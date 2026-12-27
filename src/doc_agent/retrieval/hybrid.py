from __future__ import annotations

import json
import re
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from doc_agent.config import settings
from doc_agent.ingestion.chunker import Chunk
from doc_agent.retrieval.vector_store import RetrievedItem

# Keep alphanumeric technical identifiers (e.g., STM32H743, TIM1_CR1, 3.3V) intact
_TECH_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-]+|[\u4e00-\u9fff]+")


def tokenize_tech_text(text: str) -> list[str]:
    """Mixed Chinese + English/code-aware tokenizer for technical manuals."""
    tokens: list[str] = []
    for seg in _TECH_TOKEN_RE.findall(text):
        if re.match(r"^[\u4e00-\u9fff]+$", seg):
            tokens.extend(t.strip().lower() for t in jieba.cut_for_search(seg) if t.strip())
        else:
            tokens.append(seg.lower())
    return tokens


class BM25Store:
    """Lightweight disk-persisted BM25 index for exact model/register/parameter matching."""

    def __init__(self, index_name: str = "v1_bm25") -> None:
        settings.ensure_dirs()
        self.path: Path = settings.storage_dir / f"{index_name}.json"
        self._records: list[dict] = []
        self._bm25: BM25Okapi | None = None

    def build_and_save(self, chunks: list[Chunk]) -> None:
        records = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "source_name": c.source_name,
                "text": c.text,
                "parent_id": c.parent_id,
                "parent_text": c.parent_text,
                "metadata": c.metadata,
            }
            for c in chunks
        ]
        self.path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        self._records = records
        tokenized = [tokenize_tech_text(r["text"]) for r in records]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def load(self) -> None:
        if self._bm25 is not None:
            return
        if not self.path.exists():
            raise RuntimeError(f"BM25 index not found at {self.path}. Run ingest first.")
        self._records = json.loads(self.path.read_text(encoding="utf-8"))
        tokenized = [tokenize_tech_text(r["text"]) for r in self._records]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def search(self, query: str, top_k: int = 15) -> list[RetrievedItem]:
        self.load()
        if not self._bm25 or not self._records:
            return []
        q_tokens = tokenize_tech_text(query)
        scores = self._bm25.get_scores(q_tokens)
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        items: list[RetrievedItem] = []
        for idx in ranked_idx:
            if scores[idx] <= 0:
                continue
            r = self._records[idx]
            items.append(
                RetrievedItem(
                    chunk_id=r["chunk_id"],
                    doc_id=r["doc_id"],
                    source_name=r["source_name"],
                    text=r["text"],
                    parent_id=r["parent_id"],
                    parent_text=r["parent_text"],
                    score=float(scores[idx]),
                    metadata=r.get("metadata", {}),
                )
            )
        return items


def rrf_fuse(
    ranked_lists: list[list[RetrievedItem]],
    k: int = 60,
    top_n: int = 15,
) -> list[RetrievedItem]:
    """Reciprocal Rank Fusion (RRF) combining Dense + BM25 candidates."""
    scores: dict[str, float] = {}
    best_item: dict[str, RetrievedItem] = {}

    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
            if item.chunk_id not in best_item:
                best_item[item.chunk_id] = item

    sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_n]
    fused: list[RetrievedItem] = []
    for cid in sorted_ids:
        item = best_item[cid]
        fused.append(
            RetrievedItem(
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
                source_name=item.source_name,
                text=item.text,
                parent_id=item.parent_id,
                parent_text=item.parent_text,
                score=scores[cid],
                metadata=item.metadata,
            )
        )
    return fused


class LocalReranker:
    """8GB VRAM friendly Cross-Encoder reranker (FP16 bge-reranker-v2-m3 ~1.1GB)."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.reranker_model
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            device = settings.resolve_device()
            model_kwargs = {}
            if device == "cuda" and settings.use_fp16:
                model_kwargs["torch_dtype"] = torch.float16
            self._model = CrossEncoder(
                self.model_name,
                device=device,
                model_kwargs=model_kwargs,
            )

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedItem],
        top_k: int = 5,
    ) -> list[RetrievedItem]:
        if not candidates:
            return []
        self._ensure_loaded()
        pairs = [(query, c.text) for c in candidates]
        scores = self._model.predict(pairs, batch_size=16, show_progress_bar=False)

        scored: list[RetrievedItem] = []
        for item, sc in zip(candidates, scores, strict=True):
            scored.append(
                RetrievedItem(
                    chunk_id=item.chunk_id,
                    doc_id=item.doc_id,
                    source_name=item.source_name,
                    text=item.text,
                    parent_id=item.parent_id,
                    parent_text=item.parent_text,
                    score=float(sc),
                    metadata=item.metadata,
                )
            )
        scored.sort(key=lambda x: x.score, reverse=True)
        return deduplicate_parents(scored, top_k=top_k)


def deduplicate_parents(items: list[RetrievedItem], top_k: int = 5) -> list[RetrievedItem]:
    """Keep top-scoring child per parent chunk so LLM gets full parent context without duplication."""
    seen_parents: set[str] = set()
    unique: list[RetrievedItem] = []
    for item in items:
        key = item.parent_id or item.chunk_id
        if key in seen_parents:
            continue
        seen_parents.add(key)
        unique.append(item)
        if len(unique) >= top_k:
            break
    return unique

from __future__ import annotations

import argparse
import time

from rich.console import Console

from doc_agent.config import settings
from doc_agent.ingestion.chunker import parent_child_markdown_chunk
from doc_agent.ingestion.pdf_parser import load_documents
from doc_agent.llm_client import LLMClient
from doc_agent.pipelines.v0_baseline import RAGAnswer, SYSTEM_PROMPT
from doc_agent.retrieval.embedder import Embedder
from doc_agent.retrieval.hybrid import (
    BM25Store,
    LocalReranker,
    deduplicate_parents,
    rrf_fuse,
)
from doc_agent.retrieval.vector_store import LocalQdrantStore, RetrievedItem

console = Console()


class V1HybridRAGPipeline:
    """V1 Hybrid RAG: MinerU/MD table-aware Parent-Child + Dense/BM25 + RRF + Reranker."""

    COLLECTION = "v1_hybrid"

    def __init__(
        self,
        embedder: Embedder | None = None,
        llm: LLMClient | None = None,
        use_reranker: bool | None = None,
        reranker: LocalReranker | None = None,
    ) -> None:
        self.embedder = embedder or Embedder()
        self.store = LocalQdrantStore(collection_name=self.COLLECTION, storage_subdir="qdrant_v1")
        self.bm25 = BM25Store(index_name="v1_bm25")
        self.use_reranker = settings.use_reranker if use_reranker is None else use_reranker
        if self.use_reranker:
            self.reranker = reranker or LocalReranker()
        else:
            self.reranker = None
        self._llm = llm

    def close(self) -> None:
        self.store.close()

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient()
        return self._llm

    def ingest(self, parent_size: int = 1200, child_size: int = 350) -> int:
        docs = load_documents(
            settings.raw_pdf_dir,
            parsed_dir=settings.parsed_dir,
            prefer_parsed_md=True,
            strip_references=True,
        )
        if not docs:
            raise FileNotFoundError(
                f"No files found in {settings.raw_pdf_dir} or {settings.parsed_dir}."
            )
        all_chunks = []
        for doc in docs:
            all_chunks.extend(
                parent_child_markdown_chunk(
                    doc,
                    parent_size=parent_size,
                    child_size=child_size,
                )
            )

        console.print(
            f"[cyan][V1] Loaded {len(docs)} docs -> {len(all_chunks)} parent-child chunks.[/cyan]"
        )
        vectors = self.embedder.encode([c.text for c in all_chunks]).tolist()
        self.store.recreate_and_upsert(all_chunks, vectors)
        self.bm25.build_and_save(all_chunks)
        console.print(
            f"[green][V1] Indexed {len(all_chunks)} chunks into Qdrant + BM25.[/green]"
        )
        return len(all_chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        recall_k: int = 15,
    ) -> list[RetrievedItem]:
        q_vec = self.embedder.encode_query(query)
        dense_hits = self.store.search(q_vec, top_k=recall_k)
        bm25_hits = self.bm25.search(query, top_k=recall_k)
        fused = rrf_fuse([dense_hits, bm25_hits], top_n=recall_k)

        if self.reranker is not None:
            return self.reranker.rerank(query, fused, top_k=top_k)
        return deduplicate_parents(fused, top_k=top_k)

    def ask(self, query: str, top_k: int = 5) -> RAGAnswer:
        t0 = time.perf_counter()
        contexts = self.retrieve(query, top_k=top_k)
        retrieval_s = time.perf_counter() - t0

        # Feed full parent_text (preserving full Markdown tables & section context) to LLM
        context_block = "\n\n---\n\n".join(
            f"[父文档块 {i + 1} | 来源: {c.source_name} | 相关度: {c.score:.4f}]\n{c.parent_text}"
            for i, c in enumerate(contexts)
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【参考文档片段】\n{context_block}\n\n【用户问题】\n{query}"},
        ]
        llm_resp = self.llm.chat(messages)
        total_s = time.perf_counter() - t0
        return RAGAnswer(
            answer=llm_resp.content,
            contexts=contexts,
            retrieval_latency_s=retrieval_s,
            llm_latency_s=llm_resp.latency_s,
            total_latency_s=total_s,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="V1 Hybrid RAG Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="Parse docs and build V1 Dense + BM25 index")
    ask_p = sub.add_parser("ask", help="Query V1 hybrid index")
    ask_p.add_argument("question", type=str)
    ask_p.add_argument("--top-k", type=int, default=5)
    ask_p.add_argument("--no-rerank", action="store_true", help="Ablation: disable reranker")
    args = parser.parse_args()

    pipe = V1HybridRAGPipeline(use_reranker=not getattr(args, "no_rerank", False))
    if args.cmd == "ingest":
        pipe.ingest()
    elif args.cmd == "ask":
        res = pipe.ask(args.question, top_k=args.top_k)
        console.print(f"\n[bold green]V1 回答 ({res.total_latency_s:.2f}s):[/bold green]\n{res.answer}\n")
        console.print("[dim]Top 召回来源:[/dim]", [c.source_name for c in res.contexts])


if __name__ == "__main__":
    main()

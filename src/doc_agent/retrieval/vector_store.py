from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from doc_agent.config import settings
from doc_agent.ingestion.chunker import Chunk


@dataclass
class RetrievedItem:
    chunk_id: str
    doc_id: str
    source_name: str
    text: str
    parent_id: str
    parent_text: str
    score: float
    metadata: dict


class LocalQdrantStore:
    """Zero-Docker embedded Qdrant store persisted on disk."""

    def __init__(self, collection_name: str, storage_subdir: str = "qdrant") -> None:
        settings.ensure_dirs()
        self.collection_name = collection_name
        db_path: Path = settings.storage_dir / storage_subdir
        db_path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(db_path))

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass

    def recreate_and_upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        dim = len(vectors[0])
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vec,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "source_name": chunk.source_name,
                    "text": chunk.text,
                    "parent_id": chunk.parent_id,
                    "parent_text": chunk.parent_text,
                    "metadata": chunk.metadata,
                },
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]

        # Batch upsert to avoid memory spikes
        batch_size = 128
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
            )

    def search(self, query_vector: list[float], top_k: int = 5) -> list[RetrievedItem]:
        if not self.client.collection_exists(self.collection_name):
            raise RuntimeError(
                f"Collection '{self.collection_name}' not found. Run ingest first."
            )
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
        )
        items: list[RetrievedItem] = []
        for pt in resp.points:
            p = pt.payload or {}
            items.append(
                RetrievedItem(
                    chunk_id=p.get("chunk_id", str(pt.id)),
                    doc_id=p.get("doc_id", ""),
                    source_name=p.get("source_name", ""),
                    text=p.get("text", ""),
                    parent_id=p.get("parent_id", ""),
                    parent_text=p.get("parent_text", p.get("text", "")),
                    score=float(pt.score),
                    metadata=p.get("metadata", {}),
                )
            )
        return items

from __future__ import annotations

import numpy as np
from openai import OpenAI

from doc_agent.config import settings


class Embedder:
    """8GB VRAM friendly embedder supporting local FP16 BGE models or OpenAI-compatible APIs."""

    def __init__(self) -> None:
        self.backend = settings.embedding_backend
        self.model_name = settings.embedding_model
        self._st_model = None
        self._api_client: OpenAI | None = None

    def _ensure_loaded(self) -> None:
        if self.backend == "local":
            if self._st_model is None:
                import torch
                from sentence_transformers import SentenceTransformer

                device = settings.resolve_device()
                model_kwargs = {}
                if device == "cuda" and settings.use_fp16:
                    model_kwargs["torch_dtype"] = torch.float16
                self._st_model = SentenceTransformer(
                    self.model_name,
                    device=device,
                    model_kwargs=model_kwargs,
                )
        else:
            if self._api_client is None:
                api_key = settings.embedding_api_key or settings.llm_api_key
                base_url = settings.embedding_base_url or settings.llm_base_url
                if not api_key:
                    raise ValueError("EMBEDDING_API_KEY (or LLM_API_KEY) is required for API embeddings.")
                self._api_client = OpenAI(api_key=api_key, base_url=base_url)

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        self._ensure_loaded()
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if self.backend == "local":
            vectors = self._st_model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=len(texts) > 32,
            )
            return np.asarray(vectors, dtype=np.float32)

        # OpenAI-compatible batch embedding
        all_vecs: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self._api_client.embeddings.create(model=self.model_name, input=batch)
            all_vecs.extend([item.embedding for item in resp.data])
        arr = np.asarray(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr / norms

    def encode_query(self, query: str) -> list[float]:
        vec = self.encode([query], batch_size=1)[0]
        return vec.tolist()

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings (OpenAI-compatible: DeepSeek / Qwen / local vLLM)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"

    # Judge LLM for evaluation
    judge_llm_api_key: str = ""
    judge_llm_base_url: str = "https://api.deepseek.com/v1"
    judge_llm_model: str = "deepseek-chat"

    # Embedding & Reranker settings (optimized for 8GB VRAM)
    embedding_backend: Literal["local", "api"] = "local"
    embedding_model: str = "BAAI/bge-m3"
    embedding_api_key: str = ""
    embedding_base_url: str = ""

    use_reranker: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    device: Literal["auto", "cuda", "cpu"] = "auto"
    use_fp16: bool = True
    hf_endpoint: str = "https://hf-mirror.com"

    # Paths
    raw_pdf_dir: Path = PROJECT_ROOT / "data" / "raw_pdfs"
    parsed_dir: Path = PROJECT_ROOT / "data" / "parsed"
    storage_dir: Path = PROJECT_ROOT / "storage"
    output_dir: Path = PROJECT_ROOT / "outputs"

    def ensure_dirs(self) -> None:
        for path in (self.raw_pdf_dir, self.parsed_dir, self.storage_dir, self.output_dir):
            path.mkdir(parents=True, exist_ok=True)

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def apply_hf_mirror(self) -> None:
        if self.hf_endpoint and not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = self.hf_endpoint


settings = Settings()
settings.apply_hf_mirror()

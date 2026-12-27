"""Environment & RTX 5060 Ti (8GB) sanity checker."""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.table import Table

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-api", action="store_true", help="Skip LLM API connectivity check")
    args = parser.parse_args()

    table = Table(title="Tech-Doc Agent Environment Check")
    table.add_column("Check Item", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details")

    # 1. Python version
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 11)
    table.add_row("Python", "OK" if py_ok else "WARN", py_ver)

    # 2. PyTorch & RTX 5060 Ti (sm_120) kernel check
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            # Run a real FP16 CUDA matmul to verify sm_120 kernel support
            x = torch.randn((256, 256), device="cuda", dtype=torch.float16)
            _ = (x @ x).sum().item()
            table.add_row(
                "PyTorch + CUDA",
                "OK",
                f"torch {torch.__version__} | {name} ({vram_gb:.2f} GB) | FP16 kernel verified",
            )
        else:
            table.add_row(
                "PyTorch + CUDA",
                "WARN",
                f"torch {torch.__version__} | CUDA unavailable (check cu128 install)",
            )
    except Exception as exc:
        table.add_row("PyTorch + CUDA", "FAIL", str(exc))

    # 3. Core libraries
    for mod in ("pymupdf", "qdrant_client", "rank_bm25", "sentence_transformers", "langgraph"):
        try:
            __import__(mod)
            table.add_row(f"Package: {mod}", "OK", "installed")
        except Exception as exc:
            table.add_row(f"Package: {mod}", "MISSING", str(exc))

    # 4. API check
    if not args.skip_api:
        try:
            from doc_agent.llm_client import LLMClient

            client = LLMClient()
            resp = client.chat([{"role": "user", "content": "回复 OK 两个字母即可"}], max_tokens=16)
            table.add_row(
                "LLM API",
                "OK",
                f"{client.model} replied '{resp.content}' in {resp.latency_s:.2f}s",
            )
        except Exception as exc:
            table.add_row("LLM API", "FAIL", str(exc))

    console.print(table)


if __name__ == "__main__":
    main()

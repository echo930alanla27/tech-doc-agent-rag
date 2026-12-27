"""Download curated LLM / RL / RAG / Agent / Inference papers from arXiv."""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

from rich.console import Console

from doc_agent.config import settings

console = Console()

# 15 core LLM/AI papers (high interview value + rich tables/formulas for RAG ablation)
CURATED_PAPERS: list[tuple[str, str, str]] = [
    ("1706.03762", "1706.03762_transformer_attention.pdf", "Attention Is All You Need"),
    ("2106.09685", "2106.09685_lora.pdf", "LoRA: Low-Rank Adaptation of Large Language Models"),
    ("2305.18290", "2305.18290_dpo.pdf", "Direct Preference Optimization (DPO)"),
    ("2402.03300", "2402.03300_deepseekmath_grpo.pdf", "DeepSeekMath (GRPO)"),
    ("2309.06180", "2309.06180_vllm_pagedattention.pdf", "vLLM: PagedAttention"),
    ("2305.14314", "2305.14314_qlora.pdf", "QLoRA: Efficient Finetuning of Quantized LLMs"),
    ("2501.12948", "2501.12948_deepseek_r1.pdf", "DeepSeek-R1"),
    ("2210.03629", "2210.03629_react.pdf", "ReAct: Synergizing Reasoning and Acting"),
    ("2005.11401", "2005.11401_rag.pdf", "Retrieval-Augmented Generation (RAG)"),
    ("2310.11511", "2310.11511_self_rag.pdf", "Self-RAG"),
    ("2302.04761", "2302.04761_toolformer.pdf", "Toolformer"),
    ("2104.09864", "2104.09864_roformer_rope.pdf", "RoFormer (RoPE)"),
    ("2305.13245", "2305.13245_gqa.pdf", "Grouped-Query Attention (GQA)"),
    ("2307.08691", "2307.08691_flashattention2.pdf", "FlashAttention-2"),
    ("2412.15115", "2412.15115_qwen25.pdf", "Qwen2.5 Technical Report"),
]


def download_paper(arxiv_id: str, dest: Path, retries: int = 3) -> bool:
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    headers = {"User-Agent": "Mozilla/5.0 (tech-doc-agent-rag academic setup)"}
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                raise ValueError("Response is not a valid PDF file.")
            dest.write_bytes(data)
            return True
        except Exception as exc:
            console.print(f"[yellow]  Attempt {attempt}/{retries} failed for {arxiv_id}: {exc}[/yellow]")
            time.sleep(2 * attempt)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download curated LLM/AI arXiv papers")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of papers to download (default: 5 for fast starter test; use 15 for all)",
    )
    parser.add_argument("--all", action="store_true", help="Download all 15 curated papers")
    args = parser.parse_args()

    settings.ensure_dirs()
    targets = CURATED_PAPERS if args.all else CURATED_PAPERS[: args.limit]
    console.print(f"[cyan]Target directory: {settings.raw_pdf_dir}[/cyan]")

    ok_count = 0
    for idx, (arxiv_id, filename, title) in enumerate(targets, start=1):
        dest = settings.raw_pdf_dir / filename
        if dest.exists() and dest.stat().st_size > 10_000:
            console.print(f"[dim][{idx}/{len(targets)}] Already exists: {filename}[/dim]")
            ok_count += 1
            continue
        console.print(f"[cyan][{idx}/{len(targets)}] Downloading {arxiv_id} ({title})...[/cyan]")
        if download_paper(arxiv_id, dest):
            size_mb = dest.stat().st_size / (1024 * 1024)
            console.print(f"[green]  Saved {filename} ({size_mb:.2f} MB)[/green]")
            ok_count += 1
            time.sleep(1.5)  # Respect arXiv rate limit

    console.print(f"\n[bold green]Done: {ok_count}/{len(targets)} papers ready in {settings.raw_pdf_dir}[/bold green]")


if __name__ == "__main__":
    main()

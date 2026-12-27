"""Audit and build a clean, balanced benchmark dataset (filtering References trivia + adding adversarial refusals)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from rich.console import Console

from doc_agent.config import PROJECT_ROOT

console = Console()

DIRTY_KEYWORDS = (
    "参考文献",
    "References",
    "Bibliography",
    "预印本编号",
    "arXiv 编号",
    "arXiv编号",
    "CoRR 编号",
    "页码范围",
)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    eval_dir = PROJECT_ROOT / "data" / "eval"
    starter = load_jsonl(eval_dir / "arxiv_starter_12.jsonl")
    auto_raw = load_jsonl(eval_dir / "arxiv_auto_90.jsonl")
    refusals = load_jsonl(eval_dir / "arxiv_refusal_12.jsonl")

    cleaned_auto = []
    dropped = []
    for row in auto_raw:
        q = row.get("question", "")
        if any(k in q for k in DIRTY_KEYWORDS):
            dropped.append(row)
        else:
            cleaned_auto.append(row)

    merged = starter + cleaned_auto + refusals
    out_path = eval_dir / "arxiv_bench_clean_102.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = Counter(r["type"] for r in merged)
    console.print(f"[yellow]Filtered out {len(dropped)} bibliography/reference noise questions.[/yellow]")
    console.print(f"[bold green]Saved clean benchmark ({len(merged)} questions) -> {out_path}[/bold green]")
    for k, v in sorted(counts.items()):
        console.print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()

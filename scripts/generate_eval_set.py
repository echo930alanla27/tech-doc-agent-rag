"""Semi-automated synthetic evaluation set generator from your PDF/Markdown corpus."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rich.console import Console

from doc_agent.config import settings
from doc_agent.ingestion.chunker import parent_child_markdown_chunk
from doc_agent.ingestion.pdf_parser import load_documents
from doc_agent.llm_client import LLMClient

console = Console()

GEN_PROMPT = """你是一名严格的学术 RAG 评测集构造专家。
请根据下方【论文片段】，生成 {n} 道高质量中文评测题（尽量覆盖：具体实验数据/表格提取、方法原理细节、数值对比），要求：
1. 问题必须能仅靠该片段明确回答，避免含糊指代（如“本文”、“上表”，必须明确写出论文方法名，如“在 LoRA 论文中...”）。
2. 每条输出包含字段：type（single_hop / table_extract / multi_hop_calc）、question、ground_truth、expected_keywords（2~4个核心关键词或数字字符串）。
3. 严格返回 JSON 数组，不要输出任何额外解释文本。

【来源文件】{source_name}
【论文片段】
{chunk_text}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic QA eval set from loaded docs")
    parser.add_argument("--per-doc", type=int, default=6, help="Questions per document")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/arxiv_auto_eval.jsonl"),
        help="Output JSONL file",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    docs = load_documents(
        settings.raw_pdf_dir,
        parsed_dir=settings.parsed_dir,
        prefer_parsed_md=True,
        strip_references=True,
    )
    if not docs:
        raise FileNotFoundError(f"No documents found in {settings.raw_pdf_dir}")

    llm = LLMClient()
    results: list[dict] = []
    q_idx = 1

    for doc in docs:
        chunks = parent_child_markdown_chunk(doc, parent_size=1600, child_size=1600)
        # Prefer meaty middle chunks (avoid pure references/title pages)
        candidates = [c for c in chunks if len(c.parent_text) > 500]
        if not candidates:
            continue
        sampled = random.sample(candidates, k=min(2, len(candidates)))
        per_chunk = max(1, args.per_doc // len(sampled))

        console.print(f"[cyan]Generating QA from {doc.source_name} ({len(sampled)} chunks)...[/cyan]")
        for ch in sampled:
            prompt = GEN_PROMPT.format(
                n=per_chunk,
                source_name=doc.source_name,
                chunk_text=ch.parent_text[:2200],
            )
            resp = llm.chat([{"role": "user", "content": prompt}], temperature=0.3, max_tokens=1200)
            raw = resp.content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                qa_list = json.loads(raw)
                if not isinstance(qa_list, list):
                    continue
                for qa in qa_list:
                    if not qa.get("question") or not qa.get("ground_truth"):
                        continue
                    results.append(
                        {
                            "id": f"auto_{q_idx:03d}",
                            "type": qa.get("type", "single_hop"),
                            "question": qa["question"],
                            "ground_truth": qa["ground_truth"],
                            "expected_source": doc.source_name,
                            "expected_keywords": qa.get("expected_keywords", []),
                        }
                    )
                    q_idx += 1
            except Exception as exc:
                console.print(f"[yellow]  Parse failed on {doc.source_name}: {exc}[/yellow]")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    console.print(
        f"[bold green]Generated {len(results)} synthetic QA items -> {args.output}[/bold green]\n"
        "[dim]Reminder: manually review & filter bad questions before putting metrics on your resume![/dim]"
    )


if __name__ == "__main__":
    main()

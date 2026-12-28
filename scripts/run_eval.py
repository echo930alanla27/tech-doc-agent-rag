"""Automated ablation benchmark runner for V0 vs V1 vs V2."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from doc_agent.config import settings
from doc_agent.eval_metrics import (
    SOURCE_K,
    get_expected_sources,
    score_sources,
    summarize_source_metrics,
)
from doc_agent.llm_client import LLMClient

console = Console()


def load_eval_set(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            item = json.loads(line)
            item["expected_sources"] = get_expected_sources(item)
            items.append(item)
    return items


def compute_keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    ans_low = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in ans_low)
    return hits / len(expected_keywords)


def judge_answer(
    judge_llm: LLMClient, question: str, ground_truth: str, answer: str, cross_paper: bool = False
) -> tuple[int, str]:
    requirement = (
        "跨论文题需覆盖标准答案中每篇论文的必要事实和连接这些事实的推导或比较，遗漏任一关键环节判 0 分。"
        if cross_paper
        else ""
    )
    prompt = (
        "你是严格的技术问答评测裁判。对比【标准答案】与【模型回答】，判断模型回答的核心结论与数值是否准确"
        f"（拒答题需正确拒答）。{requirement}严格返回 JSON：\n"
        '{"score": 0或1, "reason": "不超过30字简短理由"}\n\n'
        f"【问题】{question}\n【标准答案】{ground_truth}\n【模型回答】{answer}"
    )
    resp = judge_llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=120)
    try:
        raw = resp.content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw)
        return int(data.get("score", 0)), str(data.get("reason", ""))
    except Exception:
        return 0, f"parse_failed: {resp.content[:60]}"


def build_pipeline(mode: str, embedder, llm, reranker=None):
    if mode == "v0":
        from doc_agent.pipelines.v0_baseline import V0BaselinePipeline

        return V0BaselinePipeline(embedder=embedder, llm=llm)
    if mode == "v1":
        from doc_agent.pipelines.v1_hybrid_rag import V1HybridRAGPipeline

        return V1HybridRAGPipeline(
            embedder=embedder, llm=llm, use_reranker=True, reranker=reranker
        )
    if mode == "v1_no_rerank":
        from doc_agent.pipelines.v1_hybrid_rag import V1HybridRAGPipeline

        return V1HybridRAGPipeline(embedder=embedder, llm=llm, use_reranker=False)
    if mode == "v2":
        from doc_agent.agent.graph import V2AgentPipeline
        from doc_agent.pipelines.v1_hybrid_rag import V1HybridRAGPipeline

        retriever = V1HybridRAGPipeline(
            embedder=embedder, llm=llm, use_reranker=True, reranker=reranker
        )
        return V2AgentPipeline(retriever=retriever, llm=llm)
    raise ValueError(f"Unsupported mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate V0 / V1 / V2 pipelines")
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval/eval_template.jsonl"))
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["v0", "v1"],
        choices=["v0", "v1_no_rerank", "v1", "v2"],
    )
    parser.add_argument("--use-judge", action="store_true", help="Enable LLM-as-a-Judge accuracy scoring")
    args = parser.parse_args()

    eval_items = load_eval_set(args.eval_file)
    console.print(f"[cyan]Loaded {len(eval_items)} eval questions from {args.eval_file}[/cyan]")

    from doc_agent.retrieval.embedder import Embedder
    from doc_agent.retrieval.hybrid import LocalReranker

    # Share GPU models across all modes to stay well within 8GB VRAM
    shared_embedder = Embedder()
    shared_llm = LLMClient()
    shared_reranker = LocalReranker() if any(m in ("v1", "v2") for m in args.modes) else None

    # Warm up local GPU models before timing so cold-start/download doesn't skew P95 latency
    console.print("[dim]Warming up local embedding/reranker models on GPU...[/dim]")
    _ = shared_embedder.encode_query("warmup query")
    if shared_reranker is not None:
        shared_reranker._ensure_loaded()

    judge_llm = None
    if args.use_judge:
        judge_llm = LLMClient(
            api_key=settings.judge_llm_api_key or settings.llm_api_key,
            base_url=settings.judge_llm_base_url or settings.llm_base_url,
            model=settings.judge_llm_model or settings.llm_model,
        )

    summary_rows = []
    detailed_report = {}

    for mode in args.modes:
        console.print(f"\n[bold yellow]Running evaluation for mode: {mode}[/bold yellow]")
        pipe = build_pipeline(
            mode, embedder=shared_embedder, llm=shared_llm, reranker=shared_reranker
        )
        records = []
        try:
            for item in eval_items:
                res = pipe.ask(item["question"])
                sources = item["expected_sources"]
                kw_rec = compute_keyword_recall(res.answer, item.get("expected_keywords", []))

                j_score, j_reason = None, ""
                if judge_llm is not None:
                    j_score, j_reason = judge_answer(
                        judge_llm,
                        item["question"],
                        item.get("ground_truth", ""),
                        res.answer,
                        cross_paper=len(sources) > 1,
                    )

                records.append(
                    {
                        "id": item.get("id"),
                        "type": item.get("type"),
                        "question": item["question"],
                        "ground_truth": item.get("ground_truth", ""),
                        "answer": res.answer,
                        "expected_source": item.get("expected_source"),
                        "expected_sources": sources,
                        "retrieved_sources": [c.source_name for c in res.contexts],
                        **score_sources(res.contexts, sources),
                        "keyword_recall": kw_rec,
                        "judge_score": j_score,
                        "judge_reason": j_reason,
                        "latency_s": round(res.total_latency_s, 3),
                        "trace": res.trace,
                    }
                )
        finally:
            pipe.close()

        latencies = [r["latency_s"] for r in records]
        fast_hits = [r["trace"].get("used_fast_path", False) for r in records if r.get("trace")]
        row = {
            "mode": mode,
            **summarize_source_metrics(records),
            "keyword_recall": float(np.mean([r["keyword_recall"] for r in records])),
            "judge_acc": (
                float(np.mean([r["judge_score"] for r in records]))
                if args.use_judge
                else None
            ),
            "fast_path_ratio": float(np.mean(fast_hits)) if fast_hits else None,
            "p50_s": float(np.percentile(latencies, 50)),
            "p95_s": float(np.percentile(latencies, 95)),
        }
        summary_rows.append(row)
        detailed_report[mode] = {"summary": row, "records": records}

    settings.ensure_dirs()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = settings.output_dir / f"eval_{ts}.json"
    out_path.write_text(json.dumps(detailed_report, ensure_ascii=False, indent=2), encoding="utf-8")

    table = Table(title=f"RAG Ablation Benchmark Summary ({len(eval_items)} Questions)")
    table.add_column("Mode", style="cyan")
    table.add_column("Source N")
    table.add_column(f"Source Hit@{SOURCE_K}")
    table.add_column(f"MRR@{SOURCE_K}")
    table.add_column("Keyword Recall")
    table.add_column("Judge Acc")
    table.add_column("Fast Path %")
    table.add_column("P50 / P95 (s)")

    for r in summary_rows:
        j_str = f"{r['judge_acc'] * 100:.1f}%" if r["judge_acc"] is not None else "N/A"
        fp_str = f"{r['fast_path_ratio'] * 100:.1f}%" if r["fast_path_ratio"] is not None else "-"
        table.add_row(
            r["mode"],
            str(r["source_count"]),
            f"{r['source_hit']:.1%}" if r["source_hit"] is not None else "N/A",
            f"{r['mrr']:.3f}" if r["mrr"] is not None else "N/A",
            f"{r['keyword_recall'] * 100:.1f}%",
            j_str,
            fp_str,
            f"{r['p50_s']:.2f} / {r['p95_s']:.2f}",
        )

    console.print(table)

    if any("multi_source_count" in row for row in summary_rows):
        multi_table = Table(title="Cross-paper retrieval")
        multi_table.add_column("Mode", style="cyan")
        multi_table.add_column("Questions")
        multi_table.add_column(f"All-Source Hit@{SOURCE_K}")
        multi_table.add_column(f"Source Recall@{SOURCE_K}")
        for row in summary_rows:
            multi_table.add_row(
                row["mode"],
                str(row["multi_source_count"]),
                f"{row['all_source_hit']:.1%}",
                f"{row['source_recall']:.1%}",
            )
        console.print(multi_table)

    # Per-category Judge Accuracy breakdown
    if args.use_judge:
        q_types = sorted({item.get("type", "unknown") for item in eval_items})
        cat_table = Table(title="Per-Category Judge Accuracy Breakdown")
        cat_table.add_column("Question Type", style="magenta")
        cat_table.add_column("Count")
        for m in args.modes:
            cat_table.add_column(m)
        for qt in q_types:
            cnt = sum(1 for item in eval_items if item.get("type", "unknown") == qt)
            vals = []
            for m in args.modes:
                scores = [
                    rec["judge_score"]
                    for rec in detailed_report[m]["records"]
                    if rec.get("type", "unknown") == qt and rec["judge_score"] is not None
                ]
                vals.append(f"{(np.mean(scores) * 100):.1f}%" if scores else "N/A")
            cat_table.add_row(qt, str(cnt), *vals)
        console.print(cat_table)

    console.print(f"[green]Detailed report (for Badcase analysis) saved to: {out_path}[/green]")


if __name__ == "__main__":
    main()

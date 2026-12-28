"""Source retrieval metrics for the ablation benchmark."""

import re
from statistics import fmean

SOURCE_K = 5


def _paper_key(name: str) -> str:
    """Match a curated PDF or parsed Markdown by arXiv ID, other files by exact name."""
    name = name.strip().casefold()
    match = re.match(r"^(\d{4}\.\d{4,5})(?:_|\.(?:pdf|md)$|$)", name)
    return match[1] if match else name


def get_expected_sources(item: dict) -> list[str]:
    """Normalize annotations before any model calls."""
    if "expected_sources" not in item:
        source = (item.get("expected_source") or "").strip()
        return [source] if source else []
    sources = item["expected_sources"]
    if not isinstance(sources, list) or any(not isinstance(s, str) or not s.strip() for s in sources):
        raise ValueError("expected_sources must be a list of non-empty source names")
    if len({_paper_key(s) for s in sources}) != len(sources):
        raise ValueError("expected_sources must contain distinct papers")
    return [s.strip() for s in sources]


def compute_source_metrics(
    contexts, expected_source: str | None
) -> tuple[float | None, float | None]:
    """Score the first matching passage in the top K. Unlabeled queries are excluded."""
    target = (expected_source or "").strip().lower()
    if not target:
        return None, None
    for rank, ctx in enumerate(contexts[:SOURCE_K], start=1):
        if target in ctx.source_name.lower():
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def score_sources(contexts, sources: list[str]) -> dict:
    """Keep legacy single-source scoring and measure joint coverage for cross-paper queries."""
    if len(sources) < 2:
        hit, mrr = compute_source_metrics(contexts, sources[0] if sources else None)
        return {"source_hit": hit, "mrr": mrr}

    missing = {_paper_key(s): s for s in sources}
    first = 0
    for rank, ctx in enumerate(contexts[:SOURCE_K], start=1):
        if missing.pop(_paper_key(ctx.source_name), None):
            first = first or rank
    return {
        "source_hit": float(bool(first)),
        "mrr": 1.0 / first if first else 0.0,
        "all_source_hit": float(not missing),
        "source_recall": (len(sources) - len(missing)) / len(sources),
        "missing_sources": list(missing.values()),
    }


def summarize_source_metrics(records: list[dict]) -> dict[str, float | None]:
    scored = [r for r in records if r["source_hit"] is not None]
    summary = {
        "source_count": len(scored),
        "source_hit": fmean(r["source_hit"] for r in scored) if scored else None,
        "mrr": fmean(r["mrr"] for r in scored) if scored else None,
    }
    multi = [r for r in scored if "all_source_hit" in r]
    if multi:
        summary.update(
            multi_source_count=len(multi),
            all_source_hit=fmean(r["all_source_hit"] for r in multi),
            source_recall=fmean(r["source_recall"] for r in multi),
        )
    return summary

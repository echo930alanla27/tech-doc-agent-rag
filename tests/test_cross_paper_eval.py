import json
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

from doc_agent.eval_metrics import get_expected_sources

DATA = Path(__file__).resolve().parents[1] / "data"


def read_questions(name: str) -> list[dict]:
    lines = (DATA / "eval" / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_cross_paper_benchmark_is_independent_and_fully_annotated() -> None:
    items = read_questions("arxiv_cross_paper_24.jsonl")
    original = read_questions("arxiv_bench_clean_102.jsonl")
    for field in ("id", "question"):
        values = {item[field] for item in items}
        assert len(values) == 24
        assert values.isdisjoint(item[field] for item in original)
    assert Counter(len(get_expected_sources(item)) for item in items) == {2: 16, 3: 8}
    for item in items:
        assert item["ground_truth"] and item["expected_keywords"]
        assert {ref["source"] for ref in item["evidence"]} == set(item["expected_sources"])
        assert all(ref["page"] >= 1 and ref["anchor"].strip() for ref in item["evidence"])


def test_cross_paper_evidence_matches_local_pdfs() -> None:
    items = read_questions("arxiv_cross_paper_24.jsonl")
    refs = [ref for item in items for ref in item["evidence"]]
    paths = {ref["source"]: DATA / "raw_pdfs" / ref["source"] for ref in refs}
    if not all(path.is_file() for path in paths.values()):
        pytest.skip("Local arXiv corpus not downloaded")

    import pymupdf

    def normalize(text: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", text).split())

    for name, path in paths.items():
        with pymupdf.open(path) as pdf:
            for ref in refs:
                if ref["source"] == name:
                    page = pdf[ref["page"] - 1]
                    assert normalize(ref["anchor"]) in normalize(page.get_text()), ref

from types import SimpleNamespace

import pytest

from doc_agent.eval_metrics import (
    compute_source_metrics,
    get_expected_sources,
    score_sources,
    summarize_source_metrics,
)


@pytest.mark.parametrize(
    ("sources", "target", "expected"),
    [
        (["a.pdf", "b.pdf", "b.pdf"], "B.PDF", (1.0, 0.5)),
        (["a.pdf"] * 4 + ["2005.11401_rag.pdf"], "2005.11401", (1.0, 0.2)),
        (["a.pdf"] * 5 + ["b.pdf"], "b.pdf", (0.0, 0.0)),
        ([], "b.pdf", (0.0, 0.0)),
        (["a.pdf"], "", (None, None)),
        (["a.pdf"], "  ", (None, None)),
        ([], None, (None, None)),
    ],
)
def test_source_metrics_at_five(sources, target, expected) -> None:
    contexts = [SimpleNamespace(source_name=name) for name in sources]
    assert compute_source_metrics(contexts, target) == expected


def test_source_summary_counts_misses_but_excludes_unlabeled_questions() -> None:
    records = [
        {"source_hit": 1.0, "mrr": 0.5},
        {"source_hit": 0.0, "mrr": 0.0},
        {"source_hit": None, "mrr": None},
    ]
    assert summarize_source_metrics(records) == {"source_count": 2, "source_hit": 0.5, "mrr": 0.25}


def test_source_summary_without_labels_is_unavailable() -> None:
    assert summarize_source_metrics([{"source_hit": None, "mrr": None}]) == {
        "source_count": 0,
        "source_hit": None,
        "mrr": None,
    }


def test_source_labels_accept_legacy_and_multiple_papers() -> None:
    assert get_expected_sources({}) == []
    assert get_expected_sources({"expected_source": " "}) == []
    assert get_expected_sources({"expected_source": " 1706.03762 "}) == ["1706.03762"]
    assert get_expected_sources({"expected_sources": ["A.pdf", " b.pdf "]}) == ["A.pdf", "b.pdf"]


@pytest.mark.parametrize(
    "labels",
    ["a.pdf", [None], ["a.pdf", " "], ["a.pdf", "A.pdf"], ["2005.11401", "2005.11401_rag.pdf"]],
)
def test_invalid_source_labels_are_rejected(labels) -> None:
    with pytest.raises(ValueError, match="expected_sources"):
        get_expected_sources({"expected_sources": labels})


def test_cross_paper_metrics_require_every_paper_in_the_first_five_passages() -> None:
    names = ["x.pdf", "A.pdf", "a.pdf", "x.pdf", "b.pdf", "c.pdf"]
    contexts = [SimpleNamespace(source_name=name) for name in names]
    partial = score_sources(contexts, ["a.pdf", "b.pdf", "c.pdf"])
    assert partial == {
        "source_hit": 1.0,
        "mrr": 0.5,
        "all_source_hit": 0.0,
        "source_recall": 2 / 3,
        "missing_sources": ["c.pdf"],
    }
    complete = score_sources(contexts, ["b.pdf", "a.pdf"])
    assert complete["all_source_hit"] == complete["source_recall"] == 1.0
    assert complete["missing_sources"] == []
    miss = score_sources([], ["a.pdf", "b.pdf"])
    assert miss["source_hit"] == miss["mrr"] == miss["source_recall"] == miss["all_source_hit"] == 0.0
    summary = summarize_source_metrics(
        [partial, complete, miss, score_sources(contexts, ["a.pdf"]), score_sources(contexts, [])]
    )
    assert summary["source_count"] == 4
    assert summary["multi_source_count"] == 3
    assert summary["all_source_hit"] == pytest.approx(1 / 3)
    assert summary["source_recall"] == pytest.approx((2 / 3 + 1) / 3)


def test_one_paper_cannot_satisfy_two_similar_source_names() -> None:
    ctx = [SimpleNamespace(source_name="self_rag.pdf")]
    assert score_sources(ctx, ["rag.pdf", "self_rag.pdf"])["missing_sources"] == ["rag.pdf"]
    ctx = [SimpleNamespace(source_name="2005.11401_rag.pdf")]
    assert score_sources(ctx, ["2005.11401", "2310.11511"])["missing_sources"] == ["2310.11511"]

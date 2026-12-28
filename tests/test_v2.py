"""Offline regression tests for the V2 graph with scripted model responses."""

import json
from types import SimpleNamespace

import pytest

from doc_agent.agent.mcp_tools import safe_calculate
from doc_agent.retrieval.vector_store import RetrievedItem


def hit(source, index, text="fact", parent=None, heading=""):
    key = f"{source}-{index}"
    return RetrievedItem(
        key, source, source, text, key, parent or text, 0.9, {"heading": heading}
    )


def run_graph(question, hits, replies):
    pytest.importorskip("langgraph")
    from doc_agent.agent.graph import V2AgentPipeline

    prompts = []
    responses = iter(replies)

    def chat(messages, **kwargs):
        prompts.append(messages[-1]["content"])
        reply = next(responses)
        return SimpleNamespace(
            content=json.dumps(reply) if isinstance(reply, dict) else reply
        )

    retriever = SimpleNamespace(retrieve=lambda query, top_k: hits[query][:top_k])
    agent = V2AgentPipeline(retriever=retriever, llm=SimpleNamespace(chat=chat))
    return agent.ask(question), prompts


def test_retry_preserves_supported_parents_and_balances_sources():
    hits = {
        "first": [hit("A", 0), hit("A", 1, "confirmed fact")],
        "second": [hit("B", 0)],
        "third": [hit("C", 0, "original C")],
        "retry A": [hit("A", i) for i in range(2, 6)],
        "retry B": [hit("B", i) for i in range(1, 5)],
    }
    result, prompts = run_graph(
        "综合三个来源",
        hits,
        [
            {"sub_queries": ["first", "second", "third"]},
            {"sufficient": False, "missing_info": "more", "keep_indices": [3, 4]},
            {"sub_queries": ["retry A", "retry B"]},
            {"sufficient": True},
            "answer",
        ],
    )
    assert {c.source_name for c in result.contexts[:5]} == {"A", "B", "C"}
    ids = [c.parent_id for c in result.contexts]
    assert len(ids) == len(set(ids)) <= 8
    assert {"A-1", "C-0", "A-2", "B-1"} <= set(ids)
    for prompt in prompts[-2:]:
        assert "confirmed fact" in prompt and "original C" in prompt
    assert result.trace["retry_count"] == 1


def test_grader_sees_matched_child_with_surrounding_context():
    parent = "# Title\n" + "x" * 1300 + "before MATCH after" + "y" * 1300
    hits = {
        "query": [
            hit("A", 0, "# Title\nMATCH", parent, "# Title"),
            hit("B", 0, "fallback child", "no literal match"),
        ]
    }
    _, prompts = run_graph(
        "比较数据",
        hits,
        [
            {"sub_queries": ["query"], "is_complex": True},
            {"sufficient": True},
            "answer",
        ],
    )
    assert "before MATCH after" in prompts[1]
    assert "fallback child" in prompts[1]
    assert "x" * 700 not in prompts[1]
    assert parent in prompts[2]


def test_second_retry_keeps_confirmed_evidence_if_grade_is_malformed():
    hits = {
        "a": [hit("A", 0), hit("A", 1, "carry me")],
        "b": [hit("B", 0)],
        "more": [hit("A", 2), hit("C", 0), hit("C", 1)],
        "last": [hit(f"D{i}", 0) for i in range(5)],
    }
    result, prompts = run_graph(
        "综合数据",
        hits,
        [
            {"sub_queries": ["a", "b"]},
            {"sufficient": False, "keep_indices": [3, 3, 0, True, 99, "1"]},
            {"sub_queries": ["more"]},
            "invalid JSON",
            {"sub_queries": ["last"]},
            {"sufficient": True},
            "answer",
        ],
    )
    assert result.trace["retry_count"] == 2
    assert "carry me" in prompts[-2] and "carry me" in prompts[-1]


def test_duplicate_parents_and_source_at_rank_nine():
    pytest.importorskip("langgraph")
    from doc_agent.agent.graph import _select_evidence

    a = [hit("A", i) for i in range(4)]
    b = [hit("B", i) for i in range(4)]
    prior = [a[0], b[0], hit("C", 0)]
    selected = _select_evidence([a, b], prior, [])
    assert len(selected) == len({c.parent_id for c in selected}) == 8
    assert [c.source_name for c in selected[:3]] == ["A", "B", "C"]


def test_calculator_handles_both_failed_benchmark_expressions():
    assert safe_calculate("((2+1+0+1)/4, (2+3+0+1)/4)") == "(1, 1.5)"
    assert safe_calculate("(28/4) > (64/8)") == "False"
    assert safe_calculate("[round(10/3, 2), sqrt(9), 1 <= 1]") == "(3.33, 3, True)"


@pytest.mark.parametrize(
    "expression",
    [
        "(1, __import__('os'))",
        "1 < open('x')",
        "abs(1, extra=2)",
        "1e1000",
        "1 / 1e1000",
        "1/0",
    ],
)
def test_calculator_rejects_unsafe_or_invalid_expressions(expression):
    assert safe_calculate(expression).startswith("CALC_ERROR")


def test_multi_calc_keeps_successes_and_never_prompts_with_errors():
    expressions = ["(2+1+0+1)/4", "1/0", "(2+3+0+1)/4"]
    result, prompts = run_graph(
        "计算两组平均值",
        {"q": [hit("A", 0)]},
        [
            {"sub_queries": ["q"], "needs_calc": True},
            {"sufficient": True, "calc_expressions": expressions},
            "answer",
        ],
    )
    assert "(2+1+0+1)/4 = 1" in prompts[-1]
    assert "(2+3+0+1)/4 = 1.5" in prompts[-1]
    assert "CALC_ERROR" not in prompts[-1] and "1/0" not in prompts[-1]
    assert result.trace["calculations"][1]["error"]


def test_legacy_calculation_and_fast_path():
    result, prompts = run_graph(
        "计算结果",
        {"q": [hit("A", 0)]},
        [
            {"sub_queries": ["q"], "needs_calc": True},
            {"sufficient": True, "calc_expression": "2+2"},
            "answer",
        ],
    )
    assert result.trace["calc_result"] == "4"
    assert "2+2 = 4" in prompts[-1]
    result, prompts = run_graph("simple", {"simple": [hit("A", 0)]}, ["answer"])
    assert result.trace["used_fast_path"] and len(prompts) == 1

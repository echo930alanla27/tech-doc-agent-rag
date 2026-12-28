from __future__ import annotations

import argparse
import json
import time
from itertools import zip_longest
from typing import TypedDict

from langgraph.graph import END, StateGraph
from rich.console import Console

from doc_agent.agent.mcp_tools import calculate_expressions
from doc_agent.llm_client import LLMClient
from doc_agent.pipelines.v0_baseline import RAGAnswer, SYSTEM_PROMPT
from doc_agent.pipelines.v1_hybrid_rag import V1HybridRAGPipeline
from doc_agent.retrieval.vector_store import RetrievedItem

console = Console()
_CONTEXT_LIMIT = 8


class AgentState(TypedDict):
    original_question: str
    sub_queries: list[str]
    needs_calc: bool
    is_complex: bool
    top_score: float
    used_fast_path: bool
    contexts: list[RetrievedItem]
    kept: list[RetrievedItem]
    evidence_sufficient: bool
    missing_info: str
    calculations: list[dict[str, str]]
    retry_count: int
    max_retries: int
    answer: str


_CALC_OR_COMPARE_HINTS = (
    "对比",
    "比较",
    "区别",
    "差异",
    "综合",
    "结合",
    "百分之",
    "多少倍",
    "降到",
    "提升",
    "计算",
    "两篇",
    "相比",
)


def _is_likely_complex(question: str) -> bool:
    return any(tok in question for tok in _CALC_OR_COMPARE_HINTS) or len(question) > 65


def _parse_json_loose(text: str) -> dict:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        if raw.endswith("```"):
            raw = raw[:-3]
    raw = raw.strip()
    return json.loads(raw)


def _select_evidence(
    hits: list[list[RetrievedItem]], previous: list[RetrievedItem], kept: list[RetrievedItem]
) -> list[RetrievedItem]:
    """Protect query leaders and verified facts, then cover sources before filling spare slots."""
    leaders = [group[0] for group in hits if group]
    unique = {}
    for item in leaders + kept:
        unique.setdefault(item.parent_id or item.chunk_id, item)
    protected = list(unique.values())[:_CONTEXT_LIMIT]
    for row in zip_longest(*hits, previous):
        for item in row:
            if item is not None:
                unique.setdefault(item.parent_id or item.chunk_id, item)

    ranked = list(unique.values())
    if len(hits) == 1 and not previous:
        return ranked[:_CONTEXT_LIMIT]

    # Keep the first representative of each source near the front, including on retries.
    first = {}
    repeats = []
    for item in ranked:
        source = item.source_name or item.doc_id
        if source in first:
            repeats.append(item)
        else:
            first[source] = item
    # Duplicate-source leaders and confirmed facts occupy the front of repeats.
    reserved = len(protected) - len({c.source_name or c.doc_id for c in protected})
    return (list(first.values())[:_CONTEXT_LIMIT - reserved] + repeats)[:_CONTEXT_LIMIT]


def _evidence_preview(item: RetrievedItem, limit: int = 700) -> str:
    """Center the grader's window on the matched child, stripping duplicated Markdown headings."""
    parent = item.parent_text
    heading = item.metadata.get("heading", "")
    child = item.text.removeprefix(heading + "\n") if heading else item.text
    pos = parent.find(child)
    if pos < 0:
        return child[:limit]
    start = max(0, min(pos - (limit - len(child)) // 2, len(parent) - limit))
    return parent[start : start + limit]


class V2AgentPipeline:
    """V2 Controllable Agent (LangGraph): Plan(Decompose) -> Multi-Retrieve -> Grade -> Targeted Rewrite -> Calc -> Answer."""

    def __init__(
        self,
        retriever: V1HybridRAGPipeline | None = None,
        llm: LLMClient | None = None,
        max_retries: int = 2,
    ) -> None:
        self.retriever = retriever or V1HybridRAGPipeline()
        self.llm = llm or LLMClient()
        self.max_retries = max_retries
        self.graph = self._build_graph()

    def close(self) -> None:
        self.retriever.close()

    def _node_plan(self, state: AgentState) -> dict:
        """Adaptive planner: fast-path simple single-hop queries, decompose complex multi-hop ones."""
        q = state["original_question"]
        if not _is_likely_complex(q):
            return {"sub_queries": [q], "is_complex": False, "needs_calc": False}

        prompt = (
            "你是学术论文 RAG 检索规划器（知识库主要为英文 arXiv 论文）。\n"
            "分析【用户问题】，判断是否需要拆解为多个独立的原子检索查询：\n"
            "- 如果问题只涉及单一论文/单一知识点，返回 1 条包含精准英文术语的查询，is_complex=false；\n"
            "- 如果问题涉及多篇论文对比、多个独立概念组合或跨论文数值计算，必须拆成 2~3 条**彼此独立、各自只聚焦一个对象**的英文/中英混合检索查询，is_complex=true；\n"
            "- 如果需要数值算式计算，needs_calc=true。\n"
            '严格返回 JSON：{"sub_queries": ["query1", ...], "is_complex": true/false, "needs_calc": true/false}\n\n'
            f"【用户问题】\n{q}"
        )
        resp = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=260)
        sub_queries = [q]
        is_complex = True
        needs_calc = False
        try:
            parsed = _parse_json_loose(resp.content)
            qs = [str(item).strip() for item in parsed.get("sub_queries", []) if str(item).strip()]
            if qs:
                sub_queries = qs[:3]
            is_complex = bool(parsed.get("is_complex", len(sub_queries) > 1))
            needs_calc = bool(parsed.get("needs_calc", False))
        except Exception:
            pass
        return {"sub_queries": sub_queries, "is_complex": is_complex, "needs_calc": needs_calc}

    def _node_retrieve(self, state: AgentState) -> dict:
        """Retrieve independently for each sub-query and merge round-robin to prevent single-doc dominance."""
        queries = state["sub_queries"] or [state["original_question"]]
        per_q_k = 5 if len(queries) == 1 else 4
        per_query_hits = [self.retriever.retrieve(q, top_k=per_q_k) for q in queries]
        top_score = max((h[0].score for h in per_query_hits if h), default=0.0)

        contexts = _select_evidence(per_query_hits, state["contexts"], state["kept"])
        return {"contexts": contexts, "top_score": top_score}

    def _route_after_retrieve(self, state: AgentState) -> str:
        """Fast Path: skip Grade LLM call when single-hop query has high reranker confidence."""
        if (
            state["retry_count"] == 0
            and not state["is_complex"]
            and not state["needs_calc"]
            and len(state["sub_queries"]) == 1
            and state["top_score"] >= 0.75
        ):
            return "answer_fast"
        return "grade"

    def _node_grade(self, state: AgentState) -> dict:
        ctx_preview = "\n\n".join(
            f"[{i + 1} | {c.source_name}]\n{_evidence_preview(c)}"
            for i, c in enumerate(state["contexts"])
        )
        prompt = (
            "你是严谨的学术检索证据评估器。对照【用户问题】的所有子问题，检查下方【检索证据】是否已经找齐所需事实与原始定义：\n"
            "1. 如果缺失某个关键数值、公式或某篇论文的原理解释，将 sufficient 设为 false，并在 missing_info 中精确写出缺失的事实名称（如“Transformer Base 模型的 d_model 数值”或“DPO 论文中闭式重参数化移除 Reward Model 的原理”）。\n"
            "2. 如果问题明显超出知识库范围（如不存在的模型/未测试显卡），将 sufficient 设为 true（可直接拒答，无需反复重试）。\n"
            "3. 在 keep_indices 中列出直接支撑已知事实的片段编号（从 1 开始），补检时保留。"
            "仅缺少可由已知事实推导的结论时，证据已足够。\n"
            "4. 涉及计算时，把题设和证据中已知的数值代入，每个待求量写一条独立算式。"
            "只用数字、括号、+ - * / ** % 和 sqrt、log、log10、abs、round，不写变量、单位或等号。"
            "比较数值时分别计算两侧。无需计算或缺少操作数则返回空数组。\n"
            '严格返回 JSON：{"sufficient": true/false, "missing_info": "", "keep_indices": [1, 3], '
            '"calc_expressions": ["(2+4)/2", "(8+2)/2"]}\n\n'
            f"【用户问题】\n{state['original_question']}\n\n【检索证据】\n{ctx_preview}"
        )
        resp = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=512)
        try:
            parsed = _parse_json_loose(resp.content)
        except ValueError:
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        indices = parsed.get("keep_indices", [])
        if not isinstance(indices, list):
            indices = []
        kept = [
            state["contexts"][i - 1]
            for i in indices
            if type(i) is int and 1 <= i <= len(state["contexts"])
        ]
        expressions = parsed.get("calc_expressions", parsed.get("calc_expression", []))
        if isinstance(expressions, str):
            expressions = [expressions]
        return {
            "evidence_sufficient": parsed.get("sufficient") is True,
            "missing_info": str(parsed.get("missing_info") or "").strip(),
            "kept": kept or state["kept"],
            "calculations": calculate_expressions(expressions) if isinstance(expressions, list) else [],
        }

    def _node_rewrite(self, state: AgentState) -> dict:
        """Generate targeted bilingual sub-queries specifically for missing_info."""
        prompt = (
            "上一轮检索遗漏了部分关键信息。请**只针对【缺失信息】**生成 1~2 条高度精准的英文学术检索查询"
            "（不要混入已经找到的另一篇论文的关键词，防止检索再次被挤占）。\n"
            '严格返回 JSON：{"sub_queries": ["focused_english_query"]}\n\n'
            f"【原问题】{state['original_question']}\n"
            f"【缺失信息】{state['missing_info'] or '补充缺失的方法原理或具体参数数值'}"
        )
        resp = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=180)
        new_queries = [state["missing_info"] or state["original_question"]]
        try:
            parsed = _parse_json_loose(resp.content)
            qs = [str(q).strip() for q in parsed.get("sub_queries", []) if str(q).strip()]
            if qs:
                new_queries = qs[:2]
        except Exception:
            pass
        return {
            "sub_queries": new_queries,
            "retry_count": state["retry_count"] + 1,
        }

    def _node_answer(self, state: AgentState) -> dict:
        context_block = "\n\n---\n\n".join(
            f"[父文档块 {i + 1} | 来源: {c.source_name}]\n{c.parent_text}"
            for i, c in enumerate(state["contexts"])
        )
        tool_note = ""
        results = [
            f"{c['expression']} = {c['result']}" for c in state["calculations"] if "result" in c
        ]
        if results:
            tool_note = "\n\n【安全计算工具校验结果】\n" + "\n".join(results)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"【参考文档片段】\n{context_block}{tool_note}\n\n【用户问题】\n{state['original_question']}",
            },
        ]
        resp = self.llm.chat(messages, max_tokens=1536)
        return {"answer": resp.content}

    def _node_answer_fast(self, state: AgentState) -> dict:
        out = self._node_answer(state)
        out["used_fast_path"] = True
        return out

    def _route_after_grade(self, state: AgentState) -> str:
        if state["evidence_sufficient"] or state["retry_count"] >= state["max_retries"]:
            return "answer"
        return "rewrite"

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("plan", self._node_plan)
        builder.add_node("retrieve", self._node_retrieve)
        builder.add_node("grade", self._node_grade)
        builder.add_node("rewrite", self._node_rewrite)
        builder.add_node("answer", self._node_answer)
        builder.add_node("answer_fast", self._node_answer_fast)

        builder.set_entry_point("plan")
        builder.add_edge("plan", "retrieve")
        builder.add_conditional_edges(
            "retrieve",
            self._route_after_retrieve,
            {"answer_fast": "answer_fast", "grade": "grade"},
        )
        builder.add_conditional_edges(
            "grade",
            self._route_after_grade,
            {"rewrite": "rewrite", "answer": "answer"},
        )
        builder.add_edge("rewrite", "retrieve")
        builder.add_edge("answer", END)
        builder.add_edge("answer_fast", END)
        return builder.compile()

    def ask(self, query: str) -> RAGAnswer:
        t0 = time.perf_counter()
        init_state: AgentState = {
            "original_question": query,
            "sub_queries": [],
            "needs_calc": False,
            "is_complex": False,
            "top_score": 0.0,
            "used_fast_path": False,
            "contexts": [],
            "kept": [],
            "evidence_sufficient": False,
            "missing_info": "",
            "calculations": [],
            "retry_count": 0,
            "max_retries": self.max_retries,
            "answer": "",
        }
        final_state = self.graph.invoke(init_state)
        total_s = time.perf_counter() - t0
        valid = [c for c in final_state["calculations"] if "result" in c]
        return RAGAnswer(
            answer=final_state["answer"],
            contexts=final_state["contexts"],
            retrieval_latency_s=0.0,
            llm_latency_s=total_s,
            total_latency_s=total_s,
            trace={
                "sub_queries": final_state["sub_queries"],
                "is_complex": final_state["is_complex"],
                "used_fast_path": final_state["used_fast_path"],
                "top_score": round(final_state["top_score"], 4),
                "retry_count": final_state["retry_count"],
                "missing_info": final_state["missing_info"],
                "calculations": final_state["calculations"],
                "calc_expression": ", ".join(c["expression"] for c in valid),
                "calc_result": ", ".join(c["result"] for c in valid),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="V2 LangGraph Controllable Agent")
    parser.add_argument("question", type=str)
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()

    agent = V2AgentPipeline(max_retries=args.max_retries)
    try:
        res = agent.ask(args.question)
    finally:
        agent.close()
    console.print(f"\n[bold green]V2 Agent 回答 ({res.total_latency_s:.2f}s):[/bold green]\n{res.answer}\n")
    console.print("[dim]参考来源:[/dim]", [c.source_name for c in res.contexts])


if __name__ == "__main__":
    main()

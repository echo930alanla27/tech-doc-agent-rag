"""Interactive Streamlit Demo for Tech-Doc Multi-Agent RAG (supports V0 vs V2 side-by-side comparison).

Run via:
    pip install -e ".[ui]"
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st

from doc_agent.agent.graph import V2AgentPipeline
from doc_agent.llm_client import LLMClient
from doc_agent.pipelines.v0_baseline import V0BaselinePipeline
from doc_agent.pipelines.v1_hybrid_rag import V1HybridRAGPipeline
from doc_agent.retrieval.embedder import Embedder
from doc_agent.retrieval.hybrid import LocalReranker

st.set_page_config(page_title="Tech-Doc Multi-Agent RAG", layout="wide")


@st.cache_resource
def load_shared_models():
    embedder = Embedder()
    reranker = LocalReranker()
    llm = LLMClient()
    # Warm up local GPU models once
    _ = embedder.encode_query("warmup")
    reranker._ensure_loaded()
    v0 = V0BaselinePipeline(embedder=embedder, llm=llm)
    v1 = V1HybridRAGPipeline(embedder=embedder, llm=llm, use_reranker=True, reranker=reranker)
    v2 = V2AgentPipeline(retriever=v1, llm=llm, max_retries=2)
    return v0, v1, v2


SAMPLE_QUESTIONS = [
    "结合 Transformer Base 模型的隐藏层维度 d_model 和 LoRA 的低秩分解公式，若对一个 d_model × d_model 的线性投影矩阵应用秩 r=8 的 LoRA，单矩阵的可训练参数量从多少降到多少？参数量减少了百分之多少？",
    "综合 DPO 和 DeepSeekMath (GRPO) 两篇论文，对比 DPO 与 GRPO 在消除传统 PPO 开销上的不同设计思路，以及两者在是否需要在线采样或显式奖励信号上的差异。",
    "vLLM 提出的 PagedAttention 借鉴了操作系统的什么机制？它主要解决了 LLM 推理中哪几类 KV Cache 显存浪费问题？",
    "FlashAttention-2 论文在 NVIDIA Blackwell B200 GPU 上测得的 FP4 算力利用率是多少？（对抗拒答测试）",
]

st.title("Tech-Doc Multi-Agent RAG")
st.caption("15 篇大模型核心 arXiv 论文知识库 | FP16 BGE-M3 + BGE-Reranker (8GB VRAM) | Adaptive LangGraph + MCP")

with st.sidebar:
    st.header("运行模式")
    mode = st.radio(
        "选择模式",
        ["V0 vs V2 同屏对比", "V2 Adaptive Agent", "V1 Hybrid RAG", "V0 Baseline"],
    )
    st.divider()
    st.markdown("**快捷示例问题**")
    for i, sq in enumerate(SAMPLE_QUESTIONS):
        if st.button(f"示例 {i + 1}: {sq[:26]}...", key=f"sample_{i}", use_container_width=True):
            st.session_state["query_input"] = sq

query = st.text_area(
    "输入你的论文技术问题：",
    key="query_input",
    height=90,
    placeholder="例如：对比 DPO 与 GRPO 在显存开销与在线采样上的差异...",
)


def render_result(title: str, res) -> None:
    st.subheader(title)
    cols = st.columns(3)
    cols[0].metric("端到端延迟", f"{res.total_latency_s:.2f} s")
    cols[1].metric("召回片段数", str(len(res.contexts)))
    if res.trace:
        path_label = "Fast Path" if res.trace.get("used_fast_path") else "Slow Path"
        cols[2].metric("路由通道", f"{path_label} (重试 {res.trace.get('retry_count', 0)})")
    else:
        cols[2].metric("路由通道", "Single-Hop")

    st.markdown(res.answer)

    if res.trace:
        with st.expander("Agent 推理轨迹（Plan / Grade / Calculator）", expanded=True):
            st.write("**拆解子查询 (sub_queries)**：", res.trace.get("sub_queries"))
            for calc in res.trace.get("calculations", []):
                if "result" in calc:
                    st.success(f"AST 安全计算工具：`{calc['expression']}` = **{calc['result']}**")
                else:
                    st.warning(f"算式未采用：`{calc['expression']}`（{calc['error']}）")
            if res.trace.get("missing_info"):
                st.info(f"Grade 定位缺失信息：{res.trace['missing_info']}")

    with st.expander(f"查看召回证据片段 ({len(res.contexts)} 条)"):
        for idx, ctx in enumerate(res.contexts, start=1):
            st.markdown(f"**[{idx}] `{ctx.source_name}`** (score: `{ctx.score:.4f}`)")
            st.text(ctx.parent_text[:600] + ("..." if len(ctx.parent_text) > 600 else ""))


if st.button("开始检索与推理", type="primary") and query.strip():
    with st.spinner("正在加载模型并检索论文知识库..."):
        v0, v1, v2 = load_shared_models()

    if mode.startswith("V0 vs V2"):
        left, right = st.columns(2)
        with left:
            with st.spinner("V0 Baseline 运行中..."):
                res0 = v0.ask(query.strip())
            render_result("V0 Baseline (Fixed + Dense)", res0)
        with right:
            with st.spinner("V2 Adaptive Agent 运行中..."):
                res2 = v2.ask(query.strip())
            render_result("V2 Adaptive Agent (LangGraph)", res2)
    elif mode == "V2 Adaptive Agent":
        with st.spinner("V2 Adaptive Agent 运行中..."):
            render_result("V2 Adaptive Agent", v2.ask(query.strip()))
    elif mode == "V1 Hybrid RAG":
        with st.spinner("V1 Hybrid RAG 运行中..."):
            render_result("V1 Hybrid RAG", v1.ask(query.strip()))
    else:
        with st.spinner("V0 Baseline 运行中..."):
            render_result("V0 Baseline", v0.ask(query.strip()))

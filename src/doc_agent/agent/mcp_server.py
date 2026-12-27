"""Standard Model Context Protocol (MCP) Server exposing RAG retrieval & safe math tools.

Run via:
    python -m doc_agent.agent.mcp_server
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from doc_agent.agent.mcp_tools import safe_calculate
from doc_agent.pipelines.v1_hybrid_rag import V1HybridRAGPipeline

mcp = FastMCP("tech-doc-arxiv-rag")

_retriever: V1HybridRAGPipeline | None = None


def _get_retriever() -> V1HybridRAGPipeline:
    global _retriever
    if _retriever is None:
        _retriever = V1HybridRAGPipeline(use_reranker=True)
    return _retriever


@mcp.tool()
def search_papers(query: str, top_k: int = 4) -> str:
    """Search the local arXiv LLM/AI paper knowledge base using Hybrid BM25+Dense+Reranker retrieval.

    Args:
        query: Focused search query (English or bilingual technical keywords work best).
        top_k: Number of deduplicated parent chunks to return (1-8).
    """
    top_k = max(1, min(top_k, 8))
    hits = _get_retriever().retrieve(query, top_k=top_k)
    if not hits:
        return "No relevant paper passages found."
    blocks = [
        f"[{i + 1} | Source: {h.source_name} | Score: {h.score:.4f}]\n{h.parent_text}"
        for i, h in enumerate(hits)
    ]
    return "\n\n---\n\n".join(blocks)


@mcp.tool()
def calculate_formula(expression: str) -> str:
    """Safely evaluate mathematical formulas (e.g. parameter reduction percentage or speedup ratio).

    Args:
        expression: Arithmetic expression such as '(512*512 - 2*512*8) / (512*512) * 100'.
    """
    return safe_calculate(expression)


if __name__ == "__main__":
    mcp.run()

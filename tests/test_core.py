"""Unit tests for core pure-Python RAG & Agent utilities (no GPU or API required)."""

from __future__ import annotations

import pytest

from doc_agent.agent.mcp_tools import safe_calculate
from doc_agent.ingestion.chunker import fixed_size_chunk, parent_child_markdown_chunk
from doc_agent.ingestion.pdf_parser import ParsedDocument, strip_references_section
from doc_agent.retrieval.hybrid import deduplicate_parents, rrf_fuse
from doc_agent.retrieval.vector_store import RetrievedItem


def test_strip_references_section_removes_trailing_bibliography() -> None:
    body = "Introduction and experiments. " * 40
    paper = f"{body}\n\nReferences\n[1] Vaswani et al. 2017.\n[2] Hu et al. 2021."
    cleaned = strip_references_section(paper)
    assert "Vaswani et al." not in cleaned
    assert "Introduction and experiments." in cleaned


def test_strip_references_keeps_early_word_occurrence() -> None:
    paper = "Section 1 mentions references in the text.\n" + ("Main content. " * 60)
    cleaned = strip_references_section(paper)
    assert cleaned == paper


def test_strip_references_preserves_explicit_and_lettered_appendices() -> None:
    body = "Main paper content. " * 30
    # Case 1: Explicit Appendices (e.g. RAG / Self-RAG / DeepSeekMath) even when Appendix is longer than body
    long_appendix = (
        "[Page 17]\nAppendices for Retrieval-Augmented Generation\n"
        "D Further Details on Open-Domain QA\n"
        + ("For TriviaQA, we filter out answer candidates if they do not occur in top 1000 documents. " * 35)
    )
    rag_like = f"{body}\nReferences\n[1] Vaswani et al. arXiv:1706.03762, 2017.\n\n{long_appendix}"
    cleaned_rag = strip_references_section(rag_like)
    assert "Vaswani et al." not in cleaned_rag
    assert "top 1000 documents" in cleaned_rag
    assert "[Page 17]" in cleaned_rag

    # Case 2: Lettered Appendix A without word 'Appendix' + mid-bibliography wrapped title trap (LoRA / Toolformer / QLoRA)
    lora_like = (
        f"{body}\nREFERENCES\n"
        "A. Vaswani, N. Shazeer. Attention is all you need. NeurIPS, 2017.\n"
        "Lars Grasedyck.\n"
        "A Literature Survey of Low-Rank Tensor\n"
        "Approximation Techniques. arXiv preprint arXiv:1405.3866, 2014.\n"
        "A LARGE LANGUAGE MODELS STILL NEED PARAMETER UPDATES\n"
        "Few-shot learning is advantageous when training data is scarce.\n"
        "B INFERENCE LATENCY INTRODUCED BY ADAPTER LAYERS\n"
        "Adapter layers add sequential latency."
    )
    cleaned_lora = strip_references_section(lora_like)
    assert "Literature Survey" not in cleaned_lora
    assert "Vaswani" not in cleaned_lora
    assert "A LARGE LANGUAGE MODELS STILL NEED PARAMETER UPDATES" in cleaned_lora
    assert "B INFERENCE LATENCY INTRODUCED BY ADAPTER LAYERS" in cleaned_lora

    # Case 3: PyMuPDF two-line split LaTeX headings (ICLR/NeurIPS e.g. ReAct / LoRA / QLoRA)
    react_pymupdf_like = (
        f"{body}\nREFERENCES\n"
        "Shunyu Yao et al. Webshop. arXiv preprint arXiv:2207.01206, 2022.\n"
        "Yunchang Zhu et al. Adaptive information seeking. arXiv preprint arXiv:2109.06747, 2021.\n"
        "13\n\n"
        "[Page 14]\n"
        "Published as a conference paper at ICLR 2023\n"
        "A\n"
        "ADDITIONAL RESULTS\n"
        "A.1\n"
        "GPT-3 EXPERIMENTS\n"
        "Table 5: ReAct prompting results using PaLM-540B vs. GPT-3.\n"
        + ("Table 7: An Act prompt on the ALFWorld clean task with cabinet 13 and fridge 1. " * 30)
    )
    cleaned_react = strip_references_section(react_pymupdf_like)
    assert "arXiv:2207.01206" not in cleaned_react
    assert "[Page 14]" in cleaned_react
    assert "A\nADDITIONAL RESULTS" in cleaned_react
    assert "Table 7: An Act prompt on the ALFWorld clean task" in cleaned_react


def test_parent_child_chunker_preserves_markdown_table() -> None:
    md = (
        "# Model Specs\n\n"
        "| Model | d_model | Heads | Layers |\n"
        "| --- | --- | --- | --- |\n"
        "| Base | 512 | 8 | 6 |\n"
        "| Big | 1024 | 16 | 6 |\n\n"
        "Detailed explanation paragraph about multi-head attention scaling."
    )
    doc = ParsedDocument("d1", "transformer.md", md, "markdown")
    c0 = fixed_size_chunk(doc, chunk_size=60, overlap=10)
    c1 = parent_child_markdown_chunk(doc, parent_size=400, child_size=120, child_overlap=20)
    assert len(c0) >= 3
    assert len(c1) >= 1
    assert any("| Base | 512 | 8 | 6 |" in ch.parent_text and "| Model |" in ch.parent_text for ch in c1)


def test_rrf_fuse_boosts_consensus_item() -> None:
    def mk(cid: str, pid: str, score: float) -> RetrievedItem:
        return RetrievedItem(cid, "doc", "a.pdf", f"txt-{cid}", pid, f"parent-{pid}", score, {})

    dense = [mk("c1", "p1", 0.9), mk("c2", "p2", 0.8), mk("c3", "p3", 0.7)]
    bm25 = [mk("c2", "p2", 12.0), mk("c4", "p4", 10.0), mk("c1", "p1", 8.0)]
    fused = rrf_fuse([dense, bm25], k=60, top_n=5)
    # c1 (ranks 1 & 3) and c2 (ranks 2 & 1) should outrank single-list items c3/c4
    top2_ids = {fused[0].chunk_id, fused[1].chunk_id}
    assert top2_ids == {"c1", "c2"}


def test_deduplicate_parents() -> None:
    items = [
        RetrievedItem("c1", "d", "a.pdf", "t1", "p1", "P1", 0.95, {}),
        RetrievedItem("c2", "d", "a.pdf", "t2", "p1", "P1", 0.90, {}),
        RetrievedItem("c3", "d", "b.pdf", "t3", "p2", "P2", 0.85, {}),
    ]
    dedup = deduplicate_parents(items, top_k=5)
    assert [d.parent_id for d in dedup] == ["p1", "p2"]


def test_safe_calculate_valid_and_blocks_injection() -> None:
    assert safe_calculate("(512*512 - 2*512*8) / (512*512) * 100") == "96.875"
    assert safe_calculate("sqrt(64) + 2**3") == "16"
    bad = safe_calculate("__import__('os').system('echo bad')")
    assert bad.startswith("CALC_ERROR")

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field

from rich.console import Console

from doc_agent.config import settings
from doc_agent.ingestion.chunker import fixed_size_chunk
from doc_agent.ingestion.pdf_parser import load_documents
from doc_agent.llm_client import LLMClient
from doc_agent.retrieval.embedder import Embedder
from doc_agent.retrieval.vector_store import LocalQdrantStore, RetrievedItem

console = Console()

SYSTEM_PROMPT = """你是一名严谨的技术文档问答助手。
请严格根据下方提供的【参考文档片段】回答用户问题：
1. 所有数值、参数、型号必须严格忠实于参考文档，禁止编造。
2. 回答结尾请标注信息来源文件名，例如 [来源: xxx.pdf]。
3. 如果参考文档中没有足够信息回答该问题，请明确回答“参考文档中未提及相关信息，无法确认”，不要猜测。"""


@dataclass
class RAGAnswer:
    answer: str
    contexts: list[RetrievedItem]
    retrieval_latency_s: float
    llm_latency_s: float
    total_latency_s: float
    trace: dict = field(default_factory=dict)


class V0BaselinePipeline:
    """V0 Baseline: PyMuPDF + fixed chunking + dense-only Qdrant search."""

    COLLECTION = "v0_baseline"

    def __init__(self, embedder: Embedder | None = None, llm: LLMClient | None = None) -> None:
        self.embedder = embedder or Embedder()
        self.store = LocalQdrantStore(collection_name=self.COLLECTION, storage_subdir="qdrant_v0")
        self._llm = llm

    def close(self) -> None:
        self.store.close()

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient()
        return self._llm

    def ingest(self, chunk_size: int = 500, overlap: int = 80) -> int:
        docs = load_documents(settings.raw_pdf_dir, prefer_parsed_md=False)
        if not docs:
            raise FileNotFoundError(
                f"No PDF/MD files found in {settings.raw_pdf_dir}. Put documents there first."
            )
        all_chunks = []
        for doc in docs:
            all_chunks.extend(fixed_size_chunk(doc, chunk_size=chunk_size, overlap=overlap))

        console.print(f"[cyan][V0] Loaded {len(docs)} docs -> {len(all_chunks)} fixed chunks.[/cyan]")
        vectors = self.embedder.encode([c.text for c in all_chunks]).tolist()
        self.store.recreate_and_upsert(all_chunks, vectors)
        console.print(f"[green][V0] Indexed {len(all_chunks)} chunks into Qdrant ({self.COLLECTION}).[/green]")
        return len(all_chunks)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedItem]:
        q_vec = self.embedder.encode_query(query)
        return self.store.search(q_vec, top_k=top_k)

    def ask(self, query: str, top_k: int = 5) -> RAGAnswer:
        t0 = time.perf_counter()
        contexts = self.retrieve(query, top_k=top_k)
        retrieval_s = time.perf_counter() - t0

        context_block = "\n\n---\n\n".join(
            f"[片段 {i + 1} | 来源: {c.source_name} | 分数: {c.score:.4f}]\n{c.text}"
            for i, c in enumerate(contexts)
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【参考文档片段】\n{context_block}\n\n【用户问题】\n{query}"},
        ]
        llm_resp = self.llm.chat(messages)
        total_s = time.perf_counter() - t0
        return RAGAnswer(
            answer=llm_resp.content,
            contexts=contexts,
            retrieval_latency_s=retrieval_s,
            llm_latency_s=llm_resp.latency_s,
            total_latency_s=total_s,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="V0 Baseline RAG Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="Parse raw_pdfs and build V0 index")
    ask_p = sub.add_parser("ask", help="Query V0 index")
    ask_p.add_argument("question", type=str)
    ask_p.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    pipe = V0BaselinePipeline()
    if args.cmd == "ingest":
        pipe.ingest()
    elif args.cmd == "ask":
        res = pipe.ask(args.question, top_k=args.top_k)
        console.print(f"\n[bold green]V0 回答 ({res.total_latency_s:.2f}s):[/bold green]\n{res.answer}\n")
        console.print("[dim]Top 召回来源:[/dim]", [c.source_name for c in res.contexts])


if __name__ == "__main__":
    main()

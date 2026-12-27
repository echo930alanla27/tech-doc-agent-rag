from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ParsedDocument:
    doc_id: str
    source_name: str
    content: str
    parser_type: str
    num_pages: int = 1
    metadata: dict = field(default_factory=dict)


_REF_HEADING_RE = re.compile(
    r"(?im)^(?:#{1,3}\s*)?(?:\d+\.?\s*)?(?:references|bibliography)\s*$"
)


def strip_references_section(text: str) -> str:
    """Remove trailing References/Bibliography section if it appears in the latter half of a paper."""
    if not text:
        return text
    min_pos = int(len(text) * 0.45)
    matches = [m for m in _REF_HEADING_RE.finditer(text) if m.start() >= min_pos]
    if not matches:
        return text
    return text[: matches[-1].start()].rstrip()


def _make_doc_id(path: Path) -> str:
    return hashlib.md5(path.name.encode("utf-8")).hexdigest()[:12]


def parse_pdf_pymupdf(pdf_path: Path, strip_references: bool = False) -> ParsedDocument:
    """V0 Baseline parser: plain text extraction via PyMuPDF."""
    import pymupdf

    doc = pymupdf.open(pdf_path)
    pages_text: list[str] = []
    for page_idx, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages_text.append(f"[Page {page_idx}]\n{text}")
    num_pages = len(doc)
    doc.close()
    content = "\n\n".join(pages_text)
    if strip_references:
        content = strip_references_section(content)
    return ParsedDocument(
        doc_id=_make_doc_id(pdf_path),
        source_name=pdf_path.name,
        content=content,
        parser_type="pymupdf",
        num_pages=num_pages,
    )


def parse_markdown_file(
    md_path: Path,
    parser_type: str = "markdown",
    strip_references: bool = False,
) -> ParsedDocument:
    """Load MinerU-parsed Markdown or native Markdown technical docs."""
    content = md_path.read_text(encoding="utf-8", errors="ignore")
    if strip_references:
        content = strip_references_section(content)
    return ParsedDocument(
        doc_id=_make_doc_id(md_path),
        source_name=md_path.name,
        content=content,
        parser_type=parser_type,
        num_pages=1,
    )


def load_documents(
    raw_dir: Path,
    parsed_dir: Path | None = None,
    prefer_parsed_md: bool = False,
    strip_references: bool = False,
) -> list[ParsedDocument]:
    """Load documents from raw_pdfs (and optionally prefer MinerU Markdown in parsed_dir)."""
    docs: list[ParsedDocument] = []

    # 1. If V1/V2 prefers MinerU-parsed Markdown files placed under data/parsed/
    parsed_stems: set[str] = set()
    if prefer_parsed_md and parsed_dir and parsed_dir.exists():
        for md_file in sorted(parsed_dir.rglob("*.md")):
            docs.append(
                parse_markdown_file(
                    md_file, parser_type="mineru_md", strip_references=strip_references
                )
            )
            parsed_stems.add(md_file.stem.lower())

    # 2. Fall back to raw_pdfs (supports .pdf and .md for quick prototyping)
    if raw_dir.exists():
        for file_path in sorted(raw_dir.iterdir()):
            if not file_path.is_file() or file_path.name.startswith("."):
                continue
            if file_path.stem.lower() in parsed_stems:
                continue
            suffix = file_path.suffix.lower()
            if suffix == ".pdf":
                docs.append(parse_pdf_pymupdf(file_path, strip_references=strip_references))
            elif suffix in {".md", ".txt"}:
                docs.append(
                    parse_markdown_file(
                        file_path, parser_type="raw_md", strip_references=strip_references
                    )
                )

    return docs

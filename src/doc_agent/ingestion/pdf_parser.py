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

_BIB_NOISE_RE = re.compile(
    r"(?i)(?:\barxiv\b|\bcorr\b|doi:|url\s+https?://|"
    r"https?://(?:arxiv\.org|doi\.org|aclanthology\.org|openreview\.net|proceedings\.)|"
    r"\bproceedings\s+of\b|\binternational\s+conference\b|"
    r"\badvances\s+in\s+neural\b|\btransactions\s+on\b|\bisbn\b|\bissn\b|"
    r"\bpp\.\s*\d|\bpages\s+\d+\s*[–-]\s*\d+|\bvol(?:ume)?\.?\s*\d+)"
)

_EXPLICIT_APPENDIX_RE = re.compile(
    r"^(?:#{1,3}\s*)?(?:[A-Z]\.?\s+)?"
    r"(?:Appendix|Appendices|APPENDIX|APPENDICES|Supplementary(?:\s+Material|\s+Information)?|"
    r"SUPPLEMENTARY|Author\s+Contributions?|AUTHOR\s+CONTRIBUTIONS?|"
    r"Attention\s+Visualizations?|ATTENTION\s+VISUALIZATIONS?)\b[^\n]{0,80}$"
)

_TITLE_CHARS = r"A-Za-z0-9\ufb00-\ufb04\-:/()'\u2019\u2013&+ "

_STANDALONE_A_RE = re.compile(r"^(?:#{1,3}\s*)?A\.?$")

_APPENDIX_TITLE_LINE_RE = re.compile(rf"^[A-Z][{_TITLE_CHARS}]{{2,85}}$")

_LETTERED_APPENDIX_A_RE = re.compile(
    rf"^(?:#{{1,3}}\s*)?A\.?\s+([A-Z][{_TITLE_CHARS}]{{2,85}})$"
)

_SUBSECTION_CONFIRM_RE = re.compile(
    rf"(?m)^(?:#{{1,3}}\s*)?(?:"
    rf"A\.1\.?(?:[ \t]+|\r?\n)[A-Z][^\r\n]{{1,85}}"
    rf"|B\.?(?:[ \t]+|\r?\n)[A-Z][{_TITLE_CHARS}]{{2,85}}"
    rf")$"
)

_PAGE_OR_HEADER_RE = re.compile(
    r"^(?:\[Page\s+\d+\]|\d{1,3}|Preprint\.|Published as a conference paper[^\n]*)$",
    re.IGNORECASE,
)

"""判断参考文献标题后面的内容是否真的像参考文献列表"""
def _looks_like_bibliography(after_ref: str) -> bool:
    sample = after_ref[:1800]
    if _BIB_NOISE_RE.search(sample):
        return True
    if re.search(r"(?m)^\[\d+\]\s", sample):
        return True
    return len(re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", sample)) >= 2


def _is_title_or_upper_heading(title_body: str) -> bool:
    letters = [c for c in title_body if c.isalpha()]
    if not letters:
        return False
    if sum(1 for c in letters if c.isupper()) / len(letters) >= 0.75:
        return True
    long_words = [w for w in re.findall(r"[A-Za-z\ufb00-\ufb04]+", title_body) if len(w) >= 4]
    if not long_words:
        return True
    cap_ratio = sum(1 for w in long_words if w[0].isupper()) / len(long_words)
    return cap_ratio >= 0.6


def _find_appendix_start(after_ref: str) -> int | None:
    """Locate the start offset of an Appendix/Supplementary section following References."""
    lines = after_ref.splitlines(keepends=True)
    line_starts: list[int] = []
    line_ends: list[int] = []
    pos = 0
    for ln in lines:
        line_starts.append(pos)
        pos += len(ln)
        line_ends.append(pos)

    last_meaningful = ""
    recent_page_offset: int | None = None
    non_header_since_page = 0

    for idx, line in enumerate(lines):
        stripped = line.strip()
        line_start = line_starts[idx]

        if not stripped:
            continue

        if _PAGE_OR_HEADER_RE.match(stripped):
            if stripped.lower().startswith("[page "):
                recent_page_offset = line_start
                non_header_since_page = 0
            continue

        at_page_top = recent_page_offset is not None and non_header_since_page == 0
        prev_ok = not last_meaningful or last_meaningful[-1] not in ":,;-–—\ufffd"

        # 1. Explicit single-line Appendix / Supplementary / Author Contributions heading
        if (
            prev_ok
            and 3 <= len(stripped) <= 95
            and stripped[-1] not in ".,;:-–—"
            and not _BIB_NOISE_RE.search(stripped)
            and _EXPLICIT_APPENDIX_RE.match(stripped)
        ):
            return recent_page_offset if at_page_top else line_start

        # 2. Lettered Appendix A heading: single-line ("A ADDITIONAL RESULTS")
        #    or PyMuPDF two-line LaTeX split ("A\nADDITIONAL RESULTS" / "A.\nAppendix")
        title_body: str | None = None
        after_heading_offset = line_ends[idx]

        if (
            prev_ok
            and 3 <= len(stripped) <= 95
            and stripped[-1] not in ".,;:-–—"
            and not _BIB_NOISE_RE.search(stripped)
        ):
            m_let = _LETTERED_APPENDIX_A_RE.match(stripped)
            if m_let:
                title_body = m_let.group(1).strip()

        if title_body is None and prev_ok and _STANDALONE_A_RE.match(stripped):
            next_idx = idx + 1
            while next_idx < len(lines) and not lines[next_idx].strip():
                next_idx += 1
            if next_idx < len(lines):
                next_stripped = lines[next_idx].strip()
                if (
                    not _PAGE_OR_HEADER_RE.match(next_stripped)
                    and 3 <= len(next_stripped) <= 95
                    and next_stripped[-1] not in ".,;:-–—"
                    and not _BIB_NOISE_RE.search(next_stripped)
                ):
                    if _EXPLICIT_APPENDIX_RE.match(next_stripped):
                        return recent_page_offset if at_page_top else line_start
                    if _APPENDIX_TITLE_LINE_RE.match(next_stripped):
                        title_body = next_stripped
                        after_heading_offset = line_ends[next_idx]

        if (
            title_body is not None
            and "," not in title_body
            and "." not in title_body
            and _is_title_or_upper_heading(title_body)
        ):
            rest = after_ref[after_heading_offset:]
            next_window = after_ref[after_heading_offset : after_heading_offset + 450]
            has_sub_or_b = bool(_SUBSECTION_CONFIRM_RE.search(rest))
            window_clean = not _BIB_NOISE_RE.search(next_window) and not re.search(
                r"(?m)^\[\d+\]\s", next_window
            )
            if window_clean and (has_sub_or_b or at_page_top):
                return recent_page_offset if at_page_top else line_start

        last_meaningful = stripped
        non_header_since_page += 1

    return None


def strip_references_section(text: str) -> str:
    """Excise only the [References, Appendix) span while preserving any trailing Appendices."""
    if not text:
        return text
    min_pos = int(len(text) * 0.15)
    matches = [m for m in _REF_HEADING_RE.finditer(text) if m.start() >= min_pos]
    if not matches:
        return text

    result = text
    for m in reversed(matches):
        ref_start = m.start()
        after_ref = result[m.end() :]
        if not _looks_like_bibliography(after_ref):
            continue
        app_rel = _find_appendix_start(after_ref)
        if app_rel is None:
            result = result[:ref_start].rstrip()
        else:
            app_abs = m.end() + app_rel
            result = result[:ref_start].rstrip() + "\n\n" + result[app_abs:].lstrip()
    return result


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

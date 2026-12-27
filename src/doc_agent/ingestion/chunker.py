from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from doc_agent.ingestion.pdf_parser import ParsedDocument


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_name: str
    text: str
    parent_id: str
    parent_text: str
    metadata: dict = field(default_factory=dict)


def fixed_size_chunk(
    doc: ParsedDocument,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[Chunk]:
    """V0 Baseline: naive fixed-length character sliding window."""
    text = doc.content.strip()
    if not text:
        return []

    chunks: list[Chunk] = []
    step = max(1, chunk_size - overlap)
    for idx, start in enumerate(range(0, len(text), step)):
        segment = text[start : start + chunk_size].strip()
        if not segment:
            continue
        cid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc.doc_id}:v0:{idx}"))
        chunks.append(
            Chunk(
                chunk_id=cid,
                doc_id=doc.doc_id,
                source_name=doc.source_name,
                text=segment,
                parent_id=cid,
                parent_text=segment,
                metadata={"chunker": "fixed", "index": idx},
            )
        )
    return chunks


_HEADING_RE = re.compile(r"(?m)^(#{1,4}\s+.+)$")


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown by headings, preserving heading context."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("Preamble", preamble))

    for i, m in enumerate(matches):
        heading = m.group(1).strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        if body:
            sections.append((heading, body))
    return sections


def _split_blocks_preserve_tables(text: str) -> list[str]:
    """Split text into logical blocks while keeping Markdown/HTML tables unbroken."""
    lines = text.splitlines()
    blocks: list[str] = []
    buf: list[str] = []
    in_table = False

    def flush() -> None:
        if buf:
            block = "\n".join(buf).strip()
            if block:
                blocks.append(block)
            buf.clear()

    for line in lines:
        stripped = line.strip()
        is_table_line = (
            (stripped.startswith("|") and "|" in stripped[1:])
            or "<table" in stripped.lower()
            or "</table>" in stripped.lower()
        )
        if is_table_line:
            if not in_table:
                flush()
                in_table = True
            buf.append(line)
            if "</table>" in stripped.lower():
                flush()
                in_table = False
        else:
            if in_table and not stripped:
                flush()
                in_table = False
            elif not stripped:
                flush()
            else:
                if in_table:
                    flush()
                    in_table = False
                buf.append(line)
    flush()
    return blocks


def parent_child_markdown_chunk(
    doc: ParsedDocument,
    parent_size: int = 1200,
    child_size: int = 350,
    child_overlap: int = 60,
) -> list[Chunk]:
    """V1 Chunker: heading-aware, table-preserving Parent-Child chunking."""
    sections = _split_into_sections(doc.content)
    chunks: list[Chunk] = []
    parent_counter = 0

    for heading, body in sections:
        blocks = _split_blocks_preserve_tables(body)
        # Pack blocks into parent chunks without splitting tables
        parents: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for block in blocks:
            is_table = block.lstrip().startswith("|") or "<table" in block.lower()
            if current_parts and current_len + len(block) > parent_size and not is_table:
                parents.append("\n\n".join(current_parts))
                current_parts = [block]
                current_len = len(block)
            elif current_parts and is_table and current_len + len(block) > parent_size * 1.4:
                parents.append("\n\n".join(current_parts))
                parents.append(block)
                current_parts = []
                current_len = 0
            else:
                current_parts.append(block)
                current_len += len(block) + 2

        if current_parts:
            parents.append("\n\n".join(current_parts))

        for p_text in parents:
            parent_counter += 1
            full_parent = f"{heading}\n{p_text}".strip() if heading else p_text
            pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc.doc_id}:p:{parent_counter}"))

            # Slice parent into smaller child chunks for high-precision retrieval
            step = max(1, child_size - child_overlap)
            if len(p_text) <= child_size:
                child_slices = [p_text]
            else:
                child_slices = [
                    p_text[s : s + child_size].strip()
                    for s in range(0, len(p_text), step)
                    if p_text[s : s + child_size].strip()
                ]

            for c_idx, c_text in enumerate(child_slices):
                child_with_heading = f"{heading}\n{c_text}".strip() if heading else c_text
                cid = str(
                    uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc.doc_id}:p:{parent_counter}:c:{c_idx}")
                )
                chunks.append(
                    Chunk(
                        chunk_id=cid,
                        doc_id=doc.doc_id,
                        source_name=doc.source_name,
                        text=child_with_heading,
                        parent_id=pid,
                        parent_text=full_parent,
                        metadata={
                            "chunker": "parent_child_md",
                            "heading": heading,
                            "parent_index": parent_counter,
                            "child_index": c_idx,
                        },
                    )
                )

    return chunks

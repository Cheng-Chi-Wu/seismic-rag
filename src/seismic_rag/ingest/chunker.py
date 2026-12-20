"""Chunking strategies with exact per-chunk page attribution, strict token caps, and table header preservation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from seismic_rag.config import (
    CHUNK_OVERLAP_TOKENS,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    MAX_CHUNK_TOKENS,
    PROCESSED_DATA_DIR,
    Chunk,
    DocumentPage,
)

# Matches Markdown headings or seismic code numbered headings like "12.8.1 Base Shear"
_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+.+|(?:\*{2})?(?:Chapter\s+\d+|Section\s+\d+(?:\.\d+)*|\d+(?:\.\d+){1,3})\s+[A-Z][^\n]{2,110}(?:\*{2})?)$"
)
_MD_TABLE_CHECK_RE = re.compile(r"(?:^|\n)\|[^\n]+\|\n\|[-:\s|]+\|", re.MULTILINE)
_TABLE_SEP_RE = re.compile(r"^\|(?:\s*:?-{2,}:?\s*\|)+\s*$")


def get_token_counter(
    model_name: str = EMBEDDING_MODEL,
    revision: str = EMBEDDING_REVISION,
) -> Callable[[str], int]:
    """Return a fast exact token counter using the pinned embedding model tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)

    def _count(text: str) -> int:
        if not text:
            return 0
        return len(tokenizer.encode(text, add_special_tokens=False))

    return _count


def approx_token_counter(text: str) -> int:
    """Lightweight deterministic token estimator for unit tests without HF downloads."""
    if not text:
        return 0
    return max(1, (len(re.findall(r"\S+", text)) * 4 + 2) // 3)


def format_context_header(doc_title: str, section_path: str, pdf_pages: list[int]) -> str:
    """Build a compact contextual header prepended to chunks before indexing."""
    if len(pdf_pages) == 1:
        page_str = f"p.{pdf_pages[0]}"
    else:
        page_str = f"pp.{min(pdf_pages)}-{max(pdf_pages)}"
    return f"[Doc: {doc_title} | Section: {section_path} | {page_str}]\n"


def _split_markdown_tables_and_prose(text: str) -> list[tuple[bool, str]]:
    """Split text into (is_table, block_text) blocks so Markdown tables stay intact or keep headers."""
    lines = text.splitlines()
    blocks: list[tuple[bool, str]] = []
    buf: list[str] = []
    i = 0

    while i < len(lines):
        # Detect start of a Markdown table: |...| followed by |---|...|
        if (
            i + 1 < len(lines)
            and lines[i].lstrip().startswith("|")
            and _TABLE_SEP_RE.match(lines[i + 1].strip())
        ):
            if buf:
                prose = "\n".join(buf).strip()
                if prose:
                    blocks.append((False, prose))
                buf = []
            tbl_lines = [lines[i], lines[i + 1]]
            i += 2
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            blocks.append((True, "\n".join(tbl_lines).strip()))
            continue

        buf.append(lines[i])
        i += 1

    if buf:
        prose = "\n".join(buf).strip()
        if prose:
            blocks.append((False, prose))
    return blocks


def _split_table_preserving_header(
    table_text: str,
    max_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[str]:
    """Split an oversized Markdown table by rows while repeating its 2-line header."""
    if count_tokens(table_text) <= max_tokens:
        return [table_text]

    lines = table_text.splitlines()
    if len(lines) <= 2:
        return _split_prose_atomic(table_text, max_tokens, count_tokens)

    header = lines[:2]
    header_str = "\n".join(header)
    if count_tokens(header_str) >= max_tokens:
        return _split_prose_atomic(table_text, max_tokens, count_tokens)

    out: list[str] = []
    cur_rows: list[str] = []
    for row in lines[2:]:
        candidate = "\n".join([*header, *cur_rows, row])
        if count_tokens(candidate) <= max_tokens:
            cur_rows.append(row)
        else:
            if cur_rows:
                out.append("\n".join([*header, *cur_rows]))
                cur_rows = []
            single_row_tbl = "\n".join([*header, row])
            if count_tokens(single_row_tbl) <= max_tokens:
                cur_rows = [row]
            else:
                # Pathological single wide row: hard-split row text with header
                row_budget = max(16, max_tokens - count_tokens(header_str) - 2)
                for piece in _split_prose_atomic(row, row_budget, count_tokens):
                    out.append(f"{header_str}\n{piece}")

    if cur_rows:
        out.append("\n".join([*header, *cur_rows]))
    return out


def _split_prose_atomic(
    text: str,
    max_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[str]:
    """Split prose into fine-grained pieces <= max_tokens without dropping punctuation."""
    text = text.strip()
    if not text:
        return []
    if count_tokens(text) <= max_tokens:
        return [text]

    # Hierarchical regex splitters that preserve punctuation/delimiters on the left piece
    split_patterns = [
        r"\n\n+",
        r"\n+",
        r"(?<=[.!?])\s+",
        r"\s+",
    ]

    def _split_rec(segment: str, depth: int) -> list[str]:
        segment = segment.strip()
        if not segment:
            return []
        if count_tokens(segment) <= max_tokens:
            return [segment]
        if depth >= len(split_patterns):
            # Hard character split for unspaced pathological strings
            mid = max(1, len(segment) // 2)
            return _split_rec(segment[:mid], depth) + _split_rec(segment[mid:], depth)

        parts = re.split(split_patterns[depth], segment)
        if len(parts) <= 1:
            return _split_rec(segment, depth + 1)

        joiner = "\n\n" if depth == 0 else ("\n" if depth == 1 else " ")
        pieces: list[str] = []
        buf = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            cand = f"{buf}{joiner}{part}".strip() if buf else part
            if count_tokens(cand) <= max_tokens:
                buf = cand
            else:
                if buf:
                    pieces.append(buf)
                    buf = ""
                if count_tokens(part) <= max_tokens:
                    buf = part
                else:
                    pieces.extend(_split_rec(part, depth + 1))
        if buf:
            pieces.append(buf)
        return pieces

    return _split_rec(text, 0)


def _page_segments_to_chunks(
    page_segments: list[tuple[int, str]],
    body_max_tokens: int,
    overlap_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[tuple[list[int], str]]:
    """Pack (pdf_page, text) segments into overlapping chunks with exact per-chunk page lists."""
    # Fine-grained atomic units enable genuine token overlap across chunk boundaries
    atomic_cap = min(44, max(20, overlap_tokens // 2)) if overlap_tokens > 0 else body_max_tokens
    atomic_units: list[tuple[int, str, bool]] = []  # (pdf_page, text, is_table)

    for pdf_page, raw_text in page_segments:
        for is_table, block in _split_markdown_tables_and_prose(raw_text):
            if is_table:
                for tbl_part in _split_table_preserving_header(block, body_max_tokens, count_tokens):
                    atomic_units.append((pdf_page, tbl_part, True))
            else:
                for piece in _split_prose_atomic(block, atomic_cap, count_tokens):
                    atomic_units.append((pdf_page, piece, False))

    if not atomic_units:
        return []

    def _join_units(units: list[tuple[int, str, bool]]) -> str:
        out_parts: list[str] = []
        for idx, (_, txt, is_tbl) in enumerate(units):
            if idx == 0:
                out_parts.append(txt)
            else:
                prev_tbl = units[idx - 1][2]
                sep = "\n\n" if (is_tbl or prev_tbl) else " "
                out_parts.append(sep + txt)
        return "".join(out_parts).strip()

    packed: list[tuple[list[int], str]] = []
    current: list[tuple[int, str, bool]] = []

    for unit in atomic_units:
        cand_text = _join_units([*current, unit])
        if count_tokens(cand_text) <= body_max_tokens:
            current.append(unit)
        else:
            if current:
                packed.append((sorted({u[0] for u in current}), _join_units(current)))
                # Carry trailing atomic units up to overlap_tokens (skip repeating huge tables)
                overlap_buf: list[tuple[int, str, bool]] = []
                for prev in reversed(current):
                    if prev[2]:  # don't carry full table blocks as overlap
                        break
                    cand_ov = _join_units([prev, *overlap_buf])
                    if count_tokens(cand_ov) <= overlap_tokens and count_tokens(
                        _join_units([prev, *overlap_buf, unit])
                    ) <= body_max_tokens:
                        overlap_buf.insert(0, prev)
                    else:
                        break
                current = [*overlap_buf, unit]
            else:
                current = [unit]

    if current:
        packed.append((sorted({u[0] for u in current}), _join_units(current)))

    return packed


def _make_chunk(
    chunk_id: str,
    doc_id: str,
    doc_title: str,
    strategy: Literal["fixed", "section"],
    include_context_header: bool,
    pdf_pages: list[int],
    section_path: str,
    raw_text: str,
    max_tokens: int,
    count_tokens: Callable[[str], int],
) -> Chunk:
    raw_clean = raw_text.strip()
    unique_pages = sorted(set(pdf_pages))
    header = format_context_header(doc_title, section_path, unique_pages) if include_context_header else ""
    indexed_text = f"{header}{raw_clean}" if header else raw_clean
    tok_count = count_tokens(indexed_text)

    # Hard safety invariant: trim trailing words if any pathological header+body ever hits cap
    while tok_count > max_tokens and " " in raw_clean:
        words = raw_clean.split()
        trim_to = max(1, int(len(words) * max_tokens / tok_count) - 2)
        raw_clean = " ".join(words[:trim_to]).strip()
        indexed_text = f"{header}{raw_clean}" if header else raw_clean
        tok_count = count_tokens(indexed_text)

    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_title=doc_title,
        strategy=strategy,
        include_context_header=include_context_header,
        pdf_page=unique_pages[0],
        pdf_pages=unique_pages,
        section_path=section_path,
        raw_text=raw_clean,
        indexed_text=indexed_text,
        token_count=tok_count,
        has_table=bool(_MD_TABLE_CHECK_RE.search(raw_clean)),
    )


def _compute_body_budget(
    doc_title: str,
    section_path: str,
    max_tokens: int,
    include_context_header: bool,
    count_tokens: Callable[[str], int],
) -> int:
    if not include_context_header:
        return max_tokens
    sample_header = format_context_header(doc_title, section_path, [999, 999])
    header_tokens = count_tokens(sample_header)
    return max(64, max_tokens - header_tokens - 2)


def chunk_pages_fixed(
    pages: list[DocumentPage],
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    include_context_header: bool = True,
    count_tokens: Callable[[str], int] | None = None,
) -> list[Chunk]:
    """Fixed-size recursive chunking per indexable page with strict total token budget."""
    counter = count_tokens or get_token_counter()
    chunks: list[Chunk] = []
    seq = 0

    for page in pages:
        if not page.is_indexable or not page.markdown_text.strip():
            continue
        body_budget = _compute_body_budget(
            page.doc_title, page.section_path, max_tokens, include_context_header, counter
        )
        packed = _page_segments_to_chunks(
            [(page.pdf_page, page.markdown_text)],
            body_max_tokens=body_budget,
            overlap_tokens=overlap_tokens,
            count_tokens=counter,
        )
        for p_pages, text in packed:
            seq += 1
            chunks.append(
                _make_chunk(
                    chunk_id=f"{page.doc_id}_fixed_{seq:05d}",
                    doc_id=page.doc_id,
                    doc_title=page.doc_title,
                    strategy="fixed",
                    include_context_header=include_context_header,
                    pdf_pages=p_pages,
                    section_path=page.section_path,
                    raw_text=text,
                    max_tokens=max_tokens,
                    count_tokens=counter,
                )
            )
    return chunks


def _extract_inline_sections(page: DocumentPage) -> list[tuple[str, str]]:
    """Split a page's markdown into (section_label, text_block) pairs using inline headings."""
    lines = page.markdown_text.splitlines()
    blocks: list[tuple[str, list[str]]] = []
    current_label = page.section_path
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        clean_heading = re.sub(r"^#{1,6}\s+", "", stripped).strip("*_ ")
        is_heading = bool(_HEADING_RE.match(stripped)) and len(clean_heading) >= 4
        if is_heading:
            if current_lines and "\n".join(current_lines).strip():
                blocks.append((current_label, current_lines))
            toc_root = page.section_path.split(" > ")[0] if page.section_path else ""
            if toc_root and toc_root.lower() not in clean_heading.lower() and toc_root != "Front Matter":
                current_label = f"{toc_root} > {clean_heading}"
            else:
                current_label = clean_heading
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        blocks.append((current_label, current_lines))

    return [(label, "\n".join(lns).strip()) for label, lns in blocks if "\n".join(lns).strip()]


def chunk_pages_section(
    pages: list[DocumentPage],
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    include_context_header: bool = True,
    count_tokens: Callable[[str], int] | None = None,
) -> list[Chunk]:
    """Structure-aware section chunking with exact per-subchunk page tracking & strict token cap."""
    counter = count_tokens or get_token_counter()
    chunks: list[Chunk] = []
    seq = 0

    grouped: list[dict] = []
    for page in pages:
        if not page.is_indexable or not page.markdown_text.strip():
            continue
        for sec_label, block_text in _extract_inline_sections(page):
            if (
                grouped
                and grouped[-1]["doc_id"] == page.doc_id
                and grouped[-1]["section_path"] == sec_label
                and grouped[-1]["char_len"] + len(block_text) <= max_tokens * 12
            ):
                grouped[-1]["segments"].append((page.pdf_page, block_text))
                grouped[-1]["char_len"] += len(block_text)
            else:
                grouped.append(
                    {
                        "doc_id": page.doc_id,
                        "doc_title": page.doc_title,
                        "section_path": sec_label,
                        "segments": [(page.pdf_page, block_text)],
                        "char_len": len(block_text),
                    }
                )

    for grp in grouped:
        body_budget = _compute_body_budget(
            grp["doc_title"], grp["section_path"], max_tokens, include_context_header, counter
        )
        packed = _page_segments_to_chunks(
            grp["segments"],
            body_max_tokens=body_budget,
            overlap_tokens=overlap_tokens,
            count_tokens=counter,
        )
        for sub_pages, text in packed:
            seq += 1
            chunks.append(
                _make_chunk(
                    chunk_id=f"{grp['doc_id']}_sec_{seq:05d}",
                    doc_id=grp["doc_id"],
                    doc_title=grp["doc_title"],
                    strategy="section",
                    include_context_header=include_context_header,
                    pdf_pages=sub_pages,
                    section_path=grp["section_path"],
                    raw_text=text,
                    max_tokens=max_tokens,
                    count_tokens=counter,
                )
            )
    return chunks


def build_chunks(
    pages: list[DocumentPage],
    strategy: Literal["fixed", "section"],
    include_context_header: bool = True,
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    count_tokens: Callable[[str], int] | None = None,
) -> list[Chunk]:
    """Dispatch chunking strategy."""
    if strategy == "fixed":
        return chunk_pages_fixed(
            pages,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            include_context_header=include_context_header,
            count_tokens=count_tokens,
        )
    if strategy == "section":
        return chunk_pages_section(
            pages,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            include_context_header=include_context_header,
            count_tokens=count_tokens,
        )
    raise ValueError(f"Unknown chunking strategy: {strategy}")


def compute_chunks_fingerprint(chunks: list[Chunk]) -> str:
    """Compute a deterministic SHA256 fingerprint over chunk IDs, pages, and indexed text."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(f"{c.chunk_id}|{c.pdf_pages}|{c.indexed_text}\n".encode("utf-8"))
    return h.hexdigest()


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(Chunk(**json.loads(line)))
    return chunks


def get_chunks_cache_path(strategy: Literal["fixed", "section"], include_context_header: bool) -> Path:
    hdr = "hdr" if include_context_header else "nohdr"
    return PROCESSED_DATA_DIR / f"chunks_{strategy}_{hdr}.jsonl"

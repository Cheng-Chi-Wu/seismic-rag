"""PDF parsing using PyMuPDF and pymupdf4llm with position-aware TOC section paths."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf
import pymupdf4llm
from rich.console import Console
from tqdm import tqdm

from seismic_rag.config import (
    CORPUS_DOCS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    CorpusDocumentSpec,
    DocumentPage,
)

console = Console()

_PRINTED_PAGE_RE = re.compile(r"^\s*(?:Page\s+)?(\d+(?:-\d+)?|[ivxlcdm]+)\s*$", re.IGNORECASE)
_MD_TABLE_RE = re.compile(r"(?:^|\n)\|[^\n]+\|\n\|[-:\s|]+\|", re.MULTILINE)

_NON_INDEXABLE_EXACT = frozenset(
    {
        "Cover",
        "Title Page",
        "Back Cover",
        "Disclaimer",
        "Table of Contents",
        "List of Figures",
        "List of Tables",
        "Project Participants",
        "Acronyms",
        "Symbols",
        "Glossary",
        "References",
    }
)


def _is_indexable_section(doc_id: str, section_path: str, char_count: int) -> bool:
    """Filter out navigation/front/back-matter pages (TOC, lists, glossaries, references)."""
    if char_count < 40:
        return False
    parts = [p.strip() for p in section_path.split(">")]
    leaf = parts[-1] if parts else ""
    if leaf in _NON_INDEXABLE_EXACT:
        return False
    if any(
        tok in section_path
        for tok in ("Table of Contents", "List of Figures", "List of Tables", "Project Participants")
    ):
        return False
    if doc_id == "fema_p1050_1" and leaf == "References":
        return False
    return True


def _build_page_section_map(doc: pymupdf.Document) -> dict[int, str]:
    """Map each 1-based pdf_page to the TOC section active at the start of that page."""
    toc = doc.get_toc(simple=False)  # [level, title, page_1_based, dest_dict]
    if not toc:
        return {}

    stack: list[tuple[int, str]] = []
    page_to_section: dict[int, str] = {}
    toc_idx = 0

    def _push_entry(level: int, raw_title: str) -> None:
        title = " ".join(raw_title.split())
        while stack and stack[-1][0] >= level:
            stack.pop()
        if title:
            stack.append((level, title))

    for page_num in range(1, len(doc) + 1):
        # 1. Apply any earlier-page entries plus top-of-page entries (y <= 140pt)
        deferred: list[tuple[int, str]] = []
        while toc_idx < len(toc) and toc[toc_idx][2] <= page_num:
            level, raw_title, toc_page = toc[toc_idx][0], toc[toc_idx][1], toc[toc_idx][2]
            dest = toc[toc_idx][3] if len(toc[toc_idx]) > 3 and isinstance(toc[toc_idx][3], dict) else {}
            pt = dest.get("to")
            y_pos = float(pt.y) if pt is not None and hasattr(pt, "y") else 0.0
            if toc_page < page_num or y_pos <= 140.0:
                _push_entry(level, raw_title)
            else:
                deferred.append((level, raw_title))
            toc_idx += 1

        if stack:
            page_to_section[page_num] = " > ".join(item[1] for item in stack)

        # 2. Apply mid/bottom-page headings so they take effect starting next page
        #    (within-page headings are handled by chunker's inline heading splitter)
        for level, raw_title in deferred:
            _push_entry(level, raw_title)

    return page_to_section


def _extract_printed_page(text: str) -> str | None:
    """Heuristically extract printed page label from top/bottom lines."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    for candidate in (lines[-1], lines[0]):
        m = _PRINTED_PAGE_RE.match(candidate)
        if m:
            return m.group(1)
    return None


def _clean_markdown(text: str) -> str:
    """Normalize excessive blank lines while preserving Markdown tables."""
    text = text.replace("\x00", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf_document(spec: CorpusDocumentSpec, pdf_path: Path) -> list[DocumentPage]:
    """Parse a single PDF document into page-level DocumentPage records."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = pymupdf.open(pdf_path)
    page_section_map = _build_page_section_map(doc)
    num_pages = len(doc)

    console.print(f"[cyan]Parsing[/cyan] {spec.doc_id} ({num_pages} pages)...")
    try:
        md_chunks = pymupdf4llm.to_markdown(
            str(pdf_path),
            page_chunks=True,
            show_progress=False,
        )
    except Exception as exc:
        console.print(f"[yellow]pymupdf4llm batch fallback ({exc}); parsing per page[/yellow]")
        md_chunks = []

    md_by_page: dict[int, str] = {}
    for item in md_chunks:
        if isinstance(item, dict):
            meta = item.get("metadata") or {}
            pno = meta.get("page_number") or meta.get("page")
            if isinstance(pno, int):
                md_by_page[pno] = item.get("text", "") or ""

    pages: list[DocumentPage] = []
    for idx in tqdm(range(num_pages), desc=f"Pages ({spec.doc_id})", leave=False):
        pdf_page = idx + 1
        raw_md = md_by_page.get(pdf_page, "")
        if not raw_md.strip():
            raw_md = doc[idx].get_text("text") or ""

        cleaned = _clean_markdown(raw_md)
        section_path = page_section_map.get(pdf_page, "Front Matter")
        printed_page = _extract_printed_page(cleaned)
        has_table = bool(_MD_TABLE_RE.search(cleaned))
        indexable = _is_indexable_section(spec.doc_id, section_path, len(cleaned))

        pages.append(
            DocumentPage(
                doc_id=spec.doc_id,
                doc_title=spec.title,
                pdf_page=pdf_page,
                printed_page=printed_page,
                section_path=section_path,
                markdown_text=cleaned,
                char_count=len(cleaned),
                has_table=has_table,
                is_indexable=indexable,
            )
        )

    doc.close()
    return pages


def parse_all_documents(
    docs: list[CorpusDocumentSpec] = CORPUS_DOCS,
    raw_dir: Path = RAW_DATA_DIR,
    output_path: Path = PROCESSED_DATA_DIR / "pages.jsonl",
    force: bool = False,
) -> list[DocumentPage]:
    """Parse all configured PDFs and save page-level JSONL."""
    if output_path.exists() and not force:
        return load_parsed_pages(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_pages: list[DocumentPage] = []
    for spec in docs:
        pdf_path = raw_dir / spec.filename
        all_pages.extend(parse_pdf_document(spec, pdf_path))

    with output_path.open("w", encoding="utf-8") as f:
        for page in all_pages:
            f.write(page.model_dump_json() + "\n")

    skipped = sum(1 for p in all_pages if not p.is_indexable)
    table_pages = sum(1 for p in all_pages if p.has_table and p.is_indexable)
    console.print(
        f"[green]✓[/green] Parsed {len(all_pages)} total pages "
        f"(indexable: {len(all_pages) - skipped}, skipped front/back-matter: {skipped}, "
        f"content table pages: {table_pages}) -> {output_path}"
    )
    return all_pages


def load_parsed_pages(path: Path = PROCESSED_DATA_DIR / "pages.jsonl") -> list[DocumentPage]:
    """Load parsed DocumentPage records from JSONL."""
    pages: list[DocumentPage] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pages.append(DocumentPage(**json.loads(line)))
    return pages

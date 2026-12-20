"""Reproducible downloader for public FEMA seismic design PDFs."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from rich.console import Console

from seismic_rag.config import CORPUS_DOCS, RAW_DATA_DIR, CorpusDocumentSpec

console = Console()


def download_corpus(
    docs: list[CorpusDocumentSpec] = CORPUS_DOCS,
    output_dir: Path = RAW_DATA_DIR,
    force: bool = False,
) -> list[Path]:
    """Download public FEMA PDF documents if not already present."""
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for doc in docs:
        dest = output_dir / doc.filename
        if dest.exists() and dest.stat().st_size > 0 and not force:
            console.print(f"[green]✓[/green] Exists: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            downloaded.append(dest)
            continue

        console.print(f"[cyan]↓[/cyan] Downloading {doc.title} -> {dest.name} ...")
        tmp_dest = dest.with_suffix(".pdf.part")
        req = urllib.request.Request(doc.url, headers={"User-Agent": "Seismic-RAG/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_dest.open("wb") as f:
            f.write(resp.read())
        tmp_dest.replace(dest)
        console.print(f"[green]✓[/green] Saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        downloaded.append(dest)
    return downloaded

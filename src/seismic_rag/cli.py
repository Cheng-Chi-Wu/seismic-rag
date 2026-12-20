"""Typer CLI entrypoint for ingestion, querying, and evaluation."""

from __future__ import annotations

import hashlib
import json

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from seismic_rag.config import (
    CHUNK_OVERLAP_TOKENS,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    MAX_CHUNK_TOKENS,
    PROCESSED_DATA_DIR,
    RetrievalSettings,
)
from seismic_rag.eval.run_ablation import run_ablation_suite
from seismic_rag.generation.abstention import check_retrieval_abstention
from seismic_rag.generation.qa import ClaudeAnswerGenerator, MissingAPIKeyError
from seismic_rag.ingest.chunker import (
    build_chunks,
    get_chunks_cache_path,
    get_token_counter,
    load_chunks,
    save_chunks,
)
from seismic_rag.ingest.download import download_corpus
from seismic_rag.ingest.pdf_parser import load_parsed_pages, parse_all_documents
from seismic_rag.retrieval.pipeline import RetrievalPipeline

app = typer.Typer(help="Seismic-RAG CLI: evaluation-first RAG over FEMA seismic documents.")
console = Console()


@app.command()
def download(force: bool = typer.Option(False, help="Re-download existing PDFs.")) -> None:
    """Download public FEMA seismic PDFs into data/raw/."""
    download_corpus(force=force)


@app.command()
def ingest(
    force_parse: bool = typer.Option(False, help="Re-parse PDFs even if pages.jsonl exists."),
    force_index: bool = typer.Option(False, help="Rebuild chunk caches and FAISS/BM25 indices."),
) -> None:
    """Parse PDFs, build fixed & section chunks, and construct FAISS + BM25 indices."""
    download_corpus(force=False)
    pages = parse_all_documents(force=force_parse)
    token_counter = get_token_counter(EMBEDDING_MODEL, EMBEDDING_REVISION)
    pages_sha = hashlib.sha256((PROCESSED_DATA_DIR / "pages.jsonl").read_bytes()).hexdigest()

    from sentence_transformers import SentenceTransformer

    shared_encoder = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION)

    for strategy, include_hdr in [("fixed", True), ("section", True), ("section", False)]:
        cache_path = get_chunks_cache_path(strategy, include_hdr)  # type: ignore[arg-type]
        meta_path = cache_path.with_suffix(".meta.json")
        if cache_path.exists() and meta_path.exists() and not force_index:
            chunks = load_chunks(cache_path)
            console.print(f"[green]✓[/green] Loaded cached {len(chunks)} chunks ({strategy}, hdr={include_hdr})")
        else:
            chunks = build_chunks(
                pages,
                strategy=strategy,  # type: ignore[arg-type]
                include_context_header=include_hdr,
                count_tokens=token_counter,
            )
            save_chunks(chunks, cache_path)
            meta_path.write_text(
                json.dumps(
                    {
                        "pages_sha256": pages_sha,
                        "max_tokens": MAX_CHUNK_TOKENS,
                        "overlap_tokens": CHUNK_OVERLAP_TOKENS,
                        "embedding_model": EMBEDDING_MODEL,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            console.print(f"[green]✓[/green] Built {len(chunks)} chunks -> {cache_path}")

        RetrievalPipeline.load_or_build(
            chunks=chunks,
            chunk_strategy=strategy,
            include_context_header=include_hdr,
            shared_encoder=shared_encoder,
            force_rebuild=force_index,
        )
    console.print("[bold green]Ingestion and indexing complete.[/bold green]")


@app.command()
def query(
    question: str = typer.Argument(..., help="Seismic engineering question to ask."),
    chunk_strategy: str = typer.Option("section", help="fixed or section"),
    retriever_mode: str = typer.Option("hybrid_rrf", help="dense, bm25, or hybrid_rrf"),
    use_reranker: bool = typer.Option(True, help="Apply cross-encoder reranker."),
    top_k: int = typer.Option(5, help="Final number of chunks to return."),
    threshold: float | None = typer.Option(
        None, help="Abstention threshold on calibrated score (auto-selected per score kind if omitted)."
    ),
    generate: bool = typer.Option(True, help="Generate answer with Claude if API key is configured."),
) -> None:
    """Query the RAG pipeline from the command line."""
    cache_path = get_chunks_cache_path(chunk_strategy, True)  # type: ignore[arg-type]
    if not cache_path.exists():
        pages = load_parsed_pages(PROCESSED_DATA_DIR / "pages.jsonl")
        chunks = build_chunks(pages, strategy=chunk_strategy)  # type: ignore[arg-type]
        save_chunks(chunks, cache_path)
    else:
        chunks = load_chunks(cache_path)

    pipe = RetrievalPipeline.load_or_build(chunks, chunk_strategy=chunk_strategy, include_context_header=True)
    settings = RetrievalSettings(
        name="cli",
        chunk_strategy=chunk_strategy,  # type: ignore[arg-type]
        include_context_header=True,
        retriever_mode=retriever_mode,  # type: ignore[arg-type]
        use_reranker=use_reranker,
        recall_k=max(20, top_k),
        final_k=top_k,
    )
    hits = pipe.retrieve(question, settings)
    abstain, top_score, reason = check_retrieval_abstention(hits, threshold=threshold)

    tbl = Table(title=f"Retrieved Top-{len(hits)} Chunks")
    tbl.add_column("Rank", justify="right")
    tbl.add_column("Doc")
    tbl.add_column("Page(s)", justify="right")
    tbl.add_column("Section")
    tbl.add_column("Score", justify="right")
    for h in hits:
        p_str = ",".join(str(p) for p in h.chunk.pdf_pages)
        tbl.add_row(
            f"C{h.rank}",
            h.chunk.doc_id,
            p_str,
            h.chunk.section_path[:48],
            f"{h.score:.4f} ({h.score_type})",
        )
    console.print(tbl)
    console.print(f"[bold]Abstention Gate:[/bold] {'ABSTAIN' if abstain else 'PASS'} — {reason}")

    if generate:
        gen = ClaudeAnswerGenerator()
        if not gen.is_configured:
            console.print(
                "[yellow]ANTHROPIC_API_KEY not set; skipping Claude generation (set .env to enable).[/yellow]"
            )
            return
        try:
            ans = gen.answer(question, hits, score_threshold=threshold)
            console.print(Panel(ans.resolved_answer, title="Answer", border_style="green" if not ans.abstained else "red"))
        except MissingAPIKeyError as exc:
            console.print(f"[yellow]{exc}[/yellow]")


@app.command(name="eval")
def evaluate() -> None:
    """Run the full retrieval & abstention ablation suite."""
    run_ablation_suite()


@app.command(name="eval-generation")
def evaluate_generation(
    final_k: int = typer.Option(8, help="Number of reranked chunks passed to Claude."),
    threshold: float = typer.Option(1.058, help="Stage-1 reranker logit abstention threshold."),
) -> None:
    """Run end-to-end 50-question Claude generation, citation, and faithfulness eval."""
    from seismic_rag.eval.eval_generation import evaluate_generation_suite

    evaluate_generation_suite(final_k=final_k, threshold=threshold)


@app.command()
def plot() -> None:
    """Generate ablation & abstention PNG charts from results/ into results/*.png."""
    from seismic_rag.eval.plots import generate_all_plots

    p1, p2 = generate_all_plots()
    console.print(f"[green]✓[/green] Generated {p1} and {p2}")


@app.command()
def dashboard() -> None:
    """Generate the standalone English HTML dashboard at docs/index.html."""
    from seismic_rag.eval.dashboard import generate_html_dashboard

    out = generate_html_dashboard()
    console.print(f"[green]✓[/green] Generated interactive dashboard -> {out}")


if __name__ == "__main__":
    app()

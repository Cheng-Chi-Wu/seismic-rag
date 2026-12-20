"""Reproducible ablation experiment runner for retrieval & threshold abstention."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from seismic_rag.config import (
    CHUNK_OVERLAP_TOKENS,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    EVAL_DATA_DIR,
    MAX_CHUNK_TOKENS,
    PROCESSED_DATA_DIR,
    RERANKER_MODEL,
    RERANKER_REVISION,
    RESULTS_DIR,
    RetrievalSettings,
)
from seismic_rag.eval.metrics import (
    AbstentionMetrics,
    AggregateRetrievalMetrics,
    aggregate_retrieval_metrics,
    calibrate_threshold_youden,
    evaluate_abstention,
    evaluate_query_retrieval,
    load_golden_questions,
)
from seismic_rag.generation.abstention import extract_calibrated_score
from seismic_rag.ingest.chunker import (
    build_chunks,
    get_chunks_cache_path,
    get_token_counter,
    load_chunks,
    save_chunks,
)
from seismic_rag.ingest.pdf_parser import load_parsed_pages
from seismic_rag.retrieval.pipeline import RetrievalPipeline
from seismic_rag.retrieval.reranker import CrossEncoderReranker

console = Console()

DEFAULT_ABLATION_SUITE: list[RetrievalSettings] = [
    RetrievalSettings(
        name="1_fixed_dense_hdr",
        chunk_strategy="fixed",
        include_context_header=True,
        retriever_mode="dense",
        use_reranker=False,
        recall_k=10,
        final_k=10,
    ),
    RetrievalSettings(
        name="2_section_dense_hdr",
        chunk_strategy="section",
        include_context_header=True,
        retriever_mode="dense",
        use_reranker=False,
        recall_k=10,
        final_k=10,
    ),
    RetrievalSettings(
        name="3_section_bm25_hdr",
        chunk_strategy="section",
        include_context_header=True,
        retriever_mode="bm25",
        use_reranker=False,
        recall_k=10,
        final_k=10,
    ),
    RetrievalSettings(
        name="4_section_hybrid_rrf_hdr",
        chunk_strategy="section",
        include_context_header=True,
        retriever_mode="hybrid_rrf",
        use_reranker=False,
        recall_k=20,
        final_k=10,
    ),
    RetrievalSettings(
        name="5_section_dense_rerank_hdr",
        chunk_strategy="section",
        include_context_header=True,
        retriever_mode="dense",
        use_reranker=True,
        recall_k=20,
        final_k=10,
    ),
    RetrievalSettings(
        name="6_section_hybrid_rerank_hdr",
        chunk_strategy="section",
        include_context_header=True,
        retriever_mode="hybrid_rrf",
        use_reranker=True,
        recall_k=20,
        final_k=10,
    ),
    RetrievalSettings(
        name="7_section_hybrid_rerank_nohdr",
        chunk_strategy="section",
        include_context_header=False,
        retriever_mode="hybrid_rrf",
        use_reranker=True,
        recall_k=20,
        final_k=10,
    ),
    RetrievalSettings(
        name="8_fixed_hybrid_rerank_hdr",
        chunk_strategy="fixed",
        include_context_header=True,
        retriever_mode="hybrid_rrf",
        use_reranker=True,
        recall_k=20,
        final_k=10,
    ),
]


def run_ablation_suite(
    golden_path: Path = EVAL_DATA_DIR / "golden_test.jsonl",
    dev_path: Path = EVAL_DATA_DIR / "dev_calibration.jsonl",
    pages_path: Path = PROCESSED_DATA_DIR / "pages.jsonl",
    results_dir: Path = RESULTS_DIR,
    suite: list[RetrievalSettings] = DEFAULT_ABLATION_SUITE,
) -> dict:
    """Execute all retrieval & abstention ablations and write reproducible artifacts."""
    from sentence_transformers import SentenceTransformer

    pages = load_parsed_pages(pages_path)
    golden = load_golden_questions(golden_path)
    dev_qs = load_golden_questions(dev_path) if dev_path.exists() else []
    results_dir.mkdir(parents=True, exist_ok=True)

    token_counter = get_token_counter(EMBEDDING_MODEL, EMBEDDING_REVISION)
    shared_encoder = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION)
    shared_reranker = CrossEncoderReranker(RERANKER_MODEL, RERANKER_REVISION)
    pages_sha = hashlib.sha256(pages_path.read_bytes()).hexdigest()

    pipeline_cache: dict[tuple[str, bool], RetrievalPipeline] = {}

    def _get_pipeline(strategy: str, include_hdr: bool) -> RetrievalPipeline:
        key = (strategy, include_hdr)
        if key in pipeline_cache:
            return pipeline_cache[key]
        cache_path = get_chunks_cache_path(strategy, include_hdr)  # type: ignore[arg-type]
        meta_path = cache_path.with_suffix(".meta.json")
        cache_ok = False
        if cache_path.exists() and meta_path.exists():
            try:
                cmeta = json.loads(meta_path.read_text(encoding="utf-8"))
                cache_ok = (
                    cmeta.get("pages_sha256") == pages_sha
                    and cmeta.get("max_tokens") == MAX_CHUNK_TOKENS
                    and cmeta.get("overlap_tokens") == CHUNK_OVERLAP_TOKENS
                    and cmeta.get("embedding_model") == EMBEDDING_MODEL
                )
            except Exception:
                cache_ok = False
        if cache_ok:
            chunks = load_chunks(cache_path)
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
        pipe = RetrievalPipeline.load_or_build(
            chunks=chunks,
            chunk_strategy=strategy,
            include_context_header=include_hdr,
            shared_encoder=shared_encoder,
            shared_reranker=shared_reranker,
        )
        pipeline_cache[key] = pipe
        return pipe

    summary_rows: list[tuple[RetrievalSettings, AggregateRetrievalMetrics, AbstentionMetrics | None, dict]] = []

    for settings in suite:
        console.rule(f"[bold cyan]{settings.name}[/bold cyan]")
        pipe = _get_pipeline(settings.chunk_strategy, settings.include_context_header)

        per_query_metrics = []
        abstention_records = []
        trace_path = results_dir / f"{settings.name}.jsonl"

        with trace_path.open("w", encoding="utf-8") as tf:
            for q in golden:
                hits = pipe.retrieve(q.question, settings)
                top_cal_score, cal_kind = (
                    extract_calibrated_score(hits[0]) if hits else (None, settings.retriever_mode)
                )
                abstention_records.append((q, top_cal_score))

                q_metrics = None
                if q.is_answerable:
                    q_metrics = evaluate_query_retrieval(q, hits)
                    per_query_metrics.append(q_metrics)

                tf.write(
                    json.dumps(
                        {
                            "question_id": q.question_id,
                            "category": q.category,
                            "is_answerable": q.is_answerable,
                            "involves_table_or_eq": q.involves_table_or_eq,
                            "top_calibrated_score": top_cal_score,
                            "calibrated_score_kind": cal_kind,
                            "metrics": q_metrics.model_dump() if q_metrics else None,
                            "top_hits": [
                                {
                                    "rank": h.rank,
                                    "chunk_id": h.chunk.chunk_id,
                                    "doc_id": h.chunk.doc_id,
                                    "pdf_pages": h.chunk.pdf_pages,
                                    "section_path": h.chunk.section_path,
                                    "score": h.score,
                                    "score_type": h.score_type,
                                    "dense_score": h.dense_score,
                                    "bm25_score": h.bm25_score,
                                    "rerank_logit": h.rerank_logit,
                                }
                                for h in hits
                            ],
                        }
                    )
                    + "\n"
                )

        agg = aggregate_retrieval_metrics(per_query_metrics)

        # Stratified metrics by category & table/equation tag
        stratified = {}
        for label, subset in [
            ("factoid", [m for m in per_query_metrics if m.category == "factoid"]),
            ("comparative", [m for m in per_query_metrics if m.category == "comparative"]),
            ("table_or_eq", [m for m in per_query_metrics if m.involves_table_or_eq]),
            ("prose_only", [m for m in per_query_metrics if not m.involves_table_or_eq]),
        ]:
            if subset:
                stratified[label] = aggregate_retrieval_metrics(subset).model_dump()

        # Calibrate abstention threshold on dev set ONLY when a calibrated score exists
        # (reranker_logit or pure dense_cosine; never uncalibrated bm25 or rrf rank scores)
        abst_metrics: AbstentionMetrics | None = None
        if dev_qs and (settings.use_reranker or settings.retriever_mode == "dense"):
            dev_pairs: list[tuple[bool, float]] = []
            score_kind = "reranker_logit" if settings.use_reranker else "dense_cosine"
            for dq in dev_qs:
                dhits = pipe.retrieve(dq.question, settings)
                dscore, dkind = extract_calibrated_score(dhits[0]) if dhits else (None, score_kind)
                if dscore is not None:
                    score_kind = dkind
                    dev_pairs.append((dq.is_answerable, dscore))
            if dev_pairs:
                thr = calibrate_threshold_youden(dev_pairs)
                abst_metrics = evaluate_abstention(abstention_records, threshold=thr, score_kind=score_kind)

        summary_rows.append((settings, agg, abst_metrics, stratified))

    _print_summary_table(summary_rows)
    report_path = results_dir / "ablation_report.md"
    _write_markdown_report(summary_rows, report_path, len(golden), len(dev_qs))
    console.print(f"\n[green]✓[/green] Wrote report to {report_path}")

    summary_json = {
        "golden_count": len(golden),
        "dev_count": len(dev_qs),
        "runs": [
            {
                "settings": s.model_dump(),
                "retrieval": agg.model_dump(),
                "abstention": abst.model_dump() if abst else None,
                "stratified": strat,
            }
            for s, agg, abst, strat in summary_rows
        ],
    }
    (results_dir / "ablation_summary.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )
    return summary_json


def _print_summary_table(summary_rows) -> None:
    table = Table(title="Seismic-RAG Retrieval & Abstention Ablation")
    table.add_column("Run", style="cyan")
    table.add_column("R@3", justify="right")
    table.add_column("R@5", justify="right")
    table.add_column("R@10", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column("nDCG@10", justify="right")
    table.add_column("AUROC", justify="right")
    table.add_column("Decoy Abst.", justify="right")
    table.add_column("False Abst.", justify="right")

    for s, agg, abst, _ in summary_rows:
        auroc_str = f"{abst.auroc:.3f}" if abst and abst.auroc is not None else "—"
        decoy_str = (
            f"{abst.correct_abstentions}/{abst.num_decoys} ({abst.decoy_abstention_rate:.0%})"
            if abst
            else "—"
        )
        false_str = (
            f"{abst.false_abstentions}/{abst.num_answerable} ({abst.false_abstention_rate:.0%})"
            if abst
            else "—"
        )
        table.add_row(
            s.name,
            f"{agg.recall_at_3:.3f}",
            f"{agg.recall_at_5:.3f}",
            f"{agg.recall_at_10:.3f}",
            f"{agg.mrr:.3f}",
            f"{agg.ndcg_at_10:.3f}",
            auroc_str,
            decoy_str,
            false_str,
        )
    console.print(table)


def _write_markdown_report(summary_rows, path: Path, num_golden: int, num_dev: int) -> None:
    lines = [
        "# Seismic-RAG Ablation Report",
        "",
        f"- **Frozen Golden Test Set**: {num_golden} questions",
        f"- **Dev Calibration Set**: {num_dev} questions (used strictly for Youden-J abstention threshold calibration)",
        f"- **Embedding Model**: `{EMBEDDING_MODEL}` | **Reranker**: `{RERANKER_MODEL}`",
        "",
        "## 1. Retrieval & Abstention Summary",
        "",
        "| Run | Chunking | Header | Retriever | Rerank | R@3 | R@5 | R@10 | P@5 | MRR | nDCG@5 | nDCG@10 | AUROC | Decoy Abst. | False Abst. |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, agg, abst, _ in summary_rows:
        auroc = f"{abst.auroc:.3f}" if abst and abst.auroc is not None else "—"
        decoy = (
            f"{abst.correct_abstentions}/{abst.num_decoys} ({abst.decoy_abstention_rate:.1%})"
            if abst
            else "—"
        )
        false_a = (
            f"{abst.false_abstentions}/{abst.num_answerable} ({abst.false_abstention_rate:.1%})"
            if abst
            else "—"
        )
        lines.append(
            f"| `{s.name}` | {s.chunk_strategy} | {'yes' if s.include_context_header else 'no'} | "
            f"{s.retriever_mode} | {'yes' if s.use_reranker else 'no'} | "
            f"{agg.recall_at_3:.3f} | {agg.recall_at_5:.3f} | {agg.recall_at_10:.3f} | "
            f"{agg.precision_at_5:.3f} | {agg.mrr:.3f} | {agg.ndcg_at_5:.3f} | {agg.ndcg_at_10:.3f} | "
            f"{auroc} | {decoy} | {false_a} |"
        )

    lines.extend(["", "## 2. Stratified Breakdown (Best vs. Baseline)", ""])
    for s, _, _, strat in summary_rows:
        if s.name in ("1_fixed_dense_hdr", "6_section_hybrid_rerank_hdr"):
            lines.append(f"### `{s.name}`")
            lines.append("| Slice | N | R@5 | R@10 | MRR | nDCG@10 |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for label, vals in strat.items():
                lines.append(
                    f"| {label} | {vals['num_answerable']} | {vals['recall_at_5']:.3f} | "
                    f"{vals['recall_at_10']:.3f} | {vals['mrr']:.3f} | {vals['ndcg_at_10']:.3f} |"
                )
            lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")

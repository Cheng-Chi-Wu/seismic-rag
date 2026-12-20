"""Unit tests for chunking, BM25 tokenization, RRF, abstention, citations, and metrics."""

from __future__ import annotations

import math

from seismic_rag.config import (
    Chunk,
    DocumentPage,
    GoldenQuestion,
    GroundTruthSource,
    RetrievedChunk,
)
from seismic_rag.eval.dashboard import build_dashboard_payload, generate_html_dashboard
from seismic_rag.eval.eval_generation import _parse_judge_json
from seismic_rag.eval.metrics import (
    calibrate_threshold_youden,
    evaluate_abstention,
    evaluate_query_retrieval,
)
from seismic_rag.generation.abstention import (
    check_retrieval_abstention,
    extract_calibrated_score,
)
from seismic_rag.generation.qa import format_context_for_llm, resolve_citations
from seismic_rag.ingest.chunker import (
    approx_token_counter,
    chunk_pages_fixed,
    chunk_pages_section,
)
from seismic_rag.retrieval.bm25 import tokenize_seismic
from seismic_rag.retrieval.pipeline import rrf_fuse


def test_tokenize_seismic_preserves_codes_and_symbols() -> None:
    tokens = tokenize_seismic("In FEMA P-1050 Table 12.2-1, S_DS governs SDC D.")
    assert "p-1050" in tokens
    assert "12.2-1" in tokens
    assert "s_ds" in tokens
    assert "d" in tokens
    assert "in" not in tokens


def test_chunking_respects_indexed_token_cap_and_exact_pages() -> None:
    p10_text = " ".join([f"Page ten sentence {i} defines lateral force." for i in range(18)])
    p11_text = " ".join([f"Page eleven sentence {i} specifies vertical distribution." for i in range(18)])
    pages = [
        DocumentPage(
            doc_id="fema_p1050_1",
            doc_title="FEMA P-1050-1",
            pdf_page=10,
            section_path="Chapter 12 > 12.8 Equivalent Lateral Force",
            markdown_text=f"## 12.8.1 Base Shear\n\n{p10_text}",
            char_count=len(p10_text),
        ),
        DocumentPage(
            doc_id="fema_p1050_1",
            doc_title="FEMA P-1050-1",
            pdf_page=11,
            section_path="Chapter 12 > 12.8 Equivalent Lateral Force",
            markdown_text=p11_text,
            char_count=len(p11_text),
        ),
    ]
    fixed = chunk_pages_fixed(
        pages, max_tokens=110, overlap_tokens=30, include_context_header=True, count_tokens=approx_token_counter
    )
    assert len(fixed) >= 4
    assert all(c.indexed_text.startswith("[Doc: FEMA P-1050-1") for c in fixed)
    # Must enforce strict cap on indexed_text (including contextual header), not just raw_text
    assert all(approx_token_counter(c.indexed_text) <= 110 for c in fixed)

    sec_hdr = chunk_pages_section(
        pages, max_tokens=110, overlap_tokens=30, include_context_header=True, count_tokens=approx_token_counter
    )
    assert len(sec_hdr) >= 4
    assert all(approx_token_counter(c.indexed_text) <= 110 for c in sec_hdr)
    # First chunk only touches page 10; final chunk only touches page 11
    assert sec_hdr[0].pdf_pages == [10]
    assert sec_hdr[-1].pdf_pages == [11]
    # Periods are preserved when splitting sentences
    assert any(c.raw_text.endswith(".") for c in sec_hdr)


def test_table_split_preserves_markdown_header() -> None:
    rows = "\n".join(f"| System {i} | {i}.5 | 2.0 | 4.0 |" for i in range(1, 25))
    tbl = f"| Structural System | R | Omega | Cd |\n|---|---:|---:|---:|\n{rows}"
    pages = [
        DocumentPage(
            doc_id="fema_p1050_1",
            doc_title="FEMA P-1050-1",
            pdf_page=55,
            section_path="Chapter 12 > Table 12.2-1",
            markdown_text=tbl,
            char_count=len(tbl),
            has_table=True,
        )
    ]
    chunks = chunk_pages_fixed(
        pages, max_tokens=120, overlap_tokens=0, include_context_header=True, count_tokens=approx_token_counter
    )
    assert len(chunks) >= 2
    for ch in chunks:
        assert "| Structural System | R | Omega | Cd |" in ch.raw_text
        assert approx_token_counter(ch.indexed_text) <= 120


def test_frontmatter_pages_are_skipped_by_chunker() -> None:
    pages = [
        DocumentPage(
            doc_id="fema_p749",
            doc_title="FEMA P-749",
            pdf_page=9,
            section_path="Table of Contents",
            markdown_text="Chapter 1 ... 1-1",
            char_count=19,
            is_indexable=False,
        )
    ]
    assert chunk_pages_fixed(pages, count_tokens=approx_token_counter) == []
    assert chunk_pages_section(pages, count_tokens=approx_token_counter) == []


def test_rrf_fuse_combines_ranks() -> None:
    dense = [(0, 0.9), (1, 0.8), (2, 0.7)]
    bm25 = [(2, 15.0), (1, 10.0), (3, 5.0)]
    fused = rrf_fuse(dense, bm25, rrf_k=60)
    top_ids = [idx for idx, _ in fused[:2]]
    assert set(top_ids) == {1, 2}


def test_abstention_ignores_uncalibrated_rrf_and_uses_logit_or_dense() -> None:
    dummy_chunk = Chunk(
        chunk_id="c1",
        doc_id="fema_p749",
        doc_title="FEMA P-749",
        strategy="section",
        include_context_header=True,
        pdf_page=5,
        pdf_pages=[5],
        section_path="Part A",
        raw_text="text",
        indexed_text="text",
        token_count=1,
    )
    rrf_hit = RetrievedChunk(
        chunk=dummy_chunk, rank=1, score=0.032, score_type="rrf", dense_score=0.72, rrf_score=0.032
    )
    score, kind = extract_calibrated_score(rrf_hit)
    assert score is None
    assert kind == "rrf"
    abstain, _, _ = check_retrieval_abstention([rrf_hit], threshold=2.45)
    assert abstain is False

    reranked = RetrievedChunk(
        chunk=dummy_chunk,
        rank=1,
        score=-2.5,
        score_type="reranker_logit",
        dense_score=0.65,
        rerank_logit=-2.5,
    )
    abstain2, top_s, _ = check_retrieval_abstention([reranked], threshold=-1.0)
    assert abstain2 is True
    assert top_s == -2.5


def test_resolve_citations_handles_groups_and_invalid_ids() -> None:
    c1 = Chunk(
        chunk_id="c1",
        doc_id="fema_p749",
        doc_title="FEMA P-749",
        strategy="section",
        include_context_header=True,
        pdf_page=12,
        pdf_pages=[12],
        section_path="Chapter 2",
        raw_text="Shear walls resist lateral forces.",
        indexed_text="Shear walls resist lateral forces.",
        token_count=6,
    )
    c2 = Chunk(
        chunk_id="c2",
        doc_id="fema_p749",
        doc_title="FEMA P-749",
        strategy="section",
        include_context_header=True,
        pdf_page=15,
        pdf_pages=[15],
        section_path="Chapter 2",
        raw_text="Diaphragms transfer lateral forces.",
        indexed_text="Diaphragms transfer lateral forces.",
        token_count=5,
    )
    hits = [
        RetrievedChunk(chunk=c1, rank=1, score=2.0, score_type="reranker_logit", rerank_logit=2.0),
        RetrievedChunk(chunk=c2, rank=2, score=1.5, score_type="reranker_logit", rerank_logit=1.5),
    ]
    _, id_map = format_context_for_llm(hits)
    resolved, valid, invalid = resolve_citations("Lateral path [C1, C2] and [C99].", id_map)
    assert "[C1: fema_p749, Chapter 2, p.12]" in resolved
    assert "[C2: fema_p749, Chapter 2, p.15]" in resolved
    assert "[C99 INVALID]" in resolved
    assert len(valid) == 2
    assert invalid == ["C99"]


def test_retrieval_metrics_dedup_and_comparative_recall() -> None:
    def _mk_hit(cid: str, doc_id: str, page: int, rank: int) -> RetrievedChunk:
        ch = Chunk(
            chunk_id=cid,
            doc_id=doc_id,
            doc_title=doc_id,
            strategy="fixed",
            include_context_header=True,
            pdf_page=page,
            pdf_pages=[page],
            section_path="S",
            raw_text="x",
            indexed_text="x",
            token_count=1,
        )
        return RetrievedChunk(chunk=ch, rank=rank, score=1.0 / rank, score_type="dense_cosine", dense_score=0.8)

    q = GoldenQuestion(
        question_id="q1",
        question="Compare A and B",
        category="comparative",
        is_answerable=True,
        sources=[
            GroundTruthSource(doc_id="fema_p749", pdf_pages=[10]),
            GroundTruthSource(doc_id="fema_p749", pdf_pages=[50]),
        ],
    )
    hits = [
        _mk_hit("a", "fema_p749", 10, 1),
        _mk_hit("b", "fema_p749", 10, 2),
        _mk_hit("c", "fema_p749", 50, 3),
    ]
    m = evaluate_query_retrieval(q, hits, ks=(3, 5, 10))
    assert m.recall_at_k[3] == 1.0
    assert math.isclose(m.precision_at_k[3], 2.0 / 3.0)
    assert 0.0 < m.ndcg_at_k[3] < 1.0
    assert m.mrr == 1.0


def test_abstention_calibration_and_eval() -> None:
    dev = [(True, 2.0), (True, 1.0), (False, -2.0), (False, -1.0)]
    thr = calibrate_threshold_youden(dev)
    assert -1.0 < thr < 1.0

    q_ans = GoldenQuestion(question_id="a", question="ans", category="factoid", is_answerable=True)
    q_dec = GoldenQuestion(question_id="d", question="dec", category="decoy", is_answerable=False)
    res = evaluate_abstention([(q_ans, 1.5), (q_dec, -1.5)], threshold=thr, score_kind="reranker_logit")
    assert res.decoy_abstention_rate == 1.0
    assert res.false_abstention_rate == 0.0
    assert res.auroc == 1.0


def test_dashboard_generation(tmp_path) -> None:
    import json

    summary_file = tmp_path / "ablation_summary.json"
    summary_file.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "settings": {"name": "1_fixed_dense_hdr"},
                        "retrieval": {
                            "recall_at_3": 0.5,
                            "recall_at_5": 0.6,
                            "recall_at_10": 0.8,
                            "precision_at_5": 0.2,
                            "mrr": 0.5,
                            "ndcg_at_10": 0.55,
                        },
                        "abstention": {"auroc": 0.9, "threshold": 0.78},
                        "stratified": {
                            k: {"recall_at_5": 0.6, "mrr": 0.5, "ndcg_at_10": 0.55}
                            for k in ("factoid", "comparative", "table_or_eq", "prose_only")
                        },
                    },
                    {
                        "settings": {"name": "6_section_hybrid_rerank_hdr"},
                        "retrieval": {
                            "recall_at_3": 0.9,
                            "recall_at_5": 0.95,
                            "recall_at_10": 0.98,
                            "precision_at_5": 0.25,
                            "mrr": 0.92,
                            "ndcg_at_10": 0.907,
                        },
                        "abstention": {"auroc": 0.988, "threshold": 1.06},
                        "stratified": {
                            k: {"recall_at_5": 0.95, "mrr": 0.92, "ndcg_at_10": 0.907}
                            for k in ("factoid", "comparative", "table_or_eq", "prose_only")
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    golden_file = tmp_path / "golden.jsonl"
    golden_file.write_text(
        GoldenQuestion(
            question_id="g_1",
            question="Sample seismic question?",
            category="factoid",
            is_answerable=True,
            sources=[GroundTruthSource(doc_id="fema_p749", pdf_pages=[10])],
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_text(
        json.dumps(
            {
                "question_id": "g_1",
                "top_calibrated_score": 5.2,
                "top_hits": [{"doc_id": "fema_p749", "pdf_pages": [10], "section_path": "Ch 1"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    payload = build_dashboard_payload(summary_file, trace_file, golden_file)
    assert len(payload["runs"]) == 2
    assert len(payload["points"]) == 1
    out_html = generate_html_dashboard(tmp_path / "index.html", summary_file, trace_file, golden_file)
    content = out_html.read_text(encoding="utf-8")
    assert "Seismic-RAG Evaluation Dashboard" in content
    assert "0.907" in content


def test_parse_judge_json_handles_markdown_fences() -> None:
    raw = '```json\n{"faithfulness": "faithful", "citation_support": "supported", "answer_correctness": "correct", "rationale": "Grounded."}\n```'
    verdict = _parse_judge_json(raw)
    assert verdict.faithfulness == "faithful"
    assert verdict.citation_support == "supported"
    assert verdict.answer_correctness == "correct"

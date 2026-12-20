"""End-to-end generation, citation grounding, two-stage abstention, and faithfulness evaluation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

from seismic_rag.config import (
    CALIBRATED_DEFAULT_THRESHOLDS,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    EVAL_DATA_DIR,
    RERANKER_MODEL,
    RERANKER_REVISION,
    RESULTS_DIR,
    RetrievalSettings,
)
from seismic_rag.eval.metrics import load_golden_questions
from seismic_rag.generation.qa import ClaudeAnswerGenerator, format_context_for_llm
from seismic_rag.ingest.chunker import get_chunks_cache_path, load_chunks
from seismic_rag.retrieval.pipeline import RetrievalPipeline
from seismic_rag.retrieval.reranker import CrossEncoderReranker

console = Console()

JUDGE_SYSTEM_PROMPT = """You are a strict seismic engineering RAG evaluator.
Given a Question, Retrieved Context Chunks [C1]..[Ck], a Reference Answer, and a Model Answer (with [Cn] citations), evaluate three dimensions:
1. faithfulness: Does the Model Answer contain ONLY claims directly supported by the Retrieved Context Chunks (no outside knowledge or extrapolation)? ("faithful" | "partial" | "unfaithful")
2. citation_support: Do the [Cn] citations attached to claims actually point to chunks containing that supporting evidence? ("supported" | "partial" | "unsupported")
3. answer_correctness: Compared with the Reference Answer, does the Model Answer accurately answer the Question? ("correct" | "partial" | "incorrect")

Reply ONLY with valid JSON matching:
{"faithfulness": "...", "citation_support": "...", "answer_correctness": "...", "rationale": "one concise sentence"}"""


class JudgeVerdict(BaseModel):
    faithfulness: Literal["faithful", "partial", "unfaithful"]
    citation_support: Literal["supported", "partial", "unsupported"]
    answer_correctness: Literal["correct", "partial", "incorrect"]
    rationale: str


def _parse_judge_json(raw: str) -> JudgeVerdict:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    payload = json.loads(m.group(0) if m else raw)
    return JudgeVerdict(**payload)


def evaluate_generation_suite(
    golden_path: Path = EVAL_DATA_DIR / "golden_test.jsonl",
    results_dir: Path = RESULTS_DIR,
    final_k: int = 8,
    threshold: float = CALIBRATED_DEFAULT_THRESHOLDS["reranker_logit"],
) -> dict:
    """Run full 50-question end-to-end RAG generation, citation, abstention, and judge eval."""
    from sentence_transformers import SentenceTransformer

    golden = load_golden_questions(golden_path)
    chunks = load_chunks(get_chunks_cache_path("section", True))
    encoder = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION)
    reranker = CrossEncoderReranker(RERANKER_MODEL, RERANKER_REVISION)
    pipe = RetrievalPipeline.load_or_build(
        chunks=chunks,
        chunk_strategy="section",
        include_context_header=True,
        shared_encoder=encoder,
        shared_reranker=reranker,
    )
    settings = RetrievalSettings(
        name="6_section_hybrid_rerank_hdr_gen",
        chunk_strategy="section",
        include_context_header=True,
        retriever_mode="hybrid_rrf",
        use_reranker=True,
        recall_k=20,
        final_k=final_k,
    )
    gen = ClaudeAnswerGenerator()
    if not gen.is_configured:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured in .env.")

    results_dir.mkdir(parents=True, exist_ok=True)
    trace_path = results_dir / "generation_eval.jsonl"
    records: list[dict] = []

    with trace_path.open("w", encoding="utf-8") as tf:
        for q in tqdm(golden, desc="Generating & Judging"):
            hits = pipe.retrieve(q.question, settings)
            ans = gen.answer(q.question, hits, score_threshold=threshold)

            gt_pages = {(s.doc_id, p) for s in q.sources for p in s.pdf_pages}
            cited_pages = {(c.doc_id, p) for c in ans.citations for p in c.pdf_pages}
            gt_citation_overlap = bool(gt_pages & cited_pages)

            verdict: JudgeVerdict | None = None
            if q.is_answerable and not ans.abstained:
                context_str, _ = format_context_for_llm(hits)
                judge_msg = (
                    f"Question:\n{q.question}\n\n"
                    f"Reference Answer:\n{q.reference_answer}\n\n"
                    f"Retrieved Context Chunks:\n{context_str}\n\n"
                    f"Model Answer:\n{ans.raw_answer}\n"
                )
                j_resp = gen.client.messages.create(
                    model=gen.model,
                    max_tokens=300,
                    system=JUDGE_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": judge_msg}],
                )
                j_text = "".join(
                    b.text for b in j_resp.content if getattr(b, "type", "") == "text"
                ).strip()
                verdict = _parse_judge_json(j_text)

            rec = {
                "question_id": q.question_id,
                "category": q.category,
                "is_answerable": q.is_answerable,
                "question": q.question,
                "reference_answer": q.reference_answer,
                "expected_sources": [s.model_dump() for s in q.sources],
                "top_calibrated_score": ans.top_calibrated_score,
                "abstained": ans.abstained,
                "abstention_stage": ans.abstention_stage,
                "raw_answer": ans.raw_answer,
                "resolved_answer": ans.resolved_answer,
                "citations": [c.model_dump() for c in ans.citations],
                "invalid_citation_ids": ans.invalid_citation_ids,
                "gt_citation_overlap": gt_citation_overlap,
                "judge": verdict.model_dump() if verdict else None,
            }
            records.append(rec)
            tf.write(json.dumps(rec) + "\n")

    ans_recs = [r for r in records if r["is_answerable"]]
    dec_recs = [r for r in records if not r["is_answerable"]]
    answered = [r for r in ans_recs if not r["abstained"]]

    stage1_decoy_abst = sum(1 for r in dec_recs if r["abstention_stage"] == "retrieval_threshold")
    twostage_decoy_abst = sum(1 for r in dec_recs if r["abstained"])
    stage1_false_abst = sum(1 for r in ans_recs if r["abstention_stage"] == "retrieval_threshold")
    twostage_false_abst = sum(1 for r in ans_recs if r["abstained"])

    valid_id_cnt = sum(1 for r in answered if len(r["invalid_citation_ids"]) == 0)
    has_cit_cnt = sum(1 for r in answered if len(r["citations"]) > 0)
    gt_overlap_cnt = sum(1 for r in answered if r["gt_citation_overlap"])

    judged = [r for r in answered if r["judge"] is not None]
    faith_counts = {k: sum(1 for r in judged if r["judge"]["faithfulness"] == k) for k in ("faithful", "partial", "unfaithful")}
    supp_counts = {k: sum(1 for r in judged if r["judge"]["citation_support"] == k) for k in ("supported", "partial", "unsupported")}
    corr_counts = {k: sum(1 for r in judged if r["judge"]["answer_correctness"] == k) for k in ("correct", "partial", "incorrect")}

    summary = {
        "model": gen.model,
        "retrieval_config": settings.name,
        "final_k": final_k,
        "stage1_threshold": threshold,
        "counts": {
            "total": len(records),
            "answerable": len(ans_recs),
            "decoys": len(dec_recs),
            "answered": len(answered),
        },
        "abstention": {
            "stage1_decoy_abst": stage1_decoy_abst,
            "twostage_decoy_abst": twostage_decoy_abst,
            "stage1_false_abst": stage1_false_abst,
            "twostage_false_abst": twostage_false_abst,
        },
        "citations": {
            "valid_id_count": valid_id_cnt,
            "citation_presence_count": has_cit_cnt,
            "gt_page_grounding_count": gt_overlap_cnt,
        },
        "judge": {
            "num_judged": len(judged),
            "faithfulness": faith_counts,
            "citation_support": supp_counts,
            "answer_correctness": corr_counts,
        },
    }

    (results_dir / "generation_eval_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _write_generation_report(summary, records, results_dir / "generation_report.md")
    _print_generation_summary(summary)
    return summary


def _print_generation_summary(summary: dict) -> None:
    c = summary["counts"]
    ab = summary["abstention"]
    cit = summary["citations"]
    j = summary["judge"]
    nj = max(1, j["num_judged"])
    na = max(1, c["answered"])

    tbl = Table(title=f"Generation & Faithfulness Eval ({summary['model']})")
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Result", justify="right")
    tbl.add_row("Two-Stage Decoy Abstention", f"{ab['twostage_decoy_abst']}/{c['decoys']} ({ab['twostage_decoy_abst']/c['decoys']:.1%})")
    tbl.add_row("Stage-1 Only Decoy Abstention", f"{ab['stage1_decoy_abst']}/{c['decoys']}")
    tbl.add_row("Two-Stage False Abstention", f"{ab['twostage_false_abst']}/{c['answerable']} ({ab['twostage_false_abst']/c['answerable']:.1%})")
    tbl.add_row("Citation ID Validity (0 hallucinated IDs)", f"{cit['valid_id_count']}/{c['answered']} ({cit['valid_id_count']/na:.1%})")
    tbl.add_row("Citation Presence (>=1 valid [Cn])", f"{cit['citation_presence_count']}/{c['answered']} ({cit['citation_presence_count']/na:.1%})")
    tbl.add_row("Cited Page Matches GT Source", f"{cit['gt_page_grounding_count']}/{c['answered']} ({cit['gt_page_grounding_count']/na:.1%})")
    tbl.add_row("Faithfulness (Faithful / Partial / Unfaithful)", f"{j['faithfulness']['faithful']}/{nj} ({j['faithfulness']['faithful']/nj:.1%}) | P:{j['faithfulness']['partial']} | U:{j['faithfulness']['unfaithful']}")
    tbl.add_row("Citation Support (Supported / Partial / Unsupp.)", f"{j['citation_support']['supported']}/{nj} ({j['citation_support']['supported']/nj:.1%}) | P:{j['citation_support']['partial']} | U:{j['citation_support']['unsupported']}")
    tbl.add_row("Answer Correctness (Correct / Partial / Incorr.)", f"{j['answer_correctness']['correct']}/{nj} ({j['answer_correctness']['correct']/nj:.1%}) | P:{j['answer_correctness']['partial']} | I:{j['answer_correctness']['incorrect']}")
    console.print(tbl)


def _write_generation_report(summary: dict, records: list[dict], out_path: Path) -> None:
    c = summary["counts"]
    ab = summary["abstention"]
    cit = summary["citations"]
    j = summary["judge"]
    nj = max(1, j["num_judged"])
    na = max(1, c["answered"])

    lines = [
        "# Seismic-RAG Generation, Citation & Faithfulness Report",
        "",
        f"- **Generator & Judge Model**: `{summary['model']}`",
        f"- **Retrieval Pipeline**: `6_section_hybrid_rerank_hdr` (`recall_k=20`, `final_k={summary['final_k']}`, `threshold={summary['stage1_threshold']:.4f}`)",
        "",
        "## 1. Aggregate Metrics (50 Golden Queries)",
        "",
        "| Metric | Score |",
        "|---|---:|",
        f"| Stage-1 Decoy Abstention | {ab['stage1_decoy_abst']}/{c['decoys']} ({ab['stage1_decoy_abst']/c['decoys']:.1%}) |",
        f"| **Two-Stage Decoy Abstention (Stage-1 + LLM)** | **{ab['twostage_decoy_abst']}/{c['decoys']} ({ab['twostage_decoy_abst']/c['decoys']:.1%})** |",
        f"| Two-Stage False Abstention (Answerable) | {ab['twostage_false_abst']}/{c['answerable']} ({ab['twostage_false_abst']/c['answerable']:.1%}) |",
        f"| Citation ID Validity (0 invalid `[Cn]`) | {cit['valid_id_count']}/{c['answered']} ({cit['valid_id_count']/na:.1%}) |",
        f"| Citation Presence (>=1 valid `[Cn]`) | {cit['citation_presence_count']}/{c['answered']} ({cit['citation_presence_count']/na:.1%}) |",
        f"| Cited Page Overlaps Ground-Truth Source | {cit['gt_page_grounding_count']}/{c['answered']} ({cit['gt_page_grounding_count']/na:.1%}) |",
        f"| LLM-Judge Faithfulness (`faithful`) | {j['faithfulness']['faithful']}/{nj} ({j['faithfulness']['faithful']/nj:.1%}) (partial: {j['faithfulness']['partial']}, unfaithful: {j['faithfulness']['unfaithful']}) |",
        f"| LLM-Judge Citation Support (`supported`) | {j['citation_support']['supported']}/{nj} ({j['citation_support']['supported']/nj:.1%}) (partial: {j['citation_support']['partial']}, unsupported: {j['citation_support']['unsupported']}) |",
        f"| LLM-Judge Answer Correctness (`correct`) | {j['answer_correctness']['correct']}/{nj} ({j['answer_correctness']['correct']/nj:.1%}) (partial: {j['answer_correctness']['partial']}, incorrect: {j['answer_correctness']['incorrect']}) |",
        "",
        "## 2. Stratified 10-Question Audit Sample (For Manual Spot-Checking)",
        "",
    ]

    sample_ids = ["g_05", "g_08", "g_14", "g_23", "g_26", "g_31", "g_34", "g_40", "g_47", "g_48"]
    rec_map = {r["question_id"]: r for r in records}
    for qid in sample_ids:
        r = rec_map.get(qid)
        if not r:
            continue
        lines.append(f"### `{r['question_id']}` ({r['category']}, abstained={r['abstained']} [{r['abstention_stage']}])")
        lines.append(f"- **Question**: {r['question']}")
        if r["reference_answer"]:
            lines.append(f"- **Reference**: {r['reference_answer']}")
        lines.append(f"- **Model Output**: {r['resolved_answer']}")
        if r["judge"]:
            jv = r["judge"]
            lines.append(
                f"- **LLM Judge**: faithfulness=`{jv['faithfulness']}`, "
                f"citation_support=`{jv['citation_support']}`, "
                f"correctness=`{jv['answer_correctness']}` — {jv['rationale']}"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")

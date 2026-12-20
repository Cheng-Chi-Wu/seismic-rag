"""Error analysis helper inspecting retrieval misses and borderline abstentions."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from seismic_rag.config import EVAL_DATA_DIR, RESULTS_DIR
from seismic_rag.eval.metrics import load_golden_questions

console = Console()


def summarize_retrieval_misses(
    trace_path: Path | str = RESULTS_DIR / "6_section_hybrid_rerank_hdr.jsonl",
    golden_path: Path | str = EVAL_DATA_DIR / "golden_test.jsonl",
    k: int = 10,
) -> list[dict]:
    """Identify answerable questions where Recall@k < 1.0 and return diagnostic details."""
    trace_path = Path(trace_path)
    golden_path = Path(golden_path)
    q_map = {q.question_id: q for q in load_golden_questions(golden_path)}
    misses: list[dict] = []

    with trace_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row["is_answerable"]:
                continue
            metrics = row["metrics"]
            recall_k = metrics["recall_at_k"][str(k)]
            if recall_k < 1.0:
                q = q_map[row["question_id"]]
                misses.append(
                    {
                        "question_id": q.question_id,
                        "category": q.category,
                        "involves_table_or_eq": q.involves_table_or_eq,
                        "question": q.question,
                        "recall_at_k": recall_k,
                        "expected_sources": [s.model_dump() for s in q.sources],
                        "retrieved_top3": [
                            {
                                "doc_id": h["doc_id"],
                                "pdf_pages": h["pdf_pages"],
                                "section_path": h["section_path"],
                                "score": h["score"],
                            }
                            for h in row["top_hits"][:3]
                        ],
                    }
                )

    tbl = Table(title=f"Retrieval Misses @ {k} ({trace_path.name})")
    tbl.add_column("ID")
    tbl.add_column("Cat")
    tbl.add_column("Tbl/Eq")
    tbl.add_column("R@10", justify="right")
    tbl.add_column("Expected")
    tbl.add_column("Top-1 Retrieved")
    for m in misses:
        exp = "; ".join(f"{s['doc_id']}:p{s['pdf_pages']}" for s in m["expected_sources"])
        top1 = m["retrieved_top3"][0] if m["retrieved_top3"] else {}
        top1_s = f"{top1.get('doc_id')}:p{top1.get('pdf_pages')}" if top1 else "—"
        tbl.add_row(
            m["question_id"],
            m["category"],
            str(m["involves_table_or_eq"]),
            f"{m['recall_at_k']:.2f}",
            exp[:36],
            top1_s,
        )
    console.print(tbl)
    return misses

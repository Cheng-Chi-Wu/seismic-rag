"""Chunk-independent retrieval metrics and abstention calibration metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path

from pydantic import BaseModel
from sklearn.metrics import roc_auc_score

from seismic_rag.config import GoldenQuestion, GroundTruthSource, RetrievedChunk


def load_golden_questions(path: Path | str) -> list[GoldenQuestion]:
    questions: list[GoldenQuestion] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(GoldenQuestion(**json.loads(line)))
    return questions


def _chunk_matches_source(hit: RetrievedChunk, source: GroundTruthSource) -> bool:
    """Chunk-independent ground-truth matching at (doc_id, pdf_page) granularity."""
    if hit.chunk.doc_id != source.doc_id:
        return False
    return bool(set(hit.chunk.pdf_pages) & set(source.pdf_pages))


class QueryRetrievalMetrics(BaseModel):
    question_id: str
    category: str
    involves_table_or_eq: bool
    mrr: float
    recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    hit_at_k: dict[int, bool]


class AggregateRetrievalMetrics(BaseModel):
    num_answerable: int
    mrr: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    precision_at_3: float
    precision_at_5: float
    precision_at_10: float
    ndcg_at_3: float
    ndcg_at_5: float
    ndcg_at_10: float
    hit_at_3: float
    hit_at_5: float
    hit_at_10: float


def evaluate_query_retrieval(
    question: GoldenQuestion,
    hits: list[RetrievedChunk],
    ks: tuple[int, ...] = (3, 5, 10),
) -> QueryRetrievalMetrics:
    """Compute source-level Recall@k, deduplicated Novel-Hit Precision@k, MRR, and binary chunk-level nDCG@k."""
    if not question.is_answerable or not question.sources:
        raise ValueError(f"Question {question.question_id} is not an answerable retrieval target.")

    num_sources = len(question.sources)
    first_hit_rank: int | None = None
    source_discovery_rank: dict[int, int] = {}
    rank_has_new_hit: dict[int, bool] = {}

    for rank, hit in enumerate(hits, start=1):
        new_match_found = False
        for s_idx, source in enumerate(question.sources):
            if _chunk_matches_source(hit, source):
                if first_hit_rank is None:
                    first_hit_rank = rank
                if s_idx not in source_discovery_rank:
                    source_discovery_rank[s_idx] = rank
                    new_match_found = True
        rank_has_new_hit[rank] = new_match_found

    mrr = 1.0 / first_hit_rank if first_hit_rank is not None else 0.0
    recall_at_k: dict[int, float] = {}
    precision_at_k: dict[int, float] = {}
    ndcg_at_k: dict[int, float] = {}
    hit_at_k: dict[int, bool] = {}

    for k in ks:
        matched_within_k = [r for r in source_discovery_rank.values() if r <= k]
        recall_at_k[k] = len(matched_within_k) / num_sources
        hit_at_k[k] = len(matched_within_k) > 0

        novel_hit_ranks = [r for r in range(1, k + 1) if rank_has_new_hit.get(r, False)]
        precision_at_k[k] = len(novel_hit_ranks) / k

        dcg = sum(1.0 / math.log2(r + 1) for r in novel_hit_ranks)
        idcg = sum(1.0 / math.log2(j + 1) for j in range(1, min(k, num_sources) + 1))
        ndcg_at_k[k] = dcg / idcg if idcg > 0 else 0.0

    return QueryRetrievalMetrics(
        question_id=question.question_id,
        category=question.category,
        involves_table_or_eq=question.involves_table_or_eq,
        mrr=mrr,
        recall_at_k=recall_at_k,
        precision_at_k=precision_at_k,
        ndcg_at_k=ndcg_at_k,
        hit_at_k=hit_at_k,
    )


def aggregate_retrieval_metrics(per_query: list[QueryRetrievalMetrics]) -> AggregateRetrievalMetrics:
    n = len(per_query)
    if n == 0:
        raise ValueError("Cannot aggregate empty query metrics.")
    return AggregateRetrievalMetrics(
        num_answerable=n,
        mrr=sum(m.mrr for m in per_query) / n,
        recall_at_3=sum(m.recall_at_k[3] for m in per_query) / n,
        recall_at_5=sum(m.recall_at_k[5] for m in per_query) / n,
        recall_at_10=sum(m.recall_at_k[10] for m in per_query) / n,
        precision_at_3=sum(m.precision_at_k[3] for m in per_query) / n,
        precision_at_5=sum(m.precision_at_k[5] for m in per_query) / n,
        precision_at_10=sum(m.precision_at_k[10] for m in per_query) / n,
        ndcg_at_3=sum(m.ndcg_at_k[3] for m in per_query) / n,
        ndcg_at_5=sum(m.ndcg_at_k[5] for m in per_query) / n,
        ndcg_at_10=sum(m.ndcg_at_k[10] for m in per_query) / n,
        hit_at_3=sum(1.0 for m in per_query if m.hit_at_k[3]) / n,
        hit_at_5=sum(1.0 for m in per_query if m.hit_at_k[5]) / n,
        hit_at_10=sum(1.0 for m in per_query if m.hit_at_k[10]) / n,
    )


class AbstentionMetrics(BaseModel):
    score_kind: str
    threshold: float
    auroc: float | None
    num_decoys: int
    correct_abstentions: int
    decoy_abstention_rate: float
    num_answerable: int
    false_abstentions: int
    false_abstention_rate: float
    overall_accuracy: float


def calibrate_threshold_youden(
    labels_and_scores: list[tuple[bool, float]],
) -> float:
    """Choose threshold maximizing (TPR + TNR - 1) on a dev calibration set."""
    if not labels_and_scores:
        return 0.0
    scores = sorted({s for _, s in labels_and_scores})
    candidates = [scores[0] - 1e-4] + [
        (scores[i] + scores[i + 1]) / 2.0 for i in range(len(scores) - 1)
    ] + [scores[-1] + 1e-4]

    total_pos = sum(1 for y, _ in labels_and_scores if y)
    total_neg = len(labels_and_scores) - total_pos
    best_thresh = candidates[0]
    best_score = -1.0

    for thr in candidates:
        tp = sum(1 for y, s in labels_and_scores if y and s >= thr)
        tn = sum(1 for y, s in labels_and_scores if not y and s < thr)
        tpr = tp / total_pos if total_pos > 0 else 0.0
        tnr = tn / total_neg if total_neg > 0 else 0.0
        j = tpr + tnr - 1.0
        if j > best_score:
            best_score = j
            best_thresh = thr
    return best_thresh


def evaluate_abstention(
    records: list[tuple[GoldenQuestion, float | None]],
    threshold: float,
    score_kind: str,
) -> AbstentionMetrics:
    """Evaluate threshold abstention accuracy, false-abstention rate, and AUROC."""
    valid = [(q, s if s is not None else float("-inf")) for q, s in records]
    decoys = [(q, s) for q, s in valid if not q.is_answerable]
    answerable = [(q, s) for q, s in valid if q.is_answerable]

    correct_abstentions = sum(1 for _, s in decoys if s < threshold)
    false_abstentions = sum(1 for _, s in answerable if s < threshold)

    auroc: float | None = None
    if decoys and answerable:
        y_true = [1 if q.is_answerable else 0 for q, _ in valid]
        y_scores = [s for _, s in valid]
        auroc = float(roc_auc_score(y_true, y_scores))

    total = len(valid)
    correct_total = correct_abstentions + (len(answerable) - false_abstentions)
    return AbstentionMetrics(
        score_kind=score_kind,
        threshold=threshold,
        auroc=auroc,
        num_decoys=len(decoys),
        correct_abstentions=correct_abstentions,
        decoy_abstention_rate=correct_abstentions / len(decoys) if decoys else 0.0,
        num_answerable=len(answerable),
        false_abstentions=false_abstentions,
        false_abstention_rate=false_abstentions / len(answerable) if answerable else 0.0,
        overall_accuracy=correct_total / total if total > 0 else 0.0,
    )

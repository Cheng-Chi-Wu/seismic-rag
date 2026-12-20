"""Score-based abstention gate using calibrated relevance scores (never raw RRF or BM25)."""

from __future__ import annotations

from seismic_rag.config import CALIBRATED_DEFAULT_THRESHOLDS, RetrievedChunk


def extract_calibrated_score(hit: RetrievedChunk) -> tuple[float | None, str]:
    """Return a calibrated relevance score suitable for thresholding.

    RRF rank scores and unbounded BM25 scores are not calibrated across
    in-domain vs. out-of-domain queries, so only reranker logits and
    dense cosine similarities are treated as thresholdable.
    """
    if hit.score_type == "reranker_logit" and hit.rerank_logit is not None:
        return hit.rerank_logit, "reranker_logit"
    if hit.score_type == "dense_cosine" and hit.dense_score is not None:
        return hit.dense_score, "dense_cosine"
    return None, hit.score_type


def check_retrieval_abstention(
    hits: list[RetrievedChunk],
    threshold: float | None = None,
) -> tuple[bool, float | None, str]:
    """Determine whether Stage-1 retrieval evidence is too weak to answer."""
    if not hits:
        return True, None, "No candidate chunks retrieved."

    top_score, score_kind = extract_calibrated_score(hits[0])
    if top_score is None:
        return (
            False,
            None,
            f"No calibrated score available ({score_kind}); deferring abstention to LLM stage.",
        )

    effective_thr = (
        threshold
        if threshold is not None
        else CALIBRATED_DEFAULT_THRESHOLDS.get(score_kind, 0.0)
    )

    if top_score < effective_thr:
        return (
            True,
            top_score,
            f"Top {score_kind} ({top_score:.4f}) is below abstention threshold ({effective_thr:.4f}).",
        )

    return (
        False,
        top_score,
        f"Top {score_kind} ({top_score:.4f}) >= threshold ({effective_thr:.4f}).",
    )

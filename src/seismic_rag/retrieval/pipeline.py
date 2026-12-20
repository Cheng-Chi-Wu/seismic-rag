"""Unified retrieval pipeline supporting dense, BM25, RRF hybrid, and reranking."""

from __future__ import annotations

import json
from pathlib import Path

from seismic_rag.config import (
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    INDEX_DIR,
    RERANKER_MODEL,
    RERANKER_REVISION,
    Chunk,
    RetrievalSettings,
    RetrievedChunk,
)
from seismic_rag.ingest.chunker import compute_chunks_fingerprint
from seismic_rag.retrieval.bm25 import BM25Index
from seismic_rag.retrieval.dense import DenseIndex
from seismic_rag.retrieval.reranker import CrossEncoderReranker


def rrf_fuse(
    dense_hits: list[tuple[int, float]],
    bm25_hits: list[tuple[int, float]],
    rrf_k: int = 60,
) -> list[tuple[int, float]]:
    """Fuse two ranked lists using Reciprocal Rank Fusion: sum 1 / (rrf_k + rank)."""
    scores: dict[int, float] = {}
    for rank, (idx, _) in enumerate(dense_hits, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (idx, _) in enumerate(bm25_hits, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def get_index_paths(
    chunk_strategy: str,
    include_context_header: bool,
    index_root: Path = INDEX_DIR,
) -> tuple[Path, Path, Path]:
    tag = f"{chunk_strategy}_{'hdr' if include_context_header else 'nohdr'}"
    return (
        index_root / f"faiss_{tag}.index",
        index_root / f"bm25_{tag}.pkl",
        index_root / f"meta_{tag}.json",
    )


class RetrievalPipeline:
    """Orchestrates stage-1 recall (dense/bm25/hybrid_rrf) and stage-2 cross-encoder reranking."""

    def __init__(
        self,
        chunks: list[Chunk],
        dense_index: DenseIndex,
        bm25_index: BM25Index,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.chunks = chunks
        self.dense_index = dense_index
        self.bm25_index = bm25_index
        self.reranker = reranker

    @classmethod
    def load_or_build(
        cls,
        chunks: list[Chunk],
        chunk_strategy: str,
        include_context_header: bool,
        index_root: Path = INDEX_DIR,
        embedding_model: str = EMBEDDING_MODEL,
        embedding_revision: str = EMBEDDING_REVISION,
        reranker_model: str = RERANKER_MODEL,
        reranker_revision: str = RERANKER_REVISION,
        shared_encoder=None,
        shared_reranker: CrossEncoderReranker | None = None,
        force_rebuild: bool = False,
    ) -> RetrievalPipeline:
        faiss_path, bm25_path, meta_path = get_index_paths(
            chunk_strategy, include_context_header, index_root
        )
        expected_fp = compute_chunks_fingerprint(chunks)
        cache_valid = False
        if not force_rebuild and faiss_path.exists() and bm25_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                cache_valid = (
                    meta.get("chunks_sha256") == expected_fp
                    and meta.get("embedding_model") == embedding_model
                    and meta.get("embedding_revision") == embedding_revision
                )
            except Exception:
                cache_valid = False

        if cache_valid:
            dense_idx = DenseIndex.load(
                faiss_path, chunks, model_name=embedding_model, encoder=shared_encoder
            )
            bm25_idx = BM25Index.load(bm25_path, chunks)
        else:
            dense_idx = DenseIndex.build(
                chunks, model_name=embedding_model, revision=embedding_revision, encoder=shared_encoder
            )
            dense_idx.save(faiss_path)
            bm25_idx = BM25Index(chunks)
            bm25_idx.save(bm25_path)
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(
                json.dumps(
                    {
                        "chunks_sha256": expected_fp,
                        "num_chunks": len(chunks),
                        "embedding_model": embedding_model,
                        "embedding_revision": embedding_revision,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        reranker = shared_reranker or CrossEncoderReranker(
            model_name=reranker_model, revision=reranker_revision
        )
        return cls(chunks=chunks, dense_index=dense_idx, bm25_index=bm25_idx, reranker=reranker)

    def retrieve(self, query: str, settings: RetrievalSettings) -> list[RetrievedChunk]:
        """Run retrieval according to settings, preserving per-stage scores."""
        recall_k = max(settings.recall_k, settings.final_k)
        dense_hits = (
            self.dense_index.search(query, top_k=recall_k)
            if settings.retriever_mode in ("dense", "hybrid_rrf")
            else []
        )
        bm25_hits = (
            self.bm25_index.search(query, top_k=recall_k)
            if settings.retriever_mode in ("bm25", "hybrid_rrf")
            else []
        )

        dense_map = dict(dense_hits)
        bm25_map = dict(bm25_hits)
        rrf_map: dict[int, float] = {}

        if settings.retriever_mode == "dense":
            stage1 = dense_hits[:recall_k]
            base_score_type = "dense_cosine"
        elif settings.retriever_mode == "bm25":
            stage1 = bm25_hits[:recall_k]
            base_score_type = "bm25"
        elif settings.retriever_mode == "hybrid_rrf":
            fused = rrf_fuse(dense_hits, bm25_hits, rrf_k=settings.rrf_k)
            rrf_map = dict(fused)
            stage1 = fused[:recall_k]
            base_score_type = "rrf"
        else:
            raise ValueError(f"Unsupported retriever_mode: {settings.retriever_mode}")

        if not stage1:
            return []

        if settings.use_reranker:
            if self.reranker is None:
                raise RuntimeError("use_reranker=True but reranker is not initialized.")
            cand_indices = [idx for idx, _ in stage1]
            cand_texts = [self.chunks[idx].indexed_text for idx in cand_indices]
            logits = self.reranker.score_pairs(query, cand_texts)
            reranked = sorted(
                zip(cand_indices, logits),
                key=lambda x: x[1],
                reverse=True,
            )[: settings.final_k]

            return [
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    rank=rank,
                    score=logit,
                    score_type="reranker_logit",
                    dense_score=dense_map.get(idx),
                    bm25_score=bm25_map.get(idx),
                    rrf_score=rrf_map.get(idx),
                    rerank_logit=logit,
                )
                for rank, (idx, logit) in enumerate(reranked, start=1)
            ]

        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                rank=rank,
                score=score,
                score_type=base_score_type,
                dense_score=dense_map.get(idx),
                bm25_score=bm25_map.get(idx),
                rrf_score=rrf_map.get(idx),
                rerank_logit=None,
            )
            for rank, (idx, score) in enumerate(stage1[: settings.final_k], start=1)
        ]

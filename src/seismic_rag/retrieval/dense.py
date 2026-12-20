"""Dense FAISS vector index using pinned sentence-transformers embeddings."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
from rich.console import Console
from sentence_transformers import SentenceTransformer

from seismic_rag.config import BGE_QUERY_PREFIX, EMBEDDING_MODEL, EMBEDDING_REVISION, Chunk

console = Console()


class DenseIndex:
    """Exact cosine-similarity FAISS index (IndexFlatIP over L2-normalized vectors)."""

    def __init__(
        self,
        chunks: list[Chunk],
        index: faiss.Index,
        model_name: str = EMBEDDING_MODEL,
        revision: str = EMBEDDING_REVISION,
        encoder: SentenceTransformer | None = None,
    ) -> None:
        self.chunks = chunks
        self.index = index
        self.model_name = model_name
        self.revision = revision
        self._encoder = encoder

    @property
    def encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            console.print(f"[cyan]Loading embedding model[/cyan] {self.model_name} ...")
            self._encoder = SentenceTransformer(self.model_name, revision=self.revision)
        return self._encoder

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        model_name: str = EMBEDDING_MODEL,
        revision: str = EMBEDDING_REVISION,
        batch_size: int = 64,
        encoder: SentenceTransformer | None = None,
    ) -> DenseIndex:
        model = encoder or SentenceTransformer(model_name, revision=revision)
        texts = [c.indexed_text for c in chunks]
        console.print(f"[cyan]Encoding {len(texts)} chunks[/cyan] with {model_name} ...")
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        return cls(chunks=chunks, index=index, model_name=model_name, encoder=model)

    def _format_query(self, query: str) -> str:
        if "bge-" in self.model_name.lower():
            return f"{BGE_QUERY_PREFIX}{query}"
        return query

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        """Return (chunk_index, cosine_similarity) pairs sorted descending."""
        q_vec = self.encoder.encode(
            [self._format_query(query)],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_vec, k)
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(
        cls,
        path: Path,
        chunks: list[Chunk],
        model_name: str = EMBEDDING_MODEL,
        encoder: SentenceTransformer | None = None,
    ) -> DenseIndex:
        index = faiss.read_index(str(path))
        return cls(chunks=chunks, index=index, model_name=model_name, encoder=encoder)

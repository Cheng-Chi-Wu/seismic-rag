"""BM25 sparse index with engineering-code-aware tokenization."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from seismic_rag.config import Chunk

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "they",
        "their",
        "which",
        "into",
        "such",
        "than",
        "then",
        "also",
        "when",
        "where",
        "what",
        "how",
        "in",
        "of",
        "to",
        "is",
        "on",
        "at",
        "by",
        "or",
        "an",
        "as",
        "be",
        "it",
        "its",
        "shall",
        "may",
        "can",
        "will",
        "been",
        "being",
        "these",
        "those",
        "there",
        "other",
    }
)

# Captures section numbers (12.8.1.1, 12.2-1), doc codes (p-1050, s_ds), and words
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)


def tokenize_seismic(text: str) -> list[str]:
    """Tokenize text while preserving engineering identifiers like P-1050, 12.2-1, S_DS."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        tokens.append(raw)
        # Also emit sub-parts for hyphen/underscore codes (e.g., p-1050 -> p, 1050)
        # while keeping decimal section numbers (12.8.1) intact
        if "-" in raw or "_" in raw:
            for part in re.split(r"[-_]", raw):
                if part and part not in _STOPWORDS and part != raw:
                    tokens.append(part)
    return tokens


class BM25Index:
    """Persistent BM25Okapi index over Chunk objects."""

    def __init__(self, chunks: list[Chunk], bm25: BM25Okapi | None = None) -> None:
        self.chunks = chunks
        if bm25 is None:
            corpus_tokens = [tokenize_seismic(c.indexed_text) for c in chunks]
            self.bm25 = BM25Okapi(corpus_tokens)
        else:
            self.bm25 = bm25

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        """Return (chunk_index, bm25_score) pairs sorted descending."""
        q_tokens = tokenize_seismic(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
        return [(idx, float(scores[idx])) for idx in ranked_indices[:top_k] if scores[idx] > 0.0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"bm25": self.bm25}, f)

    @classmethod
    def load(cls, path: Path, chunks: list[Chunk]) -> BM25Index:
        with path.open("rb") as f:
            payload = pickle.load(f)
        return cls(chunks=chunks, bm25=payload["bm25"])

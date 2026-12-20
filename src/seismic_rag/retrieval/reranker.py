"""Cross-encoder reranker returning calibrated raw logits."""

from __future__ import annotations

import torch
from rich.console import Console
from sentence_transformers import CrossEncoder

from seismic_rag.config import RERANKER_MODEL, RERANKER_REVISION

console = Console()


class CrossEncoderReranker:
    """Rerank candidate (query, chunk_text) pairs and return raw relevance logits."""

    def __init__(
        self,
        model_name: str = RERANKER_MODEL,
        revision: str = RERANKER_REVISION,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            console.print(f"[cyan]Loading reranker[/cyan] {self.model_name} ...")
            # Use Identity activation so we preserve unclipped raw logits for abstention calibration
            self._model = CrossEncoder(
                self.model_name,
                revision=self.revision,
                activation_fn=torch.nn.Identity(),
            )
        return self._model

    def score_pairs(self, query: str, texts: list[str], batch_size: int = 32) -> list[float]:
        """Return raw cross-encoder logits for each text in the same order."""
        if not texts:
            return []
        pairs = [(query, t) for t in texts]
        scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        return [float(s) for s in scores]

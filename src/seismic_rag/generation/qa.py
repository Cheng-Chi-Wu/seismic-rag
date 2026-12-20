"""Citation-grounded answer generation and faithfulness judging via Claude API."""

from __future__ import annotations

import os
import re
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from seismic_rag.config import DEFAULT_CLAUDE_MODEL, RetrievedChunk
from seismic_rag.generation.abstention import check_retrieval_abstention

_CIT_GROUP_RE = re.compile(r"\[(C\d+(?:\s*[,;]\s*C\d+)*)\]")

SYSTEM_PROMPT = """You are a careful seismic engineering research assistant answering questions strictly from retrieved excerpts of public FEMA seismic design publications.

Rules:
1. Base every claim ONLY on the provided context chunks [C1], [C2], ... Do NOT use outside knowledge or fill in missing code numbers from memory.
2. Attach inline citations using the exact bracketed chunk IDs (e.g., [C1], [C2]) to every factual claim.
3. If the provided chunks do NOT contain sufficient evidence to answer the question accurately—for example, if the question asks about a different code (e.g., AASHTO, Eurocode, ASCE 7-22 specifics not in the excerpts) or missing values—you MUST abstain by starting your response with:
   ABSTAIN: <brief explanation of what evidence is missing in the retrieved context>
4. Keep answers concise, technically precise, and preserve exact symbols/units from the excerpts."""


class MissingAPIKeyError(RuntimeError):
    """Raised when ANTHROPIC_API_KEY is required but not configured."""


class CitationRecord(BaseModel):
    cid: str
    doc_id: str
    doc_title: str
    section_path: str
    pdf_page: int
    pdf_pages: list[int]


class GeneratedAnswer(BaseModel):
    question: str
    abstained: bool
    abstention_stage: Literal["none", "retrieval_threshold", "llm_abstain"]
    abstention_reason: str = ""
    top_calibrated_score: float | None = None
    raw_answer: str = ""
    resolved_answer: str = ""
    citations: list[CitationRecord] = Field(default_factory=list)
    invalid_citation_ids: list[str] = Field(default_factory=list)


def format_context_for_llm(hits: list[RetrievedChunk]) -> tuple[str, dict[str, RetrievedChunk]]:
    """Format retrieved chunks as numbered [C1], [C2], ... blocks and return lookup table."""
    blocks: list[str] = []
    id_map: dict[str, RetrievedChunk] = {}
    for i, hit in enumerate(hits, start=1):
        cid = f"C{i}"
        id_map[cid] = hit
        c = hit.chunk
        pages_str = (
            f"p.{c.pdf_page}"
            if len(c.pdf_pages) == 1
            else f"pp.{min(c.pdf_pages)}-{max(c.pdf_pages)}"
        )
        blocks.append(
            f"[{cid}] (Doc: {c.doc_title} | Section: {c.section_path} | PDF {pages_str})\n"
            f"{c.raw_text}"
        )
    return "\n\n---\n\n".join(blocks), id_map


def resolve_citations(
    raw_answer: str,
    id_map: dict[str, RetrievedChunk],
) -> tuple[str, list[CitationRecord], list[str]]:
    """Map [Cn] and [C1, C2] markers to verified metadata records and detect fabricated IDs."""
    seen_valid: dict[str, CitationRecord] = {}
    invalid_ids: list[str] = []

    def _resolve_one(cid: str) -> str:
        if cid not in id_map:
            if cid not in invalid_ids:
                invalid_ids.append(cid)
            return f"[{cid} INVALID]"
        c = id_map[cid].chunk
        if cid not in seen_valid:
            seen_valid[cid] = CitationRecord(
                cid=cid,
                doc_id=c.doc_id,
                doc_title=c.doc_title,
                section_path=c.section_path,
                pdf_page=c.pdf_page,
                pdf_pages=c.pdf_pages,
            )
        return f"[{cid}: {c.doc_id}, {c.section_path}, p.{c.pdf_page}]"

    def _replace_group(match: re.Match[str]) -> str:
        cids = [part.strip() for part in re.split(r"[,;]", match.group(1)) if part.strip()]
        return " ".join(_resolve_one(cid) for cid in cids)

    resolved = _CIT_GROUP_RE.sub(_replace_group, raw_answer)
    return resolved, list(seen_valid.values()), invalid_ids


class ClaudeAnswerGenerator:
    """Deterministic (temperature=0) Claude generator with two-stage abstention."""

    def __init__(self, model: str | None = None) -> None:
        load_dotenv()
        self.model = model or os.getenv("CLAUDE_MODEL") or DEFAULT_CLAUDE_MODEL
        self.api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        self._client = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    @property
    def client(self):
        if not self.api_key:
            raise MissingAPIKeyError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

    def answer(
        self,
        question: str,
        hits: list[RetrievedChunk],
        score_threshold: float | None = None,
    ) -> GeneratedAnswer:
        """Run Stage-1 threshold abstention, then Stage-2 Claude generation with citation mapping."""
        abstain, top_score, reason = check_retrieval_abstention(hits, threshold=score_threshold)
        if abstain:
            return GeneratedAnswer(
                question=question,
                abstained=True,
                abstention_stage="retrieval_threshold",
                abstention_reason=reason,
                top_calibrated_score=top_score,
                raw_answer=f"ABSTAIN: {reason}",
                resolved_answer=f"ABSTAIN: {reason}",
            )

        context_str, id_map = format_context_for_llm(hits)
        user_msg = (
            f"Question:\n{question}\n\n"
            f"Retrieved Context Chunks:\n{context_str}\n\n"
            "Provide a concise answer with [Cn] citations, or start with 'ABSTAIN:' if evidence is insufficient."
        )

        resp = self.client.messages.create(
            model=self.model,
            max_tokens=768,
            temperature=0.0,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        raw_text = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        ).strip()

        if raw_text.upper().startswith("ABSTAIN:"):
            return GeneratedAnswer(
                question=question,
                abstained=True,
                abstention_stage="llm_abstain",
                abstention_reason=raw_text,
                top_calibrated_score=top_score,
                raw_answer=raw_text,
                resolved_answer=raw_text,
            )

        resolved, citations, invalid_ids = resolve_citations(raw_text, id_map)
        return GeneratedAnswer(
            question=question,
            abstained=False,
            abstention_stage="none",
            abstention_reason=reason,
            top_calibrated_score=top_score,
            raw_answer=raw_text,
            resolved_answer=resolved,
            citations=citations,
            invalid_citation_ids=invalid_ids,
        )

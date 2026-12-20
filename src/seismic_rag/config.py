"""Central configuration and schemas for Seismic-RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EVAL_DATA_DIR = DATA_DIR / "eval"
INDEX_DIR = PROJECT_ROOT / "indexes"
RESULTS_DIR = PROJECT_ROOT / "results"

# Pinned model versions & HuggingFace revisions for reproducibility
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANKER_MODEL = "BAAI/bge-reranker-base"
RERANKER_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"

# Strict total token budget for indexed_text (including contextual header),
# leaving headroom for query tokens inside 512-token bi-encoder/reranker windows.
MAX_CHUNK_TOKENS = 384
CHUNK_OVERLAP_TOKENS = 64
CONTEXT_HEADER_RESERVE_TOKENS = 48

# Default abstention thresholds keyed by calibrated score type
# (calibrated via Youden-J on the 12-question dev_calibration.jsonl)
CALIBRATED_DEFAULT_THRESHOLDS: dict[str, float] = {
    "reranker_logit": 1.06,
    "dense_cosine": 0.79,
}


class CorpusDocumentSpec(BaseModel):
    doc_id: str
    title: str
    filename: str
    url: str
    edition: str


CORPUS_DOCS: list[CorpusDocumentSpec] = [
    CorpusDocumentSpec(
        doc_id="fema_p749",
        title="FEMA P-749: Earthquake-Resistant Design Concepts (2022)",
        filename="fema_p-749_2022.pdf",
        url="https://www.fema.gov/sites/default/files/documents/fema_p-749-earthquake-resistant-design-concepts_112022.pdf",
        edition="2022",
    ),
    CorpusDocumentSpec(
        doc_id="fema_p1050_1",
        title="FEMA P-1050-1: NEHRP Recommended Seismic Provisions (2015, Vol. 1)",
        filename="fema_p-1050-1_2015.pdf",
        url="https://www.fema.gov/sites/default/files/2020-07/fema_nehrp-seismic-provisions-new-buildings_p-1050-1_2015.pdf",
        edition="2015",
    ),
]


class DocumentPage(BaseModel):
    doc_id: str
    doc_title: str
    pdf_page: int  # 1-based canonical PDF page number
    printed_page: str | None = None
    section_path: str = "Front Matter"
    markdown_text: str
    char_count: int
    has_table: bool = False
    is_indexable: bool = True


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    strategy: Literal["fixed", "section"]
    include_context_header: bool
    pdf_page: int
    pdf_pages: list[int]
    section_path: str
    raw_text: str
    indexed_text: str
    token_count: int
    has_table: bool = False


class RetrievedChunk(BaseModel):
    chunk: Chunk
    rank: int
    score: float
    score_type: Literal["dense_cosine", "bm25", "rrf", "reranker_logit"]
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_logit: float | None = None


class GroundTruthSource(BaseModel):
    doc_id: str
    pdf_pages: list[int]
    section_hint: str = ""


class GoldenQuestion(BaseModel):
    question_id: str
    question: str
    category: Literal["factoid", "comparative", "decoy"]
    is_answerable: bool
    involves_table_or_eq: bool = False
    reference_answer: str = ""
    sources: list[GroundTruthSource] = Field(default_factory=list)
    notes: str = ""


class RetrievalSettings(BaseModel):
    name: str
    chunk_strategy: Literal["fixed", "section"] = "section"
    include_context_header: bool = True
    retriever_mode: Literal["dense", "bm25", "hybrid_rrf"] = "hybrid_rrf"
    use_reranker: bool = True
    recall_k: int = 20
    final_k: int = 10
    rrf_k: int = 60

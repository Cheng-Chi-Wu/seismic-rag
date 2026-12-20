# Seismic-RAG: Evaluation-First RAG QA over FEMA Seismic Design Documents

**[Live Interactive Dashboard (Ablations & Abstention Simulator)](https://cheng-chi-wu.github.io/seismic-rag/)**

An evaluation-driven Retrieval-Augmented Generation (RAG) system built over public FEMA seismic design publications (`FEMA P-749` and `FEMA P-1050-1`). Rather than stopping at a demo chatbot, the project treats **retrieval ablations, chunk-independent benchmarking, two-stage abstention, citation grounding, and error taxonomy** as the primary engineering deliverables.

![Live Streamlit QA Demo with Citation Grounding](results/demo_screenshot.png)

---

## 1. Corpus & Ingestion

| `doc_id` | Publication | Total PDF Pages | Indexable Pages | Content Table Pages | Role in Corpus |
|---|---|---:|---:|---:|---|
| `fema_p749` | *FEMA P-749: Earthquake-Resistant Design Concepts* (2022) | 182 | 147 | 5 | Conceptual & design-process narrative |
| `fema_p1050_1` | *FEMA P-1050-1: 2015 NEHRP Recommended Seismic Provisions* (Vol. 1) | 555 | 500 | 52 | Code provisions, tables, equations & commentary |
| **Total** | | **737** | **647** | **57** | Canonical key: 1-based `pdf_page` |

Key ingestion & indexing design decisions:
- **Structure-preserving PDF parsing** ([pdf_parser.py](src/seismic_rag/ingest/pdf_parser.py)): `PyMuPDF` + `pymupdf4llm` extract Markdown tables, assign each page's entering `section_path` using TOC vertical Y-coordinates (so mid-page headings don't overwrite earlier content), and filter out 90 front/back-matter navigation pages (covers, TOC, lists of figures/tables, glossaries, references).
- **Strict token-bounded chunking & exact page tracking** ([chunker.py](src/seismic_rag/ingest/chunker.py)): Both `fixed` and `section` chunkers reserve budget for the Contextual Header so **every `indexed_text`** stays strictly `<= 384` tokens (leaving headroom for query tokens inside `512`-token bi-encoder/reranker windows). Multi-page section chunks track page attribution at the atomic segment level, and oversized Markdown tables repeat their 2-line headers across splits.
- **Contextual Headers**: Prepending `[Doc: <title> | Section: <path> | p.<pages>]` to `indexed_text` while keeping `raw_text` clean for LLM synthesis.
- **Engineering-code BM25 tokenizer** ([bm25.py](src/seismic_rag/retrieval/bm25.py)): `tokenize_seismic` preserves hyphenated/dotted/underscored identifiers (`p-1050`, `11.4-1`, `s_ds`, single-letter `SDC D`).

---

## 2. System Architecture

```text
FEMA PDFs (737 total pages -> 647 indexable content pages)
  └─▶ PyMuPDF / pymupdf4llm (Markdown tables + Y-coordinate TOC section paths)
        ├─▶ Fixed-size recursive chunker (indexed_text <= 384 tokens; 2,094 chunks)
        └─▶ Section-aware chunker (indexed_text <= 384 tokens; 2,890 chunks w/ header)
              ├─▶ Dense Index: BAAI/bge-small-en-v1.5 + FAISS IndexFlatIP
              └─▶ Sparse Index: BM25Okapi (engineering-code tokenizer)

Query
  └─▶ Stage-1 Recall (Dense / BM25 / RRF hybrid, k=20)
        └─▶ Stage-2 Reranker (BAAI/bge-reranker-base raw logits, top-k)
              └─▶ Stage-1 Abstention Gate (calibrated reranker logit / dense cosine; never RRF or BM25)
                    └─▶ Claude API (temperature=0, [C1]..[Ck] citation mapping + Stage-2 LLM abstention)
```

---

## 3. Evaluation Design

- **Dev Calibration Set** ([dev_calibration.jsonl](data/eval/dev_calibration.jsonl)): `12` questions (`8` answerable, `4` decoys) strictly page-disjoint from the golden test set, used exclusively to calibrate the Youden-J abstention threshold per calibrated score kind.
- **Frozen Golden Test Set** ([golden_test.jsonl](data/eval/golden_test.jsonl)): `50` questions verified directly against parsed pages:
  - `25` factoid questions (`50%`)
  - `15` multi-source comparative / synthesis questions (`30%`, each requiring `>= 2` distinct ground-truth sources)
  - `10` near-miss / out-of-scope decoys (`20%`: 7 external-code decoys + 3 implicit domain decoys without external code names)
- **Chunk-Independent Retrieval Metrics** ([metrics.py](src/seismic_rag/eval/metrics.py)):
  - Evaluated on the `40` answerable questions at `(doc_id, pdf_page)` granularity so `fixed` and `section` chunking are compared apples-to-apples.
  - `P@5` reports **Novel-Hit Precision@5** (number of top-5 ranks discovering a previously unmatched ground-truth source, divided by `5`).
  - `nDCG@k` uses binary chunk-level relevance (`rel_r = 1` iff rank `r` discovers a new ground-truth source).
  - Threshold-based abstention metrics (`AUROC`, `Decoy Abst.`, `False Abst.`) are reported only for runs with calibrated scores (`dense_cosine` or `reranker_logit`); uncalibrated `bm25` and un-reranked `hybrid_rrf` report `—` and defer abstention to the LLM stage.

---

## 4. Ablation Results

Full reproducible metrics from `seismic-rag eval` (saved in [ablation_report.md](results/ablation_report.md), figures regenerated via `seismic-rag plot`):

![Retrieval Ablation Comparison](results/ablation_comparison.png)

![Abstention Score Separation & ROC Curves](results/abstention_distribution.png)

| Run | Chunking | Header | Retriever | Rerank | R@3 | R@5 | R@10 | P@5 | MRR | nDCG@5 | nDCG@10 | AUROC | Decoy Abst. | False Abst. |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_fixed_dense_hdr` | fixed | yes | dense | no | 0.575 | 0.662 | 0.787 | 0.165 | 0.515 | 0.504 | 0.549 | 0.932 | 10/10 (100.0%) | 16/40 (40.0%) |
| `2_section_dense_hdr` | section | yes | dense | no | 0.613 | 0.688 | 0.825 | 0.185 | 0.604 | 0.559 | 0.603 | 0.963 | 10/10 (100.0%) | 13/40 (32.5%) |
| `3_section_bm25_hdr` | section | yes | bm25 | no | 0.863 | 0.887 | 0.938 | 0.235 | 0.871 | 0.832 | 0.853 | — | — | — |
| `4_section_hybrid_rrf_hdr` | section | yes | hybrid_rrf | no | 0.762 | 0.812 | 0.950 | 0.210 | 0.800 | 0.728 | 0.778 | — | — | — |
| `5_section_dense_rerank_hdr` | section | yes | dense | yes | 0.838 | 0.863 | 0.875 | 0.225 | 0.887 | 0.835 | 0.841 | 0.993 | 8/10 (80.0%) | 1/40 (2.5%) |
| `6_section_hybrid_rerank_hdr` | section | yes | hybrid_rrf | yes | **0.900** | **0.963** | **0.975** | **0.260** | **0.921** | **0.902** | **0.907** | 0.988 | 8/10 (80.0%) | **0/40 (0.0%)** |
| `7_section_hybrid_rerank_nohdr` | section | no | hybrid_rrf | yes | 0.775 | 0.887 | 0.912 | 0.235 | 0.847 | 0.813 | 0.824 | 0.940 | 10/10 (100.0%) | 17/40 (42.5%) |
| `8_fixed_hybrid_rerank_hdr` | fixed | yes | hybrid_rrf | yes | 0.787 | 0.887 | 0.950 | 0.240 | 0.818 | 0.799 | 0.823 | **0.995** | 9/10 (90.0%) | 1/40 (2.5%) |

### Key Takeaways
1. **Hybrid RRF + Cross-Encoder Reranker + Section Chunking (`6`) leads every retrieval metric**: `R@5 = 0.963`, `R@10 = 0.975`, `MRR = 0.921`, `nDCG@10 = 0.907`, outperforming both pure dense (`2`: `nDCG@10 = 0.603`), pure BM25 (`3`: `nDCG@10 = 0.853`), and fixed-size hybrid+rerank (`8`: `nDCG@10 = 0.823`).
2. **Why BM25 beats Dense alone on engineering codes**: `3_section_bm25_hdr` (`MRR = 0.871`) strongly outperforms `2_section_dense_hdr` (`MRR = 0.604`). General-purpose dense embeddings compress prose semantics well but blur exact section numbers and symbols (`Table 11.4-1`, `Section 12.10.3.4`, `FPGA`, `S_DS`), whereas an identifier-preserving tokenizer matches them verbatim. However, BM25 scores are uncalibrated TF-IDF sums and cannot gate out-of-scope decoys—so pairing Hybrid RRF recall with a Cross-Encoder reranker (`6`) yields both the best retrieval (`nDCG@10 = 0.907`) and reliable abstention (`AUROC = 0.988`).
3. **Contextual Headers (`6` vs `7`)**: Removing headers dropped `nDCG@10` from `0.907` to `0.824`, `R@5` from `0.963` to `0.887`, and `AUROC` from `0.988` to `0.940` (with false abstentions jumping from `0/40` to `17/40` at the dev-calibrated threshold).
4. **Abstention caveats**: Because `dev_calibration.jsonl` contains 12 questions and `golden_test.jsonl` contains 10 decoys, single-question swings change decoy abstention by 10%. `6_section_hybrid_rerank_hdr` achieved `0.988` AUROC (`0/40` false abstentions, `8/10` decoy abstentions at dev threshold `1.0580`), while `8_fixed_hybrid_rerank_hdr` achieved `0.995` AUROC (`9/10` decoy abstentions, `1/40` false abstentions at `2.0625`).

---

## 5. End-to-End Generation, Citation & Faithfulness Evaluation

Evaluated all `50` frozen golden queries end-to-end using `6_section_hybrid_rerank_hdr` (`recall_k=20`, `final_k=8`, Stage-1 threshold `1.0580`) paired with `claude-sonnet-4-6` for answer synthesis and LLM-as-judge scoring (full report and 10-question audit sheet in [generation_report.md](results/generation_report.md)):

| Metric | Result |
|---|---:|
| Stage-1 Only Decoy Abstention (`reranker_logit < 1.058`) | 8/10 (80.0%) |
| **Two-Stage Decoy Abstention (Stage-1 + Claude Abstain)** | **10/10 (100.0%)** |
| Two-Stage False Abstention (Answerable Queries) | **0/40 (0.0%)** |
| Citation ID Validity (0 hallucinated `[Cn]` IDs) | **40/40 (100.0%)** |
| Citation Presence (`>= 1` valid `[Cn]` per answer) | **40/40 (100.0%)** |
| Cited Page Overlaps Ground-Truth Source | **40/40 (100.0%)** |
| LLM-Judge Faithfulness (`faithful`) | **39/40 (97.5%)** (`partial: 1`, `unfaithful: 0`) |
| LLM-Judge Citation Support (`supported`) | **39/40 (97.5%)** (`partial: 1`, `unsupported: 0`) |
| LLM-Judge Answer Correctness (`correct`) | **38/40 (95.0%)** (`partial: 2`, `incorrect: 0`) |

---

## 6. Error Analysis (Observed Cases on `6_section_hybrid_rerank_hdr`)

1. **Cross-Section / Commentary Saturation (`g_31`, `g_33`, Comparative `R@10 = 0.50`)**:
   - `g_31` asked to compare structural vs. nonstructural MCE performance goals (`C12.1 p.245` vs. `C13.1 p.333`). It retrieved `C13.1` at rank 2, while `INTENT 1.1.3/1.1.5` (`p.41`) and `C11.5` (`p.236`) saturated the remaining top-k slots instead of `C12.1`.
   - `g_33` asked to compare Chapter 24 rationale (`C24.1 p.539`) vs. exclusions (`24.1.1 p.193`). Commentary `C24.1` (`p.539–542`) saturated ranks 1–3, pushing Provisions `p.193` outside top-10.
2. **Two-Stage Abstention in Action (`g_47`, `g_48`)**:
   - Stage-1 let `g_47` (AISC 358 RBS formula, `logit = 1.1801`) and `g_48` (implicit tsunami return period, `logit = 2.7734`) through due to domain terminology collisions; Stage-2 Claude inspected the chunks and abstained on both, raising decoy abstention from `8/10` to `10/10 (100%)`.
3. **Partial Table Retrieval & Terminology Nuance (`g_14`, `g_26`)**:
   - On `g_14`, prose on `p.53` provided the default Site Class D floor (`Fa >= 1.2`) while the split `Table 11.4-1` chunk fell outside `final_k=8`; Claude explicitly issued a partial abstention rather than guessing `Fa = 1.3` from pretraining memory (`faithful`, `partial` correctness).
   - On `g_26`, the model table framed FEMA P-749's `80%` threshold as a general weak-story stiffness ratio rather than strength/stiffness nuance, flagged as `partial` by the judge.

---

## 7. Quickstart & Reproduction

```bash
# 1. Install dependencies (Python 3.12 via uv)
uv sync --extra dev

# 2. Run unit tests
.venv/bin/pytest -v

# 3. Download public FEMA PDFs, parse pages, build chunks & FAISS/BM25 indices
.venv/bin/seismic-rag ingest

# 4. Run full 8-configuration retrieval & abstention ablation
.venv/bin/seismic-rag eval

# 5. Query from CLI or run 50-question Claude generation + judge eval (requires ANTHROPIC_API_KEY in .env)
cp .env.example .env
.venv/bin/seismic-rag query "What is the vertical seismic load effect Ev equation in FEMA P-1050-1?"
.venv/bin/seismic-rag eval-generation

# 6. Generate static README figures & standalone English HTML dashboard (docs/index.html)
.venv/bin/seismic-rag plot
.venv/bin/seismic-rag dashboard

# 7. Launch local Streamlit Live QA + Evaluation Dashboard
.venv/bin/streamlit run app.py
```

- **Interactive HTML Dashboard**: View the hosted dashboard at [https://cheng-chi-wu.github.io/seismic-rag/](https://cheng-chi-wu.github.io/seismic-rag/) or open [docs/index.html](docs/index.html) directly in any browser for interactive ablation charts, a live reranker-logit abstention threshold simulator, and audit comparisons.

---

## 8. License

MIT License — see [LICENSE](LICENSE).

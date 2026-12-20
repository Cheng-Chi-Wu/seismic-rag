# Seismic-RAG Ablation Report

- **Frozen Golden Test Set**: 50 questions
- **Dev Calibration Set**: 12 questions (used strictly for Youden-J abstention threshold calibration)
- **Embedding Model**: `BAAI/bge-small-en-v1.5` | **Reranker**: `BAAI/bge-reranker-base`

## 1. Retrieval & Abstention Summary

| Run | Chunking | Header | Retriever | Rerank | R@3 | R@5 | R@10 | P@5 | MRR | nDCG@5 | nDCG@10 | AUROC | Decoy Abst. | False Abst. |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_fixed_dense_hdr` | fixed | yes | dense | no | 0.575 | 0.662 | 0.787 | 0.165 | 0.515 | 0.504 | 0.549 | 0.932 | 10/10 (100.0%) | 16/40 (40.0%) |
| `2_section_dense_hdr` | section | yes | dense | no | 0.613 | 0.688 | 0.825 | 0.185 | 0.604 | 0.559 | 0.603 | 0.963 | 10/10 (100.0%) | 13/40 (32.5%) |
| `3_section_bm25_hdr` | section | yes | bm25 | no | 0.863 | 0.887 | 0.938 | 0.235 | 0.871 | 0.832 | 0.853 | — | — | — |
| `4_section_hybrid_rrf_hdr` | section | yes | hybrid_rrf | no | 0.762 | 0.812 | 0.950 | 0.210 | 0.800 | 0.728 | 0.778 | — | — | — |
| `5_section_dense_rerank_hdr` | section | yes | dense | yes | 0.838 | 0.863 | 0.875 | 0.225 | 0.887 | 0.835 | 0.841 | 0.993 | 8/10 (80.0%) | 1/40 (2.5%) |
| `6_section_hybrid_rerank_hdr` | section | yes | hybrid_rrf | yes | 0.900 | 0.963 | 0.975 | 0.260 | 0.921 | 0.902 | 0.907 | 0.988 | 8/10 (80.0%) | 0/40 (0.0%) |
| `7_section_hybrid_rerank_nohdr` | section | no | hybrid_rrf | yes | 0.775 | 0.887 | 0.912 | 0.235 | 0.847 | 0.813 | 0.824 | 0.940 | 10/10 (100.0%) | 17/40 (42.5%) |
| `8_fixed_hybrid_rerank_hdr` | fixed | yes | hybrid_rrf | yes | 0.787 | 0.887 | 0.950 | 0.240 | 0.818 | 0.799 | 0.823 | 0.995 | 9/10 (90.0%) | 1/40 (2.5%) |

## 2. Stratified Breakdown (Best vs. Baseline)

### `1_fixed_dense_hdr`
| Slice | N | R@5 | R@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| factoid | 25 | 0.800 | 0.880 | 0.470 | 0.571 |
| comparative | 15 | 0.433 | 0.633 | 0.590 | 0.513 |
| table_or_eq | 16 | 0.688 | 0.750 | 0.432 | 0.506 |
| prose_only | 24 | 0.646 | 0.812 | 0.570 | 0.578 |

### `6_section_hybrid_rerank_hdr`
| Slice | N | R@5 | R@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| factoid | 25 | 1.000 | 1.000 | 0.933 | 0.950 |
| comparative | 15 | 0.900 | 0.933 | 0.900 | 0.834 |
| table_or_eq | 16 | 1.000 | 1.000 | 0.896 | 0.915 |
| prose_only | 24 | 0.938 | 0.958 | 0.938 | 0.902 |

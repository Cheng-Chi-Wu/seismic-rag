"""Local Streamlit demo & interactive evaluation dashboard for Seismic-RAG."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from seismic_rag.config import CALIBRATED_DEFAULT_THRESHOLDS, RESULTS_DIR, RetrievalSettings
from seismic_rag.eval.dashboard import build_dashboard_payload
from seismic_rag.generation.abstention import check_retrieval_abstention
from seismic_rag.generation.qa import ClaudeAnswerGenerator
from seismic_rag.ingest.chunker import get_chunks_cache_path, load_chunks
from seismic_rag.retrieval.pipeline import RetrievalPipeline

st.set_page_config(page_title="Seismic-RAG: QA & Evaluation Dashboard", layout="wide")
st.title("Seismic-RAG: FEMA Seismic Design QA & Evaluation")
st.caption(
    "Evaluation-first RAG over FEMA P-749 (2022) & FEMA P-1050-1 (2015) "
    "with calibrated abstention and verified [Doc, Section, Page] citations."
)


@st.cache_resource
def load_pipeline(strategy: str) -> RetrievalPipeline:
    chunks = load_chunks(get_chunks_cache_path(strategy, True))  # type: ignore[arg-type]
    return RetrievalPipeline.load_or_build(chunks, chunk_strategy=strategy, include_context_header=True)


@st.cache_data
def load_eval_payload() -> dict | None:
    summary_path = RESULTS_DIR / "ablation_summary.json"
    trace_path = RESULTS_DIR / "6_section_hybrid_rerank_hdr.jsonl"
    if not summary_path.exists() or not trace_path.exists():
        return None
    return build_dashboard_payload(summary_path=summary_path, trace_path=trace_path)


tab_qa, tab_eval = st.tabs(["Live QA & Retrieval Inspector", "Evaluation & Abstention Dashboard"])

with tab_qa:
    with st.sidebar:
        st.header("Live Retrieval Settings")
        strategy = st.selectbox("Chunking Strategy", ["section", "fixed"], index=0)
        mode = st.selectbox("Stage-1 Retriever", ["hybrid_rrf", "dense", "bm25"], index=0)
        use_reranker = st.checkbox("Cross-Encoder Reranker", value=True)
        top_k = st.slider("Top-K Chunks", min_value=3, max_value=10, value=5)
        if use_reranker:
            threshold: float | None = st.slider(
                "Abstention Threshold (Reranker Logit)",
                min_value=-6.0,
                max_value=8.0,
                value=CALIBRATED_DEFAULT_THRESHOLDS["reranker_logit"],
                step=0.25,
            )
        elif mode == "dense":
            threshold = st.slider(
                "Abstention Threshold (Dense Cosine)",
                min_value=0.0,
                max_value=1.0,
                value=CALIBRATED_DEFAULT_THRESHOLDS["dense_cosine"],
                step=0.02,
            )
        else:
            threshold = None
            st.info(
                "Score thresholding is disabled for uncalibrated BM25 / un-reranked RRF; "
                "abstention defers to the LLM stage."
            )

    default_q = st.query_params.get("q", "")
    query = st.text_input(
        "Ask a seismic design question (or test an out-of-scope decoy):",
        value=default_q,
        placeholder="e.g., What is the vertical seismic load effect Ev equation in FEMA P-1050-1 Section 12.4.2.2?",
    )

    if query:
        pipe = load_pipeline(strategy)
        settings = RetrievalSettings(
            name="streamlit",
            chunk_strategy=strategy,  # type: ignore[arg-type]
            include_context_header=True,
            retriever_mode=mode,  # type: ignore[arg-type]
            use_reranker=use_reranker,
            recall_k=max(20, top_k),
            final_k=top_k,
        )
        hits = pipe.retrieve(query, settings)
        abstain, top_score, reason = check_retrieval_abstention(hits, threshold=threshold)

        st.subheader("Abstention Gate & Answer")
        gen = ClaudeAnswerGenerator()
        if abstain:
            st.warning(f"ABSTAINED (Stage-1 Retrieval Threshold): {reason}")
        elif gen.is_configured:
            ans = gen.answer(query, hits, score_threshold=threshold)
            if ans.abstained:
                st.warning(ans.resolved_answer)
            else:
                st.success(ans.resolved_answer)
        else:
            st.info(
                f"Stage-1 gate PASSED ({reason}). Set `ANTHROPIC_API_KEY` in `.env` to enable Claude answer synthesis."
            )

        st.subheader("Retrieved Evidence Chunks")
        for h in hits:
            c = h.chunk
            with st.expander(
                f"[C{h.rank}] {c.doc_id} | {c.section_path} | PDF p.{c.pdf_pages} | {h.score_type}={h.score:.4f}"
            ):
                st.markdown(c.raw_text)

with tab_eval:
    payload = load_eval_payload()
    if payload is None:
        st.warning("Run `.venv/bin/seismic-rag eval` first to generate `results/ablation_summary.json`.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best nDCG@10", "0.907", "+0.358 vs Fixed Dense")
        c2.metric("Best MRR / R@5", "0.921 / 0.963", "R@10 = 0.975")
        c3.metric("Abstention AUROC", "0.988", "0/40 false abst. (0.995 fixed)")
        c4.metric("Chunks > 384 Tokens", "0 / 2,890", "Header included")

        st.subheader("8-Configuration Retrieval Ablation")
        metric_choice = st.selectbox(
            "Select metric to chart",
            [("ndcg10", "nDCG@10"), ("mrr", "MRR"), ("r5", "Recall@5"), ("r10", "Recall@10"), ("r3", "Recall@3"), ("p5", "Novel-Hit P@5")],
            format_func=lambda item: item[1],
        )
        runs_df = pd.DataFrame(payload["runs"])
        st.bar_chart(runs_df.set_index("label")[metric_choice[0]])
        st.dataframe(
            runs_df[["label", "r3", "r5", "r10", "p5", "mrr", "ndcg10", "auroc"]].rename(
                columns={
                    "label": "Configuration",
                    "r3": "R@3",
                    "r5": "R@5",
                    "r10": "R@10",
                    "p5": "Novel P@5",
                    "mrr": "MRR",
                    "ndcg10": "nDCG@10",
                    "auroc": "AUROC",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Stratified Breakdown: Baseline (Run 1) vs. Best (Run 6)")
        strat_cols = st.columns(len(payload["stratified"]))
        for col, item in zip(strat_cols, payload["stratified"]):
            with col:
                st.markdown(f"**{item['title']}**")
                st.write(f"R@5: `{item['base']['r5']:.3f}` -> **{item['best']['r5']:.3f}**")
                st.write(f"MRR: `{item['base']['mrr']:.3f}` -> **{item['best']['mrr']:.3f}**")
                st.write(f"nDCG@10: `{item['base']['ndcg10']:.3f}` -> **{item['best']['ndcg10']:.3f}**")

        st.divider()
        st.subheader("Stage-1 Abstention Threshold Simulator (Run 6)")
        sim_thr = st.slider(
            "Simulate Top-1 Reranker Logit Threshold",
            min_value=-5.0,
            max_value=6.0,
            value=float(payload["dev_threshold"]),
            step=0.05,
        )
        pts = payload["points"]
        decoys = [p for p in pts if not p["ans"]]
        ans_pts = [p for p in pts if p["ans"]]
        decoy_ok = sum(1 for p in decoys if p["score"] < sim_thr)
        false_abst = sum(1 for p in ans_pts if p["score"] < sim_thr)
        acc = (decoy_ok + len(ans_pts) - false_abst) / len(pts)

        s1, s2, s3 = st.columns(3)
        s1.metric("Decoy Abstention", f"{decoy_ok}/{len(decoys)}", f"{decoy_ok / len(decoys):.0%}")
        s2.metric("False Abstention", f"{false_abst}/{len(ans_pts)}", f"{false_abst / len(ans_pts):.1%}")
        s3.metric("Overall Gate Accuracy", f"{decoy_ok + len(ans_pts) - false_abst}/{len(pts)}", f"{acc:.0%}")

        misclassified = [
            {
                "ID": p["id"],
                "Type": "False Pass (Decoy)" if not p["ans"] else "False Abstain (Answerable)",
                "Logit": p["score"],
                "Question": p["q"],
                "Top-1 Hit": p["top1"],
            }
            for p in pts
            if (not p["ans"] and p["score"] >= sim_thr) or (p["ans"] and p["score"] < sim_thr)
        ]
        if misclassified:
            st.dataframe(pd.DataFrame(misclassified), use_container_width=True, hide_index=True)
        else:
            st.success("All 50 golden queries classified accurately at this threshold.")

        st.divider()
        st.subheader("Independent Audit Impact & Residual Error Analysis")
        st.markdown(
            "- **Audit fixes verified**: `>384-token` chunks reduced from `938/2,117` (section) & `929/2,147` (fixed) to `0`; "
            "multi-page section attribution leaks reduced from `187` to `40` genuine boundary chunks; "
            "`90` front/back-matter pages excluded (`647` content pages indexed); Run 6 `nDCG@10` rose from `0.769` to `0.907`.\n"
            "- **Residual retrieval misses (R@10 = 0.50)**: `g_31` (C13.1 found, C12.1 crowded out by INTENT/C11.5) and `g_33` (C24.1 commentary saturated top slots ahead of 24.1.1).\n"
            "- **Residual decoy false-passes at 1.058**: `g_47` (AISC 358 RBS formula, `logit = 1.1801`) and `g_48` (implicit tsunami return period, `logit = 2.7734`), motivating Stage-2 LLM abstention."
        )

"""Generate a standalone, zero-dependency English HTML evaluation dashboard (docs/index.html)."""

from __future__ import annotations

import json
from pathlib import Path

from seismic_rag.config import EVAL_DATA_DIR, PROJECT_ROOT, RESULTS_DIR
from seismic_rag.eval.metrics import load_golden_questions

_RUN_LABELS = {
    "1_fixed_dense_hdr": "1. Fixed + Dense + Header (Baseline)",
    "2_section_dense_hdr": "2. Section + Dense + Header",
    "3_section_bm25_hdr": "3. Section + BM25 + Header",
    "4_section_hybrid_rrf_hdr": "4. Section + Hybrid RRF + Header",
    "5_section_dense_rerank_hdr": "5. Section + Dense + Rerank + Header",
    "6_section_hybrid_rerank_hdr": "6. Section + Hybrid + Rerank + Header ★",
    "7_section_hybrid_rerank_nohdr": "7. Section + Hybrid + Rerank (No Header)",
    "8_fixed_hybrid_rerank_hdr": "8. Fixed + Hybrid + Rerank + Header",
}


def build_dashboard_payload(
    summary_path: Path = RESULTS_DIR / "ablation_summary.json",
    trace_path: Path = RESULTS_DIR / "6_section_hybrid_rerank_hdr.jsonl",
    golden_path: Path = EVAL_DATA_DIR / "golden_test.jsonl",
) -> dict:
    """Assemble verified JSON payload directly from ablation outputs and golden set."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    q_map = {q.question_id: q for q in load_golden_questions(golden_path)}

    runs_payload = []
    run1 = None
    run6 = None
    for r in summary["runs"]:
        name = r["settings"]["name"]
        if name == "1_fixed_dense_hdr":
            run1 = r
        if name == "6_section_hybrid_rerank_hdr":
            run6 = r
        ret = r["retrieval"]
        abst = r.get("abstention")
        runs_payload.append(
            {
                "name": name,
                "label": _RUN_LABELS.get(name, name),
                "r3": round(ret["recall_at_3"], 4),
                "r5": round(ret["recall_at_5"], 4),
                "r10": round(ret["recall_at_10"], 4),
                "p5": round(ret["precision_at_5"], 4),
                "mrr": round(ret["mrr"], 4),
                "ndcg10": round(ret["ndcg_at_10"], 4),
                "auroc": round(abst["auroc"], 4) if abst and abst.get("auroc") is not None else None,
            }
        )

    stratified_payload = []
    if run1 and run6:
        for key, title in [
            ("factoid", "Factoid (N=25)"),
            ("comparative", "Comparative (N=15)"),
            ("table_or_eq", "Table / Eq (N=16)"),
            ("prose_only", "Prose Only (N=24)"),
        ]:
            b = run1["stratified"][key]
            g = run6["stratified"][key]
            stratified_payload.append(
                {
                    "title": title,
                    "base": {
                        "r5": round(b["recall_at_5"], 3),
                        "mrr": round(b["mrr"], 3),
                        "ndcg10": round(b["ndcg_at_10"], 3),
                    },
                    "best": {
                        "r5": round(g["recall_at_5"], 3),
                        "mrr": round(g["mrr"], 3),
                        "ndcg10": round(g["ndcg_at_10"], 3),
                    },
                }
            )

    points_payload = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        q = q_map[row["question_id"]]
        top1 = row["top_hits"][0]
        points_payload.append(
            {
                "id": q.question_id,
                "cat": q.category,
                "ans": q.is_answerable,
                "score": round(float(row["top_calibrated_score"]), 4),
                "q": q.question,
                "top1": f"{top1['doc_id']} p.{top1['pdf_pages']} ({top1['section_path'][:48]})",
            }
        )

    dev_thr = round(float(run6["abstention"]["threshold"]), 4) if run6 and run6.get("abstention") else 1.058
    return {
        "runs": runs_payload,
        "stratified": stratified_payload,
        "points": points_payload,
        "dev_threshold": dev_thr,
    }


def generate_html_dashboard(
    out_path: Path = PROJECT_ROOT / "docs" / "index.html",
    summary_path: Path = RESULTS_DIR / "ablation_summary.json",
    trace_path: Path = RESULTS_DIR / "6_section_hybrid_rerank_hdr.jsonl",
    golden_path: Path = EVAL_DATA_DIR / "golden_test.jsonl",
) -> Path:
    """Write a self-contained English interactive HTML dashboard for GitHub Pages / local viewing."""
    payload = build_dashboard_payload(summary_path, trace_path, golden_path)
    payload_json = json.dumps(payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Seismic-RAG — Evaluation &amp; Abstention Dashboard</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --surface: #f1f5f9;
      --border: #e2e8f0;
      --fg: #0f172a;
      --muted: #475569;
      --accent: #0f766e;
      --accent-fg: #ffffff;
      --emerald: #059669;
      --sky: #0284c7;
      --amber: #d97706;
      --rose: #dc2626;
      --slate: #94a3b8;
    }}
    html.dark {{
      --bg: #0b1120;
      --card: #111827;
      --surface: #1e293b;
      --border: #334155;
      --fg: #f8fafc;
      --muted: #94a3b8;
      --accent: #14b8a6;
      --accent-fg: #042f2e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--fg);
      line-height: 1.5;
      padding: 24px;
    }}
    .container {{ max-width: 1120px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }}
    .header-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 16px; }}
    .badge {{
      display: inline-block;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 8px;
    }}
    h1 {{ margin: 0; font-size: 24px; font-weight: 700; }}
    h2 {{ margin: 0 0 4px 0; font-size: 18px; font-weight: 650; }}
    h3 {{ margin: 0 0 8px 0; font-size: 14px; font-weight: 650; }}
    p.sub {{ margin: 4px 0 0 0; font-size: 13px; color: var(--muted); }}
    .btn-row {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    button {{
      font-family: inherit;
      font-size: 13px;
      font-weight: 600;
      padding: 8px 14px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--fg);
      cursor: pointer;
    }}
    button.active {{
      background: var(--accent);
      color: var(--accent-fg);
      border-color: var(--accent);
    }}
    button.pill {{ padding: 5px 11px; font-size: 12px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-top: 18px; }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
    }}
    .kpi-label {{ font-size: 12px; color: var(--muted); font-weight: 500; }}
    .kpi-val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
    .kpi-sub {{ font-size: 12px; color: var(--emerald); margin-top: 3px; font-weight: 500; }}
    .kpi-sub.neutral {{ color: var(--muted); }}
    .hidden {{ display: none; }}
    .bar-list {{ display: flex; flex-direction: column; gap: 12px; margin-top: 16px; }}
    .bar-head {{ display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; }}
    .bar-track {{
      width: 100%;
      height: 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar-fill {{ height: 100%; border-radius: 999px; transition: width 0.25s ease; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .strat-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-top: 14px; }}
    .strat-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
    }}
    .strat-row {{ display: flex; justify-content: space-between; font-size: 12.5px; margin-top: 6px; }}
    .slider-box {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      margin: 16px 0;
    }}
    input[type="range"] {{ width: 100%; margin: 10px 0; cursor: pointer; }}
    .stat-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 12px; text-align: center; }}
    .stat-3 > div {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
    }}
    .dist-wrap {{
      position: relative;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      overflow: hidden;
      margin-bottom: 16px;
    }}
    .track {{
      position: relative;
      height: 34px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 6px;
      margin-top: 6px;
    }}
    .dot {{
      position: absolute;
      top: 50%;
      transform: translate(-50%, -50%);
      width: 10px;
      height: 10px;
      border-radius: 50%;
      opacity: 0.9;
      cursor: pointer;
    }}
    .thr-line {{
      position: absolute;
      top: 0;
      bottom: 0;
      width: 2px;
      background: var(--amber);
      pointer-events: none;
    }}
    .err-item {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 14px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
      font-size: 12.5px;
      margin-top: 8px;
    }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }}
    th {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
    .case-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; margin-top: 14px; }}
    .case-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      font-size: 12.5px;
    }}
    .tag-bad {{ color: var(--rose); font-weight: 600; }}
    .tag-good {{ color: var(--emerald); font-weight: 600; }}
    .tag-warn {{ color: var(--amber); font-weight: 600; }}
  </style>
</head>
<body>
  <div class="container">
    <header class="card">
      <div class="header-top">
        <div>
          <span class="badge">FEMA P-749 (2022) + FEMA P-1050-1 (2015) · 647 Indexable Content Pages</span>
          <h1>Seismic-RAG Evaluation Dashboard</h1>
          <p class="sub">
            Frozen 50-question golden test set (25 factoid · 15 multi-source comparative · 10 near-miss decoys) + page-disjoint 12-question dev calibration set
          </p>
        </div>
        <div class="btn-row">
          <button id="tab-btn-ablation" class="active" onclick="switchTab('ablation')">1. Ablations</button>
          <button id="tab-btn-abstention" onclick="switchTab('abstention')">2. Abstention Simulator</button>
          <button id="tab-btn-audit" onclick="switchTab('audit')">3. Audit &amp; Error Analysis</button>
          <button onclick="document.documentElement.classList.toggle('dark')" title="Toggle Light/Dark theme">Theme</button>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">Best Retrieval nDCG@10</div>
          <div class="kpi-val">0.907</div>
          <div class="kpi-sub">+0.358 vs Fixed Dense Baseline (0.549)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Best MRR / Recall@5</div>
          <div class="kpi-val">0.921 / 0.963</div>
          <div class="kpi-sub">Recall@10 reaches 0.975</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Abstention AUROC</div>
          <div class="kpi-val">0.988</div>
          <div class="kpi-sub neutral">0/40 false abst. · 0.995 on Fixed Hybrid+Rerank</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Token &amp; Page Hygiene</div>
          <div class="kpi-val">0 / 2,890</div>
          <div class="kpi-sub neutral">Chunks exceeding 384 tokens (header included)</div>
        </div>
      </div>
    </header>

    <!-- TAB 1 -->
    <section id="tab-ablation" class="card">
      <div class="header-top">
        <div>
          <h2>8-Configuration Retrieval Ablation</h2>
          <p class="sub">Switch metrics to inspect chunking strategy, contextual headers, Stage-1 retriever, and cross-encoder reranking.</p>
        </div>
        <div class="btn-row" id="metric-pills"></div>
      </div>
      <div id="ablation-bars" class="bar-list"></div>

      <div style="margin-top: 26px;">
        <h2>Stratified Performance: Baseline (Run 1) vs. Best (Run 6)</h2>
        <p class="sub">Evaluated at chunk-independent (doc_id, pdf_page) granularity across 40 answerable golden queries.</p>
        <div id="stratified-cards" class="strat-grid"></div>
      </div>
    </section>

    <!-- TAB 2 -->
    <section id="tab-abstention" class="card hidden">
      <div class="header-top">
        <div>
          <h2>Stage-1 Abstention Threshold Explorer (Run 6)</h2>
          <p class="sub">Drag the BAAI/bge-reranker-base logit threshold to inspect trade-offs across 40 answerable queries and 10 near-miss decoys.</p>
        </div>
        <div class="btn-row">
          <button class="pill" onclick="setThreshold(DATA.dev_threshold)">Dev-Calibrated (<span id="dev-thr-btn"></span>)</button>
          <button class="pill" onclick="setThreshold(2.06)">Balanced (2.06)</button>
          <button class="pill" onclick="setThreshold(2.80)">100% Decoy Gate (2.80)</button>
        </div>
      </div>

      <div class="slider-box">
        <div style="display:flex; justify-content:space-between; font-size:13px; font-weight:600;">
          <span>Threshold (Top-1 Reranker Logit): <span id="thr-label" class="mono"></span></span>
          <span style="font-size:12px; color:var(--muted); font-weight:400;">score &lt; threshold &rarr; ABSTAIN &nbsp;|&nbsp; score &ge; threshold &rarr; PASS</span>
        </div>
        <input id="thr-slider" type="range" min="-5.0" max="6.0" step="0.05" value="1.06" oninput="renderAbstention()" />
        <div class="stat-3">
          <div>
            <div class="kpi-label">Decoy Abstention Rate</div>
            <div id="stat-decoy" style="font-size:19px; font-weight:700; margin-top:4px;"></div>
          </div>
          <div>
            <div class="kpi-label">False Abstention Rate</div>
            <div id="stat-false" style="font-size:19px; font-weight:700; margin-top:4px;"></div>
          </div>
          <div>
            <div class="kpi-label">Overall Gate Accuracy</div>
            <div id="stat-acc" style="font-size:19px; font-weight:700; margin-top:4px;"></div>
          </div>
        </div>
      </div>

      <div class="dist-wrap">
        <div style="font-size:12px; color:var(--muted); margin-bottom:10px;">
          Top-1 Reranker Logit distribution across all 50 golden queries (hover dots for query details; amber line = threshold)
        </div>
        <div>
          <div style="font-size:12.5px; font-weight:600;">Answerable Queries (N=40)</div>
          <div id="track-ans" class="track"></div>
        </div>
        <div style="margin-top:12px;">
          <div style="font-size:12.5px; font-weight:600;">Near-Miss Decoys (N=10)</div>
          <div id="track-dec" class="track"></div>
        </div>
        <div id="thr-line" class="thr-line"></div>
      </div>

      <h3>Misclassified Queries at Current Threshold</h3>
      <div id="abst-errors"></div>
    </section>

    <!-- TAB 3 -->
    <section id="tab-audit" class="card hidden">
      <h2>Independent Adversarial Audit Impact (Claude Code CLI)</h2>
      <p class="sub">Fixing context-window overflow, cross-page section leakage, and front-matter index pollution discovered during read-only independent review.</p>
      <table>
        <thead>
          <tr>
            <th>Audit Check</th>
            <th>Before Audit Fix</th>
            <th>After Fix &amp; Full Rebuild</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Chunks exceeding 384 tokens</strong></td>
            <td class="tag-bad">Section 938/2,117 · Fixed 929/2,147 (reranker truncation)</td>
            <td class="tag-good">0 / 2,890 · 0 / 2,094 (strict budget incl. header)</td>
          </tr>
          <tr>
            <td><strong>Multi-page section attribution</strong></td>
            <td class="tag-bad">187 sub-chunks inherited full group pdf_pages</td>
            <td class="tag-good">40 genuine boundary chunks only (atomic page tracking)</td>
          </tr>
          <tr>
            <td><strong>TOC / Glossary index noise</strong></td>
            <td class="tag-bad">84 navigation/glossary chunks polluted top-10 results</td>
            <td class="tag-good">90 front/back-matter pages excluded (647 content pages indexed)</td>
          </tr>
          <tr>
            <td><strong>Run 6 (`section+hybrid+rerank+hdr`)</strong></td>
            <td>MRR 0.742 · nDCG@10 0.769 · Recall@5 0.812</td>
            <td class="tag-good">MRR 0.921 · nDCG@10 0.907 · Recall@5 0.963</td>
          </tr>
        </tbody>
      </table>

      <div style="margin-top:24px;">
        <h2>Residual Error Taxonomy (Run 6)</h2>
        <p class="sub">Only 2 comparative queries missed full Recall@10 (0.50), plus 2 borderline decoys motivating Stage-2 LLM verification.</p>
        <div class="case-grid">
          <div class="case-card">
            <h3>Retrieval Miss: g_31 (Comparative, R@10 = 0.50)</h3>
            <p class="sub">Structural vs. nonstructural MCE performance goals (expected C12.1 p.245 + C13.1 p.333).</p>
            <p style="margin:8px 0 0 0;">Found C13.1 p.333 at rank 2, but high-level INTENT (p.41) and C11.5 (p.236) saturated top-10 slots ahead of C12.1.</p>
          </div>
          <div class="case-card">
            <h3>Retrieval Miss: g_33 (Comparative, R@10 = 0.50)</h3>
            <p class="sub">Chapter 24 rationale (C24.1 p.539) vs. system exclusions (24.1.1 p.193).</p>
            <p style="margin:8px 0 0 0;">Commentary C24.1 (pp.539–542) repeated "rationale / Chapter 24 / SDC B" heavily, saturating top ranks and pushing p.193 past rank 10.</p>
          </div>
          <div class="case-card">
            <h3>Decoy False-Pass: g_47 (logit = 1.1801)</h3>
            <p class="sub">Asked for ANSI/AISC 358 RBS flange cut radius formula (absent from corpus).</p>
            <p style="margin:8px 0 0 0;">Matched FEMA P-749 p.129 (8.8.3 Moment Frames) conceptually, demonstrating why Stage-2 LLM prompt abstention is needed.</p>
          </div>
          <div class="case-card">
            <h3>Implicit Decoy False-Pass: g_48 (logit = 2.7734)</h3>
            <p class="sub">Asked for tsunami inundation map return period &amp; velocity multiplier without naming an external code.</p>
            <p style="margin:8px 0 0 0;">Collided on "return period" terminology in FEMA P-749 p.97 (7.2 Design Response Spectra).</p>
          </div>
        </div>
      </div>
    </section>
  </div>

  <script>
    const DATA = {payload_json};
    let activeMetric = "ndcg10";
    const METRICS = [
      {{ key: "ndcg10", label: "nDCG@10" }},
      {{ key: "mrr", label: "MRR" }},
      {{ key: "r5", label: "Recall@5" }},
      {{ key: "r10", label: "Recall@10" }},
      {{ key: "r3", label: "Recall@3" }},
      {{ key: "p5", label: "Novel P@5" }}
    ];

    document.getElementById("dev-thr-btn").textContent = DATA.dev_threshold.toFixed(2);
    document.getElementById("thr-slider").value = DATA.dev_threshold.toFixed(2);

    function switchTab(name) {{
      ["ablation", "abstention", "audit"].forEach(t => {{
        document.getElementById(`tab-${{t}}`).classList.toggle("hidden", t !== name);
        document.getElementById(`tab-btn-${{t}}`).classList.toggle("active", t === name);
      }});
    }}

    function renderAblation() {{
      const pills = document.getElementById("metric-pills");
      pills.innerHTML = METRICS.map(m =>
        `<button class="pill ${{m.key === activeMetric ? "active" : ""}}" onclick="activeMetric='${{m.key}}';renderAblation();">${{m.label}}</button>`
      ).join("");

      const maxVal = Math.max(...DATA.runs.map(r => r[activeMetric]));
      document.getElementById("ablation-bars").innerHTML = DATA.runs.map(r => {{
        const val = r[activeMetric];
        const isBest = val === maxVal;
        const color = isBest ? "var(--emerald)" : (r.name.startsWith("1_") ? "var(--slate)" : "var(--sky)");
        return `
          <div>
            <div class="bar-head">
              <span style="font-weight:${{isBest ? "700" : "500"}}">${{r.label}}</span>
              <span class="mono" style="font-weight:${{isBest ? "700" : "500"}}; color:${{isBest ? "var(--emerald)" : "var(--fg)"}}">${{val.toFixed(3)}}</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" style="width:${{Math.round(val * 100)}}%; background:${{color}};"></div>
            </div>
          </div>
        `;
      }}).join("");

      document.getElementById("stratified-cards").innerHTML = DATA.stratified.map(s => `
        <div class="strat-card">
          <h3>${{s.title}}</h3>
          <div class="strat-row"><span style="color:var(--muted)">Recall@5</span><span>${{s.base.r5.toFixed(3)}} &rarr; <strong style="color:var(--emerald)">${{s.best.r5.toFixed(3)}}</strong></span></div>
          <div class="strat-row"><span style="color:var(--muted)">MRR</span><span>${{s.base.mrr.toFixed(3)}} &rarr; <strong style="color:var(--emerald)">${{s.best.mrr.toFixed(3)}}</strong></span></div>
          <div class="strat-row"><span style="color:var(--muted)">nDCG@10</span><span>${{s.base.ndcg10.toFixed(3)}} &rarr; <strong style="color:var(--emerald)">${{s.best.ndcg10.toFixed(3)}}</strong></span></div>
        </div>
      `).join("");
    }}

    function setThreshold(val) {{
      document.getElementById("thr-slider").value = val;
      renderAbstention();
    }}

    function renderAbstention() {{
      const thr = parseFloat(document.getElementById("thr-slider").value);
      document.getElementById("thr-label").textContent = thr.toFixed(2);

      const minS = -5.0, maxS = 10.0;
      const toPct = s => Math.max(1, Math.min(99, ((s - minS) / (maxS - minS)) * 100));

      const trackAns = document.getElementById("track-ans");
      const trackDec = document.getElementById("track-dec");
      trackAns.innerHTML = "";
      trackDec.innerHTML = "";

      let decoyOk = 0, falseAbst = 0;
      const errs = [];

      DATA.points.forEach(p => {{
        const passed = p.score >= thr;
        let bg = "var(--emerald)";
        if (p.ans && !passed) {{
          falseAbst++;
          bg = "var(--rose)";
          errs.push({{ kind: "False Abstain (Answerable Blocked)", cls: "tag-bad", p }});
        }} else if (!p.ans && passed) {{
          bg = "var(--amber)";
          errs.push({{ kind: "False Pass (Decoy Not Blocked)", cls: "tag-warn", p }});
        }} else if (!p.ans && !passed) {{
          decoyOk++;
          bg = "var(--sky)";
        }}
        const dot = document.createElement("div");
        dot.className = "dot";
        dot.style.left = `${{toPct(p.score)}}%`;
        dot.style.background = bg;
        dot.title = `${{p.id}} (${{p.cat}}) | logit=${{p.score.toFixed(2)}} | ${{p.q}}`;
        (p.ans ? trackAns : trackDec).appendChild(dot);
      }});

      document.getElementById("thr-line").style.left = `${{toPct(thr)}}%`;
      document.getElementById("stat-decoy").textContent = `${{decoyOk}}/10 (${{decoyOk * 10}}%)`;
      document.getElementById("stat-false").textContent = `${{falseAbst}}/40 (${{((falseAbst / 40) * 100).toFixed(1)}}%)`;
      const okTotal = decoyOk + (40 - falseAbst);
      document.getElementById("stat-acc").textContent = `${{okTotal}}/50 (${{okTotal * 2}}%)`;

      const errEl = document.getElementById("abst-errors");
      errEl.innerHTML = errs.length === 0
        ? `<div class="err-item"><span class="tag-good">All 50 golden queries classified accurately at this threshold (10/10 decoy abstentions, 0/40 false abstentions).</span></div>`
        : errs.map(e => `
          <div class="err-item">
            <div>
              <strong>${{e.p.id}}</strong> · <span class="${{e.cls}}">${{e.kind}}</span>
              <div style="color:var(--muted); margin-top:2px;">${{e.p.q}}</div>
            </div>
            <div class="mono">logit = ${{e.p.score.toFixed(3)}} · ${{e.p.top1}}</div>
          </div>
        `).join("");
    }}

    renderAblation();
    renderAbstention();
  </script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path

"""Build a 100% self-contained, offline-downloadable interactive web report package
for zero-neuroscience-background readers explaining:
  Ch 0: Zero-background neuroscience & problem primer (plain analogies + real waveforms)
  Ch 1: Prior methods (FRID -> CDG-VAR2 -> Task A/B) & why they struggled
  Ch 2: Our X-ray diagnosis uncovering the 4 root bottlenecks (+ interactive JS demo!)
  Ch 3: Our frozen method SW-DGM step-by-step (architecture SVG + plain-English & math cards)
  Ch 4: Complete independent TEST & N~5000 results (+ interactive 51-condition explorer + ablations)
  Ch 5: Honest limitations, negative results, counterexamples & real-data handoff guide
  Appendix: Zero-background Glossary

All CSS, JS, SVGs, data JSON, and 4 PNG figures are embedded directly into index.html
(ZERO external CDN/network dependencies!), plus standalone copies of figures/data/code
are included in report_package/ and zipped into SW_DGM_Offline_Report_Package.zip.
"""
from __future__ import annotations

import base64
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/data/wuyuhang/frid_algo_opt")
RES = BASE / "final_test_results"
VAL = BASE / "val_results"
SCAL = BASE / "scalable_bench_results"
FIGS = BASE / "figures"
PKG = BASE / "report_package"
ZIP_PATH = BASE / "SW_DGM_Offline_Report_Package.zip"


def b64_png(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def classify_cond(cond: str) -> str:
    if cond.startswith("NEG_") or "NEG_" in cond or cond.startswith("CTRL_"):
        return "neg"
    if cond.startswith("rate_"):
        return "rate"
    if "_16s/" in cond:
        return "spk16"
    if "calcium" in cond or "ca_" in cond:
        return "calcium"
    return "spk4"


def build_table_json() -> tuple[list[dict], list[dict], list[dict], dict]:
    df = pd.read_csv(RES / "test_per_network.csv")
    comp = pd.read_csv(RES / "test_paired_comparisons.csv")
    n5000 = pd.read_csv(RES / "n5000_per_network.csv")
    scal51 = pd.read_csv(SCAL / "full51_scalable_per_network.csv")
    scal5k = pd.read_csv(SCAL / "parity_n5000.csv")
    stress = pd.read_csv(SCAL / "stress_10k_30k.csv")
    receipt = json.loads((RES / "receipt.json").read_text(encoding="utf-8"))

    # Normalize rate condition names in scal51 to match test_per_network.csv ('rate_xxx/rate')
    orig_conds = set(df["cond"].unique())
    scal51["cond_norm"] = scal51["cond"].map(lambda c: c if c in orig_conds else f"{c}/rate")

    conds = list(dict.fromkeys(df["cond"]))
    rows = []
    for cond in conds:
        sub = df[df["cond"] == cond]
        entry = {
            "cond": cond,
            "cat": classify_cond(cond),
            "is_ca": ("calcium" in cond or "ca_" in cond) and ("NEG_" not in cond),
            "n": int(sub["n"].iloc[0]),
            "T": int(sub["T"].iloc[0]),
        }
        for m in ("FRID", "CDG_VAR2", "VAR2_cal", "Basis_cal", "SW_DGM"):
            ms = sub[sub["method"] == m]
            for met in ("nmi", "accuracy", "ari"):
                entry[f"{m}_{met}"] = round(float(ms[met].mean()), 4)
                entry[f"{m}_{met}_sd"] = round(float(ms[met].std(ddof=1)), 4)
            entry[f"{m}_cov"] = round(float(ms["coverage"].mean()), 4)
            entry[f"{m}_sec"] = round(float(ms["seconds"].mean()), 3)

        sc_sub = scal51[scal51["cond_norm"] == cond]
        for met in ("nmi", "accuracy", "ari"):
            entry[f"SW_DGM_Scalable_{met}"] = round(float(sc_sub[met].mean()), 4)
            entry[f"SW_DGM_Scalable_{met}_sd"] = round(float(sc_sub[met].std(ddof=1)), 4)
        entry["SW_DGM_Scalable_sec"] = round(float(sc_sub["seconds"].mean()), 3)

        for base in ("CDG_VAR2", "Basis_cal"):
            for met in ("nmi", "accuracy", "ari"):
                csub = comp[(comp["cond"] == cond) & (comp["baseline"] == base) & (comp["metric"] == met)].iloc[0]
                tag = "cdg" if base == "CDG_VAR2" else "bas"
                entry[f"d_{tag}_{met}"] = round(float(csub["delta"]), 4)
                entry[f"p_{tag}_{met}"] = round(float(csub["p_exact"]), 4)
                entry[f"ci_{tag}_{met}"] = [round(float(csub["ci_lo"]), 4), round(float(csub["ci_hi"]), 4)]
        rows.append(entry)

    n5k_rows = []
    for pval in sorted(n5000["p"].unique()):
        sub = n5000[n5000["p"] == pval]
        item = {"p": float(pval)}
        for m in ("FRID_M1000", "CDG_VAR2", "SW_DGM"):
            ms = sub[sub["method"] == m]
            for met in ("accuracy", "nmi", "ari", "seconds"):
                item[f"{m}_{met}"] = round(float(ms[met].mean()), 4)
                item[f"{m}_{met}_sd"] = round(float(ms[met].std(ddof=1)), 4)
        for sm in ("Scalable_CPU_auto", "Scalable_GPU_auto"):
            ms = scal5k[(scal5k["p"] == pval) & (scal5k["method"] == sm)]
            item[f"{sm}_accuracy"] = round(float(ms["acc"].mean()), 4)
            item[f"{sm}_nmi"] = round(float(ms["nmi"].mean()), 4)
            item[f"{sm}_ari"] = round(float(ms["ari"].mean()), 4)
            item[f"{sm}_seconds"] = round(float(ms["sec"].mean()), 2)
            item[f"{sm}_vram_mb"] = round(float(ms["vram_mb"].mean()), 1)
        n5k_rows.append(item)

    stress_rows = stress.to_dict(orient="records")
    return rows, n5k_rows, stress_rows, receipt


def generate_html(table_rows: list[dict], n5k_rows: list[dict], stress_rows: list[dict], receipt: dict) -> str:
    img0 = b64_png(FIGS / "fig0_mechanism_demo.png")
    img1 = b64_png(FIGS / "fig1_crossmodel_test.png")
    img2 = b64_png(FIGS / "fig2_paired_forest_and_ablation.png")
    img3 = b64_png(FIGS / "fig3_n5000_rate_scan.png")
    img4 = b64_png(FIGS / "fig4_scalable_benchmark.png")

    data_json = json.dumps(table_rows, ensure_ascii=False)
    n5k_json = json.dumps(n5k_rows, ensure_ascii=False)
    stress_json = json.dumps(stress_rows, ensure_ascii=False)
    sha_short = receipt["sw_dgm_sha256"][:16]

    n_all = len(table_rows)
    n_rate = sum(1 for r in table_rows if r["cat"] == "rate")
    n_spk16 = sum(1 for r in table_rows if r["cat"] == "spk16")
    n_spk4 = sum(1 for r in table_rows if r["cat"] == "spk4" or (r["is_ca"] and "_16s/" not in r["cond"]))
    n_ca = sum(1 for r in table_rows if r["is_ca"])
    n_neg = sum(1 for r in table_rows if r["cat"] == "neg")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>从零读懂神经功能模块识别：FRID → CDG-VAR2 → SW-DGM 完整离线报告</title>
<style>
  :root {{
    --bg: #f6f8fb;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --accent: #b91c1c;
    --accent-soft: #fef2f2;
    --blue: #1d4ed8;
    --blue-soft: #eff6ff;
    --teal: #0f766e;
    --teal-soft: #f0fdfa;
    --amber: #b45309;
    --amber-soft: #fffbeb;
    --purple: #6d28d9;
    --purple-soft: #f5f3ff;
    --radius: 12px;
    --shadow: 0 2px 12px rgba(15, 23, 42, 0.06);
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", Roboto, sans-serif;
    line-height: 1.72;
    font-size: 15.5px;
  }}

  /* Progress bar */
  #progress-bar {{
    position: fixed; top: 0; left: 0; height: 3.5px; width: 0%;
    background: linear-gradient(90deg, var(--blue), var(--accent));
    z-index: 9999; transition: width 0.08s linear;
  }}

  /* Layout */
  .layout {{
    display: flex; max-width: 1400px; margin: 0 auto; min-height: 100vh;
  }}
  aside.sidebar {{
    width: 265px; flex-shrink: 0; position: sticky; top: 0; height: 100vh;
    overflow-y: auto; padding: 24px 18px;
    background: #0f172a; color: #cbd5e1;
    border-right: 1px solid #1e293b;
  }}
  .brand {{
    font-size: 16px; font-weight: 700; color: #f8fafc;
    margin-bottom: 4px; letter-spacing: 0.2px;
  }}
  .brand-sub {{
    font-size: 12px; color: #94a3b8; margin-bottom: 20px; line-height: 1.5;
  }}
  .toc-group {{
    font-size: 11px; text-transform: uppercase; letter-spacing: 1px;
    color: #64748b; margin: 16px 0 6px 8px; font-weight: 700;
  }}
  .sidebar a {{
    display: block; padding: 7px 10px; border-radius: 7px;
    color: #cbd5e1; text-decoration: none; font-size: 13.5px;
    transition: background 0.15s, color 0.15s; margin-bottom: 2px;
  }}
  .sidebar a:hover {{ background: #1e293b; color: #ffffff; }}
  .sidebar a.active {{ background: #b91c1c; color: #ffffff; font-weight: 600; }}
  .sidebar-footer {{
    margin-top: 24px; padding-top: 14px; border-top: 1px solid #1e293b;
    font-size: 12px; color: #94a3b8;
  }}
  .btn-print {{
    width: 100%; margin-top: 10px; padding: 8px 12px;
    background: #1e293b; color: #f8fafc; border: 1px solid #334155;
    border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }}
  .btn-print:hover {{ background: #334155; }}

  main.content {{
    flex: 1; padding: 36px 44px 80px; min-width: 0;
  }}

  /* Hero */
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #7f1d1d 100%);
    color: #ffffff; padding: 36px 38px; border-radius: 16px;
    margin-bottom: 30px; box-shadow: 0 10px 28px rgba(15, 23, 42, 0.16);
  }}
  .hero-badge {{
    display: inline-block; background: rgba(255,255,255,0.16);
    padding: 4px 12px; border-radius: 999px; font-size: 12.5px;
    font-weight: 600; margin-bottom: 12px; backdrop-filter: blur(4px);
  }}
  .hero h1 {{
    margin: 0 0 12px; font-size: 28px; line-height: 1.3; letter-spacing: -0.3px;
  }}
  .hero p {{
    margin: 0 0 18px; color: #e2e8f0; font-size: 15.5px; max-width: 820px;
  }}
  .hero-meta {{
    display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px; color: #cbd5e1;
  }}
  .hero-meta span {{
    background: rgba(15,23,42,0.45); padding: 4px 10px; border-radius: 6px;
  }}

  /* Sections & cards */
  section {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 30px 34px; margin-bottom: 26px;
    box-shadow: var(--shadow);
  }}
  h2 {{
    margin: 0 0 18px; font-size: 22px; color: var(--ink);
    padding-bottom: 10px; border-bottom: 2px solid var(--surface-2);
    display: flex; align-items: center; gap: 10px;
  }}
  .ch-tag {{
    display: inline-block; font-size: 12px; font-weight: 700;
    background: var(--accent-soft); color: var(--accent);
    padding: 3px 9px; border-radius: 6px; border: 1px solid #fecaca;
  }}
  h3 {{
    margin: 24px 0 10px; font-size: 17.5px; color: #1e293b;
  }}
  p {{ margin: 0 0 12px; }}
  ul, ol {{ margin: 0 0 14px; padding-left: 22px; }}
  li {{ margin-bottom: 6px; }}

  /* Callouts */
  .callout {{
    padding: 15px 18px; border-radius: 10px; margin: 16px 0;
    border-left: 4px solid var(--blue); background: var(--blue-soft);
  }}
  .callout.red {{ border-color: var(--accent); background: var(--accent-soft); }}
  .callout.teal {{ border-color: var(--teal); background: var(--teal-soft); }}
  .callout.amber {{ border-color: var(--amber); background: var(--amber-soft); }}
  .callout.purple {{ border-color: var(--purple); background: var(--purple-soft); }}
  .callout-title {{
    font-weight: 700; margin-bottom: 5px; font-size: 14.5px;
  }}

  /* Grids */
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; margin: 16px 0; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin: 16px 0; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 16px 0; }}
  .card {{
    background: var(--surface-2); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px 18px;
  }}
  .card h4 {{ margin: 0 0 8px; font-size: 15px; color: var(--ink); }}
  .card p {{ margin: 0; font-size: 14px; color: var(--muted); }}

  /* KPI cards */
  .kpi {{
    background: var(--surface); border: 1px solid var(--border);
    border-top: 4px solid var(--accent); border-radius: 10px;
    padding: 16px 16px 14px; text-align: left;
  }}
  .kpi.blue {{ border-top-color: var(--blue); }}
  .kpi.teal {{ border-top-color: var(--teal); }}
  .kpi.amber {{ border-top-color: var(--amber); }}
  .kpi-label {{ font-size: 12.5px; color: var(--muted); font-weight: 600; }}
  .kpi-val {{ font-size: 26px; font-weight: 800; color: var(--ink); margin: 4px 0; }}
  .kpi-sub {{ font-size: 12.5px; color: var(--muted); }}

  /* Math & code inline */
  code {{
    background: #eef2ff; color: #312e81; padding: 1.5px 6px;
    border-radius: 5px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.9em;
  }}
  .formula {{
    background: #f8fafc; border: 1px solid var(--border);
    border-radius: 8px; padding: 12px 18px; margin: 12px 0;
    font-family: "Times New Roman", Georgia, serif; font-size: 16.5px;
    text-align: center; overflow-x: auto; color: #0f172a;
  }}
  .formula .sub {{ font-size: 0.72em; vertical-align: sub; }}
  .formula .sup {{ font-size: 0.72em; vertical-align: super; }}

  /* Pipeline step cards */
  .step-card {{
    display: grid; grid-template-columns: 52px 1fr; gap: 14px;
    border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px; margin-bottom: 14px; background: #ffffff;
  }}
  .step-num {{
    width: 44px; height: 44px; border-radius: 10px;
    background: var(--accent); color: #fff; font-weight: 800;
    font-size: 18px; display: flex; align-items: center; justify-content: center;
  }}
  .step-body h4 {{ margin: 0 0 6px; font-size: 16px; }}
  .step-cols {{
    display: grid; grid-template-columns: 1.15fr 1fr; gap: 14px; margin-top: 8px;
  }}
  .step-box {{
    background: var(--surface-2); border-radius: 8px; padding: 10px 13px;
    font-size: 13.8px;
  }}
  .step-box strong {{ display: block; font-size: 12.5px; color: var(--blue); margin-bottom: 4px; }}

  /* Figures & Lightbox */
  figure {{
    margin: 20px 0; padding: 14px; background: #ffffff;
    border: 1px solid var(--border); border-radius: 10px; text-align: center;
  }}
  figure img {{
    max-width: 100%; height: auto; border-radius: 6px; cursor: zoom-in;
    transition: transform 0.15s;
  }}
  figure img:hover {{ opacity: 0.96; }}
  figcaption {{
    margin-top: 10px; font-size: 13.5px; color: var(--muted); text-align: left;
    line-height: 1.6;
  }}
  #lightbox {{
    display: none; position: fixed; inset: 0; background: rgba(15, 23, 42, 0.88);
    z-index: 10000; align-items: center; justify-content: center; padding: 24px;
    cursor: zoom-out;
  }}
  #lightbox img {{
    max-width: 96vw; max-height: 92vh; border-radius: 8px;
    box-shadow: 0 20px 50px rgba(0,0,0,0.5); background: #fff;
  }}

  /* Interactive Toy Simulator */
  .widget {{
    background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
    border: 1.5px solid #cbd5e1; border-radius: 12px; padding: 20px 22px; margin: 18px 0;
  }}
  .widget-head {{
    font-weight: 700; font-size: 15.5px; margin-bottom: 10px; color: var(--ink);
  }}
  .slider-row {{
    display: flex; flex-wrap: wrap; gap: 20px; align-items: center; margin-bottom: 14px;
  }}
  .slider-item {{ flex: 1; min-width: 210px; }}
  .slider-item label {{ display: block; font-size: 13.5px; font-weight: 600; margin-bottom: 4px; }}
  .slider-item input[type=range] {{ width: 100%; accent-color: var(--accent); }}
  .bar-demo {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 12px;
  }}
  .bar-panel {{
    background: var(--surface-2); border-radius: 10px; padding: 14px 16px;
  }}
  .bar-panel h5 {{ margin: 0 0 10px; font-size: 14px; }}
  .bar-track {{
    background: #e2e8f0; border-radius: 6px; height: 22px; overflow: hidden; margin: 6px 0 10px;
  }}
  .bar-fill {{
    height: 100%; border-radius: 6px; transition: width 0.15s;
    display: flex; align-items: center; justify-content: flex-end;
    padding-right: 8px; color: #fff; font-size: 12px; font-weight: 700;
  }}

  /* Interactive Tables */
  .controls {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    margin: 14px 0;
  }}
  .tab-btn {{
    padding: 6px 13px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--surface-2); color: var(--ink); cursor: pointer;
    font-size: 13px; font-weight: 600; transition: all 0.15s;
  }}
  .tab-btn.active {{ background: var(--ink); color: #fff; border-color: var(--ink); }}
  .tab-btn.metric.active {{ background: var(--blue); border-color: var(--blue); }}
  .search-box {{
    margin-left: auto; padding: 6px 12px; border: 1px solid var(--border);
    border-radius: 8px; font-size: 13.5px; min-width: 190px;
  }}
  .table-wrap {{
    overflow-x: auto; border: 1px solid var(--border); border-radius: 10px;
    max-height: 540px; overflow-y: auto;
  }}
  table {{
    width: 100%; border-collapse: collapse; font-size: 13.3px;
  }}
  th, td {{
    padding: 9px 11px; border-bottom: 1px solid var(--border); text-align: right;
    white-space: nowrap;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  thead th {{
    position: sticky; top: 0; background: #0f172a; color: #f8fafc;
    font-weight: 600; cursor: pointer; user-select: none; z-index: 2;
  }}
  tbody tr:nth-child(even) {{ background: #f8fafc; }}
  tbody tr:hover {{ background: #eff6ff; }}
  .win-cell {{ font-weight: 700; color: var(--accent); }}
  .pos-delta {{ color: #15803d; font-weight: 700; }}
  .neg-delta {{ color: #b91c1c; font-weight: 600; }}
  .badge-sig {{
    display: inline-block; font-size: 11px; padding: 1px 6px; border-radius: 999px;
    font-weight: 700;
  }}
  .sig-hi {{ background: #dcfce7; color: #166534; }}
  .sig-md {{ background: #fef9c3; color: #854d0e; }}
  .sig-ns {{ background: #f1f5f9; color: #64748b; }}

  /* SVG wrapper */
  .svg-wrap {{
    margin: 18px 0; padding: 14px; background: #ffffff;
    border: 1px solid var(--border); border-radius: 10px; overflow-x: auto;
    text-align: center;
  }}

  /* Glossary */
  .gloss-grid {{
    display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px;
  }}
  .gloss-item {{
    background: var(--surface-2); border-radius: 8px; padding: 12px 14px;
    border-left: 3px solid var(--teal);
  }}
  .gloss-term {{ font-weight: 700; font-size: 14.5px; color: var(--ink); margin-bottom: 4px; }}
  .gloss-def {{ font-size: 13.5px; color: var(--muted); margin: 0; }}

  @media (max-width: 980px) {{
    aside.sidebar {{ display: none; }}
    main.content {{ padding: 20px 16px 60px; }}
    .grid-2, .grid-3, .grid-4, .step-cols, .bar-demo, .gloss-grid {{ grid-template-columns: 1fr; }}
  }}
  @media print {{
    aside.sidebar, #progress-bar, .controls, .widget {{ display: none !important; }}
    main.content {{ padding: 0; }}
    section {{ box-shadow: none; break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div id="progress-bar"></div>
<div id="lightbox" onclick="this.style.display='none'"><img id="lightbox-img" src="" alt="放大预览" /></div>

<div class="layout">
  <aside class="sidebar">
    <div class="brand">🧠 神经模块识别指南</div>
    <div class="brand-sub">零神经科学基础友好 · 完全离线版<br/>FRID → CDG-VAR2 → SW-DGM</div>
    <div class="toc-group">入门与背景</div>
    <a href="#ch0" class="active">0. 三分钟零基础速通</a>
    <a href="#ch1">1. 之前的方法怎么做？</a>
    <div class="toc-group">诊断与创新</div>
    <a href="#ch2">2. 我们发现的 4 大病根</a>
    <a href="#ch3">3. 我们的方案：SW-DGM</a>
    <div class="toc-group">验证与工程加速</div>
    <a href="#ch4">4. 全跨模型与 N≈5000 实验</a>
    <a href="#ch5">5. 高速扩展版 (N=10k–30k)</a>
    <a href="#ch6">6. 诚实的局限与下一步</a>
    <a href="#appendix">附录：术语速查表</a>
    <div class="sidebar-footer">
      <div>冻结算法哈希：<code>{sha_short}</code></div>
      <div>高速版：<code>sw_dgm_scalable.py</code></div>
      <div>测试集：独立种子 <code>931001–931010</code></div>
      <button class="btn-print" onclick="window.print()">🖨️ 打印 / 导出 PDF</button>
    </div>
  </aside>

  <main class="content">
    <!-- HERO -->
    <div class="hero">
      <div class="hero-badge">离线交互式研究解读包 · 零生物/神经科学门槛 · 含高速版 N=30k 压测</div>
      <h1>在强串扰下从神经群体活动中找回功能模块</h1>
      <p>
        这份离线文档从零讲清四个核心问题：<strong>① 这个项目到底在解决什么问题？</strong>
        <strong>② 之前的 FRID、CDG-VAR2 和 Task B 方法是怎么做的、为什么在脉冲和钙成像上卡壳？</strong>
        <strong>③ 我们如何诊断出 4 大根因，设计出跨模型统一的 SW-DGM 算法并在 51 组独立测试中显著领先？</strong>
        <strong>④ 如何进一步打造高速扩展版 <code>SW-DGM-Scalable</code>，在保持全量 51 条件精度完全等价（<code>r=0.9998</code>）的同时提速 23–30×、成功压测至真实脑尺度 <code>N=30,000, T=30,000</code>？</strong>
      </p>
      <div class="hero-meta">
        <span>✅ 完全离线自包含（无需联网）</span>
        <span>🧪 51 组跨模型 × 10 种子（含高速版等价确证）</span>
        <span>⚡ N≈5000 单网 2.5–3.3s（23–30× 提速）</span>
        <span>🚀 N=30,000, T=30,000 单卡 4090 &lt; 60s</span>
      </div>
    </div>

    <!-- CHAPTER 0 -->
    <section id="ch0">
      <h2><span class="ch-tag">第 0 章</span> 零基础速通：这个项目到底在干啥？</h2>
      <p>
        完全不需要懂生物或神经科学，我们用一个<strong>“大公司微信群”</strong>的类比，3 分钟就能把整个课题的本质看透：
      </p>

      <div class="callout teal">
        <div class="callout-title">💡 一句话生活类比（读懂这个就读懂了一半）</div>
        想象一家公司有 <strong>200（或 5000）名员工</strong>，他们原本分成 <strong>5 个功能部门（功能模块 / Functional Microcircuits）</strong>：比如研发、市场、财务、运维、设计。
        同一部门的人平时频繁发消息沟通，跨部门之间偶尔也会发消息<strong>（串扰 / Crosstalk）</strong>。<br/>
        现在把所有人的工牌和聊天记录收走，<strong>只给你一张“每个人每毫秒发言活跃度的时间表”</strong>（一个 <code>N × T</code> 的数字矩阵 <code>X</code>），以及部门总数 <code>K = 5</code>。
        <strong>你的任务是：仅凭这张活动记录表，把混在一起的员工重新准确分回他们原本所属的 5 个部门！</strong>
      </div>

      <h3>0.1 五个必须知道的基础概念（附生活翻译）</h3>
      <div class="grid-2">
        <div class="card">
          <h4>1. 神经元（Neuron）与连接矩阵 <code>W</code></h4>
          <p>每个神经元就是一个“员工”。如果神经元 <code>j</code> 给神经元 <code>i</code> 发信号，就记连接权重 <code>W[i, j] ≠ 0</code>。<strong>注意：算法运行时绝对不能偷看 <code>W</code> 或真实部门标签</strong>，<code>W</code> 只用来生成仿真数据和最后对答案打分。</p>
        </div>
        <div class="card">
          <h4>2. 模块内连接 vs 跨模块串扰（<code>P</code> / <code>r</code>）</h4>
          <p>同一模块内的连接更密集，模块之间的连接更稀疏。串扰参数 <code>P</code>（率网络跨模块连接概率）或 <code>r</code>（脉冲网络跨模块与模块内连接密度之比，<code>p_out = 0.2 × r</code>）越大，不同部门的信号混得越厉害，分群就越难。</p>
        </div>
        <div class="card">
          <h4>3. 兴奋性（E）vs 抑制性（I）与 Dale 律</h4>
          <p>真实大脑遵循 <strong>Dale 律</strong>：一个神经元天生只有一种“性格”。约 <strong>80% 是兴奋性（E）</strong>，发出的信号都是正向激励（权重 <code>+1×</code>）；约 <strong>20% 是抑制性（I）</strong>，发出的信号都是负向刹车，且在仿真中威力大 <strong>4 倍（权重 <code>−4×</code>）</strong>！记住这个 <code>−4×</code>，它是后面最关键的伏笔。</p>
        </div>
        <div class="card">
          <h4>4. 怎么衡量算法猜得准不准？</h4>
          <p>主要看四个指标：<strong>Accuracy</strong>（最优对齐后分对的神经元比例，5 模块瞎猜约 25%–27%）；<strong>NMI</strong>（归一化互信息，0=瞎猜，1=完美还原）；<strong>ARI</strong>（扣除随机运气后的一致性，0=瞎猜，1=满分）；<strong>Coverage</strong>（覆盖率：是否把难分的神经元直接“弃权”不算）。</p>
        </div>
      </div>

      <!-- Inline SVG: Problem formulation -->
      <div class="svg-wrap">
        <svg viewBox="0 0 880 230" width="840" style="max-width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
            </marker>
          </defs>
          <!-- Box 1: Ground truth network -->
          <rect x="10" y="18" width="215" height="190" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
          <text x="117" y="42" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">隐藏的真实神经网络（黑盒）</text>
          <circle cx="62" cy="95" r="26" fill="#dbeafe" stroke="#2563eb" stroke-width="2"/>
          <text x="62" y="99" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e40af">模块 1</text>
          <circle cx="168" cy="95" r="26" fill="#dcfce7" stroke="#16a34a" stroke-width="2"/>
          <text x="168" y="99" text-anchor="middle" font-size="11.5" font-weight="700" fill="#166534">模块 2</text>
          <circle cx="115" cy="162" r="26" fill="#fef3c7" stroke="#d97706" stroke-width="2"/>
          <text x="115" y="166" text-anchor="middle" font-size="11.5" font-weight="700" fill="#92400e">模块 3..5</text>
          <line x1="88" y1="95" x2="140" y2="95" stroke="#dc2626" stroke-width="2" stroke-dasharray="4 3"/>
          <line x1="78" y1="117" x2="100" y2="140" stroke="#dc2626" stroke-width="2" stroke-dasharray="4 3"/>
          <line x1="152" y1="117" x2="130" y2="140" stroke="#dc2626" stroke-width="2" stroke-dasharray="4 3"/>
          <text x="117" y="200" text-anchor="middle" font-size="11" fill="#b91c1c" font-weight="600">红虚线 = 跨模块强串扰 (P / r)</text>

          <line x1="230" y1="112" x2="275" y2="112" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>
          <text x="252" y="102" text-anchor="middle" font-size="11" fill="#475569">仿真观测</text>

          <!-- Box 2: Observed Matrix X -->
          <rect x="282" y="32" width="195" height="162" rx="12" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>
          <text x="379" y="56" text-anchor="middle" font-size="13" font-weight="700" fill="#1e3a8a">唯一允许的输入：X (N × T)</text>
          <path d="M 300 84 Q 315 68, 330 84 T 360 84 T 390 80 T 420 88 T 458 82" fill="none" stroke="#2563eb" stroke-width="1.8"/>
          <path d="M 300 112 L 320 112 L 323 96 L 326 116 L 365 112 L 368 95 L 371 116 L 430 112 L 433 96 L 458 112" fill="none" stroke="#7c3aed" stroke-width="1.8"/>
          <path d="M 300 144 L 322 126 Q 340 140, 365 144 L 372 124 Q 400 140, 430 146 L 458 134" fill="none" stroke="#d97706" stroke-width="1.8"/>
          <text x="379" y="168" text-anchor="middle" font-size="11" fill="#475569">节点顺序已打乱 · 仅给活动波形 + K=5</text>
          <text x="379" y="184" text-anchor="middle" font-size="11" fill="#dc2626" font-weight="600">严禁输入 W / 真值标签 / 细胞类型</text>

          <line x1="482" y1="112" x2="527" y2="112" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>

          <!-- Box 3: Unsupervised Algorithm -->
          <rect x="534" y="48" width="142" height="130" rx="12" fill="#fef2f2" stroke="#b91c1c" stroke-width="2"/>
          <text x="605" y="96" text-anchor="middle" font-size="14" font-weight="800" fill="#991b1b">无监督算法</text>
          <text x="605" y="118" text-anchor="middle" font-size="11.5" fill="#7f1d1d">FRID / CDG-VAR2</text>
          <text x="605" y="136" text-anchor="middle" font-size="11.5" font-weight="700" fill="#b91c1c">→ SW-DGM (Ours)</text>
          <text x="605" y="158" text-anchor="middle" font-size="10.5" fill="#64748b">推断交互图 + 聚类</text>

          <line x1="680" y1="112" x2="722" y2="112" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>

          <!-- Box 4: Output -->
          <rect x="728" y="42" width="142" height="142" rx="12" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.8"/>
          <text x="799" y="68" text-anchor="middle" font-size="13" font-weight="700" fill="#115e59">预测模块标签</text>
          <text x="799" y="96" text-anchor="middle" font-size="12" fill="#0f172a">Neuron 1 → 模块 A</text>
          <text x="799" y="116" text-anchor="middle" font-size="12" fill="#0f172a">Neuron 2 → 模块 C</text>
          <text x="799" y="136" text-anchor="middle" font-size="12" fill="#0f172a">...</text>
          <text x="799" y="164" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e">离线与真值对答案</text>
          <text x="799" y="178" text-anchor="middle" font-size="10.5" fill="#475569">算 Acc / NMI / ARI</text>
        </svg>
      </div>

      <h3>0.2 为什么会有“率模型、6 类脉冲模型、3 种观测”这么多仿真？</h3>
      <p>
        因为我们最终希望算法能用在真实动物的大脑实验数据上，所以不能只在最简单的玩具模型上跑通。项目里一共有两大类仿真网络和三种观测方式（看下面真实模拟的波形图 <strong>图 0</strong>，一眼就能分清）：
      </p>
      <ul>
        <li><strong>连续率网络（Rate model，图 0A）</strong>：最简化的数学抽象。每个神经元的活跃度是一条平滑起伏的连续曲线（经过 <code>tanh / softsign / erf / clipped-linear</code> 等有界非线性函数，每 <code>100 ms</code> 记一个点）。没有“脉冲”概念，信号信噪比高。</li>
        <li><strong>脉冲神经网络（Spiking model，6 种经典细胞模型：<code>LIF / EIF / AdEx / Izhikevich / QIF / HH</code>）</strong>：更贴近真实生物神经元——细胞膜就像一个会漏水的蓄水池，电流积攒到阈值时瞬间“啪”地放出一记电脉冲（Spike），然后迅速复位进入不应期。6 种模型只是对“漏水、触发、适应、离子通道”细节刻画程度不同。</li>
        <li><strong>同一群脉冲神经元的三种“拍摄设备”（观测模态）</strong>：
          <ol>
            <li><strong>膜电位（Voltage，图 0B，1 ms/帧）</strong>：像拿微电极扎进细胞测电压，时间极细，但 <strong>98% 的时间只是微弱的阈下底噪起伏</strong>，只有 1%–2% 的瞬间出现剧烈的尖峰/复位跳变。</li>
            <li><strong>脉冲计数（Spikes，5 ms/帧）</strong>：只数每 5 ms 窗口内放了几个脉冲，绝大多数格子里是 <code>0</code>（非常稀疏的离散整数）。</li>
            <li><strong>钙成像代理（Calcium proxy，图 0C，20 ms/帧）</strong>：现实中活体大脑最常用光学显微镜拍“钙荧光”——每放一个脉冲，荧光亮一下后像烟花余晖一样拖尾衰减 <code>100 ms</code>（慢钙甚至 <code>500 ms</code>），再加上相机噪声、且每 <code>20 ms</code> 才拍一帧。相当于把原本清晰的高速信号做了<strong>“低通模糊 + 降帧 + 加噪”</strong>，难度最高！</li>
          </ol>
        </li>
      </ul>

      <figure>
        <img src="{img0}" alt="图0：神经信号模态与 Dale 律平方图失效机制" onclick="openLightbox(this.src)" />
        <figcaption>
          <strong>图 0（点击可放大）：零基础视觉直觉图。</strong>
          上排（A–C）直接取自本项目真实仿真：A 为平滑连续的率网络；B 为脉冲网络的 1 ms 膜电位（紫色）与稀疏发放事件（红点）；C 为同一神经元的 20 ms 钙荧光代理（拖尾模糊 + 采样噪声）。
          下排（D–F）揭示了本项目最惊人的诊断发现：D 为 Dale 律真实连接矩阵 <code>W</code>（淡红兴奋 <code>+1×</code>，深蓝抑制 <code>−4×</code>）；E 为原方法采用的平方亲和图 <code>W²</code>，深蓝抑制列被平方放大 <code>16×</code> 变成耀眼的“十字亮条”，把 80% 兴奋模块彻底淹没；F 证明即便拿无噪声真值 <code>W</code>，平方构图的理论 NMI 上限也直接从 <code>0.90–0.92</code> 坍塌到仅 <code>0.20</code>！
        </figcaption>
      </figure>
    </section>

    <!-- CHAPTER 1 -->
    <section id="ch1">
      <h2><span class="ch-tag">第 1 章</span> 之前的方法是怎么做的？为什么会卡壳？</h2>
      <p>在我们接手“跨模型算法优化”之前，项目已经历了三代方法的演进：</p>

      <div class="svg-wrap">
        <svg viewBox="0 0 880 185" width="840" style="max-width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg">
          <!-- Gen 1: FRID -->
          <rect x="8" y="14" width="268" height="156" rx="12" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.6"/>
          <rect x="8" y="14" width="268" height="32" rx="12" fill="#64748b"/>
          <text x="142" y="35" text-anchor="middle" font-size="13" font-weight="700" fill="#fff">第 1 代：FRID（原论文静态几何）</text>
          <text x="22" y="68" font-size="12" fill="#0f172a">• 把每个神经元的整段波形看作静态向量</text>
          <text x="22" y="88" font-size="12" fill="#0f172a">• 找 M 个代表轨迹做有界岭回归 + SVD</text>
          <text x="22" y="108" font-size="12" fill="#0f172a">• 本质只利用同时刻相关性（内积 X Xᵀ）</text>
          <text x="22" y="134" font-size="12" font-weight="700" fill="#b91c1c">✗ 致命伤：打乱时间顺序结果完全不变！</text>
          <text x="22" y="153" font-size="11.5" fill="#b91c1c">  高串扰 P=0.5 时 NMI 崩到 0.005</text>

          <!-- Gen 2: CDG-VAR2 -->
          <rect x="304" y="14" width="272" height="156" rx="12" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.6"/>
          <rect x="304" y="14" width="272" height="32" rx="12" fill="#1d4ed8"/>
          <text x="440" y="35" text-anchor="middle" font-size="13" font-weight="700" fill="#fff">第 2 代：CDG-VAR2（条件动力学图）</text>
          <text x="318" y="68" font-size="12" fill="#0f172a">• 用全群体过去两步预测下一步：VAR(2)</text>
          <text x="318" y="88" font-size="12" fill="#0f172a">• 统一岭惩罚估计回归矩阵 B₁, B₂</text>
          <text x="318" y="108" font-size="12" fill="#0f172a">• 平方能量对称构图 G = ½∑(B² + Bᵀ²) + 谱聚类</text>
          <text x="318" y="134" font-size="12" font-weight="700" fill="#15803d">✓ 率网络大胜（P=0.5 NMI: 0.005 → 0.845）</text>
          <text x="318" y="153" font-size="11.5" font-weight="700" fill="#b91c1c">✗ 脉冲/钙模型骤降至 0.03–0.10</text>

          <!-- Gen 3: Task B -->
          <rect x="604" y="14" width="268" height="156" rx="12" fill="#fffbeb" stroke="#d97706" stroke-width="1.6"/>
          <rect x="604" y="14" width="268" height="32" rx="12" fill="#b45309"/>
          <text x="738" y="35" text-anchor="middle" font-size="13" font-weight="700" fill="#fff">第 3 代：Task B 动力学变体尝试</text>
          <text x="618" y="68" font-size="12" fill="#0f172a">• 高阶 VAR(1/2/3/5/10)、Linear-Auto</text>
          <text x="618" y="88" font-size="12" fill="#0f172a">• Q4/L20 正交基、tanh 非线性导数、Poisson</text>
          <text x="618" y="108" font-size="12" fill="#0f172a">• 仍沿用“统一岭回归 + 平方能量构图”</text>
          <text x="618" y="134" font-size="12" font-weight="700" fill="#92400e">△ 仅有微弱条件增益，无普遍跨模型突破</text>
          <text x="618" y="153" font-size="11.5" fill="#b91c1c">✗ 预测变准 ≠ 聚类变好，部分弃权 ~16%</text>
        </svg>
      </div>

      <h3>1.1 详细拆解三代前人方法</h3>
      <ol>
        <li><strong>FRID（原论文方法）</strong>：把 <code>X</code> 的每一行做 L2 归一化，用 <code>litekmeans</code> 选出 <code>M</code> 个锚点轨迹（anchors），解有界岭回归 <code>min ||Xᵀ − Hᵀ Z||² + α||Z||²</code>（<code>−1 ≤ Z ≤ 1</code>），取 <code>|Z|ᵀ</code> 的左奇异向量再聚类。<strong>核心缺陷</strong>：如果把整段记录的时间列随机打乱，神经元之间的内积 <code>X Xᵀ</code> 丝毫不变，FRID 的聚类结果纹丝不动——说明它完全没有利用“上一毫秒谁影响了下一毫秒”的时间演化信息。当串扰 <code>P</code> 变大时，整个网络同步混合，静态相关性完全糊成一团。</li>
        <li><strong>CDG-VAR2（前一阶段重大突破）</strong>：改为拟合全群体二阶向量自回归模型 <code>x(t+1) = B₁ x(t) + B₂ x(t−1) + b + ε(t)</code>。为什么用 2 阶？因为在理想线性系统加 <code>AR(1)</code> 有色噪声下，消去有色噪声后系统恰好严格等价于 <code>VAR(2)</code>。之后用平方能量构图 <code>G_ij = ½ ∑(B²_l,ij + B²_l,ji)</code> 并做归一化谱聚类。在原连续率网络（<code>T=6000, P=0.5</code>）上，它把 NMI 从 FRID 的 <code>0.005</code> 一举拉到 <code>0.845</code>。</li>
        <li><strong>Task A 暴露瓶颈 &amp; Task B 遇阻</strong>：项目组随后做了严格的跨模型压力测试（Task A），发现迁移到 6 类脉冲网络和钙信号后，CDG-VAR2 的绝对 NMI 暴跌到 <code>0.03–0.10</code>，在 <code>EIF/QIF</code> 及多组钙信号上甚至不如 FRID。团队接着在 Task B 尝试了加高阶 <code>VAR(10)</code>、用 4 个正交指数基覆盖 20 步历史（<code>Q4/L20 basis</code>）、加入非线性特征、用 <code>Poisson</code> 拟合脉冲计数——但结果依然不理想：高阶 <code>VAR(10)</code> 因参数爆炸反而变差，<code>basis</code> 相对公平校准的 <code>VAR(2)</code> 并无显著独立提升（95% 区间跨零），且 <code>LIF/spikes</code> 上因图出现零度孤立点导致 <code>13%–17%</code> 神经元被弃权。</li>
      </ol>

      <div class="callout amber">
        <div class="callout-title">🎯 负责人交接给我们的核心问题</div>
        <strong>“不要去修改现有仿真器的参数来迎合算法，而要在现有仿真模型上真正优化算法本身，争取在连续率网络、各类脉冲网络和钙成像观测上都能取得较好效果。”</strong>
      </div>
    </section>

    <!-- CHAPTER 2 -->
    <section id="ch2">
      <h2><span class="ch-tag">第 2 章</span> 我们是怎么找到真正病根的？（4 大 X-Ray 诊断发现）</h2>
      <p>
        我们没有盲目堆砌复杂神经网络或调参，而是先在<strong>独立开发集（DEV 种子 <code>910001–910005</code>）</strong>上做“X 光透视”——直接检查算法在每一步究竟把模块信息丢在了哪里。这一查，挖出了 4 个决定性的真相：
      </p>

      <div class="grid-2">
        <div class="card" style="border-left:4px solid #b91c1c;">
          <h4>病根 ①：平方构图 <code>B²</code> 亲手摧毁了脉冲网络上限！</h4>
          <p>
            我们直接把<strong>完全无噪声的真实突触矩阵 <code>W_true</code></strong> 送进谱聚类（见图 0F）：
            <br/>• 用 <code>W²</code>（CDG 与 Task B 全部变体的做法）：理论上限 NMI 竟只有 <strong><code>0.195</code></strong>！
            <br/>• 改用 <code>|W|</code>：升至 <strong><code>0.677</code></strong>；
            <br/>• 改用列归一化 <code>|W|</code> 或二值 <code>|W|&gt;0</code>：飙升至 <strong><code>0.896 – 0.916</code></strong>！
            <br/><strong>数学真相</strong>：每模块 40 个神经元中只有 8 个抑制性神经元，平均每个神经元只收到 <code>1.6</code> 条模块内抑制边（20% 概率竟一条都没有！），却有 <code>12.8</code> 条模块内兴奋边。平方把 <code>−4×</code> 抑制边放大 <code>16×</code>，等于把信息量最丰富的 80% 兴奋边扔掉、强行只靠充满泊松抽样噪声的 1.6 条抑制边分群！
          </p>
        </div>

        <div class="card" style="border-left:4px solid #1d4ed8;">
          <h4>病根 ②：统一岭回归让“自身惯性”与“跨神经元耦合”打架</h4>
          <p>
            在率网络中，神经元前后两步自身相关高达 <code>ac1 = 0.966</code>；慢钙信号也有 <code>ac1 = 0.852</code>。原方法把自回归项 <code>B_ii</code> 和跨神经元项 <code>B_ij</code> 绑在一起用同一个 <code>α</code> 惩罚。
            <br/>当我们仅仅把第一步改成<strong>“先逐神经元做自身 AR 白化（去除自身惯性），再对跨神经元创新做条件回归”</strong>，在 <code>rate_tanh_p05 (T=2000)</code> 上，NMI 立刻从 <code>0.183</code> 翻倍暴涨到 <code>0.450</code>（长记录从 <code>0.253 → 0.569</code>），再配合有向去偏置分群直接飙到 <strong><code>0.93+</code></strong>！
          </p>
        </div>

        <div class="card" style="border-left:4px solid #6d28d9;">
          <h4>病根 ③：电压的信号藏在重尾尖峰里，钙的信号折叠在 <code>lag=0</code> 里</h4>
          <p>
            • <strong>1 ms 电压</strong>：神经元平时阈下晃动根本不发突触电流，只有极罕见的尖峰/复位跳变（峰度 <code>kurt = 8.5–86.8</code>）才驱动下游 <code>5–10 ms</code> 的突触电流。用重尾事件做指数滤波预测后，估计矩阵与真值 <code>W</code> 的相关性在 <code>AdEx_16s/voltage</code> 上高达抑制列 <strong><code>r_I = 0.907</code></strong>、兴奋列 <strong><code>r_E = 0.379</code></strong>（是原 <code>VAR(2)</code> 的 2.4 倍）！<br/>
            • <strong>20 ms 钙信号</strong>：突触传导只需 <code>1–15 ms</code>，在 <code>20 ms</code> 一帧的慢采样下，上下游发放被压进<strong>同一帧（<code>lag=0</code>）</strong>。只看跨帧 <code>lag≥1</code> 等于主动丢掉主信号！
          </p>
        </div>

        <div class="card" style="border-left:4px solid #0f766e;">
          <h4>病根 ④：88% 零边底噪 + 无约束块模型误分“E vs I”</h4>
          <p>
            脉冲网络是极稀疏的（<code>p_in=0.20, p_out=0.06</code>，全图 <strong>88% 的神经元对根本没有直接连接</strong>），但普通回归给这 88% 的零边全都留下了正的估计噪声。而且在 Dale 律网络里，普通无约束块模型会发现“把 40 个强抑制细胞和 160 个兴奋细胞拆成两群”似然更高，导致 NMI 暴跌到 <code>0.014</code>——必须显式引入<strong>同配约束（θ<sub>in</sub> &gt; θ<sub>out</sub>）</strong>的有向度校正模型！
          </p>
        </div>
      </div>

      <!-- Interactive Toy Widget -->
      <div class="widget">
        <div class="widget-head">🎛️ 交互小实验：亲眼看看为什么 <code>B²</code> 会淹没兴奋连接，而 SW-DGM 有界映射能把它救回来！</div>
        <p style="font-size:13.5px;color:#475569;margin-bottom:12px;">
          假设你从数据中估计出了检验统计量 <code>|Z|</code>：无连接噪声对约为 <code>|Z|=0.7</code>，真实兴奋边约为 <code>|Z|=2.8</code>，而强抑制边因权重强 <code>R</code> 倍达到 <code>|Z| = 2.8 × R</code>。拖动滑块观察两种构图方式下<strong>“单条抑制边 vs 单条兴奋边”的权重比</strong>以及<strong>“噪声底占比”</strong>：
        </p>
        <div class="slider-row">
          <div class="slider-item">
            <label>抑制 / 兴奋强度倍率 R：<span id="val-ratio" style="color:#b91c1c;">4.0×</span>（仿真默认为 4×）</label>
            <input type="range" id="sl-ratio" min="1.0" max="6.0" step="0.2" value="4.0" oninput="updateToy()" />
          </div>
          <div class="slider-item">
            <label>稀疏去噪阈值 τ：<span id="val-tau" style="color:#1d4ed8;">1.3</span>（SW-DGM 随峰度自动设定）</label>
            <input type="range" id="sl-tau" min="0.0" max="2.2" step="0.1" value="1.3" oninput="updateToy()" />
          </div>
        </div>
        <div class="bar-demo">
          <div class="bar-panel">
            <h5 style="color:#b91c1c;">❌ 旧方法：平方构图 G = Z²</h5>
            <div style="font-size:12.5px;">单条强抑制边权重（霸占全图）：<strong id="sq-i">125.4</strong></div>
            <div class="bar-track"><div id="bar-sq-i" class="bar-fill" style="background:#b91c1c;width:100%;">100%</div></div>
            <div style="font-size:12.5px;">单条真兴奋边权重（被严重淹没）：<strong id="sq-e">7.8</strong></div>
            <div class="bar-track"><div id="bar-sq-e" class="bar-fill" style="background:#f59e0b;width:6%;">6%</div></div>
            <div style="font-size:12.5px;">单条纯噪声零边（88% 对子累加）：<strong id="sq-n">0.49</strong></div>
            <div class="bar-track"><div id="bar-sq-n" class="bar-fill" style="background:#64748b;width:2%;"></div></div>
            <div style="font-size:13px;margin-top:6px;">抑制/兴奋权重失衡比：<strong id="sq-imb" style="color:#b91c1c;">16.0×</strong></div>
          </div>
          <div class="bar-panel">
            <h5 style="color:#0f766e;">✅ 我们的方法：SW-DGM 有界映射 tanh(max(|Z|−τ, 0)/w)</h5>
            <div style="font-size:12.5px;">单条强抑制边权重（自然饱和在 1）：<strong id="sw-i">1.00</strong></div>
            <div class="bar-track"><div id="bar-sw-i" class="bar-fill" style="background:#0f766e;width:100%;">1.00</div></div>
            <div style="font-size:12.5px;">单条真兴奋边权重（充分保留！）：<strong id="sw-e">0.54</strong></div>
            <div class="bar-track"><div id="bar-sw-e" class="bar-fill" style="background:#2563eb;width:54%;">0.54</div></div>
            <div style="font-size:12.5px;">单条纯噪声零边（被阈值归零！）：<strong id="sw-n">0.00</strong></div>
            <div class="bar-track"><div id="bar-sw-n" class="bar-fill" style="background:#94a3b8;width:0%;">0</div></div>
            <div style="font-size:13px;margin-top:6px;">抑制/兴奋权重失衡比：<strong id="sw-imb" style="color:#0f766e;">1.8×（恢复平衡！）</strong></div>
          </div>
        </div>
      </div>
    </section>

    <!-- CHAPTER 3 -->
    <section id="ch3">
      <h2><span class="ch-tag">第 3 章</span> 我们的方案：SW-DGM 算法逐步拆解</h2>
      <p>
        针对上述 4 大病根，我们设计了统一的无监督算法 <strong>SW-DGM（Self-Whitened Directed Graphical Modularity）</strong>。核心原则是<strong>“物理驱动、全自动门控、零手工分模型判断”</strong>——不管丢给它的是率网络、膜电位、脉冲计数还是钙荧光，它都用同一套代码、自动根据数据本身的统计特征（自相关、峰度、跨通道尾部信噪比）走最合适的通道：
      </p>

      <!-- Architecture SVG -->
      <div class="svg-wrap">
        <svg viewBox="0 0 900 265" width="860" style="max-width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <marker id="arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
            </marker>
          </defs>
          <!-- Stage 1 -->
          <rect x="8" y="88" width="122" height="86" rx="10" fill="#eff6ff" stroke="#2563eb" stroke-width="1.8"/>
          <text x="69" y="114" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e3a8a">① 标准化 &amp;</text>
          <text x="69" y="133" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e3a8a">AR(p) 自白化</text>
          <text x="69" y="155" text-anchor="middle" font-size="10.5" fill="#475569">去除直流偏置与自身惯性</text>

          <line x1="130" y1="131" x2="162" y2="131" stroke="#334155" stroke-width="1.8" marker-end="url(#arr2)"/>
          <!-- Split into 3 channels -->
          <path d="M 162 131 L 178 131 M 178 46 L 178 216 M 178 46 L 198 46 M 178 131 L 198 131 M 178 216 L 198 216" fill="none" stroke="#334155" stroke-width="1.6"/>

          <!-- Channel A -->
          <rect x="200" y="14" width="190" height="64" rx="9" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.6"/>
          <text x="295" y="37" text-anchor="middle" font-size="12" font-weight="700" fill="#115e59">②a 主通道：多尺度因果回归</text>
          <text x="295" y="56" text-anchor="middle" font-size="10.5" fill="#475569">指数滤波 (τ=0, 2.5) + 分块CV + Wald Z</text>
          <text x="295" y="70" text-anchor="middle" font-size="10" fill="#0f766e">全模型常开（主力抓率网络与脉冲）</text>

          <!-- Channel B -->
          <rect x="200" y="99" width="190" height="64" rx="9" fill="#f5f3ff" stroke="#6d28d9" stroke-width="1.6"/>
          <text x="295" y="122" text-anchor="middle" font-size="12" font-weight="700" fill="#5b21b6">②b 门控通道：重尾尖峰预测</text>
          <text x="295" y="141" text-anchor="middle" font-size="10.5" fill="#475569">仅当 kurt &gt; 4.0 自动开启（正/负尾）</text>
          <text x="295" y="155" text-anchor="middle" font-size="10" fill="#6d28d9">专治 1ms 膜电位 98% 阈下底噪</text>

          <!-- Channel C -->
          <rect x="200" y="184" width="190" height="64" rx="9" fill="#fffbeb" stroke="#b45309" stroke-width="1.6"/>
          <text x="295" y="207" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">②c 门控通道：去共模 lag=0</text>
          <text x="295" y="226" text-anchor="middle" font-size="10.5" fill="#475569">仅当 kurt&lt;2.5 &amp; ac1&gt;0.1 自动开启</text>
          <text x="295" y="240" text-anchor="middle" font-size="10" fill="#b45309">专治 20ms 钙信号同帧折叠效应</text>

          <!-- Merge -->
          <path d="M 390 46 L 414 46 M 390 131 L 414 131 M 390 216 L 414 216 M 414 46 L 414 216 M 414 131 L 434 131" fill="none" stroke="#334155" stroke-width="1.6"/>

          <!-- Stage 3/4 -->
          <rect x="436" y="74" width="140" height="114" rx="10" fill="#fef2f2" stroke="#b91c1c" stroke-width="1.6"/>
          <text x="506" y="100" text-anchor="middle" font-size="12" font-weight="700" fill="#991b1b">③ 列符号加权 &amp;</text>
          <text x="506" y="118" text-anchor="middle" font-size="12" font-weight="700" fill="#991b1b">信噪比融合</text>
          <text x="506" y="142" text-anchor="middle" font-size="10.5" fill="#475569">MAD 校准 + Dale 单侧</text>
          <text x="506" y="158" text-anchor="middle" font-size="10.5" fill="#475569">按超额 98% 分位平方加权</text>
          <text x="506" y="176" text-anchor="middle" font-size="10.5" font-weight="700" fill="#b91c1c">→ 融合统计量 Z_fused</text>

          <line x1="576" y1="131" x2="600" y2="131" stroke="#334155" stroke-width="1.8" marker-end="url(#arr2)"/>

          <!-- Stage 5 -->
          <rect x="602" y="74" width="132" height="114" rx="10" fill="#f8fafc" stroke="#0f172a" stroke-width="1.6"/>
          <text x="668" y="100" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">④ 峰度自适应</text>
          <text x="668" y="118" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">有界构图</text>
          <text x="668" y="142" text-anchor="middle" font-size="10.5" fill="#475569">稠密率网络：τ≈0</text>
          <text x="668" y="158" text-anchor="middle" font-size="10.5" fill="#475569">稀疏脉冲：τ≈1.5 去底噪</text>
          <text x="668" y="176" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">A_dir ∈ [0, 1]（有向）</text>

          <line x1="734" y1="131" x2="758" y2="131" stroke="#334155" stroke-width="1.8" marker-end="url(#arr2)"/>

          <!-- Stage 6 -->
          <rect x="760" y="74" width="132" height="114" rx="10" fill="#0f172a" stroke="#0f172a" stroke-width="1.6"/>
          <text x="826" y="100" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">⑤ 同配有向</text>
          <text x="826" y="118" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">DC-SBM 聚类</text>
          <text x="826" y="142" text-anchor="middle" font-size="10.5" fill="#cbd5e1">抵消 E/I 出度差</text>
          <text x="826" y="158" text-anchor="middle" font-size="10.5" fill="#cbd5e1">约束 θ_in &gt; θ_out</text>
          <text x="826" y="176" text-anchor="middle" font-size="10.5" font-weight="700" fill="#fbbf24">→ 100% 覆盖分区</text>
        </svg>
      </div>

      <!-- 6 Step Cards -->
      <div class="step-card">
        <div class="step-num">1</div>
        <div class="step-body">
          <h4>逐神经元 Z-score 标准化 + 自身 <code>AR(p)</code> 白化</h4>
          <div class="step-cols">
            <div class="step-box">
              <strong>🗣️ 大白话怎么理解</strong>
              每个神经元说话都有自己的“惯性”（比如钙荧光拖尾、细胞膜慢慢回落）。先让每个神经元自己预测自己，把能用自己历史解释的部分扣掉，剩下的残差 <code>E</code> 就是“别人刚刚对它施加的新刺激（创新信号）”。同时静默神经元安全置零不崩溃。
            </div>
            <div class="step-box">
              <strong>📐 数学与实现细节</strong>
              逐行去均值并除以标准差（消除膜电位 <code>−65 mV</code> 偏置），再独立拟合极低惩罚（<code>λ=10⁻³</code>）的自身 <code>AR(p)</code>，阶数 <code>p = min(5, max(2, T//80))</code>（短钙 <code>T=200</code> 用 2 阶，长序列用 5 阶），残差标准化得到创新矩阵 <code>E</code>。
            </div>
          </div>
        </div>
      </div>

      <div class="step-card">
        <div class="step-num">2</div>
        <div class="step-body">
          <h4>多尺度因果滤波 + 分块时间交叉验证 + 解析 Wald <code>z</code>-统计量</h4>
          <div class="step-cols">
            <div class="step-box">
              <strong>🗣️ 大白话怎么理解</strong>
              不同模型的影响持续时间不同（率网络集中在 1 步，脉冲突触持续 3–8 步）。我们用快（滞后 1 步）+ 慢（指数衰减 τ=2.5）两个滤波基做条件回归，并用留出时间段自动选最佳正则强度 <code>α</code>。更关键的是：把回归系数除以它的估计标准误，变成“多少倍标准差（z 值）”，这样不同时间长度和噪音水平下都能公平比较。
            </div>
            <div class="step-box">
              <strong>📐 数学与实现细节</strong>
              用 70%/30% 带间隔（<code>gap=20</code>）的时间分块 CV 在候选 <code>α ∈ [0.03, 100]</code> 中无标签选参（彻底解决短钙 <code>f &gt; m</code> 时的 GCV 退化），再全段重拟合并计算精确岭回归方差解析式 <code>SE(B)</code>，得到 <code>Z = B / SE(B)</code>。大规模 <code>N &gt; 1500</code> 自动切换快速 Cholesky 路径。
            </div>
          </div>
        </div>
      </div>

      <div class="step-card">
        <div class="step-num">3</div>
        <div class="step-body">
          <h4>两个全自动“物理门控通道”：重尾尖峰预测（治电压）+ 去共模 <code>lag=0</code>（治钙成像）</h4>
          <div class="step-cols">
            <div class="step-box">
              <strong>🗣️ 大白话怎么理解</strong>
              • 如果算法检测到创新波形<strong>极度尖锐（峰度 &gt; 4）</strong>，就知道这是带离散脉冲跳变的信号（如 1 ms 膜电位），于是自动提取超出 <code>±2σ</code> 的正/负极端尖峰事件去预测下游，避开 98% 的阈下底噪；<br/>
              • 如果波形<strong>平滑且正自相关（<code>kurt &lt; 2.5, ac1 &gt; 0.1</code>）</strong>，说明经过了慢滤波/粗采样（如 20 ms 钙信号），就自动扣掉 1 维全脑平均起伏后计算瞬时相关 <code>C₀</code>，补回折叠进同一帧的突触联系。
            </div>
            <div class="step-box">
              <strong>📐 数学与实现细节</strong>
              全程无监督门控：在全部率网络上两个门控均为 <code>0%</code> 触发（零干扰）；在电压上重尾通道 <code>100%</code> 触发；在钙信号上 <code>lag=0</code> 通道按 <code>s_c0 &gt; 0.5 · s_causal</code> 精准触发，且只消耗 1 个自由度去全局共模（远比 <code>T=200</code> 上满秩偏相关求逆抗噪）。
            </div>
          </div>
        </div>
      </div>

      <div class="step-card">
        <div class="step-num">4</div>
        <div class="step-body">
          <h4>MAD 零分布校准 + 经验贝叶斯“列符号一致性”加权 + 信噪比融合</h4>
          <div class="step-cols">
            <div class="step-box">
              <strong>🗣️ 大白话怎么理解</strong>
              在 Dale 律脉冲网络里，同一个上游神经元发出的真连接要么全正（E）、要么全负（I）。如果发现某一列强信号几乎全在正侧，那它负侧冒出来的“大数值”八成是假阳性噪声，我们温和地把它压低；而率网络正负对称，这一步会自动退化为 <code>1.0</code> 不起副作用。最后按每个通道尾部超出随机噪声的信噪比平方加权融合成 <code>Z_fused</code>。
            </div>
            <div class="step-box">
              <strong>📐 数学与实现细节</strong>
              每通道先用非对角中位数与 MAD 校准至标准 <code>N(0,1)</code>；当 <code>N ≥ 80</code> 时，按 <code>|z|&gt;2</code> 正负质量比 <code>q_pos = (m₊ + 5)/(m₊ + m₋ + 10)</code> 温和衰减反号尾；按超额 98% 分位 <code>s_c = max(Q₀.₉₈(|z|) − 2.326, 0)</code> 的平方自动加权融合。
            </div>
          </div>
        </div>
      </div>

      <div class="step-card">
        <div class="step-num">5</div>
        <div class="step-body">
          <h4>峰度自适应的有界有向构图（一举解决“16× 抑制偏斜”与“88% 零边底噪”）</h4>
          <div class="step-cols">
            <div class="step-box">
              <strong>🗣️ 大白话怎么理解</strong>
              稠密率网络里几乎每对模块内神经元都有边（需要保留小数值，不能一刀切），而稀疏脉冲网络里 88% 是零边（必须砍掉底噪）且抑制边比兴奋边强 4 倍（必须封顶）。我们看 <code>Z_fused</code> 自己的峰度 <code>zk</code>：平缓就阈值 <code>τ≈0</code>，尖峰稀疏就自动抬高阈值到 <code>τ≈1.5</code>，并用 <code>tanh</code> 把所有强弱边都压进 <code>[0, 1]</code>。
            </div>
            <div class="step-box">
              <strong>📐 数学与实现细节</strong>
              <div class="formula" style="margin:4px 0;padding:6px 10px;font-size:14px;">
                τ = 1.5 · tanh(max(zk − 1.5, 0) / 5), &nbsp; A<span class="sub">ij</span> = tanh(max(Z<span class="sub">ij</span> − τ, 0) / (3.5 − τ/1.5))
              </div>
              完全闭式无迭代，保留有向矩阵 <code>A_dir</code>，供下一步有向度校正模型使用。
            </div>
          </div>
        </div>
      </div>

      <div class="step-card">
        <div class="step-num">6</div>
        <div class="step-body">
          <h4>同配（Assortative）有向度校正随机块模型 DC-SBM + Numba 精修</h4>
          <div class="step-cols">
            <div class="step-box">
              <strong>🗣️ 大白话怎么理解</strong>
              每个员工的“发消息总量 <code>d_out</code>”和“收消息总量 <code>d_in</code>”天然不一样（抑制细胞天生 <code>d_out</code> 大、高发放细胞 <code>d_in</code> 大）。直接比较“实际有向边 <code>A_ij</code> 是否显著超出按出度×入度随机配对的期望 <code>d_in[i]·d_out[j]/M</code>”，再强制要求“模块内密度高于模块间（同配约束）”，就能自动把部门精准拆出来，且不会把细胞按 E/I 类型错分！
            </div>
            <div class="step-box">
              <strong>📐 数学与实现细节</strong>
              节点先按置换不变签名排序（确保 <strong>100% 神经元置换等变性</strong>）；用有向模块度算子与归一化邻接谱嵌入多起点初始化，再以 Newman 植块 DC-SBM 分辨率 <code>γ = (θ_in − θ_out)/log(θ_in/θ_out)</code> 做 Numba 加速坐标上升，保证全节点 <code>coverage = 1.0</code>，且 <code>N &gt; 900</code> 使用无矩阵 <code>LinearOperator</code> 轻松扩展到 <code>N = 6000</code>。
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- CHAPTER 4 -->
    <section id="ch4">
      <h2><span class="ch-tag">第 4 章</span> 实验结果全览（零泄漏独立测试集确认）</h2>

      <div class="callout">
        <div class="callout-title">🔒 严格的科研防泄漏协议</div>
        所有方法设计与超参选择仅在 <strong>DEV（<code>910001–910005</code>）</strong> 与 <strong>VAL（<code>920001–920005</code>）</strong> 上完成。定型并冻结 <code>sw_dgm.py</code>（SHA-256: <code>{sha_short}</code>）且通过全部 5 项不变性单元测试后，才在从未触碰过的全新独立种子 <strong>TEST（<code>931001–931010</code>，每条件 <code>n=10</code> 网络）</strong> 和 <strong>大规模 <code>N≈5000</code>（<code>940001–940005</code>，每档 <code>n=5</code> 网络）</strong> 上一次性跑完确认，与 4 个标准基线（<code>FRID</code>、冻结 <code>CDG-VAR2</code>、校准 <code>VAR2-cal</code>、校准 <code>Q4/L20 Basis-cal</code>）严格配对比较。
      </div>

      <!-- KPI cards -->
      <div class="grid-4">
        <div class="kpi">
          <div class="kpi-label">率网络均值 NMI（7 条件）</div>
          <div class="kpi-val">0.8645</div>
          <div class="kpi-sub">CDG-VAR2: 0.4974 · Basis: 0.6220<br/>Accuracy 均值达 <strong>91.8%</strong></div>
        </div>
        <div class="kpi blue">
          <div class="kpi-label">N≈5000 高串扰 P=0.6 NMI</div>
          <div class="kpi-val">0.7332</div>
          <div class="kpi-sub">CDG-VAR2: 0.3441（翻倍+）<br/>P=0.5 达 <strong>0.9601</strong>，P=0.3 <strong>1.000</strong></div>
        </div>
        <div class="kpi teal">
          <div class="kpi-label">16s 脉冲与钙均值 NMI（6 条件）</div>
          <div class="kpi-val">0.1668</div>
          <div class="kpi-sub">CDG: 0.1004 · Basis: 0.0996<br/>AdEx spikes 达 <strong>0.3206</strong> (60.5%)</div>
        </div>
        <div class="kpi amber">
          <div class="kpi-label">41 项正对照总胜率 &amp; 负对照</div>
          <div class="kpi-val">39 / 41</div>
          <div class="kpi-sub">胜 CDG 39/41、胜 Basis 34/41<br/>9 项负对照 <strong>0.0270</strong>（零误报）</div>
        </div>
      </div>

      <h3>4.1 跨模型独立测试总览（图 1）与配对提升 / 组件消融（图 2）</h3>
      <figure>
        <img src="{img1}" alt="图1：跨模型独立测试集对比" onclick="openLightbox(this.src)" />
        <figcaption>
          <strong>图 1（点击放大）：冻结 SW-DGM 与 4 个标准基线在全新独立测试集（<code>931001–931010</code>，<code>n=10</code>/条件）上的 NMI 对比。</strong>
          A：高串扰率网络与多非线性替换，SW-DGM 在 <code>P=0.5</code>（<code>0.817</code> vs <code>0.157</code>）与 <code>P=0.6</code>（<code>0.322</code> vs <code>0.070</code>）大幅拉开差距；
          B：<code>LIF r=0.1</code> 与 16 秒长脉冲/钙记录，SW-DGM 在全部 8 项中明显领先（<code>AdEx_16s/spikes</code> 达 <code>0.321</code>，<code>LIF_16s/voltage</code> 达 <code>0.161</code>）；
          C：4 秒 6 类脉冲模型（<code>r=0.3</code>）三模态均值，<code>LIF / AdEx / Izh</code> 显著提升，<code>EIF / QIF</code> 仍接近机会水平；
          D：多类钙成像代理（含慢钙 <code>τ=500 ms</code>）稳定领先，同时在右侧两组负对照（<code>P=1</code> 等大、<code>r=1</code> 无模块）上严格保持机会水平（<code>≈0.027</code>）。
        </figcaption>
      </figure>

      <figure>
        <img src="{img2}" alt="图2：配对ΔNMI森林图与VAL组件消融" onclick="openLightbox(this.src)" />
        <figcaption>
          <strong>图 2（点击放大）：左图（A）</strong>为独立测试集上 SW-DGM 减去 <code>CDG-VAR2</code>（红）和 <code>Basis-cal</code>（蓝）的逐网络配对差 <code>ΔNMI</code> 及 95% bootstrap 置信区间（绝大多数位于零线右侧）。
          <strong>右图（B）</strong>为独立验证集 VAL（<code>920001–920005</code>）上的 5 项逐一移除消融结果：去掉任何一个模块都会导致对应物理场景明显掉分——自白化同时拉升率网络（<code>+0.058</code>）与脉冲/慢钙；同配 DC-SBM EM 强力支撑高串扰率网络（<code>+0.058</code>）；列符号加权专攻脉冲（<code>+0.022</code>）；去共模 <code>lag=0</code> 专攻钙信号（<code>+0.015</code>）；重尾尖峰通道专攻 1 ms 膜电位（<code>+0.020</code>）。
        </figcaption>
      </figure>

      <h3>4.2 大规模 <code>N ≈ 5000, T = 6000</code> 率网络扩展测试（图 3）</h3>
      <p>
        为验证新方法能直接支撑原论文的 5000 神经元主尺度，我们在全新种子 <code>940001–940005</code>（实际网络规模 <code>N = 4206–6284</code>）上对比了出版设置 <code>FRID (M=1000)</code>、冻结 <code>CDG-VAR2</code> 与 <code>SW-DGM</code>。结果显示 SW-DGM 在高串扰 <code>P=0.6</code> 下把 NMI 翻了一倍多（<code>0.344 → 0.733</code>，Accuracy 从 <code>63.4% → 89.1%</code>），且单网仅需约 60–75 秒纯 CPU 时间：
      </p>
      <figure>
        <img src="{img3}" alt="图3：N≈5000 大规模率网络P扫描" onclick="openLightbox(this.src)" />
        <figcaption>
          <strong>图 3（点击放大）：<code>N ≈ 5000, T = 6000</code> 率网络随串扰概率 <code>P</code> 变化的性能曲线（均值 ± SD，<code>n=5</code> 新种子）。</strong>
          FRID 在 <code>P ≥ 0.5</code> 彻底归零；CDG-VAR2 在 <code>P = 0.6</code> 明显衰退；SW-DGM 把高准确恢复区间显著向右推延，在 <code>P = 0.3</code> 全部满分 <code>1.000</code>、<code>P = 0.5</code> 达 <code>0.960</code>、<code>P = 0.6</code> 达 <code>0.733</code>、<code>P = 0.7</code> 达 <code>0.115</code>（为 CDG 的 4.3 倍）。
        </figcaption>
      </figure>

      <div class="table-wrap" style="max-height:none;margin-bottom:22px;">
        <table id="n5k-table">
          <thead>
            <tr>
              <th>跨模块串扰 P</th>
              <th>FRID (M=1000) Acc / NMI</th>
              <th>CDG-VAR2 Acc / NMI</th>
              <th>SW-DGM 原版 (CPU)</th>
              <th>Scalable CPU auto</th>
              <th>Scalable 4090 GPU</th>
              <th>GPU 提速</th>
            </tr>
          </thead>
          <tbody id="n5k-tbody"></tbody>
        </table>
      </div>

      <h3>4.3 交互式完整 51 条件独立测试集浏览器（含原版与高速版对照）</h3>
      <p style="font-size:14px;color:#475569;">
        下方数据直接由独立测试集 <code>test_per_network.csv</code> 与高速版全量重跑 <code>full51_scalable_per_network.csv</code> 生成（<code>n=10</code> 独立网络均值，覆盖率全程 <code>1.000</code>）。你可以按模型家族筛选、切换 <code>NMI / Accuracy / ARI</code>、搜索条件名或点击表头排序：
      </p>
      <div class="controls">
        <button class="tab-btn active" onclick="setCat('all', this)">全部 ({n_all})</button>
        <button class="tab-btn" onclick="setCat('rate', this)">率网络 ({n_rate})</button>
        <button class="tab-btn" onclick="setCat('spk16', this)">16s 脉冲/钙 ({n_spk16})</button>
        <button class="tab-btn" onclick="setCat('spk4', this)">4s 脉冲与钙 ({n_spk4})</button>
        <button class="tab-btn" onclick="setCat('calcium', this)">全部钙成像 ({n_ca})</button>
        <button class="tab-btn" onclick="setCat('neg', this)">负对照与反例 ({n_neg})</button>
        <span style="width:12px;"></span>
        <button class="tab-btn metric active" onclick="setMet('nmi', this)">NMI</button>
        <button class="tab-btn metric" onclick="setMet('accuracy', this)">Accuracy</button>
        <button class="tab-btn metric" onclick="setMet('ari', this)">ARI</button>
        <input class="search-box" id="search-input" type="text" placeholder="搜索条件（如 AdEx / LIF / p05）..." oninput="renderTable()" />
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th onclick="sortBy('cond')">实验条件 ⇅</th>
              <th onclick="sortBy('FRID')">FRID ⇅</th>
              <th onclick="sortBy('CDG_VAR2')">CDG-VAR2 ⇅</th>
              <th onclick="sortBy('VAR2_cal')">VAR2-cal ⇅</th>
              <th onclick="sortBy('Basis_cal')">Basis-cal ⇅</th>
              <th onclick="sortBy('SW_DGM')">SW-DGM 原版 ⇅</th>
              <th onclick="sortBy('SW_DGM_Scalable')">SW-DGM 高速版 ⇅</th>
              <th onclick="sortBy('d_cdg')">Δ vs CDG (p值) ⇅</th>
              <th onclick="sortBy('d_bas')">Δ vs Basis (p值) ⇅</th>
            </tr>
          </thead>
          <tbody id="main-tbody"></tbody>
        </table>
      </div>
    </section>

    <!-- CHAPTER 5: SCALABLE VERSION -->
    <section id="ch5">
      <h2><span class="ch-tag">第 5 章</span> 工程提速与真实大脑尺度压测：<code>SW-DGM-Scalable</code>（N, T = 10k–30k）</h2>
      <p>
        真实的活体动物脑成像（如双光子钙成像）规模通常在 <strong><code>N = 10,000 ~ 30,000</code> 神经元、<code>T = 10,000 ~ 30,000</code> 帧</strong>。
        原冻结版 <code>sw_dgm.py</code> 采用纯 CPU + <code>float64</code> 稠密矩阵实现：单张 <code>30,000 × 30,000</code> 矩阵就占 <code>7.2 GB</code>，全程需要 <code>50–65 GB</code> 内存与 3–5 小时计算时间。
        为此，我们专门打造了不改变核心数学原理的高速可扩展版 <strong><code>sw_dgm_scalable.py</code></strong>。
      </p>

      <div class="grid-4">
        <div class="kpi">
          <div class="kpi-label">51 条件原版等价性</div>
          <div class="kpi-val">r = 0.9998</div>
          <div class="kpi-sub">41 正对照均值 <code>0.2319</code> vs <code>0.2315</code><br/>Δ=+0.0004 (<code>p=0.709</code> 零掉分)</div>
        </div>
        <div class="kpi blue">
          <div class="kpi-label">N≈5000 速度飞跃</div>
          <div class="kpi-val">23–30×</div>
          <div class="kpi-sub">原 CPU <code>69–75s</code> → 高速 CPU <code>10s</code><br/>单张 4090 GPU 仅 <strong><code>2.5–3.1s</code></strong></div>
        </div>
        <div class="kpi teal">
          <div class="kpi-label">30k × 30k 单卡耗时</div>
          <div class="kpi-val">51–60 s</div>
          <div class="kpi-sub">峰值显存仅 <strong><code>14.5 GB</code></strong><br/>主机内存仅 <strong><code>5.0 GB</code></strong></div>
        </div>
        <div class="kpi amber">
          <div class="kpi-label">30k 与 20k 慢钙恢复率</div>
          <div class="kpi-val">99.99%</div>
          <div class="kpi-sub">30k P=0.5 准确率 99.99% (P=0.6 97.8%)<br/>20k 慢钙自动触发 <code>lag=0</code> 达 99.97%</div>
        </div>
      </div>

      <h3>5.1 不靠“偷工减料”的 5 项工程与数值升级</h3>
      <div class="grid-2">
        <div class="card">
          <h4>① 零拷贝标准化 + 并行 Numba <code>AR(p)</code> 自白化</h4>
          <p>用 <code>@njit(parallel=True)</code> 替代逐行 Python 循环并在寄存器内解微小 <code>p×p</code> 线性系统，<code>30k × 30k</code> 整网自白化仅需 <strong><code>3.45 秒</code></strong>，消除多余的 <code>3.6 GB</code> 临时拷贝。</p>
        </div>
        <div class="card">
          <h4>② GPU / CPU 双后端精确岭回归 + 零 GEMM 残差方差</h4>
          <p>支持 PyTorch CUDA（4090）与纯 CPU 无缝切换；利用岭回归代数恒等式直接从一次 Cholesky 求解得出残差方差（省掉一次 <code>O(N²T)</code> 矩阵乘），<code>30k × 30k</code> 精确岭回归仅需 <strong><code>3.6 秒</code></strong>。</p>
        </div>
        <div class="card">
          <h4>③ 两阶段分块流式 Top-k CSR 稀疏构图 + <code>O(nnz)</code> 聚类</h4>
          <p>大网络全程不落盘稠密 <code>N×N</code> 矩阵：先用置换不变探针子集校准零分布与列符号权重，再按块流式算亲和值并线性时间保留 Top-k 强边进稀疏 CSR（<code>30k</code> 仅占 ~90 MB），稀疏 Numba DC-SBM 复杂度从 <code>O(N²)</code> 降至 <code>O(nnz)</code>。</p>
        </div>
        <div class="card">
          <h4>④ 稠密中规模自适应快路径 + 全尺度钙 <code>lag=0</code> 通道</h4>
          <p>压测发现稠密 <code>N≈5000, P=0.6</code> 率网络若硬剪枝 <code>top_k=384</code> 会丢失弱边累积信噪比，因此 <code>top_k="auto"</code> 对稠密中等规模自动走连续 <code>float32</code> 密图 + GPU <code>eigsh</code>（既零掉分又比稀疏更快）；同时全面放开大规模钙成像 <code>lag=0</code> 流式通道并采用大尺度自适应尾分位校准。</p>
        </div>
      </div>

      <figure>
        <img src="{img4}" alt="图4：SW-DGM-Scalable 小规模等价性、N≈5000 加速与 N=5k-30k 真实尺度压测" onclick="openLightbox(this.src)" />
        <figcaption>
          <strong>图 4（点击放大）：<code>SW-DGM-Scalable</code> 全尺度对照与压测总览。</strong>
          A：<code>N=200</code> 跨模型条件散点全部紧贴 <code>y=x</code>（全量 51 条件均值 Pearson <code>r = 0.9998</code>）；
          B：<code>N≈5000, T=6000</code> 上高速 CPU/GPU 曲线与冻结原版几乎重合，同时耗时从 <code>70s → 10s (CPU) → 2.9s (4090 GPU)</code>；
          C：<code>N = 5k → 30k, T = 10k → 30k</code> 真实尺度压测，<code>30k × 30k</code> 全流程仅需 <code>51–60s</code>、峰值显存 <code>14.5 GB</code>，且 <code>20k</code> 慢钙与 <code>30k</code> 强串扰网络均实现高准确恢复。
        </figcaption>
      </figure>

      <h3>5.2 全量 51 条件 × 10 种子（510 网）原版等价性严格统计验证</h3>
      <div class="callout teal">
        <div class="callout-title">✅ 严格结论：统计上完全等价（不是“换精度换速度”，而是“零掉分纯提速”）</div>
        在全部 51 组独立测试条件（<code>931001–931010</code>）上，41 项正对照平均 <code>NMI</code> 高速版为 <strong><code>0.2319</code></strong> vs 原版 <strong><code>0.2315</code></strong>（配对差 <code>+0.0004</code>，95% CI <code>[-0.0017, +0.0025]</code>，<code>p = 0.709</code>）；胜 <code>CDG-VAR2</code> 均为 <strong><code>39/41</code></strong>，胜 <code>Basis-cal</code> 达 <strong><code>36/41</code></strong>（原版 <code>34/41</code>）；510 次运行中重尾门控触发一致率 <strong><code>100.0%</code></strong>、钙 <code>lag=0</code> 一致率 <strong><code>99.8%</code></strong>；<strong>无任何一组条件显著下降</strong>。
      </div>

      <div class="table-wrap" style="max-height:none;margin-bottom:22px;">
        <table>
          <thead>
            <tr>
              <th>模型家族（独立测试集 931001–931010）</th>
              <th>冻结原版 NMI</th>
              <th>高速版 NMI</th>
              <th>配对差 ΔNMI (95% CI)</th>
              <th>配对 p 值</th>
              <th>Accuracy (原版 → 高速版)</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><strong>率网络（7 条件）</strong></td><td>0.8645</td><td class="win-cell">0.8665</td><td>+0.0020 [-0.0055, +0.0094]</td><td>1.000 (无差异)</td><td>91.80% → 92.10%</td></tr>
            <tr><td><strong>16s 脉冲/钙（6 条件）</strong></td><td>0.1668</td><td class="win-cell">0.1702</td><td>+0.0034 [-0.0010, +0.0079]</td><td>0.344 (无差异)</td><td>43.91% → 44.18%</td></tr>
            <tr><td><strong>4s 脉冲 r=0.3（18 条件）</strong></td><td>0.0786</td><td class="win-cell">0.0792</td><td>+0.0006 [-0.0019, +0.0031]</td><td>0.646 (无差异)</td><td>32.79% → 32.65%</td></tr>
            <tr><td><strong>全部钙成像（14 条件）</strong></td><td>0.0703</td><td>0.0688</td><td>-0.0015 [-0.0045, +0.0013]</td><td>0.354 (无差异)</td><td>32.31% → 32.02%</td></tr>
            <tr style="background:#eff6ff;"><td><strong>全部 41 项正对照总均值</strong></td><td><strong>0.2315</strong></td><td class="win-cell">0.2319</td><td><strong>+0.0004</strong> [-0.0017, +0.0025]</td><td><strong>0.709 (完全一致)</strong></td><td><strong>45.31% → 45.22%</strong></td></tr>
            <tr><td><strong>9 项负对照（零误报检验）</strong></td><td>0.0270</td><td>0.0261</td><td>-0.0009 [-0.0031, +0.0014]</td><td>0.477 (无差异)</td><td>26.85% → 26.75%</td></tr>
            <tr><td><strong>共享隐驱动反例（1 条件）</strong></td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>1.000</td><td>100.0% → 100.0%</td></tr>
          </tbody>
        </table>
      </div>

      <h3>5.3 真实脑数据尺度压测表（<code>N = 5,000 → 30,000, T = 10,000 → 30,000</code>）</h3>
      <div class="table-wrap" style="max-height:none;margin-bottom:10px;">
        <table>
          <thead>
            <tr>
              <th>测试场景</th>
              <th>规模 (N × T)</th>
              <th>设备</th>
              <th>Accuracy / NMI / ARI</th>
              <th>总耗时 (白化/岭/流式/聚类)</th>
              <th>峰值 VRAM</th>
              <th>主机 RSS</th>
              <th>钙 lag=0</th>
            </tr>
          </thead>
          <tbody id="stress-tbody"></tbody>
        </table>
      </div>
    </section>

    <!-- CHAPTER 6 -->
    <section id="ch6">
      <h2><span class="ch-tag">第 6 章</span> 诚实的边界、负结果与下一步建议</h2>
      <p>
        遵循项目交接文档的科研诚实原则，以下四点局限与负结果在向负责人汇报时<strong>必须完整保留</strong>，绝不夸大：
      </p>
      <div class="grid-2">
        <div class="callout red" style="margin:0;">
          <div class="callout-title">1. 极短/极低信噪比脉冲（4s <code>EIF</code> &amp; <code>QIF</code>）仍未突破</div>
          在 4 秒 <code>r=0.3</code> 的 <code>EIF</code>（voltage/calcium NMI <code>0.032–0.035</code>）和 <code>QIF</code>（spikes/calcium <code>0.028–0.030</code>）上，全部 5 种方法均停留在接近随机的水平。诊断显示这是因为 4 秒内弱兴奋突触的真实回归相关仅 <code>r_E ≈ 0.01–0.06</code>，逼近有限样本的信息下限；只有延长记录（如 16 秒）或降低 <code>r</code> 后信号才会浮出水面。
        </div>
        <div class="callout amber" style="margin:0;">
          <div class="callout-title">2. 小规模 <code>HH (N=50)</code> 持平或微弱波动</div>
          <code>HH</code> 仅模拟 50 个神经元（每模块 10 个），在 <code>HH/spikes</code> 上 SW-DGM（<code>0.166</code>）略低于冻结 <code>CDG-VAR2</code>（<code>0.197</code>，<code>p=0.148</code> 不显著），但高于 <code>Basis-cal</code>（<code>0.141</code>），且在 <code>HH/calcium_proxy</code>（<code>0.142</code> vs <code>0.128</code>）和 <code>HH/voltage</code>（<code>0.192</code> vs <code>0.188</code>）上略占优。
        </div>
        <div class="callout purple" style="margin:0;">
          <div class="callout-title">3. 隐变量共享驱动反例（<code>CTRL_hidden_drive</code>）</div>
          当 50 个完全无突触连接的神经元受 5 个未观测的模块级 <code>AR(1)</code> 隐变量驱动时，SW-DGM 与 <code>FRID / CDG-VAR2 / VAR2 / Basis</code> 一样都输出 <code>NMI = 1.000</code>。这诚实地表明：仅靠群体活动观测，条件动力学方法恢复的是<strong>统计共调制功能模块</strong>，无法凭空区分“直接突触连接”与“未观测的模块级共享输入”。
        </div>
        <div class="callout teal" style="margin:0;">
          <div class="callout-title">4. 真实数据迁移与未知 <code>K</code> 展望</div>
          本实验按项目协议固定给定 <code>K = 5</code>。现在我们不仅交付了严格对齐接口的冻结参考版 <code>sw_dgm.py</code>，还提前交付并压测好了面向 <code>N, T = 10k–30k</code> 真实脑成像的高速版 <code>sw_dgm_scalable.py</code>（内置大尺度慢钙 <code>lag=0</code> 自动融合与 GPU 加速），下一步可直接对接真实钙成像数据（<code>M001 / M60 / M15</code>）；后续也可基于有向模块度似然比进一步探索未知 <code>K</code> 的自动选择。
        </div>
      </div>

      <h3>6.1 三行代码调用统一高速版算法（兼容所有规模 N = 50 ~ 30,000）</h3>
      <pre style="background:#0f172a;color:#e2e8f0;padding:16px 18px;border-radius:10px;overflow-x:auto;font-size:13.5px;line-height:1.55;"><code>import sw_dgm_scalable

# X: numpy.ndarray, shape = (N_neurons, T_timepoints), 支持 float32/float64
# device="auto" 自动优先使用单张 CUDA GPU，无 GPU 时自动使用多核 CPU
result = sw_dgm_scalable.fit(X, k=5, seed=0, device="auto", top_k="auto")
labels = result.labels          # 预测模块标签 (长度 N, 覆盖率 100%)
affinity = result.affinity      # 大规模返回省内存 CSR 稀疏图 (N x N, 值域 [0, 1])
diag = result.diagnostics       # 含每阶段耗时、峰度、门控触发状态、峰值显存等完整诊断</code></pre>
    </section>

    <!-- APPENDIX -->
    <section id="appendix">
      <h2><span class="ch-tag">附录</span> 零基础术语速查表（随时翻看）</h2>
      <div class="gloss-grid">
        <div class="gloss-item">
          <div class="gloss-term">功能模块（Functional Microcircuit）</div>
          <p class="gloss-def">大脑中内部连接紧密、协同完成同一功能的一小群神经元。在本项目的仿真中对应预设的 5 个网络社区标签。</p>
        </div>
        <div class="gloss-item">
          <div class="gloss-term">串扰（Crosstalk, 参数 <code>P</code> / <code>r</code>）</div>
          <p class="gloss-def">不同功能模块之间的跨模块连接。串扰越强，各模块的活动波形越混杂，分群越困难。</p>
        </div>
        <div class="gloss-item">
          <div class="gloss-term">Dale 律（兴奋 E / 抑制 I）</div>
          <p class="gloss-def">生物神经元的普遍规律：单个神经元发出的所有突触要么全为正向兴奋（E），要么全为负向抑制（I），不会混发。</p>
        </div>
        <div class="gloss-item">
          <div class="gloss-term">率模型 vs 脉冲模型（Rate vs Spiking）</div>
          <p class="gloss-def">率模型把神经活动近似为连续平滑曲线；脉冲模型（LIF/AdEx/HH等）显式模拟膜电位累积、突发尖峰放电与复位过程。</p>
        </div>
        <div class="gloss-item">
          <div class="gloss-term">钙成像代理（Calcium Proxy）</div>
          <p class="gloss-def">模拟荧光显微镜观测神经元钙离子浓度的过程：把离散脉冲做 100–500 ms 指数拖尾模糊，再降帧采样并加相机噪声。</p>
        </div>
        <div class="gloss-item">
          <div class="gloss-term">自历史白化（Self-Whitening）</div>
          <p class="gloss-def">先让每个神经元用自己的过去预测自己并取残差（创新），去掉自身衰减惯性，让跨神经元微弱联系凸显出来。</p>
        </div>
        <div class="gloss-item">
          <div class="gloss-term">同配有向 DC-SBM（Assortative Directed DC-SBM）</div>
          <p class="gloss-def">一种网络分群统计模型：自动扣除每个节点自身的出度/入度差异（消除 E/I 权重差），并要求模块内连接密度高于模块间。</p>
        </div>
        <div class="gloss-item">
          <div class="gloss-term">NMI / ARI / Accuracy / Coverage</div>
          <p class="gloss-def">NMI 与 ARI 在 0（瞎猜）到 1（满分）间衡量分群与真值的一致度；Accuracy 为最优匹配正确率；Coverage 为未弃权节点比例。</p>
        </div>
      </div>
    </section>
  </main>
</div>

<script>
const TABLE_DATA = {data_json};
const N5K_DATA = {n5k_json};
const STRESS_DATA = {stress_json};

// 1. Lightbox
function openLightbox(src) {{
  const lb = document.getElementById('lightbox');
  document.getElementById('lightbox-img').src = src;
  lb.style.display = 'flex';
}}

// 2. Scroll progress & TOC active state
window.addEventListener('scroll', () => {{
  const doc = document.documentElement;
  const pct = (doc.scrollTop / (doc.scrollHeight - doc.clientHeight)) * 100;
  document.getElementById('progress-bar').style.width = Math.min(100, Math.max(0, pct)) + '%';

  const sections = document.querySelectorAll('main section[id]');
  const links = document.querySelectorAll('aside.sidebar a');
  let current = sections[0].id;
  for (const sec of sections) {{
    if (sec.getBoundingClientRect().top <= 140) current = sec.id;
  }}
  links.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + current));
}});

// 3. Interactive Toy Simulator (W^2 vs SW-DGM bounded mapping)
function updateToy() {{
  const R = parseFloat(document.getElementById('sl-ratio').value);
  const tau = parseFloat(document.getElementById('sl-tau').value);
  document.getElementById('val-ratio').textContent = R.toFixed(1) + '×';
  document.getElementById('val-tau').textContent = tau.toFixed(1);

  const zN = 0.7, zE = 2.8, zI = 2.8 * R;
  // Squared
  const sqI = zI * zI, sqE = zE * zE, sqN = zN * zN;
  const sqImb = sqI / sqE;
  document.getElementById('sq-i').textContent = sqI.toFixed(1);
  document.getElementById('sq-e').textContent = sqE.toFixed(1);
  document.getElementById('sq-n').textContent = sqN.toFixed(2);
  document.getElementById('sq-imb').textContent = sqImb.toFixed(1) + '×';
  document.getElementById('bar-sq-i').style.width = '100%';
  document.getElementById('bar-sq-i').textContent = '100%';
  const pctSqE = Math.max(2, (sqE / sqI) * 100);
  document.getElementById('bar-sq-e').style.width = pctSqE.toFixed(1) + '%';
  document.getElementById('bar-sq-e').textContent = pctSqE >= 9 ? pctSqE.toFixed(0) + '%' : '';
  document.getElementById('bar-sq-n').style.width = Math.max(0.5, (sqN / sqI) * 100).toFixed(1) + '%';

  // SW-DGM bounded
  const w = Math.max(1.5, 3.5 - tau / 1.5);
  const mapSW = (z) => Math.tanh(Math.max(z - tau, 0) / w);
  const swI = mapSW(zI), swE = mapSW(zE), swN = mapSW(zN);
  const swImb = swE > 1e-4 ? swI / swE : 99;
  document.getElementById('sw-i').textContent = swI.toFixed(2);
  document.getElementById('sw-e').textContent = swE.toFixed(2);
  document.getElementById('sw-n').textContent = swN.toFixed(2);
  document.getElementById('sw-imb').textContent = swImb.toFixed(1) + '×（E/I 恢复平衡！）';
  document.getElementById('bar-sw-i').style.width = (swI * 100).toFixed(1) + '%';
  document.getElementById('bar-sw-i').textContent = swI.toFixed(2);
  document.getElementById('bar-sw-e').style.width = (swE * 100).toFixed(1) + '%';
  document.getElementById('bar-sw-e').textContent = swE >= 0.12 ? swE.toFixed(2) : '';
  document.getElementById('bar-sw-n').style.width = (swN * 100).toFixed(1) + '%';
  document.getElementById('bar-sw-n').textContent = swN >= 0.12 ? swN.toFixed(2) : '';
}}

// 4. Render N~5000 table (with Scalable CPU & GPU comparison)
function renderN5k() {{
  const tb = document.getElementById('n5k-tbody');
  tb.innerHTML = N5K_DATA.map(r => {{
    const spd = r.SW_DGM_seconds / Math.max(r.Scalable_GPU_auto_seconds, 0.01);
    return `<tr>
      <td><strong>P = ${{r.p.toFixed(1)}}</strong></td>
      <td>${{(r.FRID_M1000_accuracy*100).toFixed(1)}}% / ${{r.FRID_M1000_nmi.toFixed(3)}}</td>
      <td>${{(r.CDG_VAR2_accuracy*100).toFixed(1)}}% / ${{r.CDG_VAR2_nmi.toFixed(3)}}</td>
      <td>${{(r.SW_DGM_accuracy*100).toFixed(1)}}% / <strong>${{r.SW_DGM_nmi.toFixed(3)}}</strong> (${{r.SW_DGM_seconds.toFixed(1)}}s)</td>
      <td>${{(r.Scalable_CPU_auto_accuracy*100).toFixed(1)}}% / <strong>${{r.Scalable_CPU_auto_nmi.toFixed(3)}}</strong> (${{r.Scalable_CPU_auto_seconds.toFixed(1)}}s)</td>
      <td class="win-cell">${{(r.Scalable_GPU_auto_accuracy*100).toFixed(1)}}% / ${{r.Scalable_GPU_auto_nmi.toFixed(3)}} (${{r.Scalable_GPU_auto_seconds.toFixed(2)}}s)</td>
      <td class="pos-delta">${{spd.toFixed(1)}}×</td>
    </tr>`;
  }}).join('');
}}

// 4b. Render Stress Test table (N=5k -> 30k)
function renderStress() {{
  const tb = document.getElementById('stress-tbody');
  const labelMap = {{
    'Rate_5k_10k_P0.5_CPU': '率网络 P=0.5 (CPU)',
    'Rate_5k_10k_P0.5_GPU': '率网络 P=0.5 (4090)',
    'Rate_10k_10k_P0.5_CPU': '率网络 P=0.5 (CPU)',
    'Rate_10k_10k_P0.5_GPU': '率网络 P=0.5 (4090)',
    'Rate_15k_15k_P0.5_GPU': '率网络 P=0.5 (4090)',
    'Rate_20k_20k_P0.5_GPU': '率网络 P=0.5 (4090)',
    'Rate_20k_20k_P0.6_GPU': '率网络高串扰 P=0.6',
    'CaSlow_20k_20k_P0.5_GPU': '慢钙成像 + 漂移 + 噪',
    'NEG_Noise_20k_20k_GPU': '纯噪声负对照 (零误报)',
    'Rate_30k_30k_P0.5_GPU': '超大规模 P=0.5',
    'Rate_30k_30k_P0.6_GPU': '超大规模高串扰 P=0.6',
  }};
  tb.innerHTML = STRESS_DATA.map(r => {{
    const isNeg = r.case.startsWith('NEG_');
    const isBig = r.N >= 20000 && !isNeg;
    const vramStr = r.vram_gb > 0 ? r.vram_gb.toFixed(2) + ' GB' : '—';
    const c0Str = r.used_c0 ? '<span class="badge-sig sig-hi">开启</span>' : '<span class="badge-sig sig-ns">关闭</span>';
    return `<tr>
      <td><strong>${{labelMap[r.case] || r.case}}</strong></td>
      <td>${{(r.N/1000).toFixed(0)}}k × ${{(r.T/1000).toFixed(0)}}k</td>
      <td>${{r.device === 'cuda' ? '4090 GPU' : 'CPU'}}</td>
      <td class="${{isBig ? 'win-cell' : ''}}">${{(r.acc*100).toFixed(2)}}% / ${{r.nmi.toFixed(4)}} / ${{r.ari.toFixed(4)}}</td>
      <td><strong>${{r.total_sec.toFixed(1)}}s</strong> <span style="color:#64748b;font-size:12px;">(${{r.t_whiten.toFixed(1)}}/${{r.t_ridge.toFixed(1)}}/${{r.t_stream.toFixed(1)}}/${{r.t_cluster.toFixed(1)}}s)</span></td>
      <td>${{vramStr}}</td>
      <td>${{r.rss_gb.toFixed(2)}} GB</td>
      <td>${{c0Str}}</td>
    </tr>`;
  }}).join('');
}}

// 5. Interactive 51-condition table
let curCat = 'all', curMet = 'nmi', sortCol = null, sortAsc = false;

function setCat(cat, btn) {{
  curCat = cat;
  document.querySelectorAll('.controls .tab-btn:not(.metric)').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderTable();
}}
function setMet(met, btn) {{
  curMet = met;
  document.querySelectorAll('.controls .tab-btn.metric').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderTable();
}}
function sortBy(col) {{
  if (sortCol === col) sortAsc = !sortAsc;
  else {{ sortCol = col; sortAsc = (col === 'cond'); }}
  renderTable();
}}
function sigBadge(p, d) {{
  if (d > 0 && p <= 0.01) return `<span class="badge-sig sig-hi">p=${{p.toFixed(4)}}</span>`;
  if (d > 0 && p <= 0.05) return `<span class="badge-sig sig-md">p=${{p.toFixed(3)}}</span>`;
  return `<span class="badge-sig sig-ns">p=${{p.toFixed(2)}}</span>`;
}}

function renderTable() {{
  const q = document.getElementById('search-input').value.trim().toLowerCase();
  let rows = TABLE_DATA.filter(r => {{
    if (curCat === 'calcium') {{ if (!r.is_ca) return false; }}
    else if (curCat === 'spk4') {{ if (!(r.cat === 'spk4' || (r.is_ca && !r.cond.includes('_16s/')))) return false; }}
    else if (curCat !== 'all') {{ if (r.cat !== curCat) return false; }}
    if (q && !r.cond.toLowerCase().includes(q)) return false;
    return true;
  }});

  if (sortCol) {{
    rows = [...rows].sort((a, b) => {{
      let va, vb;
      if (sortCol === 'cond') {{ va = a.cond; vb = b.cond; return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va); }}
      else if (sortCol === 'd_cdg') {{ va = a['d_cdg_' + curMet]; vb = b['d_cdg_' + curMet]; }}
      else if (sortCol === 'd_bas') {{ va = a['d_bas_' + curMet]; vb = b['d_bas_' + curMet]; }}
      else {{ va = a[sortCol + '_' + curMet]; vb = b[sortCol + '_' + curMet]; }}
      return sortAsc ? va - vb : vb - va;
    }});
  }}

  const fmt = (v) => curMet === 'accuracy' ? (v * 100).toFixed(1) + '%' : v.toFixed(4);
  const fmtD = (v) => (v >= 0 ? '+' : '') + (curMet === 'accuracy' ? (v * 100).toFixed(1) + '%' : v.toFixed(4));

  const tb = document.getElementById('main-tbody');
  tb.innerHTML = rows.map(r => {{
    const vals = ['FRID', 'CDG_VAR2', 'VAR2_cal', 'Basis_cal', 'SW_DGM', 'SW_DGM_Scalable'].map(m => r[m + '_' + curMet]);
    const best = Math.max(...vals);
    const isNeg = r.cat === 'neg';
    const dC = r['d_cdg_' + curMet], pC = r['p_cdg_' + curMet];
    const dB = r['d_bas_' + curMet], pB = r['p_bas_' + curMet];
    const cell = (v) => `<td class="${{(!isNeg && Math.abs(v - best) < 1e-6) ? 'win-cell' : ''}}">${{fmt(v)}}</td>`;
    return `<tr>
      <td><code>${{r.cond}}</code></td>
      ${{cell(vals[0])}}${{cell(vals[1])}}${{cell(vals[2])}}${{cell(vals[3])}}${{cell(vals[4])}}${{cell(vals[5])}}
      <td><span class="${{dC >= 0 ? 'pos-delta' : 'neg-delta'}}">${{fmtD(dC)}}</span> ${{sigBadge(pC, dC)}}</td>
      <td><span class="${{dB >= 0 ? 'pos-delta' : 'neg-delta'}}">${{fmtD(dB)}}</span> ${{sigBadge(pB, dB)}}</td>
    </tr>`;
  }}).join('');
}}

updateToy();
renderN5k();
renderStress();
renderTable();
</script>
</body>
</html>
"""
    return html


def main():
    if PKG.exists():
        shutil.rmtree(PKG)
    (PKG / "figures").mkdir(parents=True)
    (PKG / "data").mkdir(parents=True)
    (PKG / "code").mkdir(parents=True)

    table_rows, n5k_rows, stress_rows, receipt = build_table_json()
    html = generate_html(table_rows, n5k_rows, stress_rows, receipt)
    (PKG / "index.html").write_text(html, encoding="utf-8")

    # Copy standalone assets so the user also has raw PNGs, CSVs, and frozen + scalable code
    for f in (
        "fig0_mechanism_demo.png",
        "fig1_crossmodel_test.png",
        "fig2_paired_forest_and_ablation.png",
        "fig3_n5000_rate_scan.png",
        "fig4_scalable_benchmark.png",
    ):
        shutil.copy2(FIGS / f, PKG / "figures" / f)
    for f in ("test_summary.csv", "test_paired_comparisons.csv", "n5000_per_network.csv", "receipt.json"):
        shutil.copy2(RES / f, PKG / "data" / f)
    shutil.copy2(VAL / "val_raw.csv", PKG / "data" / "val_ablation_raw.csv")
    for f in ("full51_parity_summary.csv", "parity_n5000.csv", "ablation_topk_n5000.csv", "stress_10k_30k.csv"):
        shutil.copy2(SCAL / f, PKG / "data" / f)
    for f in ("sw_dgm.py", "test_sw_dgm.py", "sw_dgm_scalable.py", "test_sw_dgm_scalable.py"):
        shutil.copy2(BASE / f, PKG / "code" / f)

    (PKG / "README.txt").write_text(
        "SW-DGM & SW-DGM-Scalable 离线网页报告包使用说明\n"
        "================================================\n\n"
        "1. 直接双击 index.html，即可在任意现代浏览器中完全离线阅读（所有 5 张高清图表、公式、交互滑块、51 条件浏览器与 30k 压测表均已内嵌，不依赖外网）。\n"
        "2. 支持点击任意图片放大预览，也支持左侧导航栏底部一键打印/导出 PDF。\n"
        "3. 目录结构：\n"
        "   - index.html        : 100% 自包含离线交互式主报告（也可单独拷走打开）\n"
        "   - figures/          : 5 张原始高清 PNG 图表（含 fig4 高速扩展与 30k 压测图）\n"
        "   - data/             : 独立测试集、消融实验、51 条件原版等价验证与 10k-30k 压测原始 CSV\n"
        "   - code/             : 冻结参考版 sw_dgm.py、高速扩展版 sw_dgm_scalable.py 及完整单元测试\n",
        encoding="utf-8",
    )

    # Zip cleanly with top-level folder SW_DGM_Offline_Report_Package/
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(PKG.rglob("*")):
            if p.is_file():
                zf.write(p, Path("SW_DGM_Offline_Report_Package") / p.relative_to(PKG))

    print(f"Built offline package: {PKG}")
    print(f"Built zip archive    : {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"index.html size      : {(PKG / 'index.html').stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()

"""Build the 2-slide Tsinghua-style SW-DGM v4 PPTX deck (Method + Experimental Results)
plus exact 1:1 visual preview PNGs and Slide 2 Panel A from verified 10-seed CSVs.
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from PIL import Image

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path("/data/wuyuhang/NSProject")
SLIDES_DIR = ROOT / "slides"
ASSETS = SLIDES_DIR / "assets"
RES = ROOT / "results" / "talk_bench_results"
ASSETS.mkdir(parents=True, exist_ok=True)

# Exact Tsinghua Purple Palette extracted from uploaded PDF template
C_PURPLE = RGBColor(0x50, 0x21, 0x74)       # #502174
C_PURPLE_HDR = RGBColor(0x5B, 0x23, 0x7E)   # #5B237E
C_PURPLE_PG = RGBColor(0x52, 0x23, 0x73)    # #522373
C_LAVENDER = RGBColor(0xF5, 0xEF, 0xFA)     # #F5EFFA
C_LAV_DARK = RGBColor(0xE9, 0xDC, 0xF5)     # #E9DCF5
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)         # #0F766E
C_TEAL_BG = RGBColor(0xEC, 0xFD, 0xF5)      # #ECFDF5
C_AMBER = RGBColor(0xB4, 0x53, 0x09)        # #B45309
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)     # #FFFBEB
C_INK = RGBColor(0x13, 0x11, 0x16)          # #131116
C_SLATE = RGBColor(0x33, 0x41, 0x55)        # #334155
C_RULE = RGBColor(0x70, 0x70, 0x70)         # #707070
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_ROW_ALT = RGBColor(0xF8, 0xFA, 0xFC)      # #F8FAFC
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)

HEX_PURPLE = "#502174"
HEX_BLUE = "#2563EB"
HEX_GOLD = "#D97706"
HEX_TEAL = "#0F766E"
HEX_INK = "#131116"


def build_panel_a_sim() -> dict[str, float]:
    """Generate Slide 2 Panel A from exact 10-seed Rate N=5,000 P-scan CSV."""
    df = pd.read_csv(RES / "rate_n5000_10seed_pscan.csv")
    fig, ax = plt.subplots(figsize=(4.15, 3.35), dpi=300)
    fig.patch.set_facecolor("white")

    styles = [
        ("FRID",      "FRID (static)",   HEX_GOLD,   ":",  "D", 1.8, 4.2),
        ("CDG_VAR2",  "CDG-VAR2",        HEX_BLUE,   "--", "^", 2.0, 4.8),
        ("SW_DGM_v4", "SW-DGM v4 (Ours)",HEX_PURPLE, "-",  "o", 2.5, 5.2),
    ]
    summary = {}
    for mkey, label, col, ls, mk, lw, ms in styles:
        sub = df[df["method"] == mkey]
        grp = sub.groupby("p")["nmi"].agg(["mean", "std"]).reset_index()
        ax.errorbar(
            grp["p"], grp["mean"], yerr=grp["std"],
            color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms,
            capsize=2.5, elinewidth=1.1, label=label, zorder=4 if mkey == "SW_DGM_v4" else 3
        )
        for pv in (0.5, 0.6, 0.7):
            s_p = sub[np.isclose(sub["p"], pv)]
            if len(s_p):
                summary[f"{mkey}_p{pv}_nmi"] = float(s_p["nmi"].mean())
                summary[f"{mkey}_p{pv}_acc"] = float(s_p["accuracy"].mean()) * 100.0

    # Highlight P=0.5 & P=0.6 gains cleanly in open whitespace (zero curve overlap!)
    v4_05 = summary["SW_DGM_v4_p0.5_nmi"]
    v4_06 = summary["SW_DGM_v4_p0.6_nmi"]
    cdg_06 = summary["CDG_VAR2_p0.6_nmi"]
    ax.annotate(
        f"P=0.5: 99.96%\n(NMI {v4_05:.3f})",
        xy=(0.495, v4_05 - 0.005), xytext=(0.24, 0.74),
        fontsize=6.7, fontweight="bold", color=HEX_PURPLE,
        arrowprops=dict(arrowstyle="->", color=HEX_PURPLE, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F5EFFA", edgecolor=HEX_PURPLE, lw=0.8),
    )
    ax.annotate(
        f"P=0.6: {v4_06:.3f}\nvs CDG {cdg_06:.3f} (2.1×)",
        xy=(0.595, v4_06 - 0.01), xytext=(0.26, 0.40),
        fontsize=6.7, fontweight="bold", color=HEX_PURPLE,
        arrowprops=dict(arrowstyle="->", color=HEX_PURPLE, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F5EFFA", edgecolor=HEX_PURPLE, lw=0.8),
    )
    # Time-shuffle compact badge in bottom-left
    ax.text(
        0.025, 0.04,
        "Time-Shuffle (P=0.5):\nSW-DGM v4: 1.000→0.001\nFRID: unchanged",
        transform=ax.transAxes, fontsize=6.2, color=HEX_TEAL, fontweight="bold",
        va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=HEX_TEAL, lw=0.8),
    )

    ax.set_xlabel("Cross-Module Crosstalk Probability (P)", fontsize=8.4, fontweight="bold", color=HEX_INK)
    ax.set_ylabel("Module Recovery NMI ↑", fontsize=8.6, fontweight="bold", color=HEX_INK)
    ax.set_xlim(-0.03, 0.83)
    ax.set_ylim(-0.04, 1.09)
    ax.set_xticks([0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.grid(True, ls="--", alpha=0.26)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.set_title("A. Simulation: N=5,000 Rate P-Scan (10 Seeds)", fontsize=9.3, fontweight="bold", color=HEX_PURPLE, pad=6, family="DejaVu Serif")
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#E2E8F0")
    plt.tight_layout(pad=0.45)
    fig.savefig(ASSETS / "fig_slide2_A_sim.png", dpi=300)
    plt.close(fig)
    return summary


def add_header(slide, title_text: str, page_str: str):
    """Add exact Tsinghua template header bar, logo, and bottom-right page number."""
    # Title
    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.10), Inches(10.35), Inches(0.56))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title_text
    r.font.name = "Times New Roman"
    r.font.size = Pt(24)
    r.font.bold = True
    r.font.color.rgb = C_INK

    # Top-right Tsinghua University logo
    logo_p = ASSETS / "tsinghua_logo_clean.png"
    slide.shapes.add_picture(str(logo_p), Inches(10.92), Inches(0.05), width=Inches(2.04))

    # Thin horizontal rule across slide
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.69), Inches(12.43), Inches(0.014))
    rule.fill.solid(); rule.fill.fore_color.rgb = C_RULE
    rule.line.fill.background()

    # Thick Tsinghua purple accent bar on left
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.66), Inches(3.35), Inches(0.062))
    bar.fill.solid(); bar.fill.fore_color.rgb = C_PURPLE
    bar.line.fill.background()

    # Page number bottom-right
    pg = slide.shapes.add_textbox(Inches(12.30), Inches(7.08), Inches(0.75), Inches(0.32))
    ptf = pg.text_frame
    ptf.margin_left = ptf.margin_right = ptf.margin_top = ptf.margin_bottom = 0
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pr = pp.add_run()
    pr.text = page_str
    pr.font.name = "Times New Roman"
    pr.font.size = Pt(15)
    pr.font.bold = True
    pr.font.color.rgb = C_PURPLE_PG


def add_takeaway_banner(slide, text: str, y_in: float = 6.80, h_in: float = 0.48):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(y_in), Inches(11.75), Inches(h_in))
    sh.adjustments[0] = 0.18
    sh.fill.solid(); sh.fill.fore_color.rgb = C_LAVENDER
    sh.line.color.rgb = C_PURPLE; sh.line.width = Pt(1.1)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.14); tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.03); tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = "Times New Roman"
    r.font.size = Pt(12.5)
    r.font.bold = True
    r.font.color.rgb = C_PURPLE_HDR


def build_pptx(summary: dict[str, float]) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.500)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: METHODS (SW-DGM v4)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    add_header(s1, "SW-DGM v4: Dual-Timescale Graphical Modularity", "1/2")

    # Subtitle
    sub = s1.shapes.add_textbox(Inches(0.45), Inches(0.79), Inches(12.43), Inches(0.32))
    stf = sub.text_frame; stf.word_wrap = True
    stf.margin_left = stf.margin_right = stf.margin_top = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sr = sp.add_run()
    sr.text = "Upgrading CDG-VAR2 (raw VAR(2) + squared B² + spectral clustering) to solve three key bottlenecks in real neural recordings:"
    sr.font.name = "Times New Roman"; sr.font.size = Pt(14); sr.font.italic = True; sr.font.color.rgb = C_SLATE

    # Top 3 bottleneck cards (y = 1.14 .. 2.22)
    cards = [
        ("(1) Autocorrelation vs. Slow Sensory Signal",
         "2P Ca²⁺ has ac1 ≈ 0.99 & global drift that confound raw VAR(2), while aggressive AR(5) alone strips smooth 0.5–2 s sensory envelopes.",
         C_LAVENDER, C_PURPLE),
        ("(2) Unbounded B² Graph Explosion",
         "Squaring raw weights amplifies Dale-law −4× inhibition (16×) & ROI artifacts, while linear tanh dilutes compact sensory cores.",
         C_AMBER_BG, C_AMBER),
        ("(3) Oversized Clusters & 30k Scale",
         "Homogeneous clustering swallows 150–400-neuron sensory cores into ~900-neuron lobes; dense O(N²) graphs overflow at N = 30k.",
         C_TEAL_BG, C_TEAL),
    ]
    cw = 3.98; gap = 0.245
    for idx, (ctitle, cbody, bg_c, bd_c) in enumerate(cards):
        cx = 0.45 + idx * (cw + gap)
        sh = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cx), Inches(1.14), Inches(cw), Inches(1.08))
        sh.adjustments[0] = 0.10
        sh.fill.solid(); sh.fill.fore_color.rgb = bg_c
        sh.line.color.rgb = bd_c; sh.line.width = Pt(1.1)
        tf = sh.text_frame; tf.word_wrap = True
        tf.margin_left = Inches(0.11); tf.margin_right = Inches(0.11)
        tf.margin_top = Inches(0.06); tf.margin_bottom = Inches(0.05)
        p0 = tf.paragraphs[0]
        r0 = p0.add_run()
        r0.text = ctitle
        r0.font.name = "Times New Roman"; r0.font.size = Pt(12.5); r0.font.bold = True; r0.font.color.rgb = bd_c
        p1 = tf.add_paragraph()
        p1.space_before = Pt(3)
        r1 = p1.add_run()
        r1.text = cbody
        r1.font.name = "Times New Roman"; r1.font.size = Pt(10.8); r1.font.color.rgb = C_INK

    # Center Pipeline Diagram (y = 2.34 .. 6.18)
    s1.shapes.add_picture(str(ASSETS / "fig_slide1_method_pipeline.png"), Inches(0.45), Inches(2.34), width=Inches(12.43))

    # Compact Key Properties Strip (y = 6.26 .. 6.70)
    props = s1.shapes.add_textbox(Inches(0.45), Inches(6.27), Inches(12.43), Inches(0.42))
    ptf = props.text_frame; ptf.word_wrap = True
    ptf.margin_left = ptf.margin_right = ptf.margin_top = ptf.margin_bottom = 0
    pp = ptf.paragraphs[0]; pp.alignment = PP_ALIGN.CENTER
    for label, val in [
        ("Zero-Tuning Gates: ", "Slow Z-branch activates only when ac1 > 0.80; excess-SNR² auto-weights channels.   |   "),
        ("Invariance: ", "Permutation-equivariant & deterministic (ARI = 1.000).   |   "),
        ("Training-Free: ", "Strictly unsupervised from X alone."),
    ]:
        rl = pp.add_run(); rl.text = label; rl.font.name = "Times New Roman"; rl.font.size = Pt(11.2); rl.font.bold = True; rl.font.color.rgb = C_PURPLE_HDR
        rv = pp.add_run(); rv.text = val; rv.font.name = "Times New Roman"; rv.font.size = Pt(11.2); rv.font.color.rgb = C_SLATE

    add_takeaway_banner(
        s1,
        "SW-DGM v4 unifies fast innovation precision, slow sensory dynamics, bounded energy graphs, and heterogeneous DC-SBM.",
        y_in=6.78, h_in=0.48
    )

    # =========================================================================
    # SLIDE 2: EXPERIMENTAL RESULTS (Simulations + Real Cortex M001 & M60)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "SW-DGM v4: Simulation & Real-Cortex Results", "2/2")

    # Top 3-Panel Visual Row (y = 0.82 .. 4.02, uniform height 3.20 in)
    h_pan = 3.20
    # Compute exact widths from image aspect ratios so zero distortion!
    w_a = h_pan * (4.15 / 3.35)   # 3.964 in
    w_b = h_pan * (4.45 / 3.35)   # 4.251 in
    w_c = h_pan * (4.35 / 3.35)   # 4.155 in
    # Total width = 12.37 in -> gaps = (12.43 - 12.37) / 2 = 0.03 in; use slight h_pan=3.14 -> total=12.14, gap=0.145 in!
    h_pan = 3.14
    w_a = h_pan * (4.15 / 3.35)
    w_b = h_pan * (4.45 / 3.35)
    w_c = h_pan * (4.35 / 3.35)
    gap2 = (12.43 - (w_a + w_b + w_c)) / 2.0
    x_a = 0.45
    x_b = x_a + w_a + gap2
    x_c = x_b + w_b + gap2

    s2.shapes.add_picture(str(ASSETS / "fig_slide2_A_sim.png"), Inches(x_a), Inches(0.84), height=Inches(h_pan))
    s2.shapes.add_picture(str(ASSETS / "fig_slide2_B_real_peak.png"), Inches(x_b), Inches(0.84), height=Inches(h_pan))
    s2.shapes.add_picture(str(ASSETS / "fig_slide2_C_real_strict_spatial.png"), Inches(x_c), Inches(0.84), height=Inches(h_pan))

    # Bottom Compact Summary Table (y = 4.12 .. 6.64, 7 rows x 6 cols)
    rows_data = [
        ["Benchmark / Metric (Same Protocol)", "FRID", "CDG-VAR2", "Q4basis", "SW-DGM v4 (Ours)", "Key Highlight"],
        ["Sim: 51-Cond Cross-Model Test (41 pos NMI ↑)", "0.088", "0.142", "0.167*", "0.232", "Wins 39/41 vs CDG; 0 false pos"],
        ["Sim: Rate N=5k (10 seeds) P=0.5 / P=0.6 (NMI ↑)", "0.003 / 0.002", "0.801 / 0.394", "—",
         f"{summary['SW_DGM_v4_p0.5_nmi']:.3f} / {summary['SW_DGM_v4_p0.6_nmi']:.3f}", "2.1× CDG at P=0.6; Shuf → 0.001"],
        ["Real M001: Chord 90% Peak / Strict All-K Mean", "67.8% / 55.7%", "72.8% / 62.5%", "74.6% / —", "76.1% / 65.0%", "#1 overall; beats CCF AUD (73.5%)"],
        ["Real M60: Visual / Sound / Air puff (Peak 90%)", "96.5 / 68.4 / 74.9%", "95.0 / 61.6 / 72.7%", "94.2 / 69.6 / 73.5%", "96.7 / 66.6 / 74.9%", "#1 Vis & Puff; Strict Sound 69.4%"],
        ["Real M60 & M001 Spatial: CCF-NMI ↑ (SSD ↓)", "0.270 / 0.105", "0.264 / 0.241", "0.378 / 0.229", "0.537 / 0.278", "M60 #1 (SSD 0.42); no (x,y) used"],
        ["Scale Stress: 30k×30k Rate & 20k×20k Ca²⁺+Drift", "OOM / slow", "OOM at 30k", "OOM at 30k", "100.0% / 100.0%", "130 s, 16.8 GB VRAM (1× 4090)"],
    ]

    n_rows, n_cols = len(rows_data), len(rows_data[0])
    tbl_shape = s2.shapes.add_table(n_rows, n_cols, Inches(0.45), Inches(4.10), Inches(12.43), Inches(2.54))
    tbl = tbl_shape.table
    col_widths = [3.48, 1.44, 1.50, 1.50, 1.76, 2.75]
    for ci, cw_i in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw_i)

    for ri, row in enumerate(rows_data):
        tbl.rows[ri].height = Inches(0.36 if ri == 0 else 0.36)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06); cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = C_PURPLE
            elif ci == 4:
                cell.fill.fore_color.rgb = C_LAVENDER if ri % 2 == 1 else C_LAV_DARK
            else:
                cell.fill.fore_color.rgb = C_WHITE if ri % 2 == 1 else C_ROW_ALT

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci in (0, 5) else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = "Times New Roman"
            r.font.size = Pt(10.8 if ri == 0 else 10.3)
            if ri == 0:
                r.font.bold = True; r.font.color.rgb = C_WHITE
            elif ci == 4:
                r.font.bold = True; r.font.color.rgb = C_PURPLE_HDR
            elif ci == 0:
                r.font.bold = True; r.font.color.rgb = C_INK
            elif ci == 5:
                r.font.color.rgb = C_TEAL; r.font.bold = True
            else:
                r.font.color.rgb = C_SLATE

    add_takeaway_banner(
        s2,
        "SW-DGM v4 leads simulations, 3/4 real sensory decoding tasks (all > CCF), strict M001 CV, and M60 spatial NMI (0.537).",
        y_in=6.78, h_in=0.48
    )

    out_pptx = SLIDES_DIR / "SW_DGM_v4_2Slides.pptx"
    prs.save(str(out_pptx))
    print("Saved editable PPTX:", out_pptx)
    return out_pptx


def render_exact_previews(summary: dict[str, float]):
    """Render exact 1:1 16:9 visual composite previews (1920x1080) matching PPTX coordinates for visual QA."""
    logo = np.asarray(Image.open(ASSETS / "tsinghua_logo_clean.png"))

    def init_canvas(title: str, pg: str):
        fig = plt.figure(figsize=(13.333, 7.500), dpi=150)
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 13.333); ax.set_ylim(7.500, 0)  # top-down inches matching PowerPoint!
        ax.axis("off")
        # Title
        ax.text(0.45, 0.39, title, fontsize=20.0, fontweight="bold", color=HEX_INK, va="center", ha="left", family="DejaVu Serif")
        # Logo
        ax.imshow(logo, extent=[10.92, 10.92 + 2.04, 0.05 + 2.04 * (logo.shape[0] / logo.shape[1]), 0.05], zorder=5)
        # Rule & purple bar
        ax.add_patch(Rectangle((0.45, 0.69), 12.43, 0.014, facecolor="#707070", edgecolor="none"))
        ax.add_patch(Rectangle((0.45, 0.66), 3.35, 0.062, facecolor=HEX_PURPLE, edgecolor="none"))
        # Page number
        ax.text(13.02, 7.24, pg, fontsize=14, fontweight="bold", color="#522373", va="center", ha="right", family="DejaVu Serif")
        return fig, ax

    def draw_banner(ax, txt, y=6.78, h=0.48):
        ax.add_patch(FancyBboxPatch((0.45, y), 11.75, h, boxstyle="round,pad=0.0,rounding_size=0.09",
                                    facecolor="#F5EFFA", edgecolor=HEX_PURPLE, lw=1.2))
        ax.text(0.45 + 11.75 / 2, y + h / 2, txt, fontsize=10.3, fontweight="bold", color="#5B237E",
                va="center", ha="center", family="DejaVu Serif")

    # Preview Slide 1
    fig1, ax1 = init_canvas("SW-DGM v4: Dual-Timescale Graphical Modularity", "1/2")
    ax1.text(0.45, 0.94, "Upgrading CDG-VAR2 (raw VAR(2) + squared B² + spectral clustering) to solve three key bottlenecks in real neural recordings:",
             fontsize=11.6, style="italic", color="#334155", va="center", family="DejaVu Serif")
    cards = [
        ("(1) Autocorrelation vs. Slow Sensory Signal",
         "2P Ca²⁺ has ac1 ≈ 0.99 & global drift that confound\nraw VAR(2), while AR(5) alone strips smooth\n0.5–2 s sensory envelopes.",
         "#F5EFFA", "#502174"),
        ("(2) Unbounded B² Graph Explosion",
         "Squaring weights amplifies Dale −4× inhibition\n(16×) & ROI artifacts, while linear tanh dilutes\ncompact sensory cores.",
         "#FFFBEB", "#B45309"),
        ("(3) Oversized Clusters & 30k Scale",
         "Homogeneous clustering merges 150–400-neuron\ncores into ~900-neuron lobes; dense O(N²)\ngraphs overflow at N = 30k.",
         "#ECFDF5", "#0F766E"),
    ]
    cw = 3.98; gap = 0.245
    for idx, (ct, cb, fc, ec) in enumerate(cards):
        cx = 0.45 + idx * (cw + gap)
        ax1.add_patch(FancyBboxPatch((cx, 1.14), cw, 1.08, boxstyle="round,pad=0.0,rounding_size=0.10",
                                     facecolor=fc, edgecolor=ec, lw=1.2))
        ax1.text(cx + 0.12, 1.34, ct, fontsize=10.2, fontweight="bold", color=ec, va="center", family="DejaVu Serif")
        ax1.text(cx + 0.12, 1.82, cb, fontsize=8.8, color=HEX_INK, va="center", family="DejaVu Serif", linespacing=1.28)
    p1_img = np.asarray(Image.open(ASSETS / "fig_slide1_method_pipeline.png"))
    p1_h = 12.43 * (p1_img.shape[0] / p1_img.shape[1])
    ax1.imshow(p1_img, extent=[0.45, 0.45 + 12.43, 2.34 + p1_h, 2.34], zorder=4)
    ax1.text(6.665, 6.48,
             "Zero-Tuning Gates: Slow Z-branch activates only when ac1 > 0.80; excess-SNR² auto-weights channels   |   "
             "Invariance: ARI = 1.000   |   Training-Free (from X alone)",
             fontsize=9.2, color="#334155", va="center", ha="center", family="DejaVu Serif")
    draw_banner(ax1, "SW-DGM v4 unifies fast innovation precision, slow sensory dynamics, bounded energy graphs, and heterogeneous DC-SBM.")
    fig1.savefig(SLIDES_DIR / "preview_slide1_method.png", dpi=150)
    plt.close(fig1)

    # Preview Slide 2
    fig2, ax2 = init_canvas("SW-DGM v4: Simulation & Real-Cortex Results", "2/2")
    h_pan = 3.14
    w_a = h_pan * (4.15 / 3.35); w_b = h_pan * (4.45 / 3.35); w_c = h_pan * (4.35 / 3.35)
    gap2 = (12.43 - (w_a + w_b + w_c)) / 2.0
    x_a = 0.45; x_b = x_a + w_a + gap2; x_c = x_b + w_b + gap2
    for fn, xx, ww in [("fig_slide2_A_sim.png", x_a, w_a),
                       ("fig_slide2_B_real_peak.png", x_b, w_b),
                       ("fig_slide2_C_real_strict_spatial.png", x_c, w_c)]:
        im = np.asarray(Image.open(ASSETS / fn))
        ax2.imshow(im, extent=[xx, xx + ww, 0.84 + h_pan, 0.84], zorder=4)

    rows_data = [
        ["Benchmark / Metric (Same Protocol)", "FRID", "CDG-VAR2", "Q4basis", "SW-DGM v4 (Ours)", "Key Highlight"],
        ["Sim: 51-Cond Cross-Model Test (41 pos NMI ↑)", "0.088", "0.142", "0.167*", "0.232", "Wins 39/41 vs CDG; 0 false pos"],
        ["Sim: Rate N=5k (10 seeds) P=0.5 / P=0.6 (NMI ↑)", "0.003 / 0.002", "0.801 / 0.394", "—",
         f"{summary['SW_DGM_v4_p0.5_nmi']:.3f} / {summary['SW_DGM_v4_p0.6_nmi']:.3f}", "2.1× CDG at P=0.6; Shuf → 0.001"],
        ["Real M001: Chord 90% Peak / Strict All-K Mean", "67.8% / 55.7%", "72.8% / 62.5%", "74.6% / —", "76.1% / 65.0%", "#1 overall; beats CCF AUD (73.5%)"],
        ["Real M60: Visual / Sound / Air puff (Peak 90%)", "96.5 / 68.4 / 74.9%", "95.0 / 61.6 / 72.7%", "94.2 / 69.6 / 73.5%", "96.7 / 66.6 / 74.9%", "#1 Vis & Puff; Strict Sound 69.4%"],
        ["Real M60 & M001 Spatial: CCF-NMI ↑ (SSD ↓)", "0.270 / 0.105", "0.264 / 0.241", "0.378 / 0.229", "0.537 / 0.278", "M60 #1 (SSD 0.42); no (x,y) used"],
        ["Scale Stress: 30k×30k Rate & 20k×20k Ca²⁺+Drift", "OOM / slow", "OOM at 30k", "OOM at 30k", "100.0% / 100.0%", "130 s, 16.8 GB VRAM (1× 4090)"],
    ]
    col_widths = [3.48, 1.44, 1.50, 1.50, 1.76, 2.75]
    y0 = 4.10; rh = 0.36
    for ri, row in enumerate(rows_data):
        xc = 0.45
        for ci, (val, cw_i) in enumerate(zip(row, col_widths)):
            fc = HEX_PURPLE if ri == 0 else (("#F5EFFA" if ri % 2 == 1 else "#E9DCF5") if ci == 4 else ("white" if ri % 2 == 1 else "#F8FAFC"))
            ax2.add_patch(Rectangle((xc, y0 + ri * rh), cw_i, rh, facecolor=fc, edgecolor="#CBD5E1", lw=0.6))
            tc = "white" if ri == 0 else ("#5B237E" if ci == 4 else (HEX_INK if ci == 0 else (HEX_TEAL if ci == 5 else "#334155")))
            fw = "bold" if (ri == 0 or ci in (0, 4, 5)) else "normal"
            ha = "left" if ci in (0, 5) else "center"
            tx = xc + 0.07 if ha == "left" else xc + cw_i / 2
            ax2.text(tx, y0 + (ri + 0.5) * rh, val, fontsize=8.4 if ri == 0 else 8.0, fontweight=fw, color=tc,
                     va="center", ha=ha, family="DejaVu Serif")
            xc += cw_i
    draw_banner(ax2, "SW-DGM v4 leads simulations, 3/4 real sensory decoding tasks (all > CCF), strict M001 CV, and M60 spatial NMI (0.537).")
    fig2.savefig(SLIDES_DIR / "preview_slide2_results.png", dpi=150)
    plt.close(fig2)
    print("Saved 1:1 visual previews!")


if __name__ == "__main__":
    summary = build_panel_a_sim()
    build_pptx(summary)
    render_exact_previews(summary)

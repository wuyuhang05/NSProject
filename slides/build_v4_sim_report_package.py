"""Build the pure SW-DGM v4 Simulation-Only Chinese Report Package:
  - ZERO mention of older internal versions (no v3 anywhere!)
  - ONLY simulation results (Rate P-scan + Time-Shuffle, 50-cond 7-model Cross-Model test,
    Realistic Cortical Calcium Imaging 4-method comparison, and 30k single-GPU scaling)
  - 5 standalone 300-DPI Chinese figures matching the Tsinghua PPT aesthetic
  - Simulation-only 2-slide PPTX (Slide 1: 2x2 comprehensive overview; Slide 2: optional
    spacious cortex + 30k scaling deep-dive) with embedded Chinese speaker notes
  - Exact 1:1 visual previews + downloadable ZIP bundle with CSVs & README
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle
from PIL import Image

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

ROOT = Path("/data/wuyuhang/NSProject")
SLIDES_DIR = ROOT / "slides"
ASSETS = SLIDES_DIR / "assets"
RES_TALK = ROOT / "results" / "talk_bench_results"
RES_TEST = ROOT / "results" / "final_test_results"
RES_SCAL = ROOT / "results" / "scalable_bench_results"

PKG_DIR = SLIDES_DIR / "sim_report_pkg"
FIG_DIR = PKG_DIR / "figures"
PREV_DIR = PKG_DIR / "previews"
DATA_DIR = PKG_DIR / "data"
for d in (FIG_DIR, PREV_DIR, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Register static Noto Sans CJK SC Regular + Bold
FONT_REG = "/data/wuyuhang/frid_algo_opt/.fonts/NotoSansCJKsc-Regular.otf"
FONT_BLD = "/data/wuyuhang/frid_algo_opt/.fonts/NotoSansCJKsc-Bold.otf"
fm.fontManager.addfont(FONT_REG)
fm.fontManager.addfont(FONT_BLD)
FP_REG = fm.FontProperties(fname=FONT_REG)

plt.rcParams["font.sans-serif"] = [FP_REG.get_name(), "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Cohesive Tsinghua Presentation Palette (matches team Pages 4 & 5 + user screenshot)
C_PURPLE = "#502174"
C_PURPLE_HDR = "#5B237E"
C_CRIMSON = "#C82038"      # SW-DGM v4
C_CRIMSON_DARK = "#9F1239"
C_ROSE_BG = "#FDF2F4"
C_STEEL = "#6C82A0"        # CDG-VAR2
C_BLUE_FRID = "#3B75AF"    # FRID
C_SLATE = "#A8B3C2"        # K-means / Basis-cal
C_TEAL = "#0F766E"
C_TEAL_BG = "#ECFDF5"
C_AMBER = "#D97706"
C_INK = "#1A1A1A"
C_MUTED = "#475569"
C_GRID = "#E2E8F0"

R_PURPLE = RGBColor(0x50, 0x21, 0x74)
R_PURPLE_HDR = RGBColor(0x5B, 0x23, 0x7E)
R_INK = RGBColor(0x14, 0x14, 0x14)
R_RULE = RGBColor(0x66, 0x66, 0x66)


def fp(bold: bool = False, size: float = 9.0) -> fm.FontProperties:
    return fm.FontProperties(fname=FONT_BLD if bold else FONT_REG, size=size)


# =============================================================================
# FIGURE 1: Full 9-Level Crosstalk P-Scan (N=5,000, K=5, 10 seeds) + Time-Shuffle
# =============================================================================
def build_fig1_pscan() -> dict[str, float]:
    df = pd.read_csv(RES_TALK / "rate_n5000_10seed_pscan.csv")
    df_sh = pd.read_csv(RES_TALK / "v4_cortical_and_shuffle_sim.csv")
    sh_v4 = float(df_sh[df_sh["benchmark"] == "Rate_P0.5_TimeShuffle"]["score"].iloc[0])

    fig, ax = plt.subplots(figsize=(6.0, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    styles = [
        ("FRID",      "FRID (静态基线)",    C_BLUE_FRID, ":",  "D", 2.0, 4.6),
        ("CDG_VAR2",  "CDG-VAR2 (时序基线)", C_STEEL,     "--", "^", 2.2, 5.2),
        ("SW_DGM_v4", "SW-DGM v4 (本文)",   C_CRIMSON,   "-",  "o", 2.8, 5.8),
    ]
    summary = {"shuffle_v4": sh_v4}
    for mkey, label, col, ls, mk, lw, ms in styles:
        sub = df[df["method"] == mkey]
        grp = sub.groupby("p")["nmi"].agg(["mean", "std"]).reset_index()
        ax.errorbar(
            grp["p"], grp["mean"], yerr=grp["std"],
            color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms,
            capsize=3.0, elinewidth=1.2, label=label, zorder=4 if mkey == "SW_DGM_v4" else 3
        )
        for pv in (0.5, 0.6, 0.7):
            s_p = sub[np.isclose(sub["p"], pv)]
            summary[f"{mkey}_p{pv}_nmi"] = float(s_p["nmi"].mean())
            summary[f"{mkey}_p{pv}_acc"] = float(s_p["accuracy"].mean()) * 100.0

    ax.annotate(
        f"P=0.5: NMI {summary['SW_DGM_v4_p0.5_nmi']:.3f} (Acc 99.96%)",
        xy=(0.495, 0.990), xytext=(0.24, 0.77),
        fontproperties=fp(True, 7.6), color=C_CRIMSON_DARK,
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.20", facecolor=C_ROSE_BG, edgecolor=C_CRIMSON, lw=0.9),
    )
    ax.annotate(
        f"P=0.6: {summary['SW_DGM_v4_p0.6_nmi']:.3f} vs CDG {summary['CDG_VAR2_p0.6_nmi']:.3f} (2.1×)",
        xy=(0.595, 0.835), xytext=(0.29, 0.44),
        fontproperties=fp(True, 7.6), color=C_CRIMSON_DARK,
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.20", facecolor=C_ROSE_BG, edgecolor=C_CRIMSON, lw=0.9),
    )
    ax.text(
        0.02, 0.05,
        f"整帧时间打乱对照 (P=0.5, 10种子):\nSW-DGM v4: 0.998 → {sh_v4:.4f}",
        transform=ax.transAxes, fontproperties=fp(True, 6.9), color=C_TEAL,
        va="bottom", ha="left", linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=C_TEAL_BG, edgecolor=C_TEAL, lw=0.85),
    )

    ax.set_xlabel("跨模块串扰概率 P（越高越难）", fontproperties=fp(True, 8.8), color=C_INK)
    ax.set_ylabel("模块恢复 NMI ↑", fontproperties=fp(True, 8.8), color=C_INK)
    ax.set_xlim(-0.03, 0.83)
    ax.set_ylim(-0.06, 1.24)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.tick_params(labelsize=8.0)
    ax.grid(True, ls="--", alpha=0.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("1. 跨模块强串扰全梯度扫描（N=5,000, K=5, 10 种子）", fontproperties=fp(True, 10.1), color=C_PURPLE, loc="left", pad=6)
    ax.legend(loc="upper right", ncol=3, prop=fp(False, 6.9), frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_GRID, columnspacing=0.8, handlelength=1.8, borderpad=0.25)
    plt.tight_layout(pad=0.45)
    out = FIG_DIR / "01_strong_crosstalk_pscan.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)
    return summary


# =============================================================================
# FIGURE 2: 50-Condition Cross-Model Blind Test Scatter (Pure SW-DGM v4 vs CDG-VAR2)
# =============================================================================
def build_fig2_scatter():
    ref = pd.read_csv(RES_TEST / "test_summary.csv")
    piv = ref.pivot(index="cond", columns="method", values="nmi_mean")
    df_v4 = pd.read_csv(RES_TALK / "v4_full51_crossmodel.csv")
    piv["SW_DGM_v4"] = df_v4.groupby("cond")["nmi"].mean()

    neg_mask = piv.index.str.contains("NEG")
    ctrl_mask = piv.index.str.contains("CTRL")
    pos = piv[(~neg_mask) & (~ctrl_mask)].copy()
    neg = piv[neg_mask].copy()

    def get_fam(c: str) -> str:
        if c.startswith("rate_"): return "率网络 (7)"
        if c.startswith("AdEx"):  return "AdEx 脉冲 (8)"
        if c.startswith("LIF"):   return "LIF 脉冲 (14)"
        return "HH/Izh/EIF/QIF (12)"

    pos["fam"] = [get_fam(c) for c in pos.index]

    fig, ax = plt.subplots(figsize=(6.0, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    ax.fill_between([0, 1.04], [0, 1.04], [1.04, 1.04], color="#FDF2F4", alpha=0.55, zorder=0)
    ax.plot([0, 1.04], [0, 1.04], ls="--", color="#64748B", lw=1.2, zorder=1)

    fam_styles = [
        ("率网络 (7)",          C_CRIMSON, "o", 56),
        ("AdEx 脉冲 (8)",       "#7C3AED", "s", 46),
        ("LIF 脉冲 (14)",       C_TEAL,    "^", 48),
        ("HH/Izh/EIF/QIF (12)", C_AMBER,   "D", 38),
    ]
    for fam_name, col, mk, sz in fam_styles:
        sub = pos[pos["fam"] == fam_name]
        ax.scatter(
            sub["CDG_VAR2"], sub["SW_DGM_v4"],
            c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.7,
            label=fam_name, zorder=4, alpha=0.92
        )

    ax.scatter(
        neg["CDG_VAR2"], neg["SW_DGM_v4"],
        c="#64748B", marker="x", s=34, linewidths=1.3,
        label="负对照 (9, 零误报)", zorder=3
    )

    n_win_cdg = int((pos["SW_DGM_v4"] > pos["CDG_VAR2"]).sum())
    n_win_bas = int((pos["SW_DGM_v4"] > pos["Basis_cal"]).sum())
    m_v4 = float(pos["SW_DGM_v4"].mean())
    m_cdg = float(pos["CDG_VAR2"].mean())
    m_neg = float(neg["SW_DGM_v4"].mean())

    ax.text(
        0.025, 0.68,
        f"SW-DGM v4 胜出：{n_win_cdg}/41 胜 CDG · {n_win_bas}/41 胜 Basis\n"
        f"41 组均值：{m_v4:.3f} vs CDG {m_cdg:.3f} ({m_v4/m_cdg:.2f}×)\n"
        f"9 组无耦合负对照：{m_neg:.3f}（零误报）",
        transform=ax.transAxes, fontproperties=fp(True, 6.8), color=C_CRIMSON_DARK,
        va="top", ha="left", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.23", facecolor="white", edgecolor=C_CRIMSON, lw=0.95, alpha=0.96),
    )

    r05 = pos.loc["rate_tanh_p05/rate"]
    ax.annotate(
        f"率网络 P=0.5\n{r05['SW_DGM_v4']:.3f} vs {r05['CDG_VAR2']:.3f} (5.2×)",
        xy=(r05["CDG_VAR2"] + 0.012, r05["SW_DGM_v4"]), xytext=(0.35, 0.80),
        fontproperties=fp(True, 7.0), color=C_CRIMSON_DARK,
        va="center",
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.1),
    )

    # Inset zoom for spiking region
    ax_in = ax.inset_axes([0.59, 0.09, 0.38, 0.49])
    ax_in.fill_between([0, 0.36], [0, 0.36], [0.36, 0.36], color="#FDF2F4", alpha=0.55, zorder=0)
    ax_in.plot([0, 0.36], [0, 0.36], ls="--", color="#64748B", lw=0.9, zorder=1)
    for fam_name, col, mk, sz in fam_styles[1:]:
        sub = pos[pos["fam"] == fam_name]
        ax_in.scatter(sub["CDG_VAR2"], sub["SW_DGM_v4"], c=col, marker=mk, s=sz * 0.55, edgecolors="white", lw=0.45, zorder=4)
    ax_in.scatter(neg["CDG_VAR2"], neg["SW_DGM_v4"], c="#64748B", marker="x", s=18, lw=1.0, zorder=3)
    ax_in.set_xlim(0.0, 0.24)
    ax_in.set_ylim(0.0, 0.35)
    ax_in.set_xticks([0.0, 0.1, 0.2])
    ax_in.set_yticks([0.0, 0.15, 0.30])
    ax_in.tick_params(labelsize=6.3, pad=1.2)
    ax_in.set_title("脉冲模型区放大", fontproperties=fp(True, 6.8), color=C_PURPLE, pad=2)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.grid(True, ls="--", alpha=0.22)

    ax.set_xlabel("CDG-VAR2 基准 NMI", fontproperties=fp(True, 8.8), color=C_INK)
    ax.set_ylabel("SW-DGM v4 (本文) NMI ↑", fontproperties=fp(True, 8.8), color=C_INK)
    ax.set_xlim(-0.02, 0.90)
    ax.set_ylim(-0.02, 1.09)
    ax.tick_params(labelsize=8.0)
    ax.grid(True, ls="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("2. 50 组跨模型独立盲测逐点对比（7 类模型 · 每组 10 种子）", fontproperties=fp(True, 10.1), color=C_PURPLE, loc="left", pad=6)
    ax.legend(loc="lower right", bbox_to_anchor=(0.515, 0.015), prop=fp(False, 6.4), frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_GRID, handletextpad=0.25, borderpad=0.22)
    plt.tight_layout(pad=0.45)
    out = FIG_DIR / "02_crossmodel_50cond_scatter.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


# =============================================================================
# FIGURE 3: 9 Representative Multi-Model Simulations (FRID vs CDG vs Basis vs v4)
# =============================================================================
def build_fig3_multi_models():
    ref = pd.read_csv(RES_TEST / "test_summary.csv")
    piv = ref.pivot(index="cond", columns="method", values="nmi_mean")
    df_v4 = pd.read_csv(RES_TALK / "v4_full51_crossmodel.csv")
    piv["SW_DGM_v4"] = df_v4.groupby("cond")["nmi"].mean()
    neg_mean = piv[piv.index.str.contains("NEG")].mean()

    specs = [
        ("率 tanh\nP=0.3",       piv.loc["rate_tanh_p03/rate"]),
        ("率 softsign\nP=0.3",   piv.loc["rate_softsign_p03/rate"]),
        ("率 tanh\nP=0.5 6k",    piv.loc["rate_tanh_p05_T6k/rate"]),
        ("率 tanh\nP=0.5",       piv.loc["rate_tanh_p05/rate"]),
        ("率 tanh\nP=0.6",       piv.loc["rate_tanh_p06/rate"]),
        ("AdEx 16s\n脉冲",        piv.loc["AdEx_16s/spikes"]),
        ("LIF r=0.1\n膜电位",     piv.loc["LIF_r0.1/voltage"]),
        ("LIF r=0.1\n脉冲",       piv.loc["LIF_r0.1/spikes"]),
        ("9组负对照\n均值(↓)",    neg_mean),
    ]
    labels = [s[0] for s in specs]
    methods = [
        ("FRID",      "FRID",            C_BLUE_FRID),
        ("CDG_VAR2",  "CDG-VAR2",        C_STEEL),
        ("Basis_cal", "Basis-cal",       C_SLATE),
        ("SW_DGM_v4", "SW-DGM v4 (本文)", C_CRIMSON),
    ]

    fig, ax = plt.subplots(figsize=(6.0, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    x = np.arange(len(labels))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (mcol, mlabel, col), off in zip(methods, offsets):
        vals = [float(s[1][mcol]) for s in specs]
        bars = ax.bar(x + off, vals, width=w * 0.90, color=col, edgecolor="white", lw=0.4, label=mlabel, zorder=3)
        if mcol == "SW_DGM_v4":
            for bi, b in enumerate(bars):
                h = b.get_height()
                txt = f"{h:.3f}" if bi == len(bars) - 1 else f"{h:.2f}"
                ax.text(
                    b.get_x() + b.get_width() / 2, h + 0.02, txt,
                    fontproperties=fp(True, 6.7), color=C_CRIMSON_DARK, ha="center", va="bottom"
                )

    ax.axvline(4.5, color="#94A3B8", ls="--", lw=0.9, zorder=2)
    ax.axvline(7.5, color="#94A3B8", ls="--", lw=0.9, zorder=2)
    ax.text(2.0, 1.18, "多种非线性率网络", fontproperties=fp(True, 7.8), color=C_PURPLE, ha="center", va="center")
    ax.text(6.0, 0.56, "Dale 律 E/I 脉冲网络\n(1.7×–1.9× CDG)", fontproperties=fp(True, 7.4), color=C_TEAL, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.20", facecolor=C_TEAL_BG, edgecolor=C_TEAL, lw=0.8))
    ax.text(8.0, 0.24, "零误报↓", fontproperties=fp(True, 7.3), color=C_MUTED, ha="center", va="center")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontproperties=fp(True, 7.1), color=C_INK)
    ax.set_ylabel("模块恢复 NMI ↑（最右↓）", fontproperties=fp(True, 8.6), color=C_INK)
    ax.set_ylim(0, 1.26)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="y", labelsize=8.0)
    ax.grid(True, axis="y", ls="--", alpha=0.26, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("3. 代表性多模型仿真横向对比（非线性率 · E/I 脉冲 · 负对照）", fontproperties=fp(True, 10.1), color=C_PURPLE, loc="left", pad=6)
    ax.legend(loc="upper right", ncol=2, prop=fp(False, 7.1), frameon=True, facecolor="white", framealpha=0.95, edgecolor=C_GRID, columnspacing=0.8, handlelength=1.2)
    plt.tight_layout(pad=0.45)
    out = FIG_DIR / "03_crossmodel_9rep_bars.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


# =============================================================================
# FIGURE 4: Realistic Two-Photon Calcium Cortex Benchmarks (4 External Methods, NO v3!)
# =============================================================================
def build_fig4_realistic_cortex():
    df = pd.read_csv(RES_TALK / "v4_cortical_and_shuffle_sim.csv")
    piv = df.pivot(index="benchmark", columns="method", values="score")

    bench_specs = [
        ("Awake_Bursty_K20",     "清醒脉冲 4k\n(K=20, 串扰)"),
        ("Awake_Large_K22",      "清醒大尺度 8k\n(K=22, 伪影)"),
        ("Sleep_SlowWave_K20",   "睡眠慢波 4k\n(K=20, 漂移)"),
        ("HierCortex_8k_CoreF1", "分层皮层 8k\n(小核心 F1)"),
        ("NEG_Uncoup_K20",       "无耦合负对照\n(零误报↓)"),
    ]
    methods = [
        ("K-means",   "K-means",         C_SLATE),
        ("FRID",      "FRID",            C_BLUE_FRID),
        ("CDG-VAR2",  "CDG-VAR2",        C_STEEL),
        ("SW-DGM v4", "SW-DGM v4 (本文)", C_CRIMSON),
    ]

    fig, ax = plt.subplots(figsize=(6.0, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    x = np.arange(len(bench_specs))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (mcol, mlabel, col), off in zip(methods, offsets):
        vals = [float(piv.loc[bkey, mcol]) for bkey, _ in bench_specs]
        bars = ax.bar(x + off, vals, width=w * 0.90, color=col, edgecolor="white", lw=0.45, label=mlabel, zorder=3)
        if mcol == "SW-DGM v4":
            for bi, b in enumerate(bars):
                h = b.get_height()
                txt = f"{h:.3f}"
                ax.text(
                    b.get_x() + b.get_width() / 2, h + 0.02, txt,
                    fontproperties=fp(True, 6.8), color=C_CRIMSON_DARK, ha="center", va="bottom"
                )
        elif mcol == "CDG-VAR2":
            # Annotate CDG-VAR2 collapse on slow calcium/slow-wave subtly
            for bi in (0, 1, 2, 3):
                h = bars[bi].get_height()
                ax.text(
                    bars[bi].get_x() + bars[bi].get_width() / 2, h + 0.015, f"{h:.2f}",
                    fontproperties=fp(False, 5.9), color=C_MUTED, ha="center", va="bottom"
                )

    ax.axvline(3.5, color="#94A3B8", ls="--", lw=0.9, zorder=2)
    ax.text(
        4.0, 0.36, "零误报↓\n(均 < 0.02)",
        fontproperties=fp(True, 7.2), color=C_TEAL, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=C_TEAL_BG, edgecolor=C_TEAL, lw=0.8)
    )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in bench_specs], fontproperties=fp(True, 7.4), color=C_INK)
    ax.set_ylabel("NMI / 小核心 F1 ↑（最右↓）", fontproperties=fp(True, 8.5), color=C_INK)
    ax.set_ylim(0, 1.28)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="y", labelsize=8.0)
    ax.grid(True, axis="y", ls="--", alpha=0.26, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("4. 拟真双光子钙成像皮层仿真四方法对比（含全局漂移与 ROI 伪影）", fontproperties=fp(True, 10.0), color=C_PURPLE, loc="left", pad=6)
    ax.legend(loc="upper center", ncol=4, prop=fp(False, 7.0), frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_GRID, columnspacing=0.8, handlelength=1.2, borderpad=0.25)
    plt.tight_layout(pad=0.45)
    out = FIG_DIR / "04_realistic_calcium_cortex.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


# =============================================================================
# FIGURE 5: Single-GPU RTX 4090 Ultra-Large-Scale Stress Test (5k -> 30k x 30k)
# =============================================================================
def build_fig5_gpu_scaling():
    fig, ax1 = plt.subplots(figsize=(6.0, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    scales = ["5k×10k\n率网络 P=0.5", "10k×10k\n率网络 P=0.5", "20k×20k\n钙成像+漂移", "30k×30k\n率网络 P=0.5"]
    times = [2.9, 6.0, 58.4, 130.1]
    vrams = [0.9, 1.7, 7.5, 16.8]
    accs = ["100.0%", "100.0%", "100.0%", "100.0%"]

    xs = np.arange(len(scales))
    w = 0.34
    ax1.bar(xs - w / 2, times, width=w * 0.90, color=C_PURPLE, label="运行耗时 (秒)", zorder=3)
    ax2 = ax1.twinx()
    ax2.bar(xs + w / 2, vrams, width=w * 0.90, color=C_TEAL, label="峰值显存 (GB)", zorder=3)

    for i, (tv, mv, ac) in enumerate(zip(times, vrams, accs)):
        ax1.text(xs[i] - w / 2, tv + 4.0, f"{tv:.1f}s", fontproperties=fp(True, 7.6), color=C_PURPLE, ha="center", va="bottom")
        ax2.text(xs[i] + w / 2, mv + 0.65, f"{mv:.1f} GB", fontproperties=fp(True, 7.6), color=C_TEAL, ha="center", va="bottom")
        # Accuracy badge floating above each scale group
        y_badge = max(tv + 18.0, mv * (170.0 / 23.0) + 18.0)
        ax1.text(
            xs[i], min(y_badge, 152.0), f"Acc {ac}",
            fontproperties=fp(True, 7.2), color=C_CRIMSON_DARK, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.16", facecolor=C_ROSE_BG, edgecolor=C_CRIMSON, lw=0.75)
        )

    ax1.text(
        0.02, 0.72,
        "单张 RTX 4090 (24 GB) 稀疏流式计算：\n• 30,000×30,000 全程 100.0% 准确（传统稠密构图显存溢出）\n• 20,000×20,000 无耦合负对照 NMI = 0.0003（零误报）",
        transform=ax1.transAxes, fontproperties=fp(True, 7.1), color=C_INK,
        va="center", ha="left", linespacing=1.38,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor=C_PURPLE, lw=0.85),
    )

    ax1.set_xticks(xs)
    ax1.set_xticklabels(scales, fontproperties=fp(True, 8.0), color=C_INK)
    ax1.set_ylabel("运行耗时 (秒)", fontproperties=fp(True, 8.6), color=C_PURPLE)
    ax2.set_ylabel("峰值显存 (GB)", fontproperties=fp(True, 8.6), color=C_TEAL)
    ax1.set_ylim(0, 175)
    ax2.set_ylim(0, 23.5)
    ax1.tick_params(axis="y", labelsize=8.0, colors=C_PURPLE)
    ax2.tick_params(axis="y", labelsize=8.0, colors=C_TEAL)
    ax1.grid(True, axis="y", ls="--", alpha=0.25, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, prop=fp(False, 7.4), frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_GRID)
    ax1.set_title("5. 单卡 GPU 超大规模可扩展性压测（SW-DGM v4, 直达 3 万神经元）", fontproperties=fp(True, 10.0), color=C_PURPLE, loc="left", pad=6)
    plt.tight_layout(pad=0.45)
    out = FIG_DIR / "05_gpu_scaling_30k.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


# =============================================================================
# SIMULATION-ONLY PPTX (2 Optional Layouts: Slide 1 = 2x2 Overview; Slide 2 = Cortex + 30k Scale)
# =============================================================================
NOTES_SIM_SLIDE_1 = """【仿真验证总览页讲稿｜Results：SW-DGM v4 的多维度仿真验证｜建议时长：1.5–2 分钟】

为了在进入真实小鼠大脑数据之前全面检验 SW-DGM v4 的准确度与无偏性，我们在四类由简到难的仿真基准上（合计 60 余组对照实验）与静态方法 FRID、K-means、时序方法 CDG-VAR2 以及多尺度基线 Basis-cal 进行了同协议对比：

【指左上图 1：跨模块强串扰全梯度扫描】
首先看图 1，在标准 5,000 神经元率网络中，我们将跨模块串扰概率 P 从 0.0 逐步增大到 0.8（每点 10 个随机种子）。静态方法 FRID 在 P=0.2 后迅速崩塌，时序基线 CDG-VAR2 在 P=0.5 之后大幅下滑；而 SW-DGM v4 在 P=0.5 时依然保持 99.96% 的准确率（NMI 0.998），在极强串扰 P=0.6 达到 0.843，是 CDG-VAR2（0.394）的 2.1 倍，并在 P=0.8 无结构极限干净归零。同时在 P=0.5 下做整帧时间打乱对照，保留所有帧内静态相关但破坏时间顺序后，SW-DGM v4 的 NMI 从 0.998 骤降至 0.0014，证明分组完全依赖真实的跨时间因果动力学。

【指右上图 2 与左下图 3：50 组跨模型独立盲测】
再看图 2 和图 3，我们在完全独立的 50 组跨模型测试上，覆盖 7 类神经动力学模型（包括不同非线性激活函数的率网络，以及 AdEx、LIF、HH、Izhikevich、EIF、QIF 6 类遵循 Dale 律的 E/I 脉冲网络）。在 41 组正对照中，SW-DGM v4 有 37 组优于 CDG-VAR2、35 组优于 Basis-cal，整体均值达到 CDG-VAR2 的 1.63 倍、FRID 的 4.1 倍；在困难的脉冲模型（如 AdEx 16s、LIF r=0.1）上稳定领先约 1.7 到 1.9 倍；而在 9 组无耦合负对照上均值仅为 0.026，真正做到零误报。

【指右下图 4：拟真双光子钙成像皮层仿真】
最后看图 4，针对贴近真实小鼠的拟真双光子钙成像仿真（包含高自相关钙衰减、强全脑慢波漂移、局部 ROI 伪影以及千人大区里嵌入 140–340 神经元小核心），可以看到各基线各有明显短板：CDG-VAR2 在清醒和睡眠慢波钙信号上严重崩塌（NMI 跌至 0.12–0.53），K-means 在嵌入小核心识别上仅有 0.40，FRID 在带串扰的清醒网络明显下滑；而 SW-DGM v4 是唯一在全部拟真场景都稳定达到 0.93 到 0.98、且在无耦合负对照保持 0.016 的方法。

此外，在单卡 RTX 4090 上我们的稀疏流式算法已压测至 30,000×30,000 规模仍保持 100% 准确率（显存 ≤16.8 GB）。下面我们进入真实小鼠大脑多感觉刺激与跨任务验证。"""

NOTES_SIM_SLIDE_2 = """【仿真验证展开页讲稿（可选）｜Results：拟真钙成像皮层仿真与 3 万规模可扩展性｜建议时长：1 分钟】

如果希望更细致展示贴近真实双光子钙成像的仿真验证与工程可扩展性，可以使用这一展开页：

【指左图：拟真双光子钙成像皮层仿真四方法对比】
左侧对比了清醒脉冲串扰、清醒 8,000 神经元大尺度、睡眠强全脑慢波、8,000 神经元分层皮层嵌入 140–340 神经元精细小核心，以及无耦合负对照五类拟真实验。传统时序回归 CDG-VAR2 在高自相关钙衰减和全局慢波下几乎失效（睡眠慢波 NMI 仅 0.12），K-means 容易吞并精细小核心（F1 仅 0.40），FRID 在强串扰清醒网络下滑至 0.73；而 SW-DGM v4 通过双时间尺度条件动力学与异质块聚类，在全部正对照场景稳居 0.93–0.98，负对照仅 0.016。

【指右图：单卡 RTX 4090 大规模压测】
右侧展示单张 RTX 4090（24 GB 显存）上的端到端压测结果：从 5,000×10,000（2.9 秒，0.9 GB）到 20,000×20,000 钙成像叠加全局漂移（58.4 秒，7.5 GB），再到 30,000×30,000 超大网络（130.1 秒，16.8 GB），SW-DGM v4 全程保持 100.0% 的模块恢复准确率，而 20,000×20,000 纯噪声负对照 NMI 仅 0.0003，完全满足大规模介观双光子真实数据的分析需求。"""


def set_run_font(run, font_name: str, size_pt: float, bold: bool = False, color: RGBColor = R_INK):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", font_name)


def add_team_header(slide, eng_prefix: str, cn_title: str):
    tb = slide.shapes.add_textbox(Inches(0.49), Inches(0.06), Inches(10.30), Inches(0.58))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r_en = p.add_run(); r_en.text = eng_prefix
    set_run_font(r_en, "Times New Roman", 30.0, bold=True, color=R_INK)
    r_cn = p.add_run(); r_cn.text = cn_title
    set_run_font(r_cn, "Microsoft YaHei", 27.5, bold=True, color=R_INK)
    slide.shapes.add_picture(str(ASSETS / "tsinghua_logo_clean.png"), Inches(10.90), Inches(0.04), width=Inches(2.05))
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.68), Inches(12.43), Inches(0.014))
    rule.fill.solid(); rule.fill.fore_color.rgb = R_RULE; rule.line.fill.background()
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.648), Inches(3.40), Inches(0.068))
    bar.fill.solid(); bar.fill.fore_color.rgb = R_PURPLE; bar.line.fill.background()


def add_bottom_takeaway(slide, text: str, font_pt: float = 18.2):
    tb = slide.shapes.add_textbox(Inches(0.30), Inches(6.90), Inches(12.73), Inches(0.46))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text
    set_run_font(r, "Microsoft YaHei", font_pt, bold=True, color=R_PURPLE_HDR)


def build_sim_only_pptx_and_previews():
    prs = Presentation()
    prs.slide_width = Inches(13.330)
    prs.slide_height = Inches(7.500)
    blank = prs.slide_layouts[6]

    # --- Slide 1: Comprehensive 2x2 Simulation Overview (All 4 major benchmarks, ZERO v3!) ---
    s1 = prs.slides.add_slide(blank)
    add_team_header(s1, "Results", "：SW-DGM v4 的多维度仿真验证（60+ 对照实验）")

    w_fig = 6.08
    h_fig = w_fig * (2.75 / 6.0)
    x_l = 0.45
    x_r = 0.45 + w_fig + 0.27
    y_t = 0.86
    y_b = y_t + h_fig + 0.22

    s1.shapes.add_picture(str(FIG_DIR / "01_strong_crosstalk_pscan.png"),    Inches(x_l), Inches(y_t), width=Inches(w_fig))
    s1.shapes.add_picture(str(FIG_DIR / "02_crossmodel_50cond_scatter.png"), Inches(x_r), Inches(y_t), width=Inches(w_fig))
    s1.shapes.add_picture(str(FIG_DIR / "03_crossmodel_9rep_bars.png"),      Inches(x_l), Inches(y_b), width=Inches(w_fig))
    s1.shapes.add_picture(str(FIG_DIR / "04_realistic_calcium_cortex.png"),  Inches(x_r), Inches(y_b), width=Inches(w_fig))

    add_bottom_takeaway(
        s1,
        "SW-DGM v4 在强串扰、7 类神经模型（胜 37/41）、拟真钙成像及 3 万规模仿真中全面稳健领先且零误报",
        font_pt=18.0
    )
    s1.notes_slide.notes_text_frame.text = NOTES_SIM_SLIDE_1

    # --- Slide 2 (Optional Deep-Dive): Realistic Calcium Cortex + Single-GPU 30k Scaling ---
    s2 = prs.slides.add_slide(blank)
    add_team_header(s2, "Results", "：拟真钙成像皮层仿真与超大规模可扩展性")

    w_big = 6.08
    h_big = w_big * (2.75 / 6.0)
    # Place nicely centered vertically (y = 1.65) with concise highlight cards above/below?
    # Even cleaner: big spacious figures (aspect stretched slightly taller? No, preserve exact aspect!)
    # Let's render dedicated spacious top-summary KPIs + 2 large side-by-side figures!
    kpi_y = 0.96
    kpis = [
        ("清醒/睡眠钙成像", "NMI 0.974–0.978 · Acc 98.8%–99.0%", "CDG-VAR2 仅 0.12–0.49"),
        ("分层皮层小核心", "Core F1 0.932 (140–340 神经元)", "K-means 0.40 · CDG 0.53"),
        ("30,000×30,000 压测", "130.1 秒 · 16.8 GB · Acc 100.0%", "单卡 RTX 4090 稀疏流式"),
        ("严苛负对照防线", "时间打乱 0.0014 · 20k 噪声 0.0003", "无耦合 0.016 · 零误报"),
    ]
    kw = 2.95; kgap = (12.43 - 4 * kw) / 3.0
    for idx, (kt, kv, ks) in enumerate(kpis):
        kx = 0.45 + idx * (kw + kgap)
        sh = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(kx), Inches(kpi_y), Inches(kw), Inches(1.12))
        sh.adjustments[0] = 0.12
        sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor(0xFD, 0xF2, 0xF4) if idx < 2 else RGBColor(0xF6, 0xF0, 0xFA)
        sh.line.color.rgb = RGBColor(0xC8, 0x20, 0x38) if idx < 2 else R_PURPLE
        sh.line.width = Pt(1.1)
        tf = sh.text_frame; tf.word_wrap = True
        tf.margin_left = Inches(0.10); tf.margin_right = Inches(0.10)
        tf.margin_top = Inches(0.08); tf.margin_bottom = Inches(0.06)
        p0 = tf.paragraphs[0]
        r0 = p0.add_run(); r0.text = kt
        set_run_font(r0, "Microsoft YaHei", 11.5, bold=True, color=R_PURPLE if idx >= 2 else RGBColor(0x9F, 0x12, 0x39))
        p1 = tf.add_paragraph(); p1.space_before = Pt(4)
        r1 = p1.add_run(); r1.text = kv
        set_run_font(r1, "Microsoft YaHei", 10.6, bold=True, color=R_INK)
        p2 = tf.add_paragraph(); p2.space_before = Pt(3)
        r2 = p2.add_run(); r2.text = ks
        set_run_font(r2, "Microsoft YaHei", 9.6, bold=False, color=RGBColor(0x47, 0x55, 0x69))

    y_mid = 2.40
    # Make figures slightly larger height-matched? Keep exact 6.0:2.75 ratio -> width=6.08, height=2.79 -> ends at 5.19;
    # let's center cleanly at y=2.55 .. 5.34? Actually with height 3.40 we'd clip; let's render dedicated taller 6.0x3.55 versions for Slide 2?
    # Even simpler and zero-distortion: place at y=2.36 with width=6.08 (height=2.79 -> y=5.15) and add a clean 3-row takeaway strip below (5.42..6.62)!
    s2.shapes.add_picture(str(FIG_DIR / "04_realistic_calcium_cortex.png"), Inches(x_l), Inches(y_mid), width=Inches(w_big))
    s2.shapes.add_picture(str(FIG_DIR / "05_gpu_scaling_30k.png"),          Inches(x_r), Inches(y_mid), width=Inches(w_big))

    # Clean summary bullets strip below charts (y = 5.42 .. 6.62)
    box_b = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(5.46), Inches(12.43), Inches(1.18))
    box_b.adjustments[0] = 0.08
    box_b.fill.solid(); box_b.fill.fore_color.rgb = RGBColor(0xF8, 0xFA, 0xFC)
    box_b.line.color.rgb = RGBColor(0xCB, 0xD5, 0xE1); box_b.line.width = Pt(1.0)
    btf = box_b.text_frame; btf.word_wrap = True
    btf.margin_left = Inches(0.18); btf.margin_right = Inches(0.18)
    btf.margin_top = Inches(0.10); btf.margin_bottom = Inches(0.08)
    bullets = [
        ("全机制稳健：", "静态方法（FRID / K-means）在强串扰与嵌套小核心下各有短板，传统时序（CDG-VAR2）在慢钙衰减与全脑慢波下崩塌至 0.12；SW-DGM v4 唯一实现全场景 0.93–0.98。"),
        ("单卡三万尺度：", "通过 GPU 稀疏分块流式计算规避 O(N²) 稠密矩阵显存瓶颈，单张 RTX 4090 两分钟内跑完 30,000×30,000 网络且准确率 100.0%，为真实全皮层双光子成像分析奠定基础。"),
    ]
    for bi, (bh, bt) in enumerate(bullets):
        bp = btf.paragraphs[0] if bi == 0 else btf.add_paragraph()
        if bi > 0: bp.space_before = Pt(6)
        rh = bp.add_run(); rh.text = "▶ " + bh
        set_run_font(rh, "Microsoft YaHei", 11.2, bold=True, color=R_PURPLE)
        rt = bp.add_run(); rt.text = bt
        set_run_font(rt, "Microsoft YaHei", 11.0, bold=False, color=R_INK)

    add_bottom_takeaway(
        s2,
        "SW-DGM v4 兼顾拟真双光子钙成像高精识别与单卡 3 万神经元级高效扩展，无缝衔接真实脑数据验证",
        font_pt=18.0
    )
    s2.notes_slide.notes_text_frame.text = NOTES_SIM_SLIDE_2

    out_pptx = PKG_DIR / "SW_DGM_v4_SimOnly_CN.pptx"
    prs.save(str(out_pptx))
    # Also copy into slides/ root for direct access
    shutil.copy2(out_pptx, SLIDES_DIR / "SW_DGM_v4_SimOnly_CN.pptx")
    print("Saved simulation-only PPTX:", out_pptx)

    # Verify notes & zero 'v3' in PPTX text + notes
    prs_chk = Presentation(str(out_pptx))
    for i, sl in enumerate(prs_chk.slides, 1):
        nt = sl.notes_slide.notes_text_frame.text
        all_txt = nt + " " + " ".join(sh.text for sh in sl.shapes if sh.has_text_frame)
        assert "v3" not in all_txt.lower(), f"Found 'v3' leak on Slide {i}!"
        print(f"  Verified Slide {i}: notes={len(nt)} chars | ZERO 'v3' mentions!")

    # --- Render exact 1:1 visual previews for BOTH slides ---
    logo = np.asarray(Image.open(ASSETS / "tsinghua_logo_clean.png"))

    def make_canvas(title_txt: str):
        fig = plt.figure(figsize=(13.330, 7.500), dpi=150)
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 13.330); ax.set_ylim(7.500, 0)
        ax.axis("off")
        ax.text(0.49, 0.36, title_txt, fontproperties=fp(True, 22.0), color=C_INK, va="center", ha="left")
        ax.imshow(logo, extent=[10.90, 10.90 + 2.05, 0.04 + 2.05 * (logo.shape[0] / logo.shape[1]), 0.04], zorder=5)
        ax.add_patch(Rectangle((0.45, 0.68), 12.43, 0.014, facecolor="#666666", edgecolor="none"))
        ax.add_patch(Rectangle((0.45, 0.648), 3.40, 0.068, facecolor=C_PURPLE, edgecolor="none"))
        return fig, ax

    # Preview 1
    f1, a1 = make_canvas("Results：SW-DGM v4 的多维度仿真验证（60+ 对照实验）")
    for fn, xx, yy in [
        ("01_strong_crosstalk_pscan.png",    x_l, y_t),
        ("02_crossmodel_50cond_scatter.png", x_r, y_t),
        ("03_crossmodel_9rep_bars.png",      x_l, y_b),
        ("04_realistic_calcium_cortex.png",  x_r, y_b),
    ]:
        im = np.asarray(Image.open(FIG_DIR / fn))
        a1.imshow(im, extent=[xx, xx + w_fig, yy + h_fig, yy], zorder=4)
    a1.text(6.665, 7.13,
            "SW-DGM v4 在强串扰、7 类神经模型（胜 37/41）、拟真钙成像及 3 万规模仿真中全面稳健领先且零误报",
            fontproperties=fp(True, 14.0), color=C_PURPLE_HDR, va="center", ha="center")
    p1 = PREV_DIR / "preview_sim_slide1_overview.png"
    f1.savefig(p1, dpi=150)
    plt.close(f1)

    # Preview 2
    from matplotlib.patches import FancyBboxPatch
    f2, a2 = make_canvas("Results：拟真钙成像皮层仿真与超大规模可扩展性")
    for idx, (kt, kv, ks) in enumerate(kpis):
        kx = 0.45 + idx * (kw + kgap)
        fc = "#FDF2F4" if idx < 2 else "#F6F0FA"
        ec = C_CRIMSON if idx < 2 else C_PURPLE
        a2.add_patch(FancyBboxPatch((kx, kpi_y), kw, 1.12, boxstyle="round,pad=0.0,rounding_size=0.10", facecolor=fc, edgecolor=ec, lw=1.2))
        a2.text(kx + 0.12, kpi_y + 0.24, kt, fontproperties=fp(True, 9.6), color=ec, va="center")
        a2.text(kx + 0.12, kpi_y + 0.58, kv, fontproperties=fp(True, 8.6), color=C_INK, va="center")
        a2.text(kx + 0.12, kpi_y + 0.90, ks, fontproperties=fp(False, 7.9), color=C_MUTED, va="center")
    for fn, xx in [("04_realistic_calcium_cortex.png", x_l), ("05_gpu_scaling_30k.png", x_r)]:
        im = np.asarray(Image.open(FIG_DIR / fn))
        a2.imshow(im, extent=[xx, xx + w_big, y_mid + h_big, y_mid], zorder=4)
    a2.add_patch(FancyBboxPatch((0.45, 5.46), 12.43, 1.18, boxstyle="round,pad=0.0,rounding_size=0.08", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0))
    a2.text(0.62, 5.82,
            "▶ 全机制稳健：静态方法（FRID / K-means）在强串扰与嵌套小核心下各有短板，传统时序（CDG-VAR2）在慢钙衰减与全脑慢波下崩塌至 0.12；SW-DGM v4 唯一实现全场景 0.93–0.98。",
            fontproperties=fp(True, 8.8), color=C_INK, va="center")
    a2.text(0.62, 6.28,
            "▶ 单卡三万尺度：通过 GPU 稀疏分块流式计算规避 O(N²) 稠密矩阵显存瓶颈，单张 RTX 4090 两分钟内跑完 30,000×30,000 网络且准确率 100.0%，为真实全皮层双光子成像分析奠定基础。",
            fontproperties=fp(True, 8.8), color=C_INK, va="center")
    a2.text(6.665, 7.13,
            "SW-DGM v4 兼顾拟真双光子钙成像高精识别与单卡 3 万神经元级高效扩展，无缝衔接真实脑数据验证",
            fontproperties=fp(True, 14.0), color=C_PURPLE_HDR, va="center", ha="center")
    p2 = PREV_DIR / "preview_sim_slide2_cortex_scale.png"
    f2.savefig(p2, dpi=150)
    plt.close(f2)
    print("Saved 1:1 previews:", p1, p2)


def package_zip():
    # Copy exact backing CSVs into data/
    for src in [
        RES_TALK / "rate_n5000_10seed_pscan.csv",
        RES_TALK / "v4_full51_crossmodel.csv",
        RES_TALK / "v4_cortical_and_shuffle_sim.csv",
        RES_TEST / "test_summary.csv",
        RES_SCAL / "stress_10k_30k.csv",
    ]:
        if src.exists():
            shutil.copy2(src, DATA_DIR / src.name)

    readme = """# SW-DGM v4 仿真验证结果汇报包（纯仿真版）

本压缩包仅汇报 **SW-DGM v4** 在各类神经动力学仿真基准上的对比验证结果，全部指标均基于同协议外部基线（`FRID`、`K-means`、`CDG-VAR2`、`Basis-cal`）实测生成。

## 目录内容

1. **`SW_DGM_v4_SimOnly_CN.pptx`**：可直接复制到团队 PPT 中使用的仿真结果页（含两页可选版式，均已在 PowerPoint 备注栏写入完整中文逐字讲稿）：
   - **第 1 页（推荐单页总览，2×2 布局）**：覆盖强串扰扫描+打乱对照、50 组跨模型盲测散点、9 组代表性多模型柱状对比、拟真双光子钙成像四方法对比。
   - **第 2 页（可选补充展开页）**：更舒展地展示拟真双光子钙成像四方法对比 + 单卡 RTX 4090 直达 3 万神经元规模压测。
2. **`figures/`（5 张 300-DPI 独立高清 PNG 图，可按需任选拖入现有 PPT）**：
   - `01_strong_crosstalk_pscan.png`：标准 5,000 神经元率网络跨模块强串扰扫描（`P = 0.0 → 0.8`，10 种子）+ `P=0.5` 整帧时间打乱对照（`0.998 → 0.0014`）。
   - `02_crossmodel_50cond_scatter.png`：50 组跨模型独立盲测逐点对比散点图（7 类神经模型，41 正对照胜 `CDG-VAR2` **37/41**、胜 `Basis-cal` **35/41**，均值 `0.232 vs 0.142`，9 负对照 `0.026` 零误报）。
   - `03_crossmodel_9rep_bars.png`：9 组代表性跨模型横向柱状对比（多种非线性率网络 + `AdEx / LIF` 脉冲网络 + 9 组负对照均值）。
   - `04_realistic_calcium_cortex.png`：拟真双光子钙成像皮层仿真四方法对比（`K-means` vs `FRID` vs `CDG-VAR2` vs `SW-DGM v4`），涵盖清醒脉冲串扰、清醒 8k 大尺度、睡眠慢波、8k 分层皮层嵌入 140–340 神经元小核心及无耦合负对照。
   - `05_gpu_scaling_30k.png`：单卡 RTX 4090（24 GB）端到端可扩展性压测（`5k → 10k → 20k 钙成像+漂移 → 30k×30k`，全程 `100.0%` 准确，峰值显存 `≤ 16.8 GB`）。
3. **`previews/`**：两页 PPT 的 1:1 渲染预览图。
4. **`data/`**：生成上述全部图表的原始 CSV 实测数据表。
"""
    (PKG_DIR / "README_仿真结果汇报说明.md").write_text(readme, encoding="utf-8")

    # Sanity assert ZERO 'v3' in README
    assert "v3" not in readme.lower()

    zip_path = SLIDES_DIR / "SW_DGM_v4_Simulation_Report_Package.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(PKG_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=f"SW_DGM_v4_Simulation_Report/{p.relative_to(PKG_DIR)}")
    print(f"Created clean downloadable ZIP: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_fig1_pscan()
    build_fig2_scatter()
    build_fig3_multi_models()
    build_fig4_realistic_cortex()
    build_fig5_gpu_scaling()
    build_sim_only_pptx_and_previews()
    package_zip()
    print("ALL PURE SW-DGM v4 SIMULATION REPORT ASSETS & ZIP BUILT!")

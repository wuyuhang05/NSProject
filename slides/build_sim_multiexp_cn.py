"""Generate 4 clean, high-legibility multi-experiment simulation comparison figures
matched to the user's minimalist Tsinghua Chinese PPT style (#C82038 crimson for SW-DGM,
#6C82A0 steel blue for CDG-VAR2, #94A3B8/#CBD5E1 slate for FRID/Basis, #502174 purple titles),
plus an upgraded 2-slide Chinese PPTX (SW_DGM_v4_2Slides_CN_v2.pptx) with embedded speaker notes
and exact 1:1 visual preview.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle, FancyBboxPatch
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
ASSETS_CN = SLIDES_DIR / "assets_cn"
ASSETS_CLEAN = SLIDES_DIR / "assets_cn_multiexp"
RES_TALK = ROOT / "results" / "talk_bench_results"
RES_TEST = ROOT / "results" / "final_test_results"
ASSETS_CLEAN.mkdir(parents=True, exist_ok=True)

# Register static Noto Sans CJK SC Regular + Bold
FONT_REG = "/data/wuyuhang/frid_algo_opt/.fonts/NotoSansCJKsc-Regular.otf"
FONT_BLD = "/data/wuyuhang/frid_algo_opt/.fonts/NotoSansCJKsc-Bold.otf"
fm.fontManager.addfont(FONT_REG)
fm.fontManager.addfont(FONT_BLD)
FP_REG = fm.FontProperties(fname=FONT_REG)

plt.rcParams["font.sans-serif"] = [FP_REG.get_name(), "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Exact palette matching the user's clean screenshot (media_1798571458360_89c4eb21.jpg)
C_PURPLE = "#502174"       # Tsinghua purple headers
C_PURPLE_HDR = "#5B237E"   # Bottom conclusion text
C_CRIMSON = "#C82038"      # SW-DGM / SW-DGM v4 (matches user's crimson bar!)
C_CRIMSON_DARK = "#A3162B"
C_ROSE_BG = "#FDF2F4"
C_STEEL = "#6C82A0"        # CDG-VAR2 (matches user's steel blue bar!)
C_BLUE_FRID = "#3B75AF"    # FRID (matches team Page 5 blue!)
C_SLATE_BASIS = "#A8B3C2"  # Basis-cal / v3
C_TEAL = "#0F766E"
C_TEAL_BG = "#ECFDF5"
C_AMBER = "#D97706"
C_INK = "#1A1A1A"
C_MUTED = "#475569"
C_GRID = "#E2E8F0"

# PPTX RGBColors
R_PURPLE = RGBColor(0x50, 0x21, 0x74)
R_PURPLE_HDR = RGBColor(0x5B, 0x23, 0x7E)
R_PURPLE_SEC = RGBColor(0x70, 0x30, 0xA0)
R_LAVENDER = RGBColor(0xF6, 0xF0, 0xFA)
R_AMBER = RGBColor(0xB4, 0x53, 0x09)
R_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
R_TEAL = RGBColor(0x0F, 0x76, 0x6E)
R_TEAL_BG = RGBColor(0xEC, 0xFD, 0xF5)
R_INK = RGBColor(0x14, 0x14, 0x14)
R_SLATE = RGBColor(0x33, 0x41, 0x55)
R_RULE = RGBColor(0x66, 0x66, 0x66)


def fp(bold: bool = False, size: float = 9.0) -> fm.FontProperties:
    return fm.FontProperties(fname=FONT_BLD if bold else FONT_REG, size=size)


def fig1_pscan() -> dict[str, float]:
    """Fig 1: Full 9-level P-scan (P=0.0..0.8, N=5,000, K=5, 10 seeds) + Time-Shuffle badge."""
    df = pd.read_csv(RES_TALK / "rate_n5000_10seed_pscan.csv")
    fig, ax = plt.subplots(figsize=(6.0, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    styles = [
        ("FRID",      "FRID (静态基线)",   C_BLUE_FRID, ":",  "D", 2.0, 4.6),
        ("CDG_VAR2",  "CDG-VAR2 (时序基线)", C_STEEL,     "--", "^", 2.2, 5.2),
        ("SW_DGM_v4", "SW-DGM v4 (本文)",  C_CRIMSON,   "-",  "o", 2.8, 5.8),
    ]
    summary = {}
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

    # Highlight P=0.5 & P=0.6 cleanly in whitespace (zero curve or legend overlap!)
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
    # Compact 2-line Time-shuffle pill inside P=0.0..0.28 open whitespace
    ax.text(
        0.02, 0.05,
        "整帧时间打乱对照 (P=0.5):\nSW-DGM v4: 1.000 → 0.001",
        transform=ax.transAxes, fontproperties=fp(True, 7.1), color=C_TEAL,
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
    ax.set_title("1. 跨模块强串扰全梯度扫描（N=5,000, K=5, 10 种子）", fontproperties=fp(True, 10.2), color=C_PURPLE, loc="left", pad=6)
    ax.legend(loc="upper right", ncol=3, prop=fp(False, 6.9), frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_GRID, columnspacing=0.8, handlelength=1.8, borderpad=0.25)
    plt.tight_layout(pad=0.45)
    out = ASSETS_CLEAN / "fig_clean_1_pscan.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)
    return summary


def fig2_scatter41():
    """Fig 2: All 41 positive conditions (7 neural models) + 9 negative controls: SW-DGM vs CDG-VAR2."""
    df = pd.read_csv(RES_TEST / "test_summary.csv")
    piv = df.pivot(index="cond", columns="method", values="nmi_mean")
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

    # Shaded upper triangle ("SW-DGM 胜出区")
    ax.fill_between([0, 1.04], [0, 1.04], [1.04, 1.04], color="#FDF2F4", alpha=0.55, zorder=0)
    ax.plot([0, 1.04], [0, 1.04], ls="--", color="#64748B", lw=1.2, zorder=1)

    fam_styles = [
        ("率网络 (7)",         C_CRIMSON,   "o", 56),
        ("AdEx 脉冲 (8)",      "#7C3AED",   "s", 46),
        ("LIF 脉冲 (14)",      C_TEAL,      "^", 48),
        ("HH/Izh/EIF/QIF (12)", C_AMBER,    "D", 38),
    ]
    for fam_name, col, mk, sz in fam_styles:
        sub = pos[pos["fam"] == fam_name]
        ax.scatter(
            sub["CDG_VAR2"], sub["SW_DGM"],
            c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.7,
            label=fam_name, zorder=4, alpha=0.92
        )

    # 9 negative controls
    ax.scatter(
        neg["CDG_VAR2"], neg["SW_DGM"],
        c="#64748B", marker="x", s=34, linewidths=1.3,
        label="负对照 (9, 零误报)", zorder=3
    )

    # Highlight win-rate badge in pure open middle-left whitespace (y=0.45..0.72, ZERO dots!)
    n_win = int((pos["SW_DGM"] > pos["CDG_VAR2"]).sum())
    ax.text(
        0.025, 0.68,
        f"SW-DGM 胜出：{n_win} / {len(pos)} 组胜 CDG\n"
        f"41 组均值：0.231 vs 0.142 (1.63×)\n"
        f"9 组无耦合负对照：0.027（零误报）",
        transform=ax.transAxes, fontproperties=fp(True, 7.0), color=C_CRIMSON_DARK,
        va="top", ha="left", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=C_CRIMSON, lw=0.95, alpha=0.96),
    )

    # Call out dramatic rate P=0.5 point in pure open whitespace to its right
    r05 = pos.loc["rate_tanh_p05/rate"]
    ax.annotate(
        "率网络 P=0.5\n0.817 vs 0.157 (5.2×)",
        xy=(r05["CDG_VAR2"] + 0.012, r05["SW_DGM"]), xytext=(0.35, 0.80),
        fontproperties=fp(True, 7.0), color=C_CRIMSON_DARK,
        va="center",
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.1),
    )

    # Inset zoom for the [0, 0.36] spiking region! (shifted slightly right to clear legend)
    ax_in = ax.inset_axes([0.59, 0.09, 0.38, 0.49])
    ax_in.fill_between([0, 0.36], [0, 0.36], [0.36, 0.36], color="#FDF2F4", alpha=0.55, zorder=0)
    ax_in.plot([0, 0.36], [0, 0.36], ls="--", color="#64748B", lw=0.9, zorder=1)
    for fam_name, col, mk, sz in fam_styles[1:]:
        sub = pos[pos["fam"] == fam_name]
        ax_in.scatter(sub["CDG_VAR2"], sub["SW_DGM"], c=col, marker=mk, s=sz * 0.55, edgecolors="white", lw=0.45, zorder=4)
    ax_in.scatter(neg["CDG_VAR2"], neg["SW_DGM"], c="#64748B", marker="x", s=18, lw=1.0, zorder=3)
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
    ax.set_ylabel("SW-DGM (本文) NMI ↑", fontproperties=fp(True, 8.8), color=C_INK)
    ax.set_xlim(-0.02, 0.90)
    ax.set_ylim(-0.02, 1.09)
    ax.tick_params(labelsize=8.0)
    ax.grid(True, ls="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("2. 50 组跨模型独立盲测逐点对比（7 类模型 · 每组 10 种子）", fontproperties=fp(True, 10.2), color=C_PURPLE, loc="left", pad=6)
    ax.legend(loc="lower right", bbox_to_anchor=(0.515, 0.015), prop=fp(False, 6.4), frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_GRID, handletextpad=0.25, borderpad=0.22)
    plt.tight_layout(pad=0.45)
    out = ASSETS_CLEAN / "fig_clean_2_scatter41.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


def fig3_multi_models_bar():
    """Fig 3: 8 representative diverse simulation experiments + 9 negative controls grouped bar chart."""
    df = pd.read_csv(RES_TEST / "test_summary.csv")
    piv = df.pivot(index="cond", columns="method", values="nmi_mean")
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
        ("FRID",      "FRID",         C_BLUE_FRID),
        ("CDG_VAR2",  "CDG-VAR2",     C_STEEL),
        ("Basis_cal", "Basis-cal",    C_SLATE_BASIS),
        ("SW_DGM",    "SW-DGM (本文)", C_CRIMSON),
    ]

    fig, ax = plt.subplots(figsize=(6.0, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    x = np.arange(len(labels))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (mcol, mlabel, col), off in zip(methods, offsets):
        vals = [float(s[1][mcol]) for s in specs]
        bars = ax.bar(x + off, vals, width=w * 0.90, color=col, edgecolor="white", lw=0.4, label=mlabel, zorder=3)
        if mcol == "SW_DGM":
            for bi, b in enumerate(bars):
                h = b.get_height()
                txt = f"{h:.3f}" if bi == len(bars) - 1 else f"{h:.2f}"
                ax.text(
                    b.get_x() + b.get_width() / 2, h + 0.02, txt,
                    fontproperties=fp(True, 6.7), color=C_CRIMSON_DARK, ha="center", va="bottom"
                )

    # Subtle group dividers: Rate | Spiking (Dale) | Neg controls
    ax.axvline(4.5, color="#94A3B8", ls="--", lw=0.9, zorder=2)
    ax.axvline(7.5, color="#94A3B8", ls="--", lw=0.9, zorder=2)
    ax.text(2.0, 1.18, "多种非线性率网络", fontproperties=fp(True, 7.8), color=C_PURPLE, ha="center", va="center")
    ax.text(6.0, 0.56, "Dale 律 E/I 脉冲网络\n(1.8×–2.0× CDG)", fontproperties=fp(True, 7.4), color=C_TEAL, ha="center", va="center",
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
    ax.set_title("3. 代表性多模型仿真横向对比（不同激活 · E/I 脉冲 · 负对照）", fontproperties=fp(True, 10.2), color=C_PURPLE, loc="left", pad=6)
    ax.legend(loc="upper right", ncol=2, prop=fp(False, 7.2), frameon=True, facecolor="white", framealpha=0.95, edgecolor=C_GRID, columnspacing=0.9, handlelength=1.2)
    plt.tight_layout(pad=0.45)
    out = ASSETS_CLEAN / "fig_clean_3_multi_models.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


def fig4_cortex_and_scale():
    """Fig 4: Left = Realistic GCaMP6s hierarchical cortex (v3 vs v4) + Awake/Sleep/NEG;
    Right = RTX 4090 GPU scaling up to 30k x 30k (all 100.0% accuracy)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.0, 2.75), dpi=300,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.34}
    )
    fig.patch.set_facecolor("white")

    # Left: Realistic cortical simulations (v3 vs v4)
    cats = ["Ca99 8k\n小核心F1", "Ca99 12k\n小核心F1", "清醒 8k\nK=22", "睡眠\nK=20", "无耦合\n负对照↓"]
    v3 = [0.464, 0.787, 0.978, 0.975, 0.015]
    v4 = [0.995, 1.000, 0.978, 0.975, 0.015]
    x = np.arange(len(cats))
    w = 0.36
    ax1.bar(x - w / 2, v3, width=w * 0.90, color=C_SLATE_BASIS, label="SW-DGM v3", zorder=3)
    ax1.bar(x + w / 2, v4, width=w * 0.90, color=C_CRIMSON, label="SW-DGM v4 (本文)", zorder=3)
    for i in range(len(cats)):
        if i < 2:
            ax1.text(x[i] - w / 2, v3[i] + 0.025, f"{v3[i]:.2f}", fontproperties=fp(False, 6.2), color=C_MUTED, ha="center", va="bottom")
        ax1.text(x[i] + w / 2, v4[i] + 0.025, f"{v4[i]:.3f}",
                 fontproperties=fp(True, 6.1), color=C_CRIMSON_DARK, ha="center", va="bottom")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontproperties=fp(True, 6.8), color=C_INK)
    ax1.set_ylabel("F1 / NMI", fontproperties=fp(True, 8.2), color=C_INK)
    ax1.set_ylim(0, 1.34)
    ax1.set_yticks([0.0, 0.5, 1.0])
    ax1.tick_params(axis="y", labelsize=7.5)
    ax1.grid(True, axis="y", ls="--", alpha=0.25, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", ncol=2, prop=fp(False, 6.5), frameon=True, facecolor="white", framealpha=0.95, edgecolor=C_GRID, handlelength=1.0, borderpad=0.22, columnspacing=0.6)
    ax1.set_title("拟真钙成像皮层仿真", fontproperties=fp(True, 8.8), color=C_INK, pad=4)

    # Right: GPU Large-Scale Stress (5k -> 30k)
    scales = ["5k×10k", "10k×10k", "20k 钙成像", "30k×30k"]
    times = [2.9, 6.0, 58.4, 130.1]
    vrams = [0.9, 1.7, 7.5, 16.8]
    xs = np.arange(len(scales))
    ax2.bar(xs - 0.19, times, width=0.34, color=C_PURPLE, label="耗时(s)", zorder=3)
    ax2_r = ax2.twinx()
    ax2_r.bar(xs + 0.19, vrams, width=0.34, color=C_TEAL, label="显存(GB)", zorder=3)
    for i, (tv, mv) in enumerate(zip(times, vrams)):
        ax2.text(xs[i] - 0.23, tv + 4.5, f"{tv:.0f}s" if tv >= 10 else f"{tv:.1f}s", fontproperties=fp(True, 6.2), color=C_PURPLE, ha="center", va="bottom")
        ax2_r.text(xs[i] + 0.24, mv + 0.65, f"{mv:.1f}G", fontproperties=fp(True, 6.2), color=C_TEAL, ha="center", va="bottom")

    ax2.text(
        0.03, 0.91, "单卡 4090 · 均 100.0% 准确",
        transform=ax2.transAxes, fontproperties=fp(True, 6.7), color=C_CRIMSON_DARK,
        va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=C_ROSE_BG, edgecolor=C_CRIMSON, lw=0.75),
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(scales, fontproperties=fp(True, 6.8), color=C_INK)
    ax2.set_ylabel("耗时 (s)", fontproperties=fp(True, 7.8), color=C_PURPLE)
    ax2_r.set_ylabel("显存 (GB)", fontproperties=fp(True, 7.8), color=C_TEAL)
    ax2.set_ylim(0, 175)
    ax2_r.set_ylim(0, 23.5)
    ax2.tick_params(axis="y", labelsize=7.0, colors=C_PURPLE)
    ax2_r.tick_params(axis="y", labelsize=7.0, colors=C_TEAL)
    ax2.grid(True, axis="y", ls="--", alpha=0.22, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.0, 0.80), prop=fp(False, 6.3), frameon=True, facecolor="white", framealpha=0.92, edgecolor=C_GRID, handlelength=1.0, borderpad=0.2)
    ax2.set_title("单卡 GPU 3 万规模压测", fontproperties=fp(True, 8.8), color=C_INK, pad=4)

    fig.suptitle("4. 拟真钙成像小核心识别（v3→v4）与 3 万神经元规模压测", fontproperties=fp(True, 10.2), color=C_PURPLE, x=0.02, ha="left", y=0.98)
    fig.subplots_adjust(left=0.09, right=0.91, top=0.80, bottom=0.16, wspace=0.36)
    out = ASSETS_CLEAN / "fig_clean_4_cortex_scale.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


# =============================================================================
# Build clean 2x2 Multi-Experiment Simulation Slide + Full 2-Slide PPTX v2
# =============================================================================
NOTES_SLIDE_1 = """【第 4 页讲稿｜Method：双时间尺度有向图模块度（SW-DGM v4）｜建议时长：1.5–2 分钟】

（衔接上一页 Related Work）
承接刚才提到的研究问题：当不同功能模块之间存在较强的跨模块串扰（即 P 增大）时，像 FRID 这样依赖静态相关性与代表性 anchor 的方法会迅速失效，因为它无法区分“直接的突触驱动”和“经过多跳传递的间接共波动”。

为了从神经群体活动矩阵 X 中把真正的直接功能连接剥离出来，我们提出了无监督算法 SW-DGM v4——双时间尺度有向图模块度方法。

【指上方三张瓶颈卡片】
在设计算法时，我们针对仿真和真实神经数据中的三个核心难点做了针对性突破：
第一，是“自身高自相关”与“慢感觉响应”的矛盾。真实双光子钙成像信号衰减慢、单帧自相关高达 0.95 到 0.99，还带有全脑漂移；如果不去自相关，回归会被神经元自身惯性淹没；但如果只用高频差分，又会把持续 0.5 到 2 秒的慢感觉反应滤掉。
第二，是脉冲网络中 Dale 律导致的“平方构图崩塌”。生物脉冲网络中约 80% 是兴奋性神经元、20% 是抑制性神经元，但抑制突触的绝对强度往往是兴奋性的 4 倍；如果按传统做法对连接系数直接取平方 B²，抑制边会被放大 16 倍，我们在诊断中发现即使给无噪声的真实权重矩阵，平方构图也会让聚类 NMI 从 0.91 掉到 0.20。
第三，是多尺度小核心与三万级规模的瓶颈。精细感觉微回路往往只有 100 到 350 个神经元，常规均匀聚类容易把它们吞并到上千神经元的大脑区里；同时，真实数据有 1 到 3 万个神经元，直接存稠密 N×N 矩阵在单卡上会显存溢出。

【指中间 4 步流程图，从左到右】
针对这三个难点，SW-DGM v4 分为四个全自动、纯无监督的步骤：
第一步，双时间尺度条件动力学。默认开启“快分支”，先用逐神经元 AR(5) 白化去掉自身惯性，再通过岭回归提取滞后有向因果矩阵 B1、B2，并用同帧残差偏相关 C0 剥离间接串扰和全局漂移；同时，当检测到数据自相关 ac1 大于 0.80（即典型慢钙信号）时，自动激活“慢分支”，在滑窗去漂移包络 Z 上提取慢因果和慢偏相关，而在快率网络或脉冲网络中该分支自动关闭。
第二步，统计零分布校准与超额 SNR² 自动融合。对每个通道按行做 MAD 标准化转化为 Z-score，再按各通道超出零分布阈值的信噪比平方自动分配权重——全程零手工调参，遇到没有真实连接的负对照数据时还会自动将权重置零。
第三步，EBW-Hill2 有界二次能量构图。大家可以看中间这条红线：我们用 φ(z) = z² / [1 + (z/τ)²] 替代发散的平方 B²。它在弱连接区保留了最优的二次灵敏度，在强连接区平稳封顶到 τ²，彻底消除了 Dale 律的 16 倍抑制偏置和局部伪影劫持。
第四步，共轭 PG-Het 异质块聚类与 GPU 稀疏流式计算。结合稀疏对称图与共输入双视图，在度校正与异质簇先验下精准保留 100 到 350 神经元的小微回路，并通过 GPU 分块稀疏流式计算将显存压缩到单卡 4090 即可轻松运行 3 万神经元。

总而言之，SW-DGM v4 仅以活动矩阵 X 为输入，无需训练、无需空间坐标，满足严格的神经元置换不变性与确定性复现。下面我们看它在 60 多组仿真基准上的多维度验证结果。"""

NOTES_SLIDE_2_MULTI = """【第 5 页讲稿｜Results：SW-DGM v4 的多维度仿真验证｜建议时长：1.5–2 分钟】

为了在进入真实小鼠数据前全面检验算法，我们从四个互补维度开展了超过 60 组仿真对照实验：

【指左上图 1：跨模块强串扰全梯度扫描】
首先看图 1，在标准 5,000 神经元率网络中，我们将跨模块串扰概率 P 从 0.0 一路拉到 0.8（每点 10 个随机种子）。静态基线 FRID 在 P=0.2 后迅速崩塌，时序基线 CDG-VAR2 在 P=0.5 之后大幅下滑；而 SW-DGM v4 在 P=0.5 仍保持 99.96% 准确率（NMI 0.998），在极强串扰 P=0.6 达到 0.843，是 CDG-VAR2（0.394）的 2.1 倍；而在 P=0.8 无结构极限干净归零。同时在 P=0.5 下做整帧时间打乱对照，静态相关性不变但 SW-DGM v4 从 1.000 骤降至 0.001，证明分组完全依赖真实时序因果。

【指右上图 2：50 组跨模型独立盲测散点图】
第二看图 2，我们在完全独立测试集上覆盖 7 类神经动力学模型（包括率网络和 6 类遵循 Dale 律的 E/I 脉冲模型，共 41 组正对照与 9 组负对照）。横轴是 CDG-VAR2，纵轴是我们的 SW-DGM——可以看到 41 组正对照中有 39 组稳稳落在对角线上方，整体平均 NMI 达到 CDG-VAR2 的 1.63 倍、FRID 的 4.1 倍；同时 9 组无耦合负对照紧贴原点（均值 0.027），绝不无中生有。

【指左下图 3：代表性多模型横向柱状对比】
第三看图 3，展开看具体模型：无论是 tanh、softsign 等不同激活函数的强串扰率网络，还是 AdEx、LIF 等脉冲模型的发放率与膜电位观测，红柱（本文）在所有正对照中全面领先 FRID、CDG-VAR2 和 Basis-cal——在 LIF 和 AdEx 脉冲上达到 CDG-VAR2 的 1.8 到 2.0 倍，直接验证了 EBW-Hill2 对 Dale 律崩塌的修复。

【指右下图 4：拟真钙成像小核心与 3 万规模压测】
最后看图 4，针对贴近真实双光子数据的“高自相关分层皮层仿真”（Ca99，在千人大区中嵌入 100–350 神经元小核心并加全局漂移与伪影），v4 将 8k/12k 小核心识别 F1 从 v3 的 0.46/0.79 跃升至 0.995/1.00，清醒与睡眠仿真均超 0.975；右侧单卡 RTX 4090 压测中，从 5k 到 2 万钙成像加漂移再到 3 万×3 万超大网络，全部保持 100.0% 准确率且显存不超过 16.8 GB。

（过渡到下一页真实小鼠多感觉刺激数据）
在仿真中充分验证了强串扰、跨模型、小核心和三万级可扩展性后，接下来我们展示 SW-DGM v4 在真实小鼠大脑多感觉刺激与跨任务数据上的结果。"""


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


def add_bottom_takeaway(slide, text: str, font_pt: float = 18.8):
    tb = slide.shapes.add_textbox(Inches(0.30), Inches(6.90), Inches(12.73), Inches(0.46))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text
    set_run_font(r, "Microsoft YaHei", font_pt, bold=True, color=R_PURPLE_HDR)


def build_pptx_v2():
    prs = Presentation()
    prs.slide_width = Inches(13.330)
    prs.slide_height = Inches(7.500)
    blank = prs.slide_layouts[6]

    # --- Slide 1: Method (same crisp verified Slide 1) ---
    s1 = prs.slides.add_slide(blank)
    add_team_header(s1, "Method", "：双时间尺度有向图模块度（SW-DGM v4）")
    sub = s1.shapes.add_textbox(Inches(0.45), Inches(0.80), Inches(12.43), Inches(0.32))
    stf = sub.text_frame; stf.word_wrap = True
    stf.margin_left = stf.margin_right = stf.margin_top = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    r_arr = sp.add_run(); r_arr.text = "▶ 核心思路："
    set_run_font(r_arr, "Microsoft YaHei", 13.5, bold=True, color=R_PURPLE_SEC)
    r_txt = sp.add_run()
    r_txt.text = "静态相关性（如 FRID）易混淆间接串扰与全局共漂；针对时序动力学构图的三大核心瓶颈，提出纯无监督 SW-DGM v4 框架："
    set_run_font(r_txt, "Microsoft YaHei", 12.8, bold=False, color=R_SLATE)

    cards = [
        ("瓶颈 1：自身高自相关 vs. 慢感觉响应",
         "钙成像单帧自相关高达 0.95–0.99 且含全脑漂移，直接回归易被自身惯性淹没；但纯高频差分又会滤掉 0.5–2 s 的慢感觉编码信号。",
         R_LAVENDER, R_PURPLE),
        ("瓶颈 2：Dale 律导致的 B² 构图崩塌",
         "生物脉冲网络含 80% 兴奋 (+1×) 与 20% 抑制 (−4×) 神经元；直接平方 B² 会将抑制边放大 16 倍，连无噪声真实权重 NMI 都从 0.91 掉至 0.20。",
         R_AMBER_BG, R_AMBER),
        ("瓶颈 3：多尺度小核心被吞 & 3 万尺度显存",
         "均匀聚类易把 100–350 神经元精细小核心吞并进 ~1,000 神经元粗脑区；稠密 O(N²) 构图在 N = 2–3 万时单卡显存溢出（OOM）。",
         R_TEAL_BG, R_TEAL),
    ]
    cw = 3.98; gap = 0.245
    for idx, (ctitle, cbody, bg_c, bd_c) in enumerate(cards):
        cx = 0.45 + idx * (cw + gap)
        sh = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cx), Inches(1.17), Inches(cw), Inches(1.10))
        sh.adjustments[0] = 0.10
        sh.fill.solid(); sh.fill.fore_color.rgb = bg_c
        sh.line.color.rgb = bd_c; sh.line.width = Pt(1.15)
        tf = sh.text_frame; tf.word_wrap = True
        tf.margin_left = Inches(0.11); tf.margin_right = Inches(0.11)
        tf.margin_top = Inches(0.06); tf.margin_bottom = Inches(0.05)
        p0 = tf.paragraphs[0]
        r0 = p0.add_run(); r0.text = ctitle
        set_run_font(r0, "Microsoft YaHei", 11.8, bold=True, color=bd_c)
        p1 = tf.add_paragraph(); p1.space_before = Pt(3)
        r1 = p1.add_run(); r1.text = cbody
        set_run_font(r1, "Microsoft YaHei", 9.8, bold=False, color=R_INK)

    s1.shapes.add_picture(str(ASSETS_CN / "fig_cn_slide1_pipeline.png"), Inches(0.45), Inches(2.38), width=Inches(12.43))
    props = s1.shapes.add_textbox(Inches(0.45), Inches(6.32), Inches(12.43), Inches(0.42))
    ptf = props.text_frame; ptf.word_wrap = True
    ptf.margin_left = ptf.margin_right = ptf.margin_top = ptf.margin_bottom = 0
    pp = ptf.paragraphs[0]; pp.alignment = PP_ALIGN.CENTER
    for label, val in [
        ("零手工调参：", "慢分支按 ac1 > 0.80 自动启停，多通道按超额 SNR² 自适应配权   |   "),
        ("严格不变性：", "神经元置换等变、确定性复现 (ARI = 1.000)   |   "),
        ("纯无监督：", "仅输入 X，无需空间坐标"),
    ]:
        rl = pp.add_run(); rl.text = label
        set_run_font(rl, "Microsoft YaHei", 10.6, bold=True, color=R_PURPLE_HDR)
        rv = pp.add_run(); rv.text = val
        set_run_font(rv, "Microsoft YaHei", 10.6, bold=False, color=R_SLATE)

    add_bottom_takeaway(s1, "SW-DGM v4 融合双时间尺度条件动力学、有界二次构图与异质块聚类，在强串扰下实现稳健微回路识别")
    s1.notes_slide.notes_text_frame.text = NOTES_SLIDE_1

    # --- Slide 2: Clean Spacious 2x2 Multi-Experiment Simulation Comparison ---
    s2 = prs.slides.add_slide(blank)
    add_team_header(s2, "Results", "：SW-DGM v4 的多维度仿真验证（60+ 对照实验）")

    w_fig = 6.08
    h_fig = w_fig * (2.75 / 6.0)  # 2.787 in
    x_left = 0.45
    x_right = 0.45 + w_fig + 0.27
    y_top = 0.86
    y_bot = y_top + h_fig + 0.22  # 3.867 -> bottom at 6.654 (clean gap before 6.90 takeaway!)

    s2.shapes.add_picture(str(ASSETS_CLEAN / "fig_clean_1_pscan.png"),        Inches(x_left),  Inches(y_top), width=Inches(w_fig))
    s2.shapes.add_picture(str(ASSETS_CLEAN / "fig_clean_2_scatter41.png"),    Inches(x_right), Inches(y_top), width=Inches(w_fig))
    s2.shapes.add_picture(str(ASSETS_CLEAN / "fig_clean_3_multi_models.png"), Inches(x_left),  Inches(y_bot), width=Inches(w_fig))
    s2.shapes.add_picture(str(ASSETS_CLEAN / "fig_clean_4_cortex_scale.png"), Inches(x_right), Inches(y_bot), width=Inches(w_fig))

    add_bottom_takeaway(
        s2,
        "SW-DGM v4 在强串扰、7 类神经模型（胜 39/41）、拟真钙成像小核心及 3 万规模仿真中全面领先且零误报",
        font_pt=18.2
    )
    s2.notes_slide.notes_text_frame.text = NOTES_SLIDE_2_MULTI

    out_pptx = SLIDES_DIR / "SW_DGM_v4_2Slides_CN_MultiExp.pptx"
    prs.save(str(out_pptx))
    print("Saved multi-experiment 2-slide PPTX:", out_pptx)

    # Render exact 1:1 visual preview of the new 2x2 Multi-Experiment Slide 2
    logo = np.asarray(Image.open(ASSETS / "tsinghua_logo_clean.png"))
    fig = plt.figure(figsize=(13.330, 7.500), dpi=150)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.330); ax.set_ylim(7.500, 0)
    ax.axis("off")
    ax.text(0.49, 0.36, "Results：SW-DGM v4 的多维度仿真验证（60+ 对照实验）", fontproperties=fp(True, 22.0), color=C_INK, va="center", ha="left")
    ax.imshow(logo, extent=[10.90, 10.90 + 2.05, 0.04 + 2.05 * (logo.shape[0] / logo.shape[1]), 0.04], zorder=5)
    ax.add_patch(Rectangle((0.45, 0.68), 12.43, 0.014, facecolor="#666666", edgecolor="none"))
    ax.add_patch(Rectangle((0.45, 0.648), 3.40, 0.068, facecolor=C_PURPLE, edgecolor="none"))

    for fn, xx, yy in [
        ("fig_clean_1_pscan.png",        x_left,  y_top),
        ("fig_clean_2_scatter41.png",    x_right, y_top),
        ("fig_clean_3_multi_models.png", x_left,  y_bot),
        ("fig_clean_4_cortex_scale.png", x_right, y_bot),
    ]:
        im = np.asarray(Image.open(ASSETS_CLEAN / fn))
        ax.imshow(im, extent=[xx, xx + w_fig, yy + h_fig, yy], zorder=4)

    ax.text(6.665, 7.13,
            "SW-DGM v4 在强串扰、7 类神经模型（胜 39/41）、拟真钙成像小核心及 3 万规模仿真中全面领先且零误报",
            fontproperties=fp(True, 14.2), color=C_PURPLE_HDR, va="center", ha="center")
    out_prev = SLIDES_DIR / "preview_cn_slide2_multiexp.png"
    fig.savefig(out_prev, dpi=150)
    plt.close(fig)
    print("Saved 1:1 preview:", out_prev)

    # Verify embedded notes
    prs_chk = Presentation(str(out_pptx))
    for i, sl in enumerate(prs_chk.slides, 1):
        print(f"  Verified Slide {i} notes: {len(sl.notes_slide.notes_text_frame.text)} chars")


if __name__ == "__main__":
    fig1_pscan()
    fig2_scatter41()
    fig3_multi_models_bar()
    fig4_cortex_and_scale()
    build_pptx_v2()
    print("DONE!")

"""Generate publication-quality summary figures for SW-DGM vs baselines."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = Path("/data/wuyuhang/frid_algo_opt/final_test_results")
VAL_DIR = Path("/data/wuyuhang/frid_algo_opt/val_results")
FIG_DIR = Path("/data/wuyuhang/frid_algo_opt/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def plot_fig1_overview():
    df = pd.read_csv(RES_DIR / "test_per_network.csv")
    methods = ["FRID", "CDG_VAR2", "VAR2_cal", "Basis_cal", "SW_DGM"]
    labels_m = ["FRID", "CDG-VAR2", "VAR2-cal", "Basis-cal", "SW-DGM (Ours)"]
    colors = ["#95a5a6", "#5dade2", "#48c9b0", "#f5b041", "#c0392b"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))

    # Panel A: Rate models (NMI)
    rate_conds = [
        ("rate_tanh_p03/rate", "tanh P=0.3"),
        ("rate_tanh_p05/rate", "tanh P=0.5"),
        ("rate_tanh_p06/rate", "tanh P=0.6"),
        ("rate_tanh_p05_T6k/rate", "tanh P=0.5\n(T=6000)"),
        ("rate_softsign_p03/rate", "softsign\nP=0.3"),
        ("rate_erf_p03/rate", "erf\nP=0.3"),
        ("rate_clip_p03/rate", "clip-lin\nP=0.3"),
    ]
    ax = axes[0, 0]
    x = np.arange(len(rate_conds))
    w = 0.16
    for idx_m, (m, ml, col) in enumerate(zip(methods, labels_m, colors)):
        means, sds = [], []
        for c, _ in rate_conds:
            vals = df[(df["cond"] == c) & (df["method"] == m)]["nmi"].values
            means.append(vals.mean())
            sds.append(vals.std(ddof=1) / np.sqrt(len(vals)))
        ax.bar(x + (idx_m - 2) * w, means, w, yerr=sds, capsize=2, label=ml, color=col, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in rate_conds], fontsize=8.5)
    ax.set_ylabel("Geometric NMI (mean ± SE, n=10)")
    ax.set_ylim(0, 1.08)
    ax.set_title("A. Rate Networks (High Crosstalk & Nonlinearities)")
    handles, leg_labels = ax.get_legend_handles_labels()

    # Panel B: Spiking 16s & LIF r=0.1 (stronger spiking signal regimes)
    spk_strong = [
        ("LIF_r0.1/voltage", "LIF r=0.1\nVoltage"),
        ("LIF_r0.1/spikes", "LIF r=0.1\nSpikes"),
        ("LIF_r0.1/calcium_proxy", "LIF r=0.1\nCalcium"),
        ("LIF_16s/voltage", "LIF 16s\nVoltage"),
        ("LIF_16s/spikes", "LIF 16s\nSpikes"),
        ("AdEx_16s/voltage", "AdEx 16s\nVoltage"),
        ("AdEx_16s/spikes", "AdEx 16s\nSpikes"),
        ("AdEx_16s/calcium_proxy", "AdEx 16s\nCalcium"),
    ]
    ax = axes[0, 1]
    x = np.arange(len(spk_strong))
    for idx_m, (m, ml, col) in enumerate(zip(methods, labels_m, colors)):
        means, sds = [], []
        for c, _ in spk_strong:
            vals = df[(df["cond"] == c) & (df["method"] == m)]["nmi"].values
            means.append(vals.mean())
            sds.append(vals.std(ddof=1) / np.sqrt(len(vals)))
        ax.bar(x + (idx_m - 2) * w, means, w, yerr=sds, capsize=2, color=col, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in spk_strong], fontsize=8)
    ax.set_ylabel("Geometric NMI (mean ± SE, n=10)")
    ax.set_title("B. Spiking Networks (LIF r=0.1 & 16s Extended Records)")

    # Panel C: 4s Spiking r=0.3 across 6 models (averaged across voltage/spikes/calcium or grouped)
    spk_4s_models = ["LIF", "EIF", "AdEx", "Izh", "QIF", "HH"]
    ax = axes[1, 0]
    x = np.arange(len(spk_4s_models))
    for idx_m, (m, ml, col) in enumerate(zip(methods, labels_m, colors)):
        means, sds = [], []
        for mod in spk_4s_models:
            conds_mod = [f"{mod}_r0.3/{o}" for o in ("voltage", "spikes", "calcium_proxy")]
            sub = df[(df["cond"].isin(conds_mod)) & (df["method"] == m)]
            per_seed = sub.groupby("seed")["nmi"].mean().values
            means.append(per_seed.mean())
            sds.append(per_seed.std(ddof=1) / np.sqrt(len(per_seed)))
        ax.bar(x + (idx_m - 2) * w, means, w, yerr=sds, capsize=2, color=col, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n(r=0.3, 4s)" for m in spk_4s_models], fontsize=8.5)
    ax.set_ylabel("Mean NMI across V/Spk/Ca (± SE)")
    ax.set_title("C. Six Spiking Neuron Models at 4s (r=0.3, HH N=50)")

    # Panel D: Calcium variants & Negative Controls
    ca_neg = [
        ("LIF_r0.3/calcium_proxy", "LIF 4s\nCa noisy"),
        ("LIF_r0.3/ca_slow500", "LIF 4s\nCa τ=500"),
        ("AdEx_r0.3/ca_clean", "AdEx 4s\nCa clean"),
        ("AdEx_r0.3/ca_slow500", "AdEx 4s\nCa τ=500"),
        ("Izh_r0.3/calcium_proxy", "Izh 4s\nCa noisy"),
        ("NEG_rate_p1_eq/rate", "NEG Rate\nP=1 eq"),
        ("NEG_LIF_r1/spikes", "NEG LIF\nr=1 spk"),
    ]
    ax = axes[1, 1]
    x = np.arange(len(ca_neg))
    for idx_m, (m, ml, col) in enumerate(zip(methods, labels_m, colors)):
        means, sds = [], []
        for c, _ in ca_neg:
            vals = df[(df["cond"] == c) & (df["method"] == m)]["nmi"].values
            means.append(vals.mean())
            sds.append(vals.std(ddof=1) / np.sqrt(len(vals)))
        ax.bar(x + (idx_m - 2) * w, means, w, yerr=sds, capsize=2, color=col, edgecolor="none")
    ax.axvline(4.5, color="#555555", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in ca_neg], fontsize=8)
    ax.set_ylabel("Geometric NMI (mean ± SE, n=10)")
    ax.set_title("D. Calcium Imaging Proxies & Negative Controls (Chance ≈ 0.027)")

    fig.legend(handles, leg_labels, loc="upper center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.955))
    plt.suptitle("Frozen SW-DGM vs Baselines on Fresh Independent TEST Seeds (931001–931010, n=10/cond)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "fig1_crossmodel_test.png")
    plt.close(fig)


def plot_fig2_forest_and_ablation():
    comp = pd.read_csv(RES_DIR / "test_paired_comparisons.csv")
    val_df = pd.read_csv(VAL_DIR / "val_raw.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 7.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Paired Delta NMI (SW-DGM - CDG_VAR2 and SW-DGM - Basis_cal) on key positive conditions
    selected = [
        "rate_tanh_p03/rate", "rate_tanh_p05/rate", "rate_tanh_p06/rate", "rate_tanh_p05_T6k/rate",
        "rate_softsign_p03/rate",
        "LIF_r0.1/voltage", "LIF_r0.1/spikes", "LIF_r0.1/calcium_proxy",
        "LIF_16s/voltage", "LIF_16s/spikes", "LIF_16s/calcium_proxy",
        "AdEx_16s/voltage", "AdEx_16s/spikes", "AdEx_16s/calcium_proxy",
        "LIF_r0.3/spikes", "AdEx_r0.3/voltage", "AdEx_r0.3/spikes", "AdEx_r0.3/ca_slow500",
        "Izh_r0.3/spikes", "Izh_r0.3/calcium_proxy", "QIF_r0.3/voltage", "EIF_r0.3/spikes",
        "HH_r0.3/voltage", "HH_r0.3/spikes",
    ]
    ax = axes[0]
    y = np.arange(len(selected))
    for offset, base, col, label in [
        (-0.16, "CDG_VAR2", "#c0392b", "SW-DGM − CDG-VAR2"),
        (+0.16, "Basis_cal", "#2980b9", "SW-DGM − Basis-cal"),
    ]:
        sub = comp[(comp["baseline"] == base) & (comp["metric"] == "nmi")].set_index("cond").loc[selected]
        d = sub["delta"].values
        err_lo = d - sub["ci_lo"].values
        err_hi = sub["ci_hi"].values - d
        ax.errorbar(d, y + offset, xerr=[err_lo, err_hi], fmt="o", markersize=4.5, capsize=2.5, color=col, label=label, linewidth=1.2)
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(selected, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("Paired ΔNMI (pointwise 95% bootstrap CI, n=10)")
    ax.set_title("A. Paired ΔNMI on Independent TEST Set")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Right: Component Ablations on VAL (delta vs full SW-DGM)
    ax = axes[1]
    pos_idx = [c for c in val_df["cond"].unique() if "NEG_" not in c]
    groups = [
        ("Rate (7)", [c for c in pos_idx if c.startswith("rate_")]),
        ("Spiking 16s (6)", [c for c in pos_idx if "_16s/" in c]),
        ("All Calcium (12)", [c for c in pos_idx if ("calcium" in c or "ca_" in c)]),
        ("All Positive (35)", pos_idx),
    ]
    ablations = [
        ("no_wh_nmi", "− Self-Whitening"),
        ("no_em_nmi", "− Assortative DC-SBM EM"),
        ("no_sf_nmi", "− Col-Sign Filter"),
        ("no_c0_nmi", "− Lag-0 Innovation"),
        ("no_ht_nmi", "− Heavy-Tail Filter"),
    ]
    y2 = np.arange(len(ablations))
    h = 0.18
    gcols = ["#2c3e50", "#e67e22", "#16a085", "#8e44ad"]
    for gi, ((gname, gidx), gcol) in enumerate(zip(groups, gcols)):
        sub = val_df[val_df["cond"].isin(gidx)].groupby("cond").mean(numeric_only=True)
        full_mean = sub["hyb_nmi"].mean()
        deltas = [sub[col].mean() - full_mean for col, _ in ablations]
        ax.barh(y2 + (gi - 1.5) * h, deltas, h, label=gname, color=gcol, alpha=0.9)
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_yticks(y2)
    ax.set_yticklabels([lbl for _, lbl in ablations], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Mean NMI Change When Component Removed (VAL)")
    ax.set_title("B. Component Ablation Impact on Unseen VAL Set")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_paired_forest_and_ablation.png")
    plt.close(fig)


def plot_fig3_n5000():
    p = RES_DIR / "n5000_per_network.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    methods = [("FRID_M1000", "FRID (M=1000)", "#7f8c8d", "^--"),
               ("CDG_VAR2", "CDG-VAR2 (frozen)", "#2980b9", "s-"),
               ("SW_DGM", "SW-DGM (Ours)", "#c0392b", "o-")]
    ps = sorted(df["p"].unique())
    for ax, (met, title) in zip(axes, [("accuracy", "Accuracy"), ("nmi", "Geometric NMI"), ("ari", "Adjusted Rand Index")]):
        for m, ml, col, fmt in methods:
            means, sds = [], []
            for pv in ps:
                vals = df[(df["p"] == pv) & (df["method"] == m)][met].values
                means.append(vals.mean())
                sds.append(vals.std(ddof=1))
            ax.errorbar(ps, means, yerr=sds, fmt=fmt, color=col, label=ml, capsize=3.5, linewidth=2.0, markersize=6)
        ax.set_xlabel("Inter-module Crosstalk Probability P")
        ax.set_ylabel(title)
        ax.set_title(f"{title} (mean ± SD, n=5)")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    plt.suptitle("Large-Scale Rate Networks (N ≈ 5000, T = 6000, Fresh Seeds 940001–940005)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig3_n5000_rate_scan.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig1_overview()
    plot_fig2_forest_and_ablation()
    plot_fig3_n5000()
    print("Saved figures to", FIG_DIR)

"""Generate fig0_mechanism_demo.png: visual zero-background guide to
(A) Rate vs Spiking Voltage/Spikes/Calcium waveforms from actual simulator runs,
(B) True connectivity W (E=+1x, I=-4x) vs W^2 (I=16x domination),
(C) Oracle NMI ceiling collapse under W^2 vs |W| / col-norm / binary!
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/data/wuyuhang/NS-course-proj/code")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research_frid_crossmodel.simulation import SpikeConfig, simulate_rate, simulate_spiking

FIG_DIR = Path("/data/wuyuhang/frid_algo_opt/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def main():
    # Generate 1 example Rate network and 1 example LIF spiking network (using a DEV seed)
    rate_obs, _, _, _ = simulate_rate(seed=910001, p=0.3, steps=600)
    cfg = SpikeConfig(model="LIF", r=0.3, n=200, dt=0.05, duration=4000.0)
    spk_obs, truth, events, _ = simulate_spiking(cfg, seed=910001)

    # Pick an active excitatory neuron in LIF
    counts = spk_obs["spikes"].sum(axis=1)
    exc = truth["exc"]
    idx_n = int(np.flatnonzero(exc & (counts >= 15))[0])

    fig = plt.figure(figsize=(14.6, 7.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.40, wspace=0.42)

    # Top row: 3 signal modalities side by side (1 second window of the SAME neuron + Rate example)
    # Panel A: Rate network (continuous smooth)
    ax1 = fig.add_subplot(gs[0, 0])
    t_r = np.arange(150) * 0.1
    ax1.plot(t_r, rate_obs["rate"][0, :150], color="#2980b9", lw=1.4, label="Neuron 1")
    ax1.plot(t_r, rate_obs["rate"][1, :150] - 2.3, color="#16a085", lw=1.4, label="Neuron 2")
    ax1.set_title("A. Rate Model (Continuous Smooth Activity)")
    ax1.set_xlabel("Time (s)  [dt = 100 ms]")
    ax1.set_ylabel("Firing rate tanh(h) (offset)")
    ax1.set_yticks([])
    ax1.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel B: Spiking Voltage (1ms) vs Spikes (5ms) of the SAME LIF neuron
    ax2 = fig.add_subplot(gs[0, 1])
    t_v = np.arange(1000)  # 0..1000 ms
    v_tr = spk_obs["voltage"][idx_n, :1000]
    ax2.plot(t_v, v_tr, color="#8e44ad", lw=1.0, label="Voltage (1 ms)")
    # Mark spike times in (500, 1500] ms
    st = events["times"][(events["neurons"] == idx_n) & (events["times"] > 500) & (events["times"] <= 1500)] - 500
    for s in st:
        ax2.axvline(s, color="#e74c3c", alpha=0.35, lw=1.0)
    ax2.scatter(st, np.full_like(st, -48.5), color="#e74c3c", s=16, zorder=5, label="Spike event")
    ax2.set_title("B. Spiking Voltage (1 ms) & Discrete Spikes")
    ax2.set_xlabel("Time (ms)  [98% subthreshold noise + 2% spike resets]")
    ax2.set_ylabel("Membrane Potential (mV)")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")

    # Panel C: Calcium Proxy (20ms) of the EXACT SAME LIF neuron
    ax3 = fig.add_subplot(gs[0, 2])
    t_c = np.arange(50) * 20.0  # 0..1000 ms at 20 ms
    c_tr = spk_obs["calcium_proxy"][idx_n, :50]
    ax3.plot(t_c, c_tr, "o-", color="#d35400", lw=1.5, markersize=3.5, label="Calcium proxy (20 ms)")
    for s in st:
        ax3.axvline(s, color="#e74c3c", alpha=0.30, lw=1.0)
    ax3.set_title("C. Calcium Proxy (20 ms, tau=100 ms + Noise)")
    ax3.set_xlabel("Time (ms)  [Blurred slow tail + coarse frames]")
    ax3.set_ylabel("Fluorescence (a.u.)")
    ax3.legend(frameon=False, fontsize=8, loc="upper right")

    # Bottom row: Dale's Law W_true vs W^2 visualization & Oracle ceiling bar chart!
    W = truth["W"]
    lbl = truth["labels"]
    # Sort neurons by (module, E-before-I) for crystal-clear visualization
    order = np.lexsort((~exc, lbl))
    W_s = W[np.ix_(order, order)]

    ax4 = fig.add_subplot(gs[1, 0])
    vmax = np.percentile(np.abs(W_s[W_s != 0]), 95)
    im1 = ax4.imshow(W_s, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
    for b in range(40, 200, 40):
        ax4.axhline(b - 0.5, color="black", lw=0.7, ls="--", alpha=0.6)
        ax4.axvline(b - 0.5, color="black", lw=0.7, ls="--", alpha=0.6)
    ax4.set_title("D. True Matrix W (Dale's Law: +E, -4x I)")
    ax4.set_xlabel("Presynaptic Neuron (5 modules, 80% E + 20% I)")
    ax4.set_ylabel("Postsynaptic Neuron")
    plt.colorbar(im1, ax=ax4, fraction=0.046, pad=0.03)

    ax5 = fig.add_subplot(gs[1, 1])
    W2_sym = 0.5 * (W_s ** 2 + (W_s ** 2).T)
    vmax2 = np.percentile(W2_sym[W2_sym > 0], 95)
    im2 = ax5.imshow(W2_sym, cmap="inferno", vmin=0, vmax=vmax2, aspect="auto", interpolation="nearest")
    for b in range(40, 200, 40):
        ax5.axhline(b - 0.5, color="white", lw=0.7, ls="--", alpha=0.5)
        ax5.axvline(b - 0.5, color="white", lw=0.7, ls="--", alpha=0.5)
    ax5.set_title("E. Squared W^2 (16x I-Stripes Swamp E-Blocks)")
    ax5.set_xlabel("Neuron (sorted by module)")
    ax5.set_ylabel("Neuron")
    plt.colorbar(im2, ax=ax5, fraction=0.046, pad=0.03)

    # Panel F: Oracle NMI ceiling bar chart (actual measured numbers from DEV diagnosis!)
    ax6 = fig.add_subplot(gs[1, 2])
    cats = ["W^2\n(CDG style)", "|W|\n(Abs)", "Col-Norm\n|W|", "Binary\n|W| > 0"]
    spk_vals = [0.195, 0.677, 0.896, 0.916]
    rate_vals = [0.790, 1.000, 1.000, 0.878]
    x = np.arange(len(cats))
    bw = 0.36
    b1 = ax6.bar(x - bw / 2, spk_vals, bw, color="#c0392b", label="Spiking W_true (r=0.3)")
    b2 = ax6.bar(x + bw / 2, rate_vals, bw, color="#2980b9", label="Rate W_true (P=0.5)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax6.set_xticks(x)
    ax6.set_xticklabels(cats, fontsize=8.5)
    ax6.set_ylim(0, 1.26)
    ax6.set_ylabel("Oracle Spectral Clustering NMI")
    ax6.set_title("F. Oracle NMI Ceiling on Noiseless W_true")
    ax6.legend(frameon=False, fontsize=8, loc="upper left")

    plt.suptitle("Visual Intuition: Neural Signal Modalities & Why Squared Graphs Fail on Dale's-Law Networks", fontsize=12, fontweight="bold")
    fig.savefig(FIG_DIR / "fig0_mechanism_demo.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig0_mechanism_demo.png")


if __name__ == "__main__":
    main()

"""Full 51-condition x 10-seed (n=510 networks) independent TEST parity verification:
Compares sw_dgm_scalable.py (default auto mode) against frozen sw_dgm.py
on the EXACT same Suite A independent TEST seeds (931001..931010) and alg_seed=seed+700.
"""
from __future__ import annotations

import itertools
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/data/wuyuhang/NS-course-proj/code")
sys.path.insert(0, "/data/wuyuhang/frid_algo_opt")

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_frid import metrics
from research_frid_crossmodel.simulation import SpikeConfig, simulate_rate, simulate_spiking
import sw_dgm_scalable

TEST_SEEDS = list(range(931001, 931011))
OUT_DIR = Path("/data/wuyuhang/frid_algo_opt/scalable_bench_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_calcium(times, neurons, n, burn, dur, dt_ms, tau_ms, noise_sd, seed):
    T = int(round(dur / dt_ms))
    x = np.zeros((n, T))
    state = np.zeros(n)
    j = 0
    last = 0.0
    for col, t in enumerate(burn + np.arange(1, T + 1) * dt_ms):
        state *= np.exp(-(t - last) / tau_ms)
        while j < len(times) and times[j] <= t + 1e-9:
            state[neurons[j]] += np.exp(-(t - times[j]) / tau_ms)
            j += 1
        x[:, col] = state
        last = t
    if noise_sd > 0:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 991, int(dt_ms)]))
        x += noise_sd * rng.standard_normal((T, n)).T
    return x


def run_one_task(task: tuple) -> list[dict]:
    name, kind, params, seed = task
    with threadpool_limits(limits=1):
        out = []
        if kind == "rate":
            obs_dict, truth, _, _ = simulate_rate(seed=seed, **params)
            labels = truth["labels"]
            items = [("rate", obs_dict["rate"])]
            if name == "rate_tanh_p03":
                perm_t = np.random.default_rng(seed + 888).permutation(obs_dict["rate"].shape[1])
                items.append(("NEG_shuffle", obs_dict["rate"][:, perm_t]))
        elif kind == "hidden_drive":
            rng = np.random.default_rng(seed)
            n, t, k_m = 50, 1200, 5
            labels = np.repeat(np.arange(k_m), n // k_m)
            hidden = np.zeros((k_m, t))
            for j in range(1, t):
                hidden[:, j] = 0.85 * hidden[:, j - 1] + rng.normal(size=k_m)
            X_hd = hidden[labels] + 0.4 * rng.normal(size=(n, t))
            perm = rng.permutation(n)
            X_hd = X_hd[perm]
            labels = labels[perm]
            items = [("hidden_ar1", X_hd)]
        else:
            cfg = SpikeConfig(**params)
            obs_dict, truth, events, _ = simulate_spiking(cfg, seed)
            labels = truth["labels"]
            items = [
                ("voltage", obs_dict["voltage"]),
                ("spikes", obs_dict["spikes"]),
                ("calcium_proxy", obs_dict["calcium_proxy"]),
            ]
            if name in ("LIF_r0.3", "AdEx_r0.3"):
                items.append(("ca_clean", make_calcium(events["times"], events["neurons"], cfg.n, cfg.burn, cfg.duration, 20.0, 100.0, 0.0, seed)))
                items.append(("ca_slow500", make_calcium(events["times"], events["neurons"], cfg.n, cfg.burn, cfg.duration, 20.0, 500.0, 0.05, seed)))

        k = 5
        alg_seed = seed + 700
        for obs_name, X in items:
            cond = name if obs_name == "rate" else f"{name}/{obs_name}"
            res = sw_dgm_scalable.fit(X, k=k, seed=alg_seed, device="cpu", top_k="auto")
            sc = metrics.evaluate(labels, res.labels)
            out.append({
                "cond": cond,
                "seed": seed,
                "n": X.shape[0],
                "T": X.shape[1],
                "accuracy": sc["accuracy"],
                "nmi": sc["nmi"],
                "ari": sc["ari"],
                "coverage": res.diagnostics["coverage"],
                "seconds": res.diagnostics["runtime_seconds"],
                "used_c0": int(res.diagnostics["used_c0"]),
                "used_ht": int(res.diagnostics["used_heavy_tail"]),
            })
        return out


def paired_stats(diff: np.ndarray, seed: int = 20261209) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    mean = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10000, n))
    boot = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    if n <= 12:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
        perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
        p_val = float(np.mean(perm_means >= abs(mean) - 1e-15))
    else:
        signs = rng.choice([-1.0, 1.0], size=(20000, n))
        perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
        p_val = float(np.mean(perm_means >= abs(mean) - 1e-15))
    return {"delta": mean, "ci_lo": ci_lo, "ci_hi": ci_hi, "p": p_val}


def main():
    t0 = time.perf_counter()

    tasks = []
    rate_specs = [
        ("rate_tanh_p03", dict(p=0.3, dyn="tanh", obs="tanh", steps=2000)),
        ("rate_tanh_p05", dict(p=0.5, dyn="tanh", obs="tanh", steps=2000)),
        ("rate_tanh_p06", dict(p=0.6, dyn="tanh", obs="tanh", steps=2000)),
        ("rate_tanh_p05_T6k", dict(p=0.5, dyn="tanh", obs="tanh", steps=6000)),
        ("rate_softsign_p03", dict(p=0.3, dyn="softsign", obs="softsign", steps=2000)),
        ("rate_erf_p03", dict(p=0.3, dyn="erf", obs="erf", steps=2000)),
        ("rate_clip_p03", dict(p=0.3, dyn="clipped_linear", obs="clipped_linear", steps=2000)),
        ("NEG_rate_p1_eq", dict(p=1.0, dyn="tanh", obs="tanh", steps=2000, equal=True)),
        ("NEG_rate_uncoupled", dict(p=0.3, dyn="tanh", obs="tanh", steps=2000, uncoupled=True)),
    ]
    for name, kw in rate_specs:
        for s in TEST_SEEDS:
            tasks.append((name, "rate", kw, s))

    spike_specs = [
        ("LIF_r0.1", dict(model="LIF", r=0.1, n=200, dt=0.05, duration=4000.0)),
        ("LIF_r0.3", dict(model="LIF", r=0.3, n=200, dt=0.05, duration=4000.0)),
        ("LIF_r0.5", dict(model="LIF", r=0.5, n=200, dt=0.05, duration=4000.0)),
        ("EIF_r0.3", dict(model="EIF", r=0.3, n=200, dt=0.05, duration=4000.0)),
        ("AdEx_r0.3", dict(model="AdEx", r=0.3, n=200, dt=0.05, duration=4000.0)),
        ("Izh_r0.3", dict(model="Izhikevich", r=0.3, n=200, dt=0.05, duration=4000.0)),
        ("QIF_r0.3", dict(model="QIF", r=0.3, n=200, dt=0.05, duration=4000.0)),
        ("HH_r0.3", dict(model="HH", r=0.3, n=50, dt=0.01, duration=4000.0)),
        ("LIF_16s", dict(model="LIF", r=0.3, n=200, dt=0.05, duration=16000.0)),
        ("AdEx_16s", dict(model="AdEx", r=0.3, n=200, dt=0.05, duration=16000.0)),
        ("NEG_LIF_r1", dict(model="LIF", r=1.0, n=200, dt=0.05, duration=4000.0)),
        ("NEG_LIF_uncoupled", dict(model="LIF", r=0.3, n=200, dt=0.05, duration=4000.0, uncoupled=True)),
    ]
    for name, kw in spike_specs:
        for s in TEST_SEEDS:
            tasks.append((name, "spike", kw, s))
    for s in TEST_SEEDS:
        tasks.append(("CTRL_hidden_drive", "hidden_drive", {}, s))

    print(f"Dispatching {len(tasks)} tasks across 32 workers (spawn)...", flush=True)
    all_rows = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
        for chunk in ex.map(run_one_task, tasks):
            all_rows.extend(chunk)

    df_scal = pd.DataFrame(all_rows)
    df_scal.to_csv(OUT_DIR / "full51_scalable_per_network.csv", index=False)
    print(f"Finished {len(df_scal)} rows ({df_scal['cond'].nunique()} conditions) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Load frozen SW_DGM + CDG_VAR2 + Basis_cal from verified Suite A
    df_ref = pd.read_csv("/data/wuyuhang/frid_algo_opt/final_test_results/test_per_network.csv")
    df_orig = df_ref[df_ref["method"] == "SW_DGM"].copy()
    m = df_orig.merge(df_scal, on=["cond", "seed"], suffixes=("_orig", "_scal"))
    assert len(m) == 510, f"Expected 510 paired rows, got {len(m)}"

    # Family summaries
    def is_neg(c): return c.startswith("NEG_") or "/NEG_" in c
    def is_ctrl(c): return c.startswith("CTRL_")
    def is_pos(c): return (not is_neg(c)) and (not is_ctrl(c))
    def is_rate(c): return c.startswith("rate_") and ("NEG_" not in c)
    def is_spk16(c): return "_16s/" in c
    def is_spk4(c): return is_pos(c) and (not is_rate(c)) and (not is_spk16(c)) and ("ca_" not in c) and ("LIF_r0.1" not in c) and ("LIF_r0.5" not in c)
    def is_ca(c): return is_pos(c) and ("calcium" in c or "ca_" in c)

    fams = [
        ("Rate (7 conds)", m["cond"].map(is_rate)),
        ("Spiking 16s (6 conds)", m["cond"].map(is_spk16)),
        ("Spiking 4s r=0.3 (18 conds)", m["cond"].map(is_spk4)),
        ("All Calcium (14 conds)", m["cond"].map(is_ca)),
        ("ALL 41 Positive Conds", m["cond"].map(is_pos)),
        ("9 Negative Controls", m["cond"].map(is_neg)),
        ("CTRL_hidden_drive (1 cond)", m["cond"].map(is_ctrl)),
    ]

    print("\n================ FULL 51-CONDITION FAMILY PARITY (Scalable vs Frozen SW-DGM) ================")
    for fname, mask in fams:
        sub = m[mask]
        # Condition-level paired difference (mean across 10 seeds per cond)
        cg = sub.groupby("cond")[["nmi_orig", "nmi_scal", "accuracy_orig", "accuracy_scal", "ari_orig", "ari_scal"]].mean()
        dn = (cg["nmi_scal"] - cg["nmi_orig"]).values
        da = (cg["accuracy_scal"] - cg["accuracy_orig"]).values
        st_n = paired_stats(dn) if len(dn) > 1 else {"delta": float(dn[0]), "ci_lo": float(dn[0]), "ci_hi": float(dn[0]), "p": 1.0}
        print(
            f"{fname:28s} | NMI orig={cg['nmi_orig'].mean():.4f} scal={cg['nmi_scal'].mean():.4f} "
            f"(Δ={st_n['delta']:+.4f}, 95%CI=[{st_n['ci_lo']:+.4f},{st_n['ci_hi']:+.4f}], p={st_n['p']:.3f}) | "
            f"Acc orig={cg['accuracy_orig'].mean()*100:.2f}% scal={cg['accuracy_scal'].mean()*100:.2f}%"
        )

    # Check per-condition paired p-values for any significant discrepancy (p < 0.05)
    per_cond = []
    for cond, sub in m.groupby("cond"):
        dn = (sub["nmi_scal"] - sub["nmi_orig"]).values
        st = paired_stats(dn)
        per_cond.append({
            "cond": cond,
            "nmi_orig": sub["nmi_orig"].mean(),
            "nmi_scal": sub["nmi_scal"].mean(),
            "delta_nmi": st["delta"],
            "p_exact": st["p"],
            "acc_orig": sub["accuracy_orig"].mean(),
            "acc_scal": sub["accuracy_scal"].mean(),
            "c0_match": float((sub["used_c0_orig"] == sub["used_c0_scal"]).mean()),
            "ht_match": float((sub["used_ht_orig"] == sub["used_ht_scal"]).mean()),
        })
    pc_df = pd.DataFrame(per_cond)
    pc_df.to_csv(OUT_DIR / "full51_parity_summary.csv", index=False)

    sig = pc_df[pc_df["p_exact"] < 0.05]
    print(f"\nPer-condition paired sign-flip p < 0.05 count: {len(sig)} / 51 (expected ~2.5 by pure chance at alpha=0.05)")
    if len(sig) > 0:
        print(sig[["cond", "nmi_orig", "nmi_scal", "delta_nmi", "p_exact"]].round(4).to_string(index=False))

    # Also compare Scalable vs CDG_VAR2 and Basis_cal win counts on 41 positive conds
    pos_conds = [c for c in pc_df["cond"] if is_pos(c)]
    cdg_m = df_ref[df_ref["method"] == "CDG_VAR2"].groupby("cond")["nmi"].mean()
    bas_m = df_ref[df_ref["method"] == "Basis_cal"].groupby("cond")["nmi"].mean()
    sc_m = df_scal.groupby("cond")["nmi"].mean()
    or_m = df_orig.groupby("cond")["nmi"].mean()
    print(f"\nPositive-cond win rate vs CDG_VAR2 : orig={sum(or_m[c]>cdg_m[c] for c in pos_conds)}/41 | scal={sum(sc_m[c]>cdg_m[c] for c in pos_conds)}/41")
    print(f"Positive-cond win rate vs Basis_cal: orig={sum(or_m[c]>bas_m[c] for c in pos_conds)}/41 | scal={sum(sc_m[c]>bas_m[c] for c in pos_conds)}/41")
    print(f"Max |ΔNMI| across all 51 conds: {pc_df['delta_nmi'].abs().max():.4f} (median |ΔNMI| = {pc_df['delta_nmi'].abs().median():.4f})")
    print(f"Gate match rate: c0={pc_df['c0_match'].mean()*100:.1f}%, heavy_tail={pc_df['ht_match'].mean()*100:.1f}%")


if __name__ == "__main__":
    main()

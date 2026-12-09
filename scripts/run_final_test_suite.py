"""Suite A: Final Frozen Independent Test Confirmation on NEVER-BEFORE-SEEN seeds
(930001..930010, n=10 independent networks per condition).

Compares frozen SW-DGM against 4 standard project baselines:
  1. FRID (baseline.py, frozen alpha=0.1, M=round(0.2N))
  2. CDG-VAR2 (methods.py, frozen alpha=1.0, Row-L2)
  3. VAR2-cal (research_frid_dynamics_v2/models.py, CV alpha in {0.1, 1, 10})
  4. Basis-cal (research_frid_dynamics_v2/models.py, Q4/L20 basis, CV alpha in {0.1, 1, 10})

Computes full Accuracy, NMI, ARI, coverage, runtime, paired differences,
10,000-resample paired bootstrap 95% CIs, and exact paired two-sided sign-flip p-values.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/data/wuyuhang/NS-course-proj/code")
sys.path.insert(0, "/data/wuyuhang/frid_algo_opt")

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_frid import baseline, methods, metrics
from research_frid_crossmodel.simulation import SpikeConfig, simulate_rate, simulate_spiking
from research_frid_dynamics_v2 import models as v2_models
import sw_dgm

TEST_SEEDS = list(range(931001, 931011))  # 10 completely untouched valid seeds
OUT_DIR = Path("/data/wuyuhang/frid_algo_opt/final_test_results")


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


def fit_v2_cv(X: np.ndarray, kind: str, p: int, k: int, seed: int) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    cut = int(0.6 * X.shape[1])
    best_a, best_nmse = 1.0, np.inf
    for a in (0.1, 1.0, 10.0):
        try:
            f = v2_models.fit(X, kind=kind, p=p, alpha=a, train_end=cut)
            sc = v2_models.prediction_scores(f, X, cut)["nmse"]
            if sc < best_nmse:
                best_nmse, best_a = sc, a
        except Exception:
            pass
    full = v2_models.fit(X, kind=kind, p=p, alpha=best_a)
    aff = full.affinity(X)
    lbl_v2 = v2_models.cluster(aff, k=k, seed=seed, version="stable_v2")
    cov = float(np.mean(lbl_v2 >= 0))
    if cov < 1.0:
        lbl_eval = methods.spectral_labels(aff, k, seed, degree_regularization=1e-6, version="legacy_v1")[0]
    else:
        lbl_eval = lbl_v2
    return lbl_eval, cov, time.perf_counter() - t0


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
            # Same counterexample design as research_frid_dynamics_v2/ablate.py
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
            cond = f"{name}/{obs_name}"
            n, T = X.shape
            Xn = baseline.normalize_rows(X)
            m_anc = min(n, max(k, round(0.2 * n)))

            t0 = time.perf_counter()
            frid_lbl = baseline.fit(Xn, k, alg_seed, alpha=0.1, num_anchor=m_anc, ifnorm=False).labels
            sec_frid = time.perf_counter() - t0

            t0 = time.perf_counter()
            cdg_res = methods.fit(Xn, k, alg_seed, method="var2", alpha=1.0)
            cdg_lbl = cdg_res.labels
            sec_cdg = time.perf_counter() - t0

            var2_lbl, var2_cov, sec_var2 = fit_v2_cv(X, "var", 2, k, alg_seed)
            basis_lbl, basis_cov, sec_basis = fit_v2_cv(X, "basis", 20, k, alg_seed)

            sw_res = sw_dgm.fit(X, k, alg_seed)  # FROZEN default adapt_kurt!
            sw_lbl = sw_res.labels
            sec_sw = sw_res.diagnostics["runtime_seconds"]

            for mname, lbl, cov, sec in [
                ("FRID", frid_lbl, 1.0, sec_frid),
                ("CDG_VAR2", cdg_lbl, 1.0, sec_cdg),
                ("VAR2_cal", var2_lbl, var2_cov, sec_var2),
                ("Basis_cal", basis_lbl, basis_cov, sec_basis),
                ("SW_DGM", sw_lbl, sw_res.diagnostics["coverage"], sec_sw),
            ]:
                sc = metrics.evaluate(labels, lbl)
                out.append({
                    "cond": cond,
                    "seed": seed,
                    "n": n,
                    "T": T,
                    "method": mname,
                    "accuracy": sc["accuracy"],
                    "nmi": sc["nmi"],
                    "ari": sc["ari"],
                    "coverage": cov,
                    "seconds": sec,
                    "silent_neurons": sw_res.diagnostics["silent_neurons"] if mname == "SW_DGM" else 0,
                    "used_c0": int(sw_res.diagnostics["used_c0"]) if mname == "SW_DGM" else 0,
                    "used_ht": int(sw_res.diagnostics["used_heavy_tail"]) if mname == "SW_DGM" else 0,
                })
        return out


def paired_stats(diff: np.ndarray, seed: int = 20261209) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    mean = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10000, n))
    boot = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    # Exact two-sided paired sign-flip p-value for n <= 12
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
    p_exact = float(np.mean(perm_means >= abs(mean) - 1e-15))
    return {
        "delta": mean,
        "sd": sd,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_exact": p_exact,
        "wins": int(np.sum(diff > 0)),
        "n": n,
    }


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Record frozen SHA-256 of sw_dgm.py
    sw_sha = hashlib.sha256(Path("/data/wuyuhang/frid_algo_opt/sw_dgm.py").read_bytes()).hexdigest()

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
            tasks.append((name, "spiking", kw, s))

    for s in TEST_SEEDS:
        tasks.append(("CTRL_hidden_drive", "hidden_drive", {}, s))

    rows = []
    with ProcessPoolExecutor(max_workers=min(20, os.cpu_count() or 16)) as ex:
        for chunk in ex.map(run_one_task, tasks):
            rows.extend(chunk)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "test_per_network.csv", index=False)

    # Summary table per (cond, method)
    summ = (
        df.groupby(["cond", "method"], sort=False)[["accuracy", "nmi", "ari", "coverage", "seconds"]]
        .agg(["mean", "std"])
    )
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(OUT_DIR / "test_summary.csv")

    # Paired comparisons: SW_DGM vs each baseline
    comp_rows = []
    conds = list(dict.fromkeys(df["cond"]))
    for cond in conds:
        sub = df[df["cond"] == cond]
        sw_sub = sub[sub["method"] == "SW_DGM"].sort_values("seed")
        for base in ("FRID", "CDG_VAR2", "VAR2_cal", "Basis_cal"):
            b_sub = sub[sub["method"] == base].sort_values("seed")
            assert np.array_equal(sw_sub["seed"].values, b_sub["seed"].values)
            for metric in ("accuracy", "nmi", "ari"):
                st = paired_stats(sw_sub[metric].values - b_sub[metric].values)
                comp_rows.append({"cond": cond, "baseline": base, "metric": metric, **st})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "test_paired_comparisons.csv", index=False)

    receipt = {
        "sw_dgm_sha256": sw_sha,
        "test_seeds": TEST_SEEDS,
        "n_conditions": len(conds),
        "total_method_rows": len(df),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (OUT_DIR / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    # Print clean summary tables
    piv_nmi = df.pivot_table(index="cond", columns="method", values="nmi", aggfunc="mean", sort=False)[
        ["FRID", "CDG_VAR2", "VAR2_cal", "Basis_cal", "SW_DGM"]
    ]
    piv_acc = df.pivot_table(index="cond", columns="method", values="accuracy", aggfunc="mean", sort=False)[
        ["FRID", "CDG_VAR2", "VAR2_cal", "Basis_cal", "SW_DGM"]
    ]
    # Add delta vs CDG and Basis with p-values for NMI
    c_cdg = comp_df[(comp_df["baseline"] == "CDG_VAR2") & (comp_df["metric"] == "nmi")].set_index("cond")
    c_bas = comp_df[(comp_df["baseline"] == "Basis_cal") & (comp_df["metric"] == "nmi")].set_index("cond")
    piv_nmi["d_CDG"] = c_cdg["delta"]
    piv_nmi["p_CDG"] = c_cdg["p_exact"]
    piv_nmi["d_Basis"] = c_bas["delta"]
    piv_nmi["p_Basis"] = c_bas["p_exact"]

    print(f"\n=== FINAL INDEPENDENT TEST COMPLETE in {receipt['elapsed_seconds']:.1f}s ({len(df)} method rows, n=10 fresh seeds) ===")
    print(f"Frozen SW-DGM SHA256: {sw_sha[:16]}\n")
    print("=== MEAN NMI (n=10 fresh TEST seeds) ===")
    print(piv_nmi.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n=== MEAN ACCURACY (n=10 fresh TEST seeds) ===")
    print(piv_acc.to_string(float_format=lambda x: f"{x:.4f}"))

    # Group macro averages
    pos_idx = [c for c in conds if ("NEG_" not in c and "CTRL_" not in c)]
    rate_idx = [c for c in pos_idx if c.startswith("rate_")]
    spk4_std = [c for c in pos_idx if "_r0.3/" in c and "ca_" not in c]
    spk16_idx = [c for c in pos_idx if "_16s/" in c]
    ca_idx = [c for c in pos_idx if ("calcium" in c or "ca_" in c)]
    neg_idx = [c for c in conds if "NEG_" in c]

    print("\n=== GROUP MACRO SUMMARY (NMI | Accuracy | ARI) ===")
    for gname, idx in [
        ("Rate (7 conds)", rate_idx),
        ("Spiking 4s r=0.3 (18)", spk4_std),
        ("Spiking 16s (6)", spk16_idx),
        ("All Calcium (14)", ca_idx),
        ("ALL POSITIVE (41)", pos_idx),
        ("NEGATIVE CTRL (9)", neg_idx),
    ]:
        print(f"\n[{gname}]")
        for met in ("nmi", "accuracy", "ari"):
            p = df[df["cond"].isin(idx)].pivot_table(index="cond", columns="method", values=met, aggfunc="mean")
            m = p[["FRID", "CDG_VAR2", "VAR2_cal", "Basis_cal", "SW_DGM"]].mean()
            print(f"  {met:8s}: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))


if __name__ == "__main__":
    main()

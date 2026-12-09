"""Validate SW-DGM graph_mode candidates and run component ablations on UNSEEN VAL seeds
(920001..920005), comparing against 4 standard project baselines:
  1. FRID (baseline.py)
  2. Frozen CDG-VAR2 (methods.py, alpha=1.0)
  3. Calibrated VAR(2) (research_frid_dynamics_v2/models.py)
  4. Calibrated Q4/L20 Basis (research_frid_dynamics_v2/models.py)

Strictly uses VAL seeds 920001..920005 ONLY (TEST seeds 930001..930010 untouched).
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/data/wuyuhang/NS-course-proj/code")
sys.path.insert(0, "/data/wuyuhang/frid_algo_opt")

import numpy as np
from threadpoolctl import threadpool_limits

from research_frid import baseline, methods, metrics
from research_frid_crossmodel.simulation import SpikeConfig, simulate_rate, simulate_spiking
from research_frid_dynamics_v2 import models as v2_models
import sw_dgm

VAL_SEEDS = [920001, 920002, 920003, 920004, 920005]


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


def fit_v2_cv(X: np.ndarray, kind: str, p: int, k: int, seed: int) -> tuple[np.ndarray, float]:
    """Fair Task-B calibrated VAR2 or Q4/L20 basis (select alpha in (0.1, 1.0, 10.0) by 60/40 prediction NMSE)."""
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
    # Use legacy_v1 with tiny deg_reg=0.0 so we compare full-coverage labels cleanly, AND also record stable_v2 coverage!
    lbl_v2 = v2_models.cluster(aff, k=k, seed=seed, version="stable_v2")
    cov = float(np.mean(lbl_v2 >= 0))
    if cov < 1.0:
        # Evaluate covered NMI vs full fallback; to keep fair full-coverage comparison also compute legacy_v1
        lbl_full = methods.spectral_labels(aff, k, seed, degree_regularization=1e-6, version="legacy_v1")[0]
        return lbl_full, cov
    return lbl_v2, cov


def eval_task(task: tuple) -> list[dict]:
    name, kind, params, seed = task
    with threadpool_limits(limits=1):
        out = []
        if kind == "rate":
            obs_dict, truth, _, _ = simulate_rate(seed=seed, **params)
            labels = truth["labels"]
            items = [("rate", obs_dict["rate"])]
            if name == "rate_tanh_p03":
                # Also add time-shuffle negative control
                perm_t = np.random.default_rng(seed + 888).permutation(obs_dict["rate"].shape[1])
                items.append(("NEG_shuffle", obs_dict["rate"][:, perm_t]))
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
            cond_label = f"{name}/{obs_name}"
            n, T = X.shape
            Xn = baseline.normalize_rows(X)
            m_anc = min(n, max(k, round(0.2 * n)))

            # 4 Baselines
            frid_lbl = baseline.fit(Xn, k, alg_seed, alpha=0.1, num_anchor=m_anc, ifnorm=False).labels
            cdg_lbl = methods.fit(Xn, k, alg_seed, method="var2", alpha=1.0).labels
            var2_lbl, var2_cov = fit_v2_cv(X, "var", 2, k, alg_seed)
            basis_lbl, basis_cov = fit_v2_cv(X, "basis", 20, k, alg_seed)

            # SW-DGM candidates
            res_hyb = sw_dgm.fit(X, k, alg_seed, graph_mode="hybrid_eb")
            res_ak = sw_dgm.fit(X, k, alg_seed, graph_mode="adapt_kurt")
            res_th = sw_dgm.fit(X, k, alg_seed, graph_mode="th35")

            # Key ablations of hybrid_eb
            ab_nowh = sw_dgm.fit(X, k, alg_seed, graph_mode="hybrid_eb", use_self_whiten=False)
            ab_noem = sw_dgm.fit(X, k, alg_seed, graph_mode="hybrid_eb", use_assortative_em=False)
            ab_nosf = sw_dgm.fit(X, k, alg_seed, graph_mode="hybrid_eb", use_sign_filter=False)
            ab_noc0 = sw_dgm.fit(X, k, alg_seed, graph_mode="hybrid_eb", use_c0_gate=False)
            ab_noht = sw_dgm.fit(X, k, alg_seed, graph_mode="hybrid_eb", use_heavy_tail=False)

            row = {
                "cond": cond_label,
                "seed": seed,
                "u_c0": int(res_hyb.diagnostics["used_c0"]),
                "u_ht": int(res_hyb.diagnostics["used_heavy_tail"]),
                "zk": res_hyb.diagnostics["fused_z_kurtosis"],
                "v2_cov": var2_cov,
                "sec_hyb": res_hyb.diagnostics["runtime_seconds"],
            }
            for mname, lbl in [
                ("frid", frid_lbl),
                ("cdg", cdg_lbl),
                ("var2", var2_lbl),
                ("basis", basis_lbl),
                ("hyb", res_hyb.labels),
                ("ak", res_ak.labels),
                ("th35", res_th.labels),
                ("no_wh", ab_nowh.labels),
                ("no_em", ab_noem.labels),
                ("no_sf", ab_nosf.labels),
                ("no_c0", ab_noc0.labels),
                ("no_ht", ab_noht.labels),
            ]:
                sc = metrics.evaluate(labels, lbl)
                row[f"{mname}_nmi"] = sc["nmi"]
                row[f"{mname}_acc"] = sc["accuracy"]
                row[f"{mname}_ari"] = sc["ari"]
            out.append(row)
        return out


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
        for s in VAL_SEEDS:
            tasks.append((name, "rate", kw, s))

    spike_specs = [
        ("LIF_r0.3", dict(model="LIF", r=0.3, n=200, dt=0.05, duration=4000.0)),
        ("EIF_r0.3", dict(model="EIF", r=0.3, n=200, dt=0.05, duration=4000.0)),
        ("AdEx_r0.3", dict(model="AdEx", r=0.3, n=200, dt=0.05, duration=4000.0)),
        ("Izh_r0.3", dict(model="Izhikevich", r=0.3, n=200, dt=0.05, duration=4000.0)),
        ("QIF_r0.3", dict(model="QIF", r=0.3, n=200, dt=0.05, duration=4000.0)),
        ("HH_r0.3", dict(model="HH", r=0.3, n=50, dt=0.01, duration=4000.0)),
        ("LIF_16s", dict(model="LIF", r=0.3, n=200, dt=0.05, duration=16000.0)),
        ("AdEx_16s", dict(model="AdEx", r=0.3, n=200, dt=0.05, duration=16000.0)),
        ("NEG_LIF_r1", dict(model="LIF", r=1.0, n=200, dt=0.05, duration=4000.0)),
    ]
    for name, kw in spike_specs:
        for s in VAL_SEEDS:
            tasks.append((name, "spiking", kw, s))

    rows = []
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as ex:
        for chunk in ex.map(eval_task, tasks):
            rows.extend(chunk)

    import pandas as pd
    df = pd.DataFrame(rows)
    out_dir = Path("/data/wuyuhang/frid_algo_opt/val_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "val_raw.csv", index=False)

    agg = df.groupby("cond", sort=False).mean(numeric_only=True)
    print(f"\nDone in {time.perf_counter()-t0:.1f}s ({len(df)} runs, 5 UNSEEN VAL seeds):\n")
    nmi_cols = ["u_c0", "u_ht", "frid_nmi", "cdg_nmi", "var2_nmi", "basis_nmi", "hyb_nmi", "ak_nmi", "th35_nmi", "no_wh_nmi", "no_em_nmi", "no_sf_nmi", "no_c0_nmi", "no_ht_nmi"]
    print("=== VAL NMI TABLE ===")
    print(agg[nmi_cols].rename(columns=lambda c: c.replace("_nmi", "")).to_string(float_format=lambda x: f"{x:.3f}"))

    pos_idx = [c for c in agg.index if "NEG_" not in c]
    rate_idx = [c for c in pos_idx if c.startswith("rate_")]
    spk4_idx = [c for c in pos_idx if "_r0.3/" in c and "ca_" not in c]
    spk16_idx = [c for c in pos_idx if "_16s/" in c]
    ca_idx = [c for c in pos_idx if ("calcium" in c or "ca_" in c)]
    neg_idx = [c for c in agg.index if "NEG_" in c]

    print("\n=== VAL MACRO MEAN NMI BY GROUP (5 UNSEEN VAL SEEDS) ===")
    mcols = ["frid_nmi", "cdg_nmi", "var2_nmi", "basis_nmi", "hyb_nmi", "ak_nmi", "th35_nmi", "no_wh_nmi", "no_em_nmi", "no_sf_nmi", "no_c0_nmi", "no_ht_nmi"]
    for gname, idx in [
        ("Rate (7 conds)", rate_idx),
        ("Spiking 4s std (18)", spk4_idx),
        ("Spiking 16s (6)", spk16_idx),
        ("All Calcium (12)", ca_idx),
        ("ALL POSITIVE (35)", pos_idx),
        ("NEGATIVE CTRL (6)", neg_idx),
    ]:
        m = agg.loc[idx, mcols].mean()
        print(f"{gname:22s}: " + " ".join(f"{k.replace('_nmi','')}={v:.4f}" for k, v in m.items()))


if __name__ == "__main__":
    main()

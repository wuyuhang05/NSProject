"""Run pure SW-DGM v4 simulation benchmarks vs external baselines (FRID, K-means, CDG-VAR2)
with ZERO mention of older internal versions:
  Part 1: Exact 51-condition x 10-seed synthetic cross-model test (Rate + 6 E/I Spiking models) for SW-DGM v4.
  Part 2: Realistic cortical calcium imaging benchmarks (HierCortex_8k small cores & lobes,
          Awake_Bursty_K20, Awake_Large_K22, Sleep_SlowWave_K20, NEG_Uncoup_K20) comparing
          K-means, FRID, CDG-VAR2, and SW-DGM v4.
  Part 3: 10-seed Rate P=0.5 whole-frame Time-Shuffle negative control for SW-DGM v4.
"""
from __future__ import annotations

import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")  # Use RTX 4090 with 40GB free

sys.path.insert(0, "/data/wuyuhang/NSProject/src")
sys.path.insert(0, "/data/wuyuhang/NS-course-proj/code")
sys.path.insert(0, "/data/wuyuhang/tsinghua_eval_pkg/NF_Benchmark_v2")
sys.path.insert(0, "/data/wuyuhang/tsinghua_eval_pkg")
sys.path.insert(0, "/data/wuyuhang/frid_algo_opt")

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from research_frid import baseline, metrics
from research_frid_crossmodel import matched_5000 as gen_5k
from research_frid_crossmodel.simulation import SpikeConfig, simulate_rate, simulate_spiking
import cdg_var2_gpu_adapter as cdg_mod
import sw_dgm_scalable as sw
from dev_awake_highk_stress import sim_synthetic_brain
from dev_hierarchical_microcircuit_bench import make_hierarchical_cortex, eval_cores

OUT_DIR = Path("/data/wuyuhang/NSProject/results/talk_bench_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TEST_SEEDS = list(range(931001, 931011))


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


def _run_51_task(task: tuple) -> list[dict]:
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
            cond = f"{name}/{obs_name}"
            res = sw.fit(X.astype(np.float32, copy=False), k=k, seed=alg_seed, device="cpu", top_k="auto")
            sc = metrics.evaluate(labels, res.labels)
            out.append({
                "cond": cond,
                "seed": seed,
                "accuracy": float(sc["accuracy"]),
                "nmi": float(sc["nmi"]),
                "ari": float(sc["ari"]),
                "coverage": float(res.diagnostics.get("coverage", 1.0)),
                "seconds": float(res.diagnostics.get("runtime_seconds", 0.0)),
            })
        return out


def run_part1_51cond():
    print("=== PART 1: Pure SW-DGM v4 on 51-condition x 10-seed cross-model benchmark ===", flush=True)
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

    ctx = multiprocessing.get_context("spawn")
    all_rows = []
    with ProcessPoolExecutor(max_workers=24, mp_context=ctx) as ex:
        for chunk in ex.map(_run_51_task, tasks):
            all_rows.extend(chunk)

    df = pd.DataFrame(all_rows)
    out_csv = OUT_DIR / "v4_full51_crossmodel.csv"
    df.to_csv(out_csv, index=False)

    # Quick summary vs test_summary.csv baselines
    ref = pd.read_csv("/data/wuyuhang/NSProject/results/final_test_results/test_summary.csv")
    piv = ref.pivot(index="cond", columns="method", values="nmi_mean")
    v4_mean = df.groupby("cond")["nmi"].mean()
    piv["SW_DGM_v4"] = v4_mean
    neg_mask = piv.index.str.contains("NEG")
    ctrl_mask = piv.index.str.contains("CTRL")
    pos = piv[(~neg_mask) & (~ctrl_mask)]
    neg = piv[neg_mask]
    print(f"Done 51-cond SW-DGM v4 in {time.perf_counter()-t0:.1f}s -> {out_csv}", flush=True)
    print(f"  41 Pos Mean NMI: FRID={pos['FRID'].mean():.4f} | CDG={pos['CDG_VAR2'].mean():.4f} | Basis={pos['Basis_cal'].mean():.4f} | v4={pos['SW_DGM_v4'].mean():.4f}", flush=True)
    print(f"  Wins (41 pos): v4 > CDG = {(pos['SW_DGM_v4'] > pos['CDG_VAR2']).sum()}/41 | v4 > Basis = {(pos['SW_DGM_v4'] > pos['Basis_cal']).sum()}/41 | v4 > FRID = {(pos['SW_DGM_v4'] > pos['FRID']).sum()}/41", flush=True)
    print(f"  9 Neg Mean NMI: FRID={neg['FRID'].mean():.4f} | CDG={neg['CDG_VAR2'].mean():.4f} | v4={neg['SW_DGM_v4'].mean():.4f}", flush=True)


def run_four_methods(X: np.ndarray, k: int, seed: int) -> dict[str, tuple[np.ndarray, float]]:
    """Run K-means, FRID, CDG-VAR2, and SW-DGM v4 on the exact same row-normalized X."""
    x_norm = baseline.normalize_rows(X.astype(np.float64))
    segs = np.array([[0, X.shape[1]]], dtype=np.int64)
    out = {}

    t0 = time.perf_counter()
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=2048, n_init=5, max_iter=200)
    out["K-means"] = (km.fit_predict(x_norm).astype(np.int64), time.perf_counter() - t0)

    t0 = time.perf_counter()
    fp = baseline.fit(x_norm, k, seed, num_anchor=min(1000, X.shape[0] // 2), alpha=0.1, ifnorm=False)
    out["FRID"] = (fp.labels.astype(np.int64), time.perf_counter() - t0)

    t0 = time.perf_counter()
    cp = cdg_mod.fit(xs=(x_norm,), segments=(segs,), k_values=(k,), seeds=(seed,), parameters={})
    out["CDG-VAR2"] = (cp[(k, seed)]["labels"][0].astype(np.int64), time.perf_counter() - t0)

    t0 = time.perf_counter()
    sp = sw.fit(X.astype(np.float32, copy=False), k=k, seed=seed, device="cuda", top_k="auto")
    out["SW-DGM v4"] = (sp.labels.astype(np.int64), time.perf_counter() - t0)
    return out


def run_part2_cortical_and_shuffle():
    print("\n=== PART 2: Realistic Cortical Calcium Benchmarks (K-means vs FRID vs CDG-VAR2 vs SW-DGM v4) ===", flush=True)
    # Warmup
    _w = np.random.default_rng(0).standard_normal((80, 160)).astype(np.float32)
    sw.fit(_w, k=4, seed=0, device="cuda")

    rows = []
    # 1. Hierarchical Multi-Scale Cortex (N=8000, T=4000, K=15, embedded 140..340 small cores + 3D drift + 30 ROI artifacts)
    X_hc, y_lobe, core_masks, core_sizes = make_hierarchical_cortex(8000, 4000, seed=20261229)
    preds_hc = run_four_methods(X_hc, k=15, seed=0)
    for m, (lbl, sec) in preds_hc.items():
        lobe_nmi, f1, prec, szs, _ = eval_cores(lbl, y_lobe, core_masks, 15)
        rows.append(dict(benchmark="HierCortex_8k_CoreF1", method=m, score=f1, aux_score=prec, seconds=sec))
        rows.append(dict(benchmark="HierCortex_8k_LobeNMI", method=m, score=lobe_nmi, aux_score=f1, seconds=sec))
        print(f"  [HierCortex 8k | {m:10s}] CoreF1={f1:.4f} CorePrec={prec:.4f} LobeNMI={lobe_nmi:.4f} szs={szs} ({sec:.1f}s)", flush=True)

    # 2. Awake Bursty K=20, Awake Large K=22, Sleep SlowWave K=20, NEG Uncoupled K=20
    brain_cases = [
        ("Awake_Bursty_K20",   4000, 4000, 20, "awake_bursty",        25),
        ("Awake_Large_K22",    8000, 4000, 22, "awake_large",         40),
        ("Sleep_SlowWave_K20", 4000, 4000, 20, "sleep_slowwave",      25),
        ("NEG_Uncoup_K20",     4000, 4000, 20, "neg_awake_uncoupled", 25),
    ]
    for name, N, T, K, mode, ndup in brain_cases:
        Xb, yb = sim_synthetic_brain(N, T, K, mode, n_dup_pairs=ndup, seed=20261216 + K)
        preds_b = run_four_methods(Xb, k=K, seed=0)
        for m, (lbl, sec) in preds_b.items():
            sc = metrics.evaluate(yb, lbl)
            rows.append(dict(benchmark=name, method=m, score=float(sc["nmi"]), aux_score=float(sc["accuracy"]), seconds=sec))
            print(f"  [{name:18s} | {m:10s}] NMI={sc['nmi']:.4f} Acc={sc['accuracy']:.4f} ({sec:.1f}s)", flush=True)

    # 3. 10-seed Rate P=0.5 Time-Shuffle control for SW-DGM v4
    print("\n=== PART 3: 10-seed Rate P=0.5 Time-Shuffle for SW-DGM v4 ===", flush=True)
    shuf_nmis, shuf_accs = [], []
    for s in range(1001, 1011):
        folder = gen_5k.generate("Rate", s, 0.5)
        raw = np.load(folder / "X.npy")
        truth = np.load(folder / "labels.npy")
        x = baseline.normalize_rows(raw)
        perm = np.random.default_rng(s + 99999).permutation(x.shape[1])
        x_shuf = np.ascontiguousarray(x[:, perm]).astype(np.float32)
        sp = sw.fit(x_shuf, k=5, seed=s + 70000, device="cuda", top_k="auto")
        sc = metrics.evaluate(truth, sp.labels)
        shuf_nmis.append(float(sc["nmi"]))
        shuf_accs.append(float(sc["accuracy"]))
    print(f"  [Rate_P0.5_TimeShuffle | SW-DGM v4, 10 seeds] NMI={np.mean(shuf_nmis):.4f}±{np.std(shuf_nmis):.4f} Acc={np.mean(shuf_accs)*100:.2f}%", flush=True)
    rows.append(dict(benchmark="Rate_P0.5_TimeShuffle", method="SW-DGM v4", score=float(np.mean(shuf_nmis)), aux_score=float(np.mean(shuf_accs)), seconds=0.0))

    df_out = pd.DataFrame(rows)
    out_csv = OUT_DIR / "v4_cortical_and_shuffle_sim.csv"
    df_out.to_csv(out_csv, index=False)
    print("Saved:", out_csv, flush=True)


if __name__ == "__main__":
    run_part1_51cond()
    run_part2_cortical_and_shuffle()
    print("ALL PURE SW-DGM v4 SIMULATION BENCHMARKS COMPLETE!", flush=True)

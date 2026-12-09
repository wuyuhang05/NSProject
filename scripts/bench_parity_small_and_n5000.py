"""Parity benchmark comparing frozen sw_dgm.py vs sw_dgm_scalable.py on:
  Part A: Small-N (N=200) diverse cross-model independent TEST conditions (seeds 931001..931005)
          testing both default Scalable (f64/sparse CSR) AND aggressive Scalable (f32 + top_k=64).
  Part B: Large-scale N~5000, T=6000 independent TEST suite (seeds 940001..940005, P=0.3/0.5/0.6/0.7)
          comparing frozen SW-DGM (CPU) vs Scalable (CPU f32) vs Scalable (GPU 4090 f32),
          plus top_k ablation (128, 256, 384, 512) at P=0.6.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/data/wuyuhang/NS-course-proj/code")
sys.path.insert(0, "/data/wuyuhang/frid_algo_opt")

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from research_frid import metrics
from research_frid.simulation import SimulationConfig, generate_dataset
from research_frid_crossmodel.simulation import SpikeConfig, simulate_rate, simulate_spiking
import sw_dgm
import sw_dgm_scalable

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


def run_small_n_parity(device_gpu: bool) -> pd.DataFrame:
    print("=== PART A: Small-N (N=200) Cross-Model Parity Benchmark (seeds 931001..931005) ===", flush=True)
    seeds = list(range(931001, 931006))

    rate_specs = [
        ("rate_tanh_p05", dict(p=0.5, dyn="tanh", obs="tanh", steps=2000)),
        ("rate_tanh_p06", dict(p=0.6, dyn="tanh", obs="tanh", steps=2000)),
        ("rate_softsign_p03", dict(p=0.3, dyn="softsign", obs="softsign", steps=2000)),
        ("NEG_rate_p1_eq", dict(p=1.0, dyn="tanh", obs="tanh", steps=2000, equal=True)),
    ]
    spike_specs = [
        ("LIF_16s", dict(model="LIF", r=0.3, n=200, dt=0.05, duration=16000.0), ("voltage", "spikes", "calcium_proxy")),
        ("AdEx_16s", dict(model="AdEx", r=0.3, n=200, dt=0.05, duration=16000.0), ("voltage", "spikes", "calcium_proxy")),
        ("LIF_r0.3", dict(model="LIF", r=0.3, n=200, dt=0.05, duration=4000.0), ("spikes", "ca_slow500")),
        ("Izh_r0.3", dict(model="Izhikevich", r=0.3, n=200, dt=0.05, duration=4000.0), ("voltage",)),
        ("NEG_LIF_r1", dict(model="LIF", r=1.0, n=200, dt=0.05, duration=4000.0), ("spikes",)),
    ]

    rows = []
    # Warm up Numba JIT
    _w = np.random.default_rng(0).standard_normal((40, 120))
    sw_dgm.fit(_w, k=3, seed=0)
    sw_dgm_scalable.fit(_w, k=3, seed=0, device="cpu")
    if device_gpu:
        sw_dgm_scalable.fit(_w, k=3, seed=0, device="cuda")

    def eval_item(cond_name: str, X: np.ndarray, labels: np.ndarray, seed: int):
        alg_seed = seed + 700
        # 1. Frozen original SW-DGM
        t0 = time.perf_counter()
        r_orig = sw_dgm.fit(X, k=5, seed=alg_seed)
        t_orig = time.perf_counter() - t0
        sc_orig = metrics.evaluate(labels, r_orig.labels)

        configs = [
            ("Scalable_CPU_auto", dict(device="cpu", precision="auto", top_k="auto")),
            ("Scalable_CPU_f32_k64", dict(device="cpu", precision="float32", top_k=64)),
        ]
        if device_gpu:
            configs.append(("Scalable_GPU_f32_k64", dict(device="cuda", precision="float32", top_k=64)))

        rows.append({
            "cond": cond_name, "seed": seed, "method": "SW_DGM_orig",
            "nmi": sc_orig["nmi"], "acc": sc_orig["accuracy"], "ari": sc_orig["ari"],
            "agree_ari": 1.0, "sec": t_orig,
            "used_c0": int(r_orig.diagnostics["used_c0"]),
            "used_ht": int(r_orig.diagnostics["used_heavy_tail"]),
        })

        for mname, kw in configs:
            t0 = time.perf_counter()
            r_s = sw_dgm_scalable.fit(X, k=5, seed=alg_seed, **kw)
            t_s = time.perf_counter() - t0
            sc_s = metrics.evaluate(labels, r_s.labels)
            agree = float(adjusted_rand_score(r_orig.labels, r_s.labels))
            rows.append({
                "cond": cond_name, "seed": seed, "method": mname,
                "nmi": sc_s["nmi"], "acc": sc_s["accuracy"], "ari": sc_s["ari"],
                "agree_ari": agree, "sec": t_s,
                "used_c0": int(r_s.diagnostics["used_c0"]),
                "used_ht": int(r_s.diagnostics["used_heavy_tail"]),
            })

    for name, kw in rate_specs:
        for s in seeds:
            obs, truth, _, _ = simulate_rate(seed=s, **kw)
            eval_item(name, obs["rate"], truth["labels"], s)
        print(f"  done {name}", flush=True)

    for name, kw, obs_list in spike_specs:
        for s in seeds:
            cfg = SpikeConfig(**kw)
            obs, truth, events, _ = simulate_spiking(cfg, s)
            for oname in obs_list:
                if oname == "ca_slow500":
                    X = make_calcium(events["times"], events["neurons"], cfg.n, cfg.burn, cfg.duration, 20.0, 500.0, 0.05, s)
                else:
                    X = obs[oname]
                eval_item(f"{name}/{oname}", X, truth["labels"], s)
        print(f"  done {name}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "parity_small_n.csv", index=False)

    piv = df.groupby(["cond", "method"])[["nmi", "acc", "agree_ari", "sec"]].mean().unstack("method")
    print("\n--- Small-N Mean NMI Summary ---")
    cols = [c for c in ("SW_DGM_orig", "Scalable_CPU_auto", "Scalable_CPU_f32_k64", "Scalable_GPU_f32_k64") if c in piv["nmi"].columns]
    print(piv["nmi"][cols].round(4).to_string())
    return df


def run_n5000_parity(device_gpu: bool) -> pd.DataFrame:
    print("\n=== PART B: N~5000, T=6000 Parity Benchmark (seeds 940001..940005, P=0.3/0.5/0.6/0.7) ===", flush=True)
    orig_df = pd.read_csv("/data/wuyuhang/frid_algo_opt/final_test_results/n5000_per_network.csv")
    seeds = [940001, 940002, 940003, 940004, 940005]
    ps = [0.3, 0.5, 0.6, 0.7]

    rows = []
    for p in ps:
        for s in seeds:
            cfg = SimulationConfig(p=p, mean_size=1000, n_steps=6000)
            data = generate_dataset(cfg, seed=s)
            X = data.X.astype(np.float32)
            labels = data.labels

            # Reference frozen SW_DGM & CDG_VAR2 from verified Suite B CSV
            for ref_m in ("CDG_VAR2", "SW_DGM"):
                sub = orig_df[(orig_df["p"] == p) & (orig_df["seed"] == s) & (orig_df["method"] == ref_m)].iloc[0]
                rows.append({
                    "p": p, "seed": s, "n": int(X.shape[0]), "T": int(X.shape[1]),
                    "method": f"{ref_m}_orig", "top_k": -1,
                    "acc": float(sub["accuracy"]), "nmi": float(sub["nmi"]), "ari": float(sub["ari"]),
                    "sec": float(sub["seconds"]), "vram_mb": 0.0,
                })

            # Scalable CPU (f32, top_k=384)
            r_cpu = sw_dgm_scalable.fit(X, k=5, seed=s, device="cpu", precision="float32", top_k=384)
            sc_cpu = metrics.evaluate(labels, r_cpu.labels)
            rows.append({
                "p": p, "seed": s, "n": int(X.shape[0]), "T": int(X.shape[1]),
                "method": "Scalable_CPU_k384", "top_k": 384,
                "acc": sc_cpu["accuracy"], "nmi": sc_cpu["nmi"], "ari": sc_cpu["ari"],
                "sec": r_cpu.diagnostics["runtime_seconds"], "vram_mb": 0.0,
            })

            # Scalable GPU 4090 (f32, top_k=384)
            if device_gpu:
                r_gpu = sw_dgm_scalable.fit(X, k=5, seed=s, device="cuda", precision="float32", top_k=384)
                sc_gpu = metrics.evaluate(labels, r_gpu.labels)
                rows.append({
                    "p": p, "seed": s, "n": int(X.shape[0]), "T": int(X.shape[1]),
                    "method": "Scalable_GPU_k384", "top_k": 384,
                    "acc": sc_gpu["accuracy"], "nmi": sc_gpu["nmi"], "ari": sc_gpu["ari"],
                    "sec": r_gpu.diagnostics["runtime_seconds"], "vram_mb": r_gpu.diagnostics["peak_vram_mb"],
                })
                print(
                    f"  P={p} seed={s} (N={X.shape[0]}): orig={rows[-3]['nmi']:.4f} ({rows[-3]['sec']:.1f}s) | "
                    f"CPU={sc_cpu['nmi']:.4f} ({r_cpu.diagnostics['runtime_seconds']:.1f}s) | "
                    f"GPU={sc_gpu['nmi']:.4f} ({r_gpu.diagnostics['runtime_seconds']:.1f}s, {r_gpu.diagnostics['peak_vram_mb']:.0f}MB)",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "parity_n5000.csv", index=False)

    print("\n--- N~5000 Summary (Mean NMI & Runtime) ---")
    print(df.groupby(["p", "method"])[["acc", "nmi", "ari", "sec", "vram_mb"]].mean().round(4).to_string())

    # Quick top_k ablation at P=0.6 on GPU (seeds 940001..940003)
    if device_gpu:
        print("\n=== PART B2: top_k Ablation at N~5000, P=0.6 (GPU) ===", flush=True)
        ab_rows = []
        for s in seeds[:3]:
            cfg = SimulationConfig(p=0.6, mean_size=1000, n_steps=6000)
            data = generate_dataset(cfg, seed=s)
            X = data.X.astype(np.float32)
            for tk in (128, 256, 384, 512, 1024):
                r = sw_dgm_scalable.fit(X, k=5, seed=s, device="cuda", precision="float32", top_k=tk)
                sc = metrics.evaluate(data.labels, r.labels)
                ab_rows.append({
                    "seed": s, "n": X.shape[0], "top_k": tk,
                    "acc": sc["accuracy"], "nmi": sc["nmi"], "ari": sc["ari"],
                    "sec": r.diagnostics["runtime_seconds"], "nnz": r.diagnostics["nnz"],
                })
        ab_df = pd.DataFrame(ab_rows)
        ab_df.to_csv(OUT_DIR / "ablation_topk_n5000.csv", index=False)
        print(ab_df.groupby("top_k")[["acc", "nmi", "ari", "sec", "nnz"]].mean().round(4).to_string())
    return df


def main():
    try:
        import torch
        has_gpu = torch.cuda.is_available()
        if has_gpu:
            print(f"CUDA available: {torch.cuda.get_device_name(0)}", flush=True)
    except Exception:
        has_gpu = False
    run_small_n_parity(has_gpu)
    run_n5000_parity(has_gpu)


if __name__ == "__main__":
    main()

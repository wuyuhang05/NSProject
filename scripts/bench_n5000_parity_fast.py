"""Fast complete N~5000, T=6000 parity benchmark (seeds 940001..940005, P=0.3/0.5/0.6/0.7)
using blas_threads=16 for data generation, comparing:
  - Frozen CDG-VAR2 (from verified Suite B CSV)
  - Frozen SW-DGM (from verified Suite B CSV, dense float64 CPU)
  - SW-DGM-Scalable CPU (auto: dense_f32_fast for dense N<=8500)
  - SW-DGM-Scalable GPU 4090 (auto: dense_f32_fast with GPU eigsh)
  - Plus top_k ablation (128, 256, 384, 512, 1024, None) at P=0.6 on GPU.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, "/data/wuyuhang/NS-course-proj/code")
sys.path.insert(0, "/data/wuyuhang/frid_algo_opt")

import numpy as np
import pandas as pd
import torch

from research_frid import metrics
from research_frid.simulation import SimulationConfig, generate_dataset
import sw_dgm_scalable

OUT_DIR = Path("/data/wuyuhang/frid_algo_opt/scalable_bench_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    # Warmup JIT + CUDA
    _w = np.random.default_rng(0).standard_normal((120, 240)).astype(np.float32)
    sw_dgm_scalable.fit(_w, k=5, seed=0, device="cuda")
    sw_dgm_scalable.fit(_w, k=5, seed=0, device="cpu")
    _w2 = np.random.default_rng(1).standard_normal((700, 900)).astype(np.float32)
    sw_dgm_scalable.fit(_w2, k=5, seed=0, device="cuda", top_k=None)

    orig_df = pd.read_csv("/data/wuyuhang/frid_algo_opt/final_test_results/n5000_per_network.csv")
    seeds = [940001, 940002, 940003, 940004, 940005]
    ps = [0.3, 0.5, 0.6, 0.7]

    rows = []
    ab_rows = []
    for p in ps:
        for s in seeds:
            cfg = SimulationConfig(p=p, mean_size=1000, n_steps=6000)
            data = generate_dataset(cfg, seed=s, blas_threads=16)
            X = data.X.astype(np.float32)
            labels = data.labels

            for ref_m in ("CDG_VAR2", "SW_DGM"):
                sub = orig_df[(orig_df["p"] == p) & (orig_df["seed"] == s) & (orig_df["method"] == ref_m)].iloc[0]
                rows.append({
                    "p": p, "seed": s, "n": int(X.shape[0]), "T": int(X.shape[1]),
                    "method": f"{ref_m}_orig",
                    "acc": float(sub["accuracy"]), "nmi": float(sub["nmi"]), "ari": float(sub["ari"]),
                    "sec": float(sub["seconds"]), "vram_mb": 0.0,
                })

            r_cpu = sw_dgm_scalable.fit(X, k=5, seed=s, device="cpu", precision="float32", top_k="auto")
            sc_cpu = metrics.evaluate(labels, r_cpu.labels)
            rows.append({
                "p": p, "seed": s, "n": int(X.shape[0]), "T": int(X.shape[1]),
                "method": "Scalable_CPU_auto",
                "acc": sc_cpu["accuracy"], "nmi": sc_cpu["nmi"], "ari": sc_cpu["ari"],
                "sec": r_cpu.diagnostics["runtime_seconds"], "vram_mb": 0.0,
            })

            r_gpu = sw_dgm_scalable.fit(X, k=5, seed=s, device="cuda", precision="float32", top_k="auto")
            sc_gpu = metrics.evaluate(labels, r_gpu.labels)
            rows.append({
                "p": p, "seed": s, "n": int(X.shape[0]), "T": int(X.shape[1]),
                "method": "Scalable_GPU_auto",
                "acc": sc_gpu["accuracy"], "nmi": sc_gpu["nmi"], "ari": sc_gpu["ari"],
                "sec": r_gpu.diagnostics["runtime_seconds"], "vram_mb": r_gpu.diagnostics["peak_vram_mb"],
            })

            print(
                f"  P={p} seed={s} (N={X.shape[0]}): orig={rows[-3]['nmi']:.4f} ({rows[-3]['sec']:.1f}s) | "
                f"CPU_auto={sc_cpu['nmi']:.4f} ({r_cpu.diagnostics['runtime_seconds']:.1f}s) | "
                f"GPU_auto={sc_gpu['nmi']:.4f} ({r_gpu.diagnostics['runtime_seconds']:.1f}s, {r_gpu.diagnostics['peak_vram_mb']:.0f}MB)",
                flush=True,
            )

            # top_k ablation on P=0.6 (first 3 seeds)
            if p == 0.6 and s in seeds[:3]:
                for tk in (128, 256, 384, 512, 1024, None):
                    rk = sw_dgm_scalable.fit(X, k=5, seed=s, device="cuda", precision="float32", top_k=tk)
                    sck = metrics.evaluate(labels, rk.labels)
                    ab_rows.append({
                        "seed": s, "n": int(X.shape[0]), "top_k": "None(dense)" if tk is None else str(tk),
                        "acc": sck["accuracy"], "nmi": sck["nmi"], "ari": sck["ari"],
                        "sec": rk.diagnostics["runtime_seconds"], "nnz_M": rk.diagnostics["nnz"] / 1e6,
                    })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "parity_n5000.csv", index=False)
    print("\n================ N~5000, T=6000 PARITY SUMMARY (n=5 seeds) ================")
    print(df.groupby(["p", "method"])[["acc", "nmi", "ari", "sec", "vram_mb"]].mean().round(4).to_string())

    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(OUT_DIR / "ablation_topk_n5000.csv", index=False)
    print("\n================ top_k ABLATION AT N~5000, P=0.6 (n=3 seeds, GPU) ================")
    print(ab_df.groupby("top_k", sort=False)[["acc", "nmi", "ari", "sec", "nnz_M"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()

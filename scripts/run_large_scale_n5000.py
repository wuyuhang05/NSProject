"""Suite B: Large-Scale N~5000, T=6000 Rate Network Confirmation (P = 0.3, 0.5, 0.6, 0.7)
on fresh independent seeds (940001..940005, n=5 independent networks per P).

Compares:
  1. FRID (publication setting M=1000, alpha=0.1, Row-L2)
  2. CDG-VAR2 (frozen alpha=1.0, Row-L2)
  3. SW-DGM (frozen default)
"""
from __future__ import annotations

import hashlib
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
from research_frid.simulation import SimulationConfig, generate_dataset
import sw_dgm

SEEDS = [940001, 940002, 940003, 940004, 940005]
PS = [0.3, 0.5, 0.6, 0.7]
OUT_DIR = Path("/data/wuyuhang/frid_algo_opt/final_test_results")


def run_one(task: tuple) -> list[dict]:
    p, seed = task
    with threadpool_limits(limits=2):
        cfg = SimulationConfig(p=p, mean_size=1000, n_steps=6000)
        t_sim = time.perf_counter()
        data = generate_dataset(cfg, seed=seed, blas_threads=2)
        sim_sec = time.perf_counter() - t_sim
        X, labels = data.X, data.labels
        n, T = X.shape
        alg_seed = seed + 700
        Xn = baseline.normalize_rows(X)

        rows = []
        # 1. FRID M=1000
        t0 = time.perf_counter()
        frid_res = baseline.fit(Xn, k=5, seed=alg_seed, alpha=0.1, num_anchor=1000, ifnorm=False)
        frid_sec = time.perf_counter() - t0
        sc = metrics.evaluate(labels, frid_res.labels)
        rows.append(dict(p=p, seed=seed, n=n, T=T, method="FRID_M1000", seconds=frid_sec, sim_sec=sim_sec, **sc))

        # 2. CDG-VAR2 frozen alpha=1.0
        t0 = time.perf_counter()
        cdg_res = methods.fit(Xn, k=5, seed=alg_seed, method="var2", alpha=1.0)
        cdg_sec = time.perf_counter() - t0
        sc = metrics.evaluate(labels, cdg_res.labels)
        rows.append(dict(p=p, seed=seed, n=n, T=T, method="CDG_VAR2", seconds=cdg_sec, sim_sec=sim_sec, **sc))

        # 3. SW-DGM frozen
        sw_res = sw_dgm.fit(X, k=5, seed=alg_seed)
        sc = metrics.evaluate(labels, sw_res.labels)
        rows.append(dict(p=p, seed=seed, n=n, T=T, method="SW_DGM", seconds=sw_res.diagnostics["runtime_seconds"], sim_sec=sim_sec, **sc))

        print(f"Done P={p} seed={seed} N={n} | FRID nmi={rows[0]['nmi']:.3f} | CDG nmi={rows[1]['nmi']:.3f} | SW-DGM nmi={rows[2]['nmi']:.3f} ({rows[2]['seconds']:.1f}s)", flush=True)
        return rows


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(p, s) for p in PS for s in SEEDS]
    rows = []
    # Run 8 workers x 2 BLAS threads = 16 cores total
    with ProcessPoolExecutor(max_workers=8) as ex:
        for chunk in ex.map(run_one, tasks):
            rows.extend(chunk)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "n5000_per_network.csv", index=False)

    print(f"\n=== N~5000 T=6000 BENCHMARK COMPLETE in {time.perf_counter()-t0:.1f}s ===\n")
    for met in ("accuracy", "nmi", "ari", "seconds"):
        piv = df.pivot_table(index="p", columns="method", values=met, aggfunc=["mean", "std"])
        print(f"--- {met.upper()} ---")
        print(piv.to_string(float_format=lambda x: f"{x:.4f}"))
        print()


if __name__ == "__main__":
    main()

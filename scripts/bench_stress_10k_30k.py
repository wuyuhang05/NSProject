"""Large-Scale Stress Test for SW-DGM Scalable at Real-Data Regime: N = 5,000 .. 30,000, T = 10,000 .. 30,000.

Tests BOTH computational performance (wall time, stage breakdown, peak host RAM, peak GPU VRAM, CSR nnz)
AND true ground-truth module recovery (Accuracy, NMI, ARI) on:
  1. Modular recurrent rate networks (K=5, strong crosstalk P=0.5 & P=0.6) at:
       (N=5k, T=10k), (N=10k, T=10k), (N=15k, T=15k), (N=20k, T=20k), (N=30k, T=30k)
  2. Modular slow calcium-imaging-like network (N=20,000, T=20,000, K=5, slow exponential tail tau=5 frames
     + shared global drift + camera noise) verifying large-N lag=0 calcium gate fires & recovers modules!
  3. Uncoupled pure-noise negative control (N=20,000, T=20,000) verifying zero false positives at scale.
"""
from __future__ import annotations

import gc
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, "/data/wuyuhang/NS-course-proj/code")
sys.path.insert(0, "/data/wuyuhang/frid_algo_opt")

import numpy as np
import pandas as pd
import torch

from research_frid import metrics
import sw_dgm_scalable

OUT_DIR = Path("/data/wuyuhang/frid_algo_opt/scalable_bench_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_rss_mb() -> float:
    """Current resident set size in MB (Linux /proc/self/status)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def get_hwm_mb() -> float:
    """Peak resident set size (VmHWM) in MB."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def simulate_large_modular_gpu(
    N: int,
    T: int,
    k: int = 5,
    p_cross: float = 0.5,
    deg: int = 80,
    g_rec: float = 1.2,
    dt: float = 0.1,
    tau: float = 0.2,
    tau_noise: float = 0.5,
    noise_amp: float = 0.5,
    calcium_tau: float = 0.0,
    substeps: int = 1,
    global_amp: float = 0.0,
    obs_noise: float = 0.0,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast GPU sparse-recurrent modular neural network matching research_frid/simulation.py ODE!

    Exact dynamics from research_frid/simulation.py (H += (dt/tau)*(-H + W@tanh(H) + noise_amp*input_state)
    with OU colored noise tau_noise=0.5), scaled via sparse CSR W (deg incoming synapses per neuron,
    fraction 1-p_cross within-module and p_cross cross-module) so N=10k..30k generates in seconds!
    Optional substeps + slow calcium exponential blur + global drift + camera noise models 2P calcium imaging.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(k, dtype=np.int64), N // k)
    if labels.size < N:
        labels = np.concatenate([labels, np.arange(N - labels.size, dtype=np.int64)])
    perm = rng.permutation(N)
    labels = labels[perm]

    mod_nodes = [np.flatnonzero(labels == c) for c in range(k)]
    n_in_deg = max(1, int(round(deg * (1.0 - p_cross))))
    n_out_deg = deg - n_in_deg

    rows_list = []
    cols_list = []
    for c in range(k):
        src_mod = mod_nodes[c]
        other_mods = np.concatenate([mod_nodes[m] for m in range(k) if m != c])
        m_cnt = src_mod.size
        in_cols = rng.choice(src_mod, size=(m_cnt, n_in_deg), replace=True)
        rows_list.append(np.repeat(src_mod, n_in_deg))
        cols_list.append(in_cols.ravel())
        if n_out_deg > 0:
            out_cols = rng.choice(other_mods, size=(m_cnt, n_out_deg), replace=True)
            rows_list.append(np.repeat(src_mod, n_out_deg))
            cols_list.append(out_cols.ravel())

    rows_np = np.concatenate(rows_list).astype(np.int64)
    cols_np = np.concatenate(cols_list).astype(np.int64)
    vals_np = (rng.standard_normal(rows_np.size) * (g_rec / np.sqrt(deg))).astype(np.float32)

    dev = torch.device("cuda")
    indices = torch.as_tensor(np.vstack([rows_np, cols_np]), dtype=torch.long, device=dev)
    values = torch.as_tensor(vals_np, dtype=torch.float32, device=dev)
    W_sp = torch.sparse_coo_tensor(indices, values, size=(N, N), device=dev).to_sparse_csr()

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 100)

    X_cpu = np.empty((N, T), dtype=np.float32)
    burn = 100
    H = (torch.rand(N, device=dev, generator=gen, dtype=torch.float32) * 2.0 - 1.0)
    inp_state = torch.ones(N, device=dev, dtype=torch.float32)
    decay = float(np.exp(-dt / tau_noise))
    innov_scale = float(np.sqrt(tau_noise / dt))
    alpha_h = float(dt / tau)

    ca = torch.zeros(N, device=dev, dtype=torch.float32)
    dec_ca = float(np.exp(-1.0 / (calcium_tau * substeps))) if calcium_tau > 0 else 0.0
    g_state = 0.0
    rng_g = np.random.default_rng(seed + 999)

    chunk_t = 512
    buf_gpu = torch.empty((N, chunk_t), device=dev, dtype=torch.float32)
    with torch.no_grad():
        for t in range(-burn, T):
            for _ in range(substeps):
                r = torch.tanh(H)
                jr = torch.mv(W_sp, r) + noise_amp * inp_state
                H = H + alpha_h * (-H + jr)
                innov = torch.randn(N, device=dev, generator=gen, dtype=torch.float32) * innov_scale
                inp_state = innov + (inp_state - innov) * decay
                if calcium_tau > 0:
                    ca = dec_ca * ca + torch.relu(r + 0.3)
            obs_vec = ca if calcium_tau > 0 else r
            if t >= 0:
                if global_amp > 0:
                    g_state = 0.85 * g_state + float(rng_g.standard_normal())
                    obs_vec = obs_vec + (global_amp * g_state)
                if obs_noise > 0:
                    obs_vec = obs_vec + torch.randn(N, device=dev, generator=gen, dtype=torch.float32) * obs_noise
                c_pos = t % chunk_t
                buf_gpu[:, c_pos] = obs_vec
                if c_pos == chunk_t - 1 or t == T - 1:
                    t_start = t - c_pos
                    X_cpu[:, t_start : t + 1] = buf_gpu[:, : c_pos + 1].cpu().numpy()

    del W_sp, H, inp_state, ca, buf_gpu, indices, values
    torch.cuda.empty_cache()
    print(f"  [sim] Generated N={N}, T={T}, p_cross={p_cross}, ca_tau={calcium_tau} in {time.perf_counter()-t0:.1f}s", flush=True)
    return X_cpu, labels


def main():
    print(f"Stress-Test GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB VRAM)", flush=True)

    # Warm up Numba + CUDA
    _w = np.random.default_rng(0).standard_normal((100, 200)).astype(np.float32)
    sw_dgm_scalable.fit(_w, k=5, seed=0, device="cuda", precision="float32")
    sw_dgm_scalable.fit(_w, k=5, seed=0, device="cpu", precision="float32")

    cases = [
        # (name, N, T, mode, device, top_k)
        ("Rate_5k_10k_P0.5_CPU",   5000,  10000, "rate_p05",   "cpu",  384),
        ("Rate_5k_10k_P0.5_GPU",   5000,  10000, "rate_p05",   "cuda", 384),
        ("Rate_10k_10k_P0.5_CPU", 10000,  10000, "rate_p05",   "cpu",  384),
        ("Rate_10k_10k_P0.5_GPU", 10000,  10000, "rate_p05",   "cuda", 384),
        ("Rate_15k_15k_P0.5_GPU", 15000,  15000, "rate_p05",   "cuda", 384),
        ("Rate_20k_20k_P0.5_GPU", 20000,  20000, "rate_p05",   "cuda", 384),
        ("Rate_20k_20k_P0.6_GPU", 20000,  20000, "rate_p06",   "cuda", 384),
        ("CaSlow_20k_20k_P0.5_GPU", 20000, 20000, "ca_slow",   "cuda", 384),
        ("NEG_Noise_20k_20k_GPU", 20000,  20000, "neg_noise",  "cuda", 384),
        ("Rate_30k_30k_P0.5_GPU", 30000,  30000, "rate_p05",   "cuda", 384),
        ("Rate_30k_30k_P0.6_GPU", 30000,  30000, "rate_p06",   "cuda", 384),
    ]

    results = []
    cache_sim = {}

    for name, N, T, mode, dev, tk in cases:
        print(f"\n--- Running {name} (N={N}, T={T}, dev={dev}, top_k={tk}) ---", flush=True)
        sim_key = (N, T, mode)
        if sim_key not in cache_sim:
            cache_sim.clear()
            gc.collect()
            if mode == "rate_p05":
                X, y = simulate_large_modular_gpu(N, T, k=5, p_cross=0.5, deg=80, g_rec=1.2, seed=950001 + N)
            elif mode == "rate_p06":
                X, y = simulate_large_modular_gpu(N, T, k=5, p_cross=0.6, deg=80, g_rec=1.2, seed=950002 + N)
            elif mode == "ca_slow":
                X, y = simulate_large_modular_gpu(
                    N, T, k=5, p_cross=0.5, deg=80, g_rec=1.2,
                    calcium_tau=4.0, substeps=2, global_amp=0.25, obs_noise=0.05, seed=950003 + N,
                )
            elif mode == "neg_noise":
                rng = np.random.default_rng(950009)
                X = rng.standard_normal((N, T)).astype(np.float32)
                y = np.repeat(np.arange(5, dtype=np.int64), N // 5)
            cache_sim[sim_key] = (X, y)
        else:
            X, y = cache_sim[sim_key]

        rss_before = get_rss_mb()
        res = sw_dgm_scalable.fit(
            X, k=5, seed=42, device=dev, precision="float32", top_k=tk,
            block_size=2048 if N >= 15000 else 1024,
            allow_large_c0=True,
        )
        rss_after = get_rss_mb()
        sc = metrics.evaluate(y, res.labels)
        d = res.diagnostics
        st = d["stage_timings"]

        row = {
            "case": name,
            "N": N,
            "T": T,
            "device": d["backend"],
            "top_k": tk,
            "acc": round(sc["accuracy"], 4),
            "nmi": round(sc["nmi"], 4),
            "ari": round(sc["ari"], 4),
            "total_sec": round(d["runtime_seconds"], 2),
            "t_std": st.get("standardize", 0.0),
            "t_whiten": st.get("whiten", 0.0),
            "t_ridge": st.get("ridge_factor", 0.0),
            "t_stream": st.get("stream_affinity", 0.0),
            "t_cluster": st.get("cluster_dcsbm", 0.0),
            "nnz_M": round(d["nnz"] / 1e6, 2),
            "vram_gb": round(d["peak_vram_mb"] / 1024.0, 2),
            "rss_gb": round(max(rss_before, rss_after) / 1024.0, 2),
            "hwm_gb": round(get_hwm_mb() / 1024.0, 2),
            "used_c0": int(d["used_c0"]),
            "alpha": d["alpha_lin"],
        }
        results.append(row)
        print(
            f"  [DONE] Acc={row['acc']:.4f} NMI={row['nmi']:.4f} ARI={row['ari']:.4f} | "
            f"Time={row['total_sec']:.2f}s (whiten={row['t_whiten']}s ridge={row['t_ridge']}s "
            f"stream={row['t_stream']}s dcsbm={row['t_cluster']}s) | "
            f"VRAM={row['vram_gb']:.2f}GB | RSS={row['rss_gb']:.2f}GB | nnz={row['nnz_M']:.2f}M | c0={row['used_c0']}",
            flush=True,
        )
        # Save incrementally so partial results are never lost
        pd.DataFrame(results).to_csv(OUT_DIR / "stress_10k_30k.csv", index=False)

    df = pd.DataFrame(results)
    print("\n================ FINAL STRESS TEST TABLE ================")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

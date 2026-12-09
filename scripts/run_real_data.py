#!/usr/bin/env python3
"""Production CLI runner for applying SW-DGM-Scalable to real neural recordings
(e.g., large-scale two-photon calcium imaging M001/M60/M15 or Neuropixels spikes, N,T up to 30,000+).

Supports:
  - Input formats: .npy, .npz, .mat (MATLAB v5 via scipy.io.loadmat or v7.3 HDF5 via h5py), .csv
  - Automatic NaN/Inf cleaning, optional transpose (--transpose), silent-neuron handling
  - Automatic GPU (CUDA RTX 4090) or multi-core CPU selection (--device auto|cuda|cpu)
  - Single-K clustering (--k 5) OR multi-K scan (--k-scan 3,4,5,6,7,8) with DC-SBM likelihood & eigengap diagnostics
  - Optional external ground-truth evaluation (--labels path) using Hungarian optimal matching Accuracy, NMI, ARI
  - Clean artifact export: labels.npy, labels.csv, affinity_csr.npz, diagnostics.json

Example:
  python scripts/run_real_data.py --input data/M001.npy --k 5 --device auto --out outputs/M001_k5
  python scripts/run_real_data.py --input data/M60.mat --key dFF --k-scan 3,4,5,6,7,8 --out outputs/M60_scan
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy import io as sio
from scipy import optimize, sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

import sw_dgm_scalable


def load_array(path: Path, key: str | None = None) -> np.ndarray:
    ext = path.suffix.lower()
    if ext == ".npy":
        return np.load(path)
    if ext == ".npz":
        z = np.load(path)
        k = key if key is not None else list(z.keys())[0]
        return z[k]
    if ext == ".csv":
        return np.loadtxt(path, delimiter=",")
    if ext == ".mat":
        try:
            mat = sio.loadmat(path)
            cand = [k for k in mat.keys() if not k.startswith("__")]
            k = key if key is not None else cand[0]
            return np.asarray(mat[k])
        except NotImplementedError:
            # MATLAB v7.3 HDF5 file
            import h5py
            with h5py.File(path, "r") as f:
                k = key if key is not None else list(f.keys())[0]
                return np.asarray(f[k])
    raise ValueError(f"Unsupported file format: {ext}. Supported: .npy, .npz, .mat, .csv")


def hungarian_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    t_vals, t_idx = np.unique(y_true, return_inverse=True)
    p_vals, p_idx = np.unique(y_pred, return_inverse=True)
    n_t, n_p = len(t_vals), len(p_vals)
    cost = np.zeros((max(n_t, n_p), max(n_t, n_p)), dtype=np.int64)
    for ti, pi in zip(t_idx, p_idx):
        cost[ti, pi] += 1
    r, c = optimize.linear_sum_assignment(-cost)
    return float(cost[r, c].sum() / len(y_true))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": round(hungarian_accuracy(y_true, y_pred), 4),
        "nmi": round(float(normalized_mutual_info_score(y_true, y_pred)), 4),
        "ari": round(float(adjusted_rand_score(y_true, y_pred)), 4),
    }


def sanitize_activity(X: np.ndarray, transpose: bool, dtype_str: str) -> tuple[np.ndarray, dict]:
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D activity matrix (N_neurons x T_timepoints), got shape {arr.shape}")
    if transpose:
        arr = arr.T
    target_dtype = np.float32 if (dtype_str == "float32" or (dtype_str == "auto" and max(arr.shape) >= 1500)) else np.float64
    arr = np.array(arr, dtype=target_dtype, copy=True, order="C")

    n_nonfinite = int(np.sum(~np.isfinite(arr)))
    if n_nonfinite > 0:
        # Replace NaN/Inf per neuron with neuron's finite median (or 0 if all non-finite)
        for i in range(arr.shape[0]):
            bad = ~np.isfinite(arr[i])
            if np.any(bad):
                good = arr[i, ~bad]
                arr[i, bad] = float(np.median(good)) if good.size > 0 else 0.0

    info = {
        "shape_N_T": [int(arr.shape[0]), int(arr.shape[1])],
        "input_dtype": str(arr.dtype),
        "replaced_nonfinite_entries": n_nonfinite,
        "transposed": bool(transpose),
    }
    return arr, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SW-DGM-Scalable on real neural recordings (N x T).")
    parser.add_argument("--input", type=Path, required=True, help="Path to activity matrix (.npy/.npz/.mat/.csv)")
    parser.add_argument("--key", type=str, default=None, help="Variable key for .npz or .mat files")
    parser.add_argument("--transpose", action="store_true", help="Transpose input (use if file is stored as T x N)")
    parser.add_argument("--k", type=int, default=5, help="Target number of functional modules K (default: 5)")
    parser.add_argument("--k-scan", type=str, default=None, help="Optional comma-separated K values to scan, e.g. 3,4,5,6,7,8")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for deterministic clustering")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"), help="Compute device")
    parser.add_argument("--precision", type=str, default="auto", choices=("auto", "float32", "float64"))
    parser.add_argument("--top-k", type=str, default="auto", help="Sparse edges per row ('auto', 'none', or int e.g. 384)")
    parser.add_argument("--block-size", type=int, default=2048, help="Streaming row block size (default: 2048)")
    parser.add_argument("--labels", type=Path, default=None, help="Optional ground-truth / anatomical labels (.npy/.csv)")
    parser.add_argument("--labels-key", type=str, default=None, help="Optional key if --labels is .npz/.mat")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    raw_X = load_array(args.input, key=args.key)
    X, prep_info = sanitize_activity(raw_X, transpose=args.transpose, dtype_str=args.precision)
    N, T = X.shape
    print(f"[load] Loaded X with shape N={N} neurons x T={T} timepoints ({X.dtype})", flush=True)
    if prep_info["replaced_nonfinite_entries"] > 0:
        print(f"[warn] Replaced {prep_info['replaced_nonfinite_entries']} NaN/Inf entries with row finite medians.", flush=True)
    if N > 5 * T:
        print("[warn] N >> T detected. Verify your matrix is (neurons x time); pass --transpose if stored as (time x neurons).", flush=True)

    y_true = None
    if args.labels is not None:
        y_true = np.asarray(load_array(args.labels, key=args.labels_key)).ravel()
        if y_true.size != N:
            raise ValueError(f"Label length {y_true.size} does not match N={N} neurons.")

    if args.top_k.lower() == "auto":
        tk: int | str | None = "auto"
    elif args.top_k.lower() == "none":
        tk = None
    else:
        tk = int(args.top_k)

    k_list = [int(v.strip()) for v in args.k_scan.split(",")] if args.k_scan else [args.k]
    scan_summary = []

    for k_val in k_list:
        print(f"\n[run] Fitting SW-DGM-Scalable (K={k_val}, device={args.device}, top_k={tk})...", flush=True)
        res = sw_dgm_scalable.fit(
            X,
            k=k_val,
            seed=args.seed,
            device=args.device,
            precision=args.precision,
            top_k=tk,
            block_size=args.block_size,
            allow_large_c0=True,
        )
        d = res.diagnostics
        counts = np.bincount(res.labels, minlength=k_val).tolist()
        eval_dict = evaluate_predictions(y_true, res.labels) if y_true is not None else None

        prefix = f"k{k_val}_" if len(k_list) > 1 else ""
        np.save(args.out / f"{prefix}labels.npy", res.labels)
        np.savetxt(args.out / f"{prefix}labels.csv", res.labels, fmt="%d", header="module_label", comments="")
        if sparse.isspmatrix(res.affinity):
            sparse.save_npz(args.out / f"{prefix}affinity_csr.npz", res.affinity)
        else:
            sparse.save_npz(args.out / f"{prefix}affinity_csr.npz", sparse.csr_matrix(res.affinity))

        full_diag = {
            "preprocessing": prep_info,
            "k": k_val,
            "module_sizes": counts,
            "evaluation": eval_dict,
            "diagnostics": d,
        }
        (args.out / f"{prefix}diagnostics.json").write_text(
            json.dumps(full_diag, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        print(
            f"[done] K={k_val} | time={d['runtime_seconds']:.2f}s | backend={d['backend']} | "
            f"VRAM={d['peak_vram_mb']/1024:.2f}GB | silent={d['silent_neurons']} | "
            f"c0={d['used_c0']} ht={d['used_heavy_tail']} | theta_in/out={d.get('theta_in_over_out', 0):.3f} | "
            f"sizes={counts}",
            flush=True,
        )
        if eval_dict:
            print(f"[eval] Accuracy={eval_dict['accuracy']*100:.2f}% | NMI={eval_dict['nmi']:.4f} | ARI={eval_dict['ari']:.4f}", flush=True)

        scan_summary.append({
            "k": k_val,
            "dcsbm_ll": d.get("dcsbm_ll", None),
            "theta_in_over_out": d.get("theta_in_over_out", None),
            "top_eigvals": d.get("eigvals", []),
            "module_sizes": counts,
            "runtime_seconds": round(d["runtime_seconds"], 2),
            "evaluation": eval_dict,
        })

    if len(k_list) > 1:
        (args.out / "k_scan_summary.json").write_text(
            json.dumps(scan_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n[scan] Saved multi-K diagnostics to {args.out / 'k_scan_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

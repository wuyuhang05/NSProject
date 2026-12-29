"""Segment-aware NF_Benchmark_v2 / NF_Accuracy_Kit adapter for SW-DGM v4 (Dual-Timescale).

Imports all core kernels directly from sw_dgm_scalable.py (zero external scratch dependencies):
  - Strictly unsupervised: receives only (xs, segments, k_values, seeds, parameters).
  - Segment-aware for strict 5-fold CV (receptive field <= 19 <= 20 frames across all channels).
  - Builds the directed Dual-Timescale Empirical Bayes Wiener affinity graph ONCE per fit() call
    and reuses it across all (k, seed) pairs.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit, prange
from scipy import sparse

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import sw_dgm_scalable as sw


@njit(parallel=True, cache=True)
def _row_stats_segmented(Z: np.ndarray, active: np.ndarray, segs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = Z.shape[0]
    n_seg = segs.shape[0]
    ac1 = np.zeros(n, dtype=np.float64)
    m4 = np.zeros(n, dtype=np.float64)
    madiff = np.zeros(n, dtype=np.float64)
    for i in prange(n):
        if not active[i]:
            continue
        s_xy = 0.0
        s_x2 = 0.0
        s_y2 = 0.0
        s_m4 = 0.0
        s_ad = 0.0
        cnt = 0
        for s_idx in range(n_seg):
            a = segs[s_idx, 0]
            b = segs[s_idx, 1]
            for k in range(a, b - 1):
                x = float(Z[i, k])
                y = float(Z[i, k + 1])
                s_xy += x * y
                s_x2 += x * x
                s_y2 += y * y
                s_m4 += (x * x) * (x * x)
                s_ad += abs(y - x)
                cnt += 1
        denom = np.sqrt(s_x2 * s_y2)
        if denom > 1e-12:
            ac1[i] = s_xy / denom
        if cnt > 0:
            m4[i] = s_m4 / cnt
            madiff[i] = s_ad / cnt
    return ac1, m4, madiff


@njit(parallel=True, cache=True)
def _self_whiten_segmented_f32(
    Z: np.ndarray, active: np.ndarray, segs: np.ndarray, p: int, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    n = Z.shape[0]
    n_seg = segs.shape[0]
    out_segs = np.zeros((n_seg, 2), dtype=np.int64)
    total_m = 0
    for s_idx in range(n_seg):
        length = segs[s_idx, 1] - segs[s_idx, 0]
        out_segs[s_idx, 0] = total_m
        if length > p:
            total_m += length - p
        out_segs[s_idx, 1] = total_m
    E = np.zeros((n, total_m), dtype=np.float32)
    if total_m <= 0:
        return E, out_segs

    for i in prange(n):
        if not active[i]:
            continue
        G = np.zeros((p, p), dtype=np.float64)
        rhs = np.zeros(p, dtype=np.float64)
        for s_idx in range(n_seg):
            s0 = segs[s_idx, 0]
            s1 = segs[s_idx, 1]
            if s1 - s0 <= p:
                continue
            for t in range(s0 + p, s1):
                yt = float(Z[i, t])
                for a in range(p):
                    xa = float(Z[i, t - 1 - a])
                    rhs[a] += xa * yt
                    for b in range(a, p):
                        G[a, b] += xa * float(Z[i, t - 1 - b])
        inv_m = 1.0 / total_m
        for a in range(p):
            rhs[a] *= inv_m
            for b in range(a, p):
                val = G[a, b] * inv_m
                if a == b:
                    val += lam
                G[a, b] = val
                G[b, a] = val

        L = np.zeros((p, p), dtype=np.float64)
        for a in range(p):
            for b in range(a + 1):
                s = G[a, b]
                for c in range(b):
                    s -= L[a, c] * L[b, c]
                L[a, b] = np.sqrt(max(s, 1e-15)) if a == b else s / L[b, b]
        u = np.zeros(p, dtype=np.float64)
        for a in range(p):
            s = rhs[a]
            for c in range(a):
                s -= L[a, c] * u[c]
            u[a] = s / L[a, a]
        coef = np.zeros(p, dtype=np.float64)
        for a in range(p - 1, -1, -1):
            s = u[a]
            for c in range(a + 1, p):
                s -= L[c, a] * coef[c]
            coef[a] = s / L[a, a]

        r_sum = 0.0
        pos = 0
        for s_idx in range(n_seg):
            s0 = segs[s_idx, 0]
            s1 = segs[s_idx, 1]
            if s1 - s0 <= p:
                continue
            for t in range(s0 + p, s1):
                pred = 0.0
                for a in range(p):
                    pred += coef[a] * float(Z[i, t - 1 - a])
                r = float(Z[i, t]) - pred
                E[i, pos] = np.float32(r)
                r_sum += r
                pos += 1
        r_mean = r_sum * inv_m
        r_var = 0.0
        for k in range(total_m):
            d = float(E[i, k]) - r_mean
            r_var += d * d
        rsd = np.sqrt(r_var * inv_m)
        if rsd > 1e-10:
            inv_rsd = 1.0 / rsd
            for k in range(total_m):
                E[i, k] = np.float32((float(E[i, k]) - r_mean) * inv_rsd)
        else:
            for k in range(total_m):
                E[i, k] = np.float32(0.0)
    return E, out_segs


@njit(parallel=True, cache=True)
def _exp_filter_segmented(S: np.ndarray, segs: np.ndarray, tau: float, max_lags: int = 14) -> np.ndarray:
    n, t_tot = S.shape
    n_seg = segs.shape[0]
    F = np.zeros((n, t_tot), dtype=S.dtype)
    if tau <= 0.0:
        for i in prange(n):
            for s_idx in range(n_seg):
                a = segs[s_idx, 0]
                b = segs[s_idx, 1]
                for j in range(a + 1, b):
                    F[i, j] = S[i, j - 1]
    else:
        weights = np.empty(max_lags, dtype=np.float64)
        dec = np.exp(-1.0 / tau)
        w = 1.0
        for l in range(max_lags):
            weights[l] = w
            w *= dec
        for i in prange(n):
            for s_idx in range(n_seg):
                a = segs[s_idx, 0]
                b = segs[s_idx, 1]
                for j in range(a + 1, b):
                    lim = min(max_lags, j - a)
                    acc = 0.0
                    for l in range(lim):
                        acc += weights[l] * float(S[i, j - 1 - l])
                    F[i, j] = acc
    return F


def _valid_indices_for_trim(segs: np.ndarray, trim: int) -> tuple[np.ndarray, np.ndarray]:
    tgt_chunks = [np.arange(s0 + trim, s1, dtype=np.int64) for s0, s1 in segs if s1 - s0 > trim]
    if not tgt_chunks:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    tgt = np.concatenate(tgt_chunks)
    return tgt - 1, tgt


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return 0.0 if (not math.isfinite(v)) else v
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _build_affinity_graph_v4(
    X: np.ndarray,
    segs: np.ndarray,
    device: str = "auto",
    top_k: int | str | None = "auto",
    block_size: int = 2048,
) -> tuple[Any, bool, str, dict[str, Any]]:
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    n, t = X.shape
    is_segmented = (segs.shape[0] > 1) or (int(segs[0, 0]) != 0) or (int(segs[0, 1]) != t)

    backend = sw._resolve_device(device)
    if backend == "cuda":
        import torch
        torch.cuda.reset_peak_memory_stats()

    dtype = np.float32 if (n > 1500 or t > 10000 or is_segmented) else np.float64

    t0 = time.perf_counter()
    Z, active = sw._standardize_rows(X, dtype)
    ix = np.flatnonzero(active)
    if ix.size < 5:
        return None, False, backend, {"reason": "too_few_active", "active_neurons": int(ix.size)}

    ac1_row, m4_row, madiff_row = _row_stats_segmented(Z, active, segs) if is_segmented else sw._row_stats_numba(Z, active)
    ac1 = float(np.median(ac1_row[ix]))
    max_seg_len = int(np.max(segs[:, 1] - segs[:, 0]))
    p_ar = min(5, max(1, (max_seg_len - 2) // 10)) if ac1 > 0.15 else 1
    p_ar = min(p_ar, 5)

    if is_segmented:
        E, e_segs = _self_whiten_segmented_f32(Z, active, segs, p_ar, 1e-3)
    elif dtype == np.float32:
        E = sw._self_whiten_numba_f32(Z, active, p_ar, 1e-3)
        e_segs = np.array([[0, E.shape[1]]], dtype=np.int64)
    else:
        E = sw._self_whiten_numba_f64(Z, active, p_ar, 1e-3)
        e_segs = np.array([[0, E.shape[1]]], dtype=np.int64)
    m_e = E.shape[1]
    keep_z_slow = (n > 1500) and (t >= 350) and (ac1 > 0.80)
    if not keep_z_slow:
        del Z
    timings["whiten_ar"] = time.perf_counter() - t0

    probe_idx = sw._canonical_probe_indices(active, ac1_row, m4_row, madiff_row, max_probe=min(n, 2048))
    cv_probe = sw._canonical_probe_indices(active, ac1_row, m4_row, madiff_row, max_probe=min(n, 1024))

    models: dict[str, Any] = {}
    channel_specs: list[tuple[str, int, Any]] = []

    # Fast innovation lag-1 on E
    t0 = time.perf_counter()
    if is_segmented:
        taus = (0.0,)
        src1, tgt1 = _valid_indices_for_trim(e_segs, trim=2)
        D_lin = np.ascontiguousarray(E[:, src1])
        Y_lin = np.ascontiguousarray(E[:, tgt1])
    elif m_e >= 350 and n <= 1500:
        taus = (0.0, 2.5)
        F_lin = sw._exp_filter_bank(E, taus)
        D_lin = np.vstack([f[:, 8:] for f in F_lin])
        del F_lin
        Y_lin = E[:, 8:]
    else:
        taus = (0.0,)
        D_lin = E[:, 1:-1]
        Y_lin = E[:, 2:]

    exact_se = (min(D_lin.shape) <= 1500) and (dtype == np.float64)
    lin_model = sw._RidgeBlockModel(D_lin, Y_lin, cv_probe, backend, dtype, exact_se=exact_se, n_lags=len(taus))
    del D_lin
    models["linE"] = lin_model

    zp = lin_model.predict_z_block(probe_idx)
    znp = (zp.cpu().numpy() if backend == "cuda" else zp).reshape(len(probe_idx), len(taus), n)
    for l in range(len(taus)):
        channel_specs.append(("linE", l, sw._calibrate_channel_from_probe(znp[:, l, :], probe_idx, active, True)))
    del zp, znp
    timings["linE"] = time.perf_counter() - t0

    seq_cuda_low_vram = (backend == "cuda" and n >= 10000)
    if seq_cuda_low_vram:
        lin_model.offload_to_cpu()

    # Fast innovation tau=2.5 on E
    if n > 1500 and m_e >= 350:
        t0 = time.perf_counter()
        ms_cand = None
        if is_segmented:
            F25_full = _exp_filter_segmented(E, e_segs, tau=2.5, max_lags=14)
            _, tgt_ms = _valid_indices_for_trim(e_segs, trim=8)
            if tgt_ms.size >= 200:
                F25 = np.ascontiguousarray(F25_full[:, tgt_ms])
                F25 -= F25.mean(axis=1, keepdims=True)
                sd = np.sqrt(np.mean(F25 * F25, axis=1, dtype=np.float64))
                act_f = sd > 1e-10
                F25[~act_f] = 0.0
                F25[act_f] /= sd[act_f, None].astype(dtype)
                ms_cand = sw._RidgeBlockModel(F25, np.ascontiguousarray(E[:, tgt_ms]), cv_probe, backend, dtype, exact_se=False, n_lags=1)
                del F25
            del F25_full
        else:
            F25 = sw._exp_filter_bank(E, (2.5,))[0]
            ms_cand = sw._RidgeBlockModel(F25[:, 8:], E[:, 8:], cv_probe, backend, dtype, exact_se=False, n_lags=1)
            del F25
        if ms_cand is not None:
            zp = ms_cand.predict_z_block(probe_idx)
            cal_ms = sw._calibrate_channel_from_probe(zp.cpu().numpy() if backend == "cuda" else zp, probe_idx, active, True)
            del zp
            if cal_ms.sig98 > 0.05:
                models["msE"] = ms_cand
                channel_specs.append(("msE", 0, cal_ms))
                if seq_cuda_low_vram:
                    ms_cand.offload_to_cpu()
            else:
                ms_cand.release()
        timings["msE"] = time.perf_counter() - t0

    causal_s = max(c[2].sig98 for c in channel_specs)

    # Regularized lag-0 partial correlation on E
    if ac1 > 0.12:
        t0 = time.perf_counter()
        c0_cand = sw._PartialC0BlockModel(E, active, backend, dtype, pen=max(lin_model.pen, 0.5)) if n > 1500 else sw._C0BlockModel(E, active, backend, dtype)
        if c0_cand.valid:
            zp = c0_cand.predict_z_block(probe_idx)
            cal_c0 = sw._calibrate_channel_from_probe(zp.cpu().numpy() if backend == "cuda" else zp, probe_idx, active, True)
            del zp
            if cal_c0.sig98 > 0.05 and cal_c0.sig98 > 0.50 * causal_s:
                models["c0E"] = c0_cand
                channel_specs.append(("c0E", 0, cal_c0))
                if seq_cuda_low_vram and hasattr(c0_cand, "offload_to_cpu"):
                    c0_cand.offload_to_cpu()
            else:
                c0_cand.release()
        timings["c0E"] = time.perf_counter() - t0
    del E

    # Slow-envelope causal channels on Z (strictly gated on slow indicators ac1 > 0.80)
    if keep_z_slow:
        t0 = time.perf_counter()
        if is_segmented:
            src_z, tgt_z = _valid_indices_for_trim(segs, trim=2)
            D_lz = np.ascontiguousarray(Z[:, src_z])
            Y_lz = np.ascontiguousarray(Z[:, tgt_z])
        else:
            D_lz = Z[:, 1:-1]
            Y_lz = Z[:, 2:]
        if D_lz.shape[1] >= 200:
            lz_cand = sw._RidgeBlockModel(D_lz, Y_lz, cv_probe, backend, dtype, exact_se=False, n_lags=1)
            del D_lz
            zp = lz_cand.predict_z_block(probe_idx)
            cal_lz = sw._calibrate_channel_from_probe(zp.cpu().numpy() if backend == "cuda" else zp, probe_idx, active, True)
            del zp
            if cal_lz.sig98 > 0.05:
                models["linZ"] = lz_cand
                channel_specs.append(("linZ", 0, cal_lz))
                if seq_cuda_low_vram:
                    lz_cand.offload_to_cpu()
            else:
                lz_cand.release()
        else:
            del D_lz
        timings["linZ"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        m4_cand = None
        if is_segmented:
            F4_full = _exp_filter_segmented(Z, segs, tau=4.0, max_lags=18)
            _, tgt4 = _valid_indices_for_trim(segs, trim=12)
            if tgt4.size >= 200:
                F4 = np.ascontiguousarray(F4_full[:, tgt4])
                F4 -= F4.mean(axis=1, keepdims=True)
                sd = np.sqrt(np.mean(F4 * F4, axis=1, dtype=np.float64))
                act_f = sd > 1e-10
                F4[~act_f] = 0.0
                F4[act_f] /= sd[act_f, None].astype(dtype)
                m4_cand = sw._RidgeBlockModel(F4, np.ascontiguousarray(Z[:, tgt4]), cv_probe, backend, dtype, exact_se=False, n_lags=1)
                del F4
            del F4_full
        else:
            F4 = sw._exp_filter_bank(Z, (4.0,))[0]
            m4_cand = sw._RidgeBlockModel(F4[:, 12:], Z[:, 12:], cv_probe, backend, dtype, exact_se=False, n_lags=1)
            del F4
        if m4_cand is not None:
            zp = m4_cand.predict_z_block(probe_idx)
            cal_m4 = sw._calibrate_channel_from_probe(zp.cpu().numpy() if backend == "cuda" else zp, probe_idx, active, True)
            del zp
            if cal_m4.sig98 > 0.05:
                models["ms4Z"] = m4_cand
                channel_specs.append(("ms4Z", 0, cal_m4))
                if seq_cuda_low_vram:
                    m4_cand.offload_to_cpu()
            else:
                m4_cand.release()
        timings["ms4Z"] = time.perf_counter() - t0
        del Z

    ws = np.array([max(c[2].sig98, 0.01) ** 2 for c in channel_specs], dtype=np.float64)
    ws /= ws.sum()
    zk_fused = float(sum(w * c[2].zkurt for w, c in zip(ws, channel_specs)))
    tau_g = 1.5 * float(np.tanh(max(zk_fused - 1.5, 0.0) / 5.0))
    width_g = 3.5 - 1.0 * (tau_g / 1.5)
    c_ebw = width_g * (6.0 / 3.5)
    c_ebw_sq = float(c_ebw * c_ebw)
    use_ebw = n > 1500

    if top_k == "auto":
        eff_top_k = None if (n <= 512 or (n <= 8500 and tau_g < 0.2)) else min(n - 1, 384)
    elif top_k is None:
        eff_top_k = None
    else:
        eff_top_k = min(n - 1, int(top_k))
    use_dense_fast = (eff_top_k is None) and (512 < n <= 8500) and (tau_g < 0.2)

    t0 = time.perf_counter()
    A_dense_buf = np.zeros((n, n), dtype=np.float32) if use_dense_fast else None
    indptr = np.zeros(n + 1, dtype=np.int64)
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []

    if backend == "cuda":
        import torch
        dev = torch.device("cuda")
        active_gpu = torch.as_tensor(active.astype(np.float32), device=dev)
        cal_gpu_weights = [
            (
                torch.as_tensor(cal.w_pos.astype(np.float32), device=dev) if cal.w_pos is not None else None,
                torch.as_tensor(cal.w_neg.astype(np.float32), device=dev) if cal.w_neg is not None else None,
            )
            for _, _, cal in channel_specs
        ]

    if seq_cuda_low_vram and backend == "cuda":
        import torch
        z_sq_cpu = np.zeros((n, n), dtype=np.float32)
        for mkey, smodel in list(models.items()):
            matching = [(ci, lag_i, cal) for ci, (knd, lag_i, cal) in enumerate(channel_specs) if knd == mkey]
            if not matching:
                smodel.release()
                continue
            if hasattr(smodel, "reload_to_cuda"):
                smodel.reload_to_cuda()
            with torch.no_grad():
                for i0 in range(0, n, block_size):
                    i1 = min(n, i0 + block_size)
                    row_idx = np.arange(i0, i1, dtype=np.int64)
                    b = len(row_idx)
                    Z_b = smodel.predict_z_block(row_idx)
                    if mkey == "linE":
                        Z_b = Z_b.reshape(b, len(taus), n)
                    acc_b = torch.zeros((b, n), dtype=torch.float32, device=dev)
                    for ci, lag_i, cal in matching:
                        w = float(ws[ci])
                        wp_g, wn_g = cal_gpu_weights[ci]
                        raw = Z_b[:, lag_i, :] if mkey == "linE" else Z_b
                        z_eff = sw._apply_cal_block_cuda(raw, row_idx, cal, active_gpu, wp_g, wn_g)
                        acc_b.add_(z_eff * z_eff, alpha=w)
                    z_sq_cpu[i0:i1] += acc_b.cpu().numpy()
                    del Z_b, acc_b
            smodel.release()
        with torch.no_grad():
            for i0 in range(0, n, block_size):
                i1 = min(n, i0 + block_size)
                row_idx = np.arange(i0, i1, dtype=np.int64)
                b = len(row_idx)
                z_sq_g = torch.as_tensor(z_sq_cpu[i0:i1], dtype=torch.float32, device=dev)
                u_b = torch.clamp(torch.sqrt(z_sq_g) - tau_g, min=0.0)
                A_b = (u_b * u_b) / (u_b * u_b + c_ebw_sq) if use_ebw else torch.tanh(u_b / width_g)
                A_b[torch.arange(b, device=dev), torch.as_tensor(row_idx, dtype=torch.long, device=dev)] = 0.0
                if eff_top_k is not None and eff_top_k < n - 1:
                    tv, tc = torch.topk(A_b, k=eff_top_k, dim=1, largest=True, sorted=False)
                    tv_np, tc_np = tv.cpu().numpy(), tc.cpu().numpy().astype(np.int32)
                    for r_i in range(b):
                        keep = tv_np[r_i] > 1e-6
                        col_chunks.append(tc_np[r_i, keep])
                        val_chunks.append(tv_np[r_i, keep].astype(np.float32, copy=False))
                        indptr[i0 + r_i + 1] = indptr[i0 + r_i] + int(np.sum(keep))
                else:
                    A_np = A_b.cpu().numpy()
                    for r_i in range(b):
                        cols = np.flatnonzero(A_np[r_i] > 1e-6).astype(np.int32)
                        col_chunks.append(cols)
                        val_chunks.append(A_np[r_i, cols].astype(np.float32, copy=False))
                        indptr[i0 + r_i + 1] = indptr[i0 + r_i] + cols.size
                del z_sq_g, u_b, A_b
        del z_sq_cpu
    else:
        for i0 in range(0, n, block_size):
            i1 = min(n, i0 + block_size)
            row_idx = np.arange(i0, i1, dtype=np.int64)
            b = len(row_idx)
            if backend == "cuda":
                import torch
                with torch.no_grad():
                    z_sq = torch.zeros((b, n), dtype=torch.float32, device=dev)
                    for ch_idx, (kind, lag_idx, cal) in enumerate(channel_specs):
                        w = float(ws[ch_idx])
                        wp_g, wn_g = cal_gpu_weights[ch_idx]
                        Z_m = models[kind].predict_z_block(row_idx)
                        raw = Z_m.reshape(b, len(taus), n)[:, lag_idx, :] if kind == "linE" else Z_m
                        z_eff = sw._apply_cal_block_cuda(raw, row_idx, cal, active_gpu, wp_g, wn_g)
                        z_sq.add_(z_eff * z_eff, alpha=w)
                        del Z_m, z_eff
                    u_b = torch.clamp(torch.sqrt(z_sq) - tau_g, min=0.0)
                    A_b = (u_b * u_b) / (u_b * u_b + c_ebw_sq) if use_ebw else torch.tanh(u_b / width_g)
                    A_b[torch.arange(b, device=dev), torch.as_tensor(row_idx, dtype=torch.long, device=dev)] = 0.0
                    if use_dense_fast:
                        A_dense_buf[i0:i1] = A_b.cpu().numpy()
                    elif eff_top_k is not None and eff_top_k < n - 1:
                        tv, tc = torch.topk(A_b, k=eff_top_k, dim=1, largest=True, sorted=False)
                        tv_np, tc_np = tv.cpu().numpy(), tc.cpu().numpy().astype(np.int32)
                        for r_i in range(b):
                            keep = tv_np[r_i] > 1e-6
                            col_chunks.append(tc_np[r_i, keep])
                            val_chunks.append(tv_np[r_i, keep].astype(np.float32, copy=False))
                            indptr[i0 + r_i + 1] = indptr[i0 + r_i] + int(np.sum(keep))
                    else:
                        A_np = A_b.cpu().numpy()
                        for r_i in range(b):
                            cols = np.flatnonzero(A_np[r_i] > 1e-6).astype(np.int32)
                            col_chunks.append(cols)
                            val_chunks.append(A_np[r_i, cols].astype(np.float32, copy=False))
                            indptr[i0 + r_i + 1] = indptr[i0 + r_i] + cols.size
                    del z_sq, u_b, A_b
            else:
                z_sq = np.zeros((b, n), dtype=np.float32)
                for ch_idx, (kind, lag_idx, cal) in enumerate(channel_specs):
                    w = np.float32(ws[ch_idx])
                    Z_m = models[kind].predict_z_block(row_idx)
                    raw = Z_m.reshape(b, len(taus), n)[:, lag_idx, :] if kind == "linE" else Z_m
                    z_eff = sw._apply_cal_block_cpu(raw, row_idx, cal)
                    z_sq += w * (z_eff * z_eff)
                u_b = np.maximum(np.sqrt(z_sq) - np.float32(tau_g), np.float32(0.0))
                A_b = (u_b * u_b) / (u_b * u_b + np.float32(c_ebw_sq)) if use_ebw else np.tanh(u_b / np.float32(width_g))
                for r_i, gi in enumerate(row_idx):
                    A_b[r_i, gi] = 0.0
                if use_dense_fast:
                    A_dense_buf[i0:i1] = A_b
                elif eff_top_k is not None and eff_top_k < n - 1:
                    part_idx = np.argpartition(A_b, n - eff_top_k, axis=1)[:, n - eff_top_k :]
                    part_vals = A_b[np.arange(b)[:, None], part_idx]
                    for r_i in range(b):
                        keep = part_vals[r_i] > 1e-6
                        col_chunks.append(part_idx[r_i, keep].astype(np.int32))
                        val_chunks.append(part_vals[r_i, keep].astype(np.float32, copy=False))
                        indptr[i0 + r_i + 1] = indptr[i0 + r_i] + int(np.sum(keep))
                else:
                    for r_i in range(b):
                        cols = np.flatnonzero(A_b[r_i] > 1e-6).astype(np.int32)
                        col_chunks.append(cols)
                        val_chunks.append(A_b[r_i, cols].astype(np.float32, copy=False))
                        indptr[i0 + r_i + 1] = indptr[i0 + r_i] + cols.size
        for smodel in models.values():
            smodel.release()

    if use_dense_fast:
        graph: Any = A_dense_buf
        nnz_count = int(n * (n - 1))
    else:
        all_cols = np.concatenate(col_chunks) if col_chunks else np.empty(0, dtype=np.int32)
        all_vals = np.concatenate(val_chunks) if val_chunks else np.empty(0, dtype=np.float32)
        A_dir = sparse.csr_matrix((all_vals, all_cols, indptr), shape=(n, n), dtype=np.float32)
        A_dir.sort_indices()
        graph = A_dir
        nnz_count = int(A_dir.nnz)
    timings["stream_affinity"] = time.perf_counter() - t0

    base_diag = {
        "n_neurons": int(n),
        "n_time": int(t),
        "n_segments": int(segs.shape[0]),
        "backend": backend,
        "affinity_map": "ebw_hill2_c6.0_dual" if use_ebw else "tanh1_parity",
        "top_k_used": eff_top_k,
        "use_dense_fast": use_dense_fast,
        "nnz": nnz_count,
        "raw_ac1": ac1,
        "whiten_order": int(p_ar),
        "channels_used": [c[0] for c in channel_specs],
        "channel_signals": [float(c[2].sig98) for c in channel_specs],
        "channel_weights": [float(w) for w in ws],
        "fused_z_kurtosis": zk_fused,
        "tau_graph": tau_g,
        "c_ebw": float(c_ebw),
        "graph_seconds": float(time.perf_counter() - t_start),
        "stage_timings": {k_t: round(v_t, 3) for k_t, v_t in timings.items()},
        "accesses_ground_truth": False,
    }
    return graph, use_dense_fast, backend, base_diag


def fit(*, xs, segments, k_values, seeds, parameters):
    x, = xs
    segs, = segments
    segs = np.asarray(segs, dtype=np.int64)
    n = x.shape[0]
    graph, use_dense_fast, backend, base_diag = _build_affinity_graph_v4(x, segs, device="auto", top_k="auto")

    out = {}
    if graph is None:
        zeros = np.zeros((1, n), dtype=np.int64)
        for seed in seeds:
            for k in k_values:
                out[k, seed] = dict(labels=zeros.copy(), diagnostics=_sanitize_json(base_diag))
        return out

    for seed in seeds:
        for k in k_values:
            t0 = time.perf_counter()
            if n > 1500:
                labels, _, cl_info = sw._pg_het_dcsbm(graph, use_dense_fast, int(k), int(seed), backend, kappa_frac=0.10)
            else:
                labels, _, cl_info = sw._assortative_dcsbm_sparse(graph, int(k), seed=int(seed))
            cl_sec = time.perf_counter() - t0
            cnts = np.bincount(labels, minlength=int(k))
            diag = dict(base_diag)
            diag.update({kk: vv for kk, vv in cl_info.items() if kk != "eigvals"})
            diag["k"] = int(k)
            diag["seed"] = int(seed)
            diag["cluster_seconds"] = float(cl_sec)
            diag["max_cluster_frac"] = float(cnts.max() / max(n, 1))
            diag["min_cluster_size"] = int(cnts.min())
            out[k, seed] = dict(labels=labels[None, :].astype(np.int64), diagnostics=_sanitize_json(diag))
    return out

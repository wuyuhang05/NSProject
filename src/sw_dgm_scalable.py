"""SW-DGM Scalable (v4 Dual-Timescale): High-Speed, Low-Memory Block-Streaming + Sparse CSR + Optional GPU
implementation of Self-Whitened Directed Graphical Modularity.

Designed to scale seamlessly from N = 50..200 (exact parity with frozen sw_dgm.py for N <= 1500)
up to large real-brain neural recordings of N = 10,000..30,000 and T = 10,000..30,000:
  1. Parallel Numba AR(p <= 5) self-whitening (O(N T p^2), zero Python row loop).
  2. Dual-Timescale conditional dynamics (for N > 1500):
     - Fast innovation backbone on self-whitened E: lag-1 causal ridge + tau=2.5 multi-scale ridge
       + exact Woodbury regularized lag-0 partial correlation c0.
     - Slow-envelope causal conditional dynamics on Z (strictly gated on slow indicators raw_ac1 > 0.80):
       joint multi-neuron lag-1 ridge (Z_{t-1} -> Z_t) + multi-second exponential causal ridge
       (Exp_{tau=4.0}(Z) -> Z_t), recovering smooth 0.5-2.0s sensory microcircuits suppressed by AR(5).
  3. Row/column MAD Z-score calibration, Dale sign-asymmetry weighting, excess-SNR^2 channel fusion,
     and Empirical Bayes Wiener bounded-energy affinity A_ij = u_ij^2 / (u_ij^2 + c_g^2) for N > 1500
     (Neyman-Pearson locally most powerful quadratic energy with strict [0, 1) outlier saturation).
  4. Permutation-equivariant spectral initialization + Exact Conjugate Poisson-Gamma Heterogeneous
     Assortative Directed DC-SBM (for N > 1500), resolving compact 150-500 neuron sensory functional
     microcircuits alongside broad anatomical lobes.

Strict unsupervised interface:
  fit(X, k, seed=0, ...) -> ScalableSWDGMResult(labels, affinity, embedding, diagnostics)
Never accesses connectivity W, ground-truth labels, module sizes, or cell types.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Any

import numpy as np
from numba import njit, prange
from scipy import linalg, sparse, stats
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh
from sklearn.cluster import KMeans


@dataclass
class ScalableSWDGMResult:
    labels: np.ndarray
    affinity: sparse.csr_matrix | np.ndarray
    embedding: np.ndarray
    diagnostics: dict[str, Any]


# =============================================================================
# Numba Kernels: Parallel Self-Whitening, Exp Filter, Sparse DC-SBM Sweeps
# =============================================================================

@njit(parallel=True, cache=True)
def _standardize_inplace_numba(z: np.ndarray) -> np.ndarray:
    """Zero-copy parallel row standardization; returns bool active mask."""
    n, t = z.shape
    active = np.zeros(n, dtype=np.bool_)
    for i in prange(n):
        s = 0.0
        for k in range(t):
            s += float(z[i, k])
        mu = s / t
        v = 0.0
        for k in range(t):
            d = float(z[i, k]) - mu
            v += d * d
        sd = np.sqrt(v / t)
        if sd > 1e-10:
            inv_sd = 1.0 / sd
            for k in range(t):
                z[i, k] = (float(z[i, k]) - mu) * inv_sd
            active[i] = True
        else:
            for k in range(t):
                z[i, k] = 0.0
    return active


@njit(parallel=True, cache=True)
def _row_mean_var_numba(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute row means and centered row variances with zero temporary allocation."""
    n, m = Y.shape
    means = np.empty(n, dtype=np.float64)
    variances = np.empty(n, dtype=np.float64)
    for i in prange(n):
        s = 0.0
        for k in range(m):
            s += float(Y[i, k])
        mu = s / m
        v = 0.0
        for k in range(m):
            d = float(Y[i, k]) - mu
            v += d * d
        means[i] = mu
        variances[i] = v / m
    return means, variances


@njit(parallel=True, cache=True)
def _self_whiten_numba_f32(Z: np.ndarray, active: np.ndarray, p: int, lam: float) -> np.ndarray:
    """Parallel per-neuron AR(p) self-whitening with float64 tiny Gram accumulation."""
    n, t = Z.shape
    m = t - p
    E = np.zeros((n, m), dtype=np.float32)
    for i in prange(n):
        if not active[i]:
            continue
        # Build p x p Gram and p rhs in float64
        G = np.zeros((p, p), dtype=np.float64)
        rhs = np.zeros(p, dtype=np.float64)
        for a in range(p):
            off_a = p - 1 - a
            s_rhs = 0.0
            for k in range(m):
                s_rhs += float(Z[i, off_a + k]) * float(Z[i, p + k])
            rhs[a] = s_rhs / m
            for b in range(a, p):
                off_b = p - 1 - b
                s_ab = 0.0
                for k in range(m):
                    s_ab += float(Z[i, off_a + k]) * float(Z[i, off_b + k])
                val = s_ab / m
                if a == b:
                    val += lam
                G[a, b] = val
                G[b, a] = val

        # In-place Cholesky L L^T = G (tiny p <= 5)
        L = np.zeros((p, p), dtype=np.float64)
        for a in range(p):
            for b in range(a + 1):
                s = G[a, b]
                for c in range(b):
                    s -= L[a, c] * L[b, c]
                if a == b:
                    L[a, b] = np.sqrt(max(s, 1e-15))
                else:
                    L[a, b] = s / L[b, b]
        # Forward solve L u = rhs
        u = np.zeros(p, dtype=np.float64)
        for a in range(p):
            s = rhs[a]
            for c in range(a):
                s -= L[a, c] * u[c]
            u[a] = s / L[a, a]
        # Backward solve L^T coef = u
        coef = np.zeros(p, dtype=np.float64)
        for a in range(p - 1, -1, -1):
            s = u[a]
            for c in range(a + 1, p):
                s -= L[c, a] * coef[c]
            coef[a] = s / L[a, a]

        # Compute residual, mean, variance
        r_sum = 0.0
        for k in range(m):
            pred = 0.0
            for a in range(p):
                pred += coef[a] * float(Z[i, p - 1 - a + k])
            r = float(Z[i, p + k]) - pred
            E[i, k] = np.float32(r)
            r_sum += r
        r_mean = r_sum / m
        r_var = 0.0
        for k in range(m):
            d = float(E[i, k]) - r_mean
            r_var += d * d
        rsd = np.sqrt(r_var / m)
        if rsd > 1e-10:
            inv_rsd = 1.0 / rsd
            for k in range(m):
                E[i, k] = np.float32((float(E[i, k]) - r_mean) * inv_rsd)
        else:
            for k in range(m):
                E[i, k] = np.float32(0.0)
    return E


@njit(parallel=True, cache=True)
def _self_whiten_numba_f64(Z: np.ndarray, active: np.ndarray, p: int, lam: float) -> np.ndarray:
    """Float64 parallel per-neuron AR(p) self-whitening."""
    n, t = Z.shape
    m = t - p
    E = np.zeros((n, m), dtype=np.float64)
    for i in prange(n):
        if not active[i]:
            continue
        G = np.zeros((p, p), dtype=np.float64)
        rhs = np.zeros(p, dtype=np.float64)
        for a in range(p):
            off_a = p - 1 - a
            s_rhs = 0.0
            for k in range(m):
                s_rhs += Z[i, off_a + k] * Z[i, p + k]
            rhs[a] = s_rhs / m
            for b in range(a, p):
                off_b = p - 1 - b
                s_ab = 0.0
                for k in range(m):
                    s_ab += Z[i, off_a + k] * Z[i, off_b + k]
                val = s_ab / m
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
                if a == b:
                    L[a, b] = np.sqrt(max(s, 1e-15))
                else:
                    L[a, b] = s / L[b, b]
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
        for k in range(m):
            pred = 0.0
            for a in range(p):
                pred += coef[a] * Z[i, p - 1 - a + k]
            r = Z[i, p + k] - pred
            E[i, k] = r
            r_sum += r
        r_mean = r_sum / m
        r_var = 0.0
        for k in range(m):
            d = E[i, k] - r_mean
            r_var += d * d
        rsd = np.sqrt(r_var / m)
        if rsd > 1e-10:
            inv_rsd = 1.0 / rsd
            for k in range(m):
                E[i, k] = (E[i, k] - r_mean) * inv_rsd
        else:
            for k in range(m):
                E[i, k] = 0.0
    return E


@njit(parallel=True, cache=True)
def _exp_filter_numba(S: np.ndarray, tau: float) -> np.ndarray:
    n, t = S.shape
    F = np.zeros((n, t), dtype=S.dtype)
    if tau <= 0.0:
        for i in prange(n):
            for j in range(1, t):
                F[i, j] = S[i, j - 1]
    else:
        dec = np.exp(-1.0 / tau)
        for i in prange(n):
            acc = 0.0
            for j in range(1, t):
                acc = dec * acc + float(S[i, j - 1])
                F[i, j] = acc
    return F


@njit(parallel=True, cache=True)
def _row_stats_numba(Z: np.ndarray, active: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Permutation-invariant per-row stats (lag-1 ac, kurtosis proxy, mean abs diff)."""
    n, t = Z.shape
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
        for k in range(t - 1):
            x = float(Z[i, k])
            y = float(Z[i, k + 1])
            s_xy += x * y
            s_x2 += x * x
            s_y2 += y * y
            s_m4 += (x * x) * (x * x)
            s_ad += abs(y - x)
        denom = np.sqrt(s_x2 * s_y2)
        if denom > 1e-12:
            ac1[i] = s_xy / denom
        m4[i] = s_m4 / max(t - 1, 1)
        madiff[i] = s_ad / max(t - 1, 1)
    return ac1, m4, madiff


@njit(cache=True)
def _assortative_sweeps_dense_f32_numba(
    A_plus: np.ndarray,
    d_in: np.ndarray,
    d_out: np.ndarray,
    tot: float,
    labels: np.ndarray,
    k: int,
    gamma: float,
    max_sweeps: int,
    seed: int,
    min_sz: int = 2,
) -> np.ndarray:
    """Cache-friendly contiguous float32 dense coordinate ascent for dense medium-scale graphs (N <= 8500)."""
    n = A_plus.shape[0]
    lbl = labels.copy()
    D_in = np.zeros(k, dtype=np.float64)
    D_out = np.zeros(k, dtype=np.float64)
    counts = np.zeros(k, dtype=np.int64)
    W_blk = np.zeros((n, k), dtype=np.float64)

    for i in range(n):
        c = lbl[i]
        D_in[c] += d_in[i]
        D_out[c] += d_out[i]
        counts[c] += 1
    for i in range(n):
        for j in range(n):
            W_blk[i, lbl[j]] += float(A_plus[i, j])

    state = np.uint64(seed * 6364136223846793005 + 1442695040888963407)
    order = np.arange(n, dtype=np.int64)

    for _ in range(max_sweeps):
        for idx in range(n - 1, 0, -1):
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            j = int((state >> np.uint64(33)) % np.uint64(idx + 1))
            tmp = order[idx]
            order[idx] = order[j]
            order[j] = tmp

        moved = 0
        for p in range(n):
            i = order[p]
            a = lbl[i]
            if counts[a] <= min_sz:
                continue
            di = d_in[i]
            do = d_out[i]
            D_in_rem = D_in[a] - di
            D_out_rem = D_out[a] - do
            w_ia = W_blk[i, a]

            best_b = a
            best_dq = 1e-12
            for b in range(k):
                if b == a:
                    continue
                gain_A = W_blk[i, b] - w_ia
                delta_N = (di * (D_out[b] - D_out_rem) + do * (D_in[b] - D_in_rem)) / tot
                dq = gain_A - gamma * delta_N
                if dq > best_dq:
                    best_dq = dq
                    best_b = b
            if best_b != a:
                lbl[i] = best_b
                counts[a] -= 1
                counts[best_b] += 1
                D_in[a] -= di
                D_out[a] -= do
                D_in[best_b] += di
                D_out[best_b] += do
                # A_plus is symmetric -> row i is contiguous in C-order!
                for r in range(n):
                    v = float(A_plus[i, r])
                    W_blk[r, a] -= v
                    W_blk[r, best_b] += v
                moved += 1
        if moved <= int(0.002 * n):
            break
    return lbl


@njit(cache=True)
def _eval_e_in_dense_f32_numba(A: np.ndarray, lbl: np.ndarray) -> float:
    n = A.shape[0]
    e_in = 0.0
    for i in range(n):
        ci = lbl[i]
        for j in range(n):
            if lbl[j] == ci:
                e_in += float(A[i, j])
    return e_in


@njit(cache=True)
def _eval_e_in_sparse_numba(
    indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, lbl: np.ndarray
) -> float:
    n = lbl.shape[0]
    e_in = 0.0
    for i in range(n):
        ci = lbl[i]
        for ptr in range(indptr[i], indptr[i + 1]):
            if lbl[indices[ptr]] == ci:
                e_in += float(data[ptr])
    return e_in


@njit(cache=True)
def _assortative_sweeps_sparse_numba(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    d_in: np.ndarray,
    d_out: np.ndarray,
    tot: float,
    labels: np.ndarray,
    k: int,
    gamma: float,
    max_sweeps: int,
    seed: int,
    min_sz: int = 2,
) -> np.ndarray:
    """Exact O(nnz * sweeps) sparse coordinate ascent for Assortative Directed DC-SBM."""
    n = labels.shape[0]
    lbl = labels.copy()
    D_in = np.zeros(k, dtype=np.float64)
    D_out = np.zeros(k, dtype=np.float64)
    counts = np.zeros(k, dtype=np.int64)
    W_blk = np.zeros((n, k), dtype=np.float64)

    for i in range(n):
        c = lbl[i]
        D_in[c] += d_in[i]
        D_out[c] += d_out[i]
        counts[c] += 1

    for i in range(n):
        for ptr in range(indptr[i], indptr[i + 1]):
            j = indices[ptr]
            W_blk[i, lbl[j]] += float(data[ptr])

    state = np.uint64(seed * 6364136223846793005 + 1442695040888963407)
    order = np.arange(n, dtype=np.int64)

    for _ in range(max_sweeps):
        for idx in range(n - 1, 0, -1):
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            j = int((state >> np.uint64(33)) % np.uint64(idx + 1))
            tmp = order[idx]
            order[idx] = order[j]
            order[j] = tmp

        moved = 0
        for p in range(n):
            i = order[p]
            a = lbl[i]
            if counts[a] <= min_sz:
                continue
            di = d_in[i]
            do = d_out[i]
            D_in_rem = D_in[a] - di
            D_out_rem = D_out[a] - do
            w_ia = W_blk[i, a]

            best_b = a
            best_dq = 1e-12
            for b in range(k):
                if b == a:
                    continue
                gain_A = W_blk[i, b] - w_ia
                delta_N = (di * (D_out[b] - D_out_rem) + do * (D_in[b] - D_in_rem)) / tot
                dq = gain_A - gamma * delta_N
                if dq > best_dq:
                    best_dq = dq
                    best_b = b
            if best_b != a:
                lbl[i] = best_b
                counts[a] -= 1
                counts[best_b] += 1
                D_in[a] -= di
                D_out[a] -= do
                D_in[best_b] += di
                D_out[best_b] += do
                # A_plus is symmetric with zero diagonal -> neighbors of i are row i
                for ptr in range(indptr[i], indptr[i + 1]):
                    r = indices[ptr]
                    v = float(data[ptr])
                    W_blk[r, a] -= v
                    W_blk[r, best_b] += v
                moved += 1
        if moved <= int(0.002 * n):
            break
    return lbl


@njit(cache=True)
def _eval_ec_dense_f32_numba(A: np.ndarray, lbl: np.ndarray, k: int) -> np.ndarray:
    n = A.shape[0]
    E_c = np.zeros(k, dtype=np.float64)
    for i in range(n):
        ci = lbl[i]
        for j in range(n):
            if lbl[j] == ci:
                E_c[ci] += float(A[i, j])
    return E_c


@njit(cache=True)
def _eval_ec_sparse_numba(
    indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, lbl: np.ndarray, k: int
) -> np.ndarray:
    n = lbl.shape[0]
    E_c = np.zeros(k, dtype=np.float64)
    for i in range(n):
        ci = lbl[i]
        for idx in range(indptr[i], indptr[i + 1]):
            if lbl[indices[idx]] == ci:
                E_c[ci] += data[idx]
    return E_c


@njit(cache=True)
def _pg_het_sweeps_dense_f32_numba(
    A_plus: np.ndarray,
    d_in: np.ndarray,
    d_out: np.ndarray,
    tot: float,
    labels: np.ndarray,
    k: int,
    max_sweeps: int,
    seed: int,
    min_sz: int,
    kappa_frac: float,
) -> np.ndarray:
    """Exact Conjugate Poisson-Gamma Heterogeneous Assortative DC-SBM (contiguous float32 dense)."""
    n = A_plus.shape[0]
    lbl = labels.copy()
    D_in = np.zeros(k, dtype=np.float64)
    D_out = np.zeros(k, dtype=np.float64)
    counts = np.zeros(k, dtype=np.int64)
    E_c = np.zeros(k, dtype=np.float64)
    W_blk = np.zeros((n, k), dtype=np.float64)

    for i in range(n):
        c = lbl[i]
        D_in[c] += d_in[i]
        D_out[c] += d_out[i]
        counts[c] += 1
    for i in range(n):
        ci = lbl[i]
        for j in range(n):
            v = float(A_plus[i, j])
            cj = lbl[j]
            W_blk[i, cj] += v
            if cj == ci:
                E_c[ci] += 0.5 * v

    E_in_tot = 0.0
    mu_in_tot = 0.0
    eps = 1e-12
    for c in range(k):
        E_in_tot += E_c[c]
        mu_in_tot += (D_in[c] * D_out[c]) / tot

    state = np.uint64(seed * 6364136223846793005 + 1442695040888963407)
    order = np.arange(n, dtype=np.int64)
    kap = kappa_frac * (tot / float(k * k))

    for _ in range(max_sweeps):
        for idx in range(n - 1, 0, -1):
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            j = int((state >> np.uint64(33)) % np.uint64(idx + 1))
            tmp = order[idx]
            order[idx] = order[j]
            order[j] = tmp

        moved = 0
        ti_bar = max(E_in_tot / max(mu_in_tot, eps), 1.0)
        a0 = kap * ti_bar
        for p in range(n):
            i = order[p]
            a = lbl[i]
            if counts[a] <= min_sz:
                continue
            di = d_in[i]
            do = d_out[i]
            w_ia = W_blk[i, a]
            ea_old = max(E_c[a], 0.0)
            mua_old = max((D_in[a] * D_out[a]) / tot, eps)
            ea_new = max(E_c[a] - w_ia, 0.0)
            mua_new = max(((D_in[a] - di) * (D_out[a] - do)) / tot, eps)
            eout_old = max(tot - E_in_tot, eps)
            muout_old = max(tot - mu_in_tot, eps)

            na_old = max(ea_old + a0, eps)
            da_old = max(mua_old + kap, eps)
            na_new = max(ea_new + a0, eps)
            da_new = max(mua_new + kap, eps)
            base_a = na_old * np.log(na_old / da_old)
            new_a = na_new * np.log(na_new / da_new)
            base_out = eout_old * np.log(eout_old / muout_old)

            best_b = a
            best_dl = 1e-10
            for b in range(k):
                if b == a:
                    continue
                w_ib = W_blk[i, b]
                eb_old = max(E_c[b], 0.0)
                mub_old = max((D_in[b] * D_out[b]) / tot, eps)
                eb_new = max(E_c[b] + w_ib, 0.0)
                mub_new = max(((D_in[b] + di) * (D_out[b] + do)) / tot, eps)
                ein_new = E_in_tot - w_ia + w_ib
                muin_new = mu_in_tot - mua_old - mub_old + mua_new + mub_new
                eout_new = max(tot - ein_new, eps)
                muout_new = max(tot - muin_new, eps)
                to_new = eout_new / muout_new
                nb_new = max(eb_new + a0, eps)
                db_new = max(mub_new + kap, eps)
                if (nb_new / db_new) < to_new:
                    continue
                nb_old = max(eb_old + a0, eps)
                db_old = max(mub_old + kap, eps)
                dl = (
                    (new_a - base_a)
                    + (nb_new * np.log(nb_new / db_new) - nb_old * np.log(nb_old / db_old))
                    + (eout_new * np.log(to_new) - base_out)
                )
                if dl > best_dl:
                    best_dl = dl
                    best_b = b

            if best_b != a:
                w_ib = W_blk[i, best_b]
                mua_raw = (D_in[a] * D_out[a]) / tot
                mub_raw = (D_in[best_b] * D_out[best_b]) / tot
                lbl[i] = best_b
                counts[a] -= 1
                counts[best_b] += 1
                D_in[a] -= di
                D_out[a] -= do
                D_in[best_b] += di
                D_out[best_b] += do
                E_c[a] = max(E_c[a] - w_ia, 0.0)
                E_c[best_b] += w_ib
                E_in_tot += w_ib - w_ia
                mu_in_tot += ((D_in[a] * D_out[a] + D_in[best_b] * D_out[best_b]) / tot) - mua_raw - mub_raw
                for r in range(n):
                    v = float(A_plus[i, r])
                    W_blk[r, a] -= v
                    W_blk[r, best_b] += v
                moved += 1
        if moved <= int(0.002 * n):
            break
    return lbl


@njit(cache=True)
def _pg_het_sweeps_sparse_numba(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    d_in: np.ndarray,
    d_out: np.ndarray,
    tot: float,
    labels: np.ndarray,
    k: int,
    max_sweeps: int,
    seed: int,
    min_sz: int,
    kappa_frac: float,
) -> np.ndarray:
    """Exact Conjugate Poisson-Gamma Heterogeneous Assortative DC-SBM (sparse CSR)."""
    n = labels.shape[0]
    lbl = labels.copy()
    D_in = np.zeros(k, dtype=np.float64)
    D_out = np.zeros(k, dtype=np.float64)
    counts = np.zeros(k, dtype=np.int64)
    E_c = np.zeros(k, dtype=np.float64)
    W_blk = np.zeros((n, k), dtype=np.float64)

    for i in range(n):
        c = lbl[i]
        D_in[c] += d_in[i]
        D_out[c] += d_out[i]
        counts[c] += 1
        for idx in range(indptr[i], indptr[i + 1]):
            j = indices[idx]
            v = data[idx]
            cj = lbl[j]
            W_blk[i, cj] += v
            if cj == c:
                E_c[c] += 0.5 * v

    E_in_tot = 0.0
    mu_in_tot = 0.0
    eps = 1e-12
    for c in range(k):
        E_in_tot += E_c[c]
        mu_in_tot += (D_in[c] * D_out[c]) / tot

    state = np.uint64(seed * 6364136223846793005 + 1442695040888963407)
    order = np.arange(n, dtype=np.int64)
    kap = kappa_frac * (tot / float(k * k))

    for _ in range(max_sweeps):
        for idx in range(n - 1, 0, -1):
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            j = int((state >> np.uint64(33)) % np.uint64(idx + 1))
            tmp = order[idx]
            order[idx] = order[j]
            order[j] = tmp

        moved = 0
        ti_bar = max(E_in_tot / max(mu_in_tot, eps), 1.0)
        a0 = kap * ti_bar
        for p in range(n):
            i = order[p]
            a = lbl[i]
            if counts[a] <= min_sz:
                continue
            di = d_in[i]
            do = d_out[i]
            w_ia = W_blk[i, a]
            ea_old = max(E_c[a], 0.0)
            mua_old = max((D_in[a] * D_out[a]) / tot, eps)
            ea_new = max(E_c[a] - w_ia, 0.0)
            mua_new = max(((D_in[a] - di) * (D_out[a] - do)) / tot, eps)
            eout_old = max(tot - E_in_tot, eps)
            muout_old = max(tot - mu_in_tot, eps)

            na_old = max(ea_old + a0, eps)
            da_old = max(mua_old + kap, eps)
            na_new = max(ea_new + a0, eps)
            da_new = max(mua_new + kap, eps)
            base_a = na_old * np.log(na_old / da_old)
            new_a = na_new * np.log(na_new / da_new)
            base_out = eout_old * np.log(eout_old / muout_old)

            best_b = a
            best_dl = 1e-10
            for b in range(k):
                if b == a:
                    continue
                w_ib = W_blk[i, b]
                eb_old = max(E_c[b], 0.0)
                mub_old = max((D_in[b] * D_out[b]) / tot, eps)
                eb_new = max(E_c[b] + w_ib, 0.0)
                mub_new = max(((D_in[b] + di) * (D_out[b] + do)) / tot, eps)
                ein_new = E_in_tot - w_ia + w_ib
                muin_new = mu_in_tot - mua_old - mub_old + mua_new + mub_new
                eout_new = max(tot - ein_new, eps)
                muout_new = max(tot - muin_new, eps)
                to_new = eout_new / muout_new
                nb_new = max(eb_new + a0, eps)
                db_new = max(mub_new + kap, eps)
                if (nb_new / db_new) < to_new:
                    continue
                nb_old = max(eb_old + a0, eps)
                db_old = max(mub_old + kap, eps)
                dl = (
                    (new_a - base_a)
                    + (nb_new * np.log(nb_new / db_new) - nb_old * np.log(nb_old / db_old))
                    + (eout_new * np.log(to_new) - base_out)
                )
                if dl > best_dl:
                    best_dl = dl
                    best_b = b

            if best_b != a:
                w_ib = W_blk[i, best_b]
                mua_raw = (D_in[a] * D_out[a]) / tot
                mub_raw = (D_in[best_b] * D_out[best_b]) / tot
                lbl[i] = best_b
                counts[a] -= 1
                counts[best_b] += 1
                D_in[a] -= di
                D_out[a] -= do
                D_in[best_b] += di
                D_out[best_b] += do
                E_c[a] = max(E_c[a] - w_ia, 0.0)
                E_c[best_b] += w_ib
                E_in_tot += w_ib - w_ia
                mu_in_tot += ((D_in[a] * D_out[a] + D_in[best_b] * D_out[best_b]) / tot) - mua_raw - mub_raw
                for idx in range(indptr[i], indptr[i + 1]):
                    r = indices[idx]
                    v = data[idx]
                    W_blk[r, a] -= v
                    W_blk[r, best_b] += v
                moved += 1
        if moved <= int(0.002 * n):
            break
    return lbl


# =============================================================================
# Helper utilities: standardization, canonical probe, backend selection
# =============================================================================

def _resolve_device(device: str) -> str:
    if device == "cpu":
        return "cpu"
    if device in ("auto", "cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        if device == "cuda":
            raise RuntimeError("device='cuda' requested but PyTorch CUDA is unavailable.")
    return "cpu"


def _standardize_rows(X: np.ndarray, dtype: np.dtype) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(X)
    if x.ndim != 2 or min(x.shape) < 5:
        raise ValueError("X must be 2D (neurons x time) with shape >= (5, 5)")
    if not np.all(np.isfinite(x)):
        raise ValueError("X contains non-finite values")
    z = np.array(x, dtype=dtype, copy=True, order="C")
    active = _standardize_inplace_numba(z)
    return z, active


def _exp_filter_bank(S: np.ndarray, taus: tuple[float, ...]) -> list[np.ndarray]:
    dtype = S.dtype
    out = []
    for tau in taus:
        F = _exp_filter_numba(S, float(tau))
        mean = F.mean(axis=1, keepdims=True, dtype=np.float64).astype(dtype)
        F -= mean
        sd = np.sqrt(np.mean(F * F, axis=1, dtype=np.float64))
        act = sd > 1e-10
        F[~act] = 0.0
        F[act] /= sd[act, None].astype(dtype)
        out.append(F)
    return out


def _canonical_probe_indices(
    active: np.ndarray, ac1_row: np.ndarray, m4_row: np.ndarray, madiff_row: np.ndarray, max_probe: int
) -> np.ndarray:
    """Deterministic permutation-invariant subset of active neuron indices."""
    ix = np.flatnonzero(active)
    if ix.size <= max_probe:
        return ix
    # Sort active neurons by permutation-invariant stats, then take evenly spaced probes
    order = np.lexsort((madiff_row[ix], m4_row[ix], ac1_row[ix]))
    picks = np.linspace(0, ix.size - 1, max_probe, dtype=np.int64)
    return np.sort(ix[order[picks]])


# =============================================================================
# Block-Streaming Exact Ridge Factor (CPU BLAS or PyTorch CUDA GPU)
# =============================================================================

class _RidgeBlockModel:
    """Factorizes the ridge Gram matrix ONCE and serves row blocks B[idx, :] & Z[idx, :]
    with ZERO extra GEMM for residual variance (primal & dual algebraic identities).
    """

    def __init__(
        self,
        D: np.ndarray,
        Y: np.ndarray,
        probe_idx: np.ndarray,
        backend: str,
        dtype: np.dtype,
        exact_se: bool,
        n_lags: int,
    ):
        self.backend = backend
        self.dtype = dtype
        self.n_lags = n_lags
        self.f, self.m = D.shape
        self.n = Y.shape[0]
        self.dual = self.f > self.m
        self.exact_se = exact_se and (min(self.f, self.m) <= 1500)

        if backend == "cuda":
            self._fit_cuda(D, Y, probe_idx)
        else:
            self._fit_cpu(D, Y, probe_idx)

    # ---------- CPU path ----------
    def _fit_cpu(self, D: np.ndarray, Y: np.ndarray, probe_idx: np.ndarray) -> None:
        f, m = self.f, self.m
        gap = min(20, max(2, m // 20))
        cut = int(0.7 * m)
        val_start = cut + gap
        fast_cv = min(f, m) > 1500
        alphas = (0.1, 0.3, 1.0, 3.0, 10.0) if fast_cv else (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

        if cut < 10 or val_start >= m - 5:
            best_alpha = 3.0
        else:
            D_tr = D[:, :cut]
            D_va = D[:, val_start:]
            Y_tr = Y[probe_idx, :cut]
            Y_va = Y[probe_idx, val_start:]
            dm = D_tr.mean(axis=1, keepdims=True)
            ym = Y_tr.mean(axis=1, keepdims=True)
            dtr = D_tr - dm
            dva = D_va - dm
            ytr = Y_tr - ym
            yva = Y_va - ym
            m_tr = dtr.shape[1]
            scale_tr = max(float(np.mean(dtr * dtr, dtype=np.float64)), 1e-15)
            dual_tr = f > m_tr

            if fast_cv:
                base_gram = ((dtr.T @ dtr) if dual_tr else (dtr @ dtr.T)) / m_tr
                cross_tr = ytr.T if dual_tr else (dtr @ ytr.T) / m_tr
                k_va = ((dtr.T @ dva) / m_tr) if dual_tr else None
                best_mse, best_alpha = np.inf, 1.0
                for a in alphas:
                    G = base_gram.copy()
                    G.flat[:: G.shape[0] + 1] += a * scale_tr
                    cf = linalg.cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
                    sol = linalg.cho_solve(cf, cross_tr, check_finite=False)
                    pred = (sol.T @ k_va) if dual_tr else (sol.T @ dva)
                    mse = float(np.mean((yva - pred) ** 2, dtype=np.float64))
                    if mse < best_mse:
                        best_mse, best_alpha = mse, a
                del base_gram, cross_tr, k_va
            else:
                if not dual_tr:
                    S = (dtr @ dtr.T) / m_tr
                    s, V = linalg.eigh(S, check_finite=False)
                    s = np.maximum(s, 0.0)
                    VtC = V.T @ ((dtr @ ytr.T) / m_tr)
                    VtDva = V.T @ dva
                    best_mse, best_alpha = np.inf, alphas[0]
                    for a in alphas:
                        g = 1.0 / (s + a * scale_tr)
                        pred = (VtC * g[:, None]).T @ VtDva
                        mse = float(np.mean((yva - pred) ** 2, dtype=np.float64))
                        if mse < best_mse:
                            best_mse, best_alpha = mse, a
                else:
                    K = (dtr.T @ dtr) / m_tr
                    s, U = linalg.eigh(K, check_finite=False)
                    s = np.maximum(s, 0.0)
                    UtY = U.T @ ytr.T
                    UtKva = (U.T @ (dtr.T @ dva)) / m_tr
                    best_mse, best_alpha = np.inf, alphas[0]
                    for a in alphas:
                        g = 1.0 / (s + a * scale_tr)
                        pred = (UtY * g[:, None]).T @ UtKva
                        mse = float(np.mean((yva - pred) ** 2, dtype=np.float64))
                        if mse < best_mse:
                            best_mse, best_alpha = mse, a

        self.alpha = float(best_alpha)
        self.dc = D - D.mean(axis=1, keepdims=True)
        self.y_ref = Y
        self.y_mean, self.y_var = _row_mean_var_numba(Y)
        _, d_vars = _row_mean_var_numba(self.dc)
        scale = max(float(np.mean(d_vars)), 1e-15)
        self.pen = float(best_alpha * scale)

        gram = ((self.dc.T @ self.dc) if self.dual else (self.dc @ self.dc.T)) / m
        if self.exact_se:
            S_or_K = gram.copy()
        gram.flat[:: gram.shape[0] + 1] += self.pen
        self.cf = linalg.cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)

        if self.exact_se:
            G_inv_S = linalg.cho_solve(self.cf, S_or_K, check_finite=False)
            self.df = float(np.trace(G_inv_S))
            G_inv = linalg.cho_solve(self.cf, np.eye(gram.shape[0], dtype=self.dtype), check_finite=False)
            if not self.dual:
                var_f = np.maximum(np.sum(G_inv_S * G_inv, axis=1, dtype=np.float64), 1e-15) / m
            else:
                M = (self.dc @ G_inv) / m
                var_f = np.maximum(np.sum(M * M, axis=1, dtype=np.float64), 1e-15)
            self.inv_se_col = (1.0 / np.sqrt(var_f)).astype(np.float64)
            self.denom_df = max(m - self.df, 1.0)
        else:
            f_sd = np.sqrt(np.maximum(d_vars, 1e-15))
            self.inv_se_col = (f_sd * np.sqrt(m)).astype(np.float64)
            self.denom_df = float(m)

    def predict_z_block_cpu(self, idx: np.ndarray) -> np.ndarray:
        yb = self.y_ref[idx] - self.y_mean[idx, None].astype(self.dtype)
        m = self.m
        if not self.dual:
            cross = (self.dc @ yb.T) / m
            B_blk = linalg.cho_solve(self.cf, cross, check_finite=False).T
            # Zero-GEMM exact residual variance: var(y - B D) = mean(y^2) - <B, C^T + pen*B>
            res_var = self.y_var[idx] - np.sum(
                B_blk.astype(np.float64) * (cross.T.astype(np.float64) + self.pen * B_blk.astype(np.float64)),
                axis=1,
            )
            if self.exact_se:
                sigma = np.sqrt(np.maximum(res_var * (m / self.denom_df), 1e-15))
            else:
                sigma = np.sqrt(np.maximum(res_var, 1e-12))
        else:
            sol = linalg.cho_solve(self.cf, yb.T, check_finite=False)
            B_blk = (sol.T @ self.dc.T) / m
            # Zero-GEMM exact dual residual: y - B D = pen * sol^T
            res_var = (self.pen * self.pen) * np.mean(sol.astype(np.float64) ** 2, axis=0)
            if self.exact_se:
                sigma = np.sqrt(np.maximum(res_var * (m / self.denom_df), 1e-15))
            else:
                sigma = np.sqrt(np.maximum(res_var, 1e-12))

        Z_blk = (B_blk / sigma[:, None].astype(B_blk.dtype)) * self.inv_se_col[None, :].astype(B_blk.dtype)
        return Z_blk

    # ---------- PyTorch CUDA GPU path ----------
    def _fit_cuda(self, D: np.ndarray, Y: np.ndarray, probe_idx: np.ndarray) -> None:
        import torch

        dev = torch.device("cuda")
        tdtype = torch.float32 if self.dtype == np.float32 else torch.float64
        f, m = self.f, self.m
        gap = min(20, max(2, m // 20))
        cut = int(0.7 * m)
        val_start = cut + gap
        fast_cv = min(f, m) > 1500
        alphas = (0.1, 0.3, 1.0, 3.0, 10.0) if fast_cv else (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

        with torch.no_grad():
            D_gpu = torch.as_tensor(D, dtype=tdtype, device=dev)
            if cut < 10 or val_start >= m - 5:
                best_alpha = 3.0
            else:
                D_tr = D_gpu[:, :cut]
                D_va = D_gpu[:, val_start:]
                dm = D_tr.mean(dim=1, keepdim=True)
                dtr = D_tr - dm
                dva = D_va - dm
                Y_probe_tr = torch.as_tensor(Y[probe_idx, :cut], dtype=tdtype, device=dev)
                Y_probe_va = torch.as_tensor(Y[probe_idx, val_start:], dtype=tdtype, device=dev)
                ym = Y_probe_tr.mean(dim=1, keepdim=True)
                ytr = Y_probe_tr - ym
                yva = Y_probe_va - ym
                m_tr = dtr.shape[1]
                scale_tr = max(float((dtr * dtr).mean().item()), 1e-15)
                dual_tr = f > m_tr

                if fast_cv:
                    base_gram = (dtr.T @ dtr if dual_tr else dtr @ dtr.T).div_(m_tr)
                    cross_tr = ytr.T.contiguous() if dual_tr else (dtr @ ytr.T).div_(m_tr)
                    k_va = (dtr.T @ dva).div_(m_tr) if dual_tr else None
                    g_dim = base_gram.shape[0]
                    diag_idx = torch.arange(g_dim, device=dev)
                    G_work = torch.empty_like(base_gram)
                    best_mse, best_alpha = np.inf, 1.0
                    for a in alphas:
                        G_work.copy_(base_gram)
                        G_work[diag_idx, diag_idx] += a * scale_tr
                        L, info = torch.linalg.cholesky_ex(G_work)
                        if int(info.item()) != 0:
                            G_work[diag_idx, diag_idx] += 1e-4 * scale_tr
                            L = torch.linalg.cholesky(G_work)
                        sol = torch.cholesky_solve(cross_tr, L)
                        pred = (sol.T @ k_va) if dual_tr else (sol.T @ dva)
                        mse = float(((yva - pred) ** 2).mean().item())
                        if mse < best_mse:
                            best_mse, best_alpha = mse, a
                    del base_gram, G_work, L, sol, pred, cross_tr, k_va
                else:
                    if not dual_tr:
                        S = (dtr @ dtr.T).div_(m_tr)
                        s, V = torch.linalg.eigh(S)
                        s = torch.clamp(s, min=0.0)
                        VtC = V.T @ ((dtr @ ytr.T).div_(m_tr))
                        VtDva = V.T @ dva
                        best_mse, best_alpha = np.inf, alphas[0]
                        for a in alphas:
                            g = 1.0 / (s + a * scale_tr)
                            pred = (VtC * g[:, None]).T @ VtDva
                            mse = float(((yva - pred) ** 2).mean().item())
                            if mse < best_mse:
                                best_mse, best_alpha = mse, a
                        del S, s, V, VtC, VtDva
                    else:
                        K = (dtr.T @ dtr).div_(m_tr)
                        s, U = torch.linalg.eigh(K)
                        s = torch.clamp(s, min=0.0)
                        UtY = U.T @ ytr.T
                        UtKva = (U.T @ (dtr.T @ dva)).div_(m_tr)
                        best_mse, best_alpha = np.inf, alphas[0]
                        for a in alphas:
                            g = 1.0 / (s + a * scale_tr)
                            pred = (UtY * g[:, None]).T @ UtKva
                            mse = float(((yva - pred) ** 2).mean().item())
                            if mse < best_mse:
                                best_mse, best_alpha = mse, a
                        del K, s, U, UtY, UtKva
                del dtr, dva, ytr, yva, Y_probe_tr, Y_probe_va

            self.alpha = float(best_alpha)
            D_gpu -= D_gpu.mean(dim=1, keepdim=True)
            self.dc_gpu = D_gpu  # (f, m) on GPU
            # Keep Y view on CPU + compact row means/vars (saves 3.6 GB RAM at N=30k, T=30k!)
            self.y_ref = Y
            self.y_mean, self.y_var = _row_mean_var_numba(Y)

            scale = max(float((self.dc_gpu * self.dc_gpu).mean().item()), 1e-15)
            self.pen = float(best_alpha * scale)

            gram = (self.dc_gpu.T @ self.dc_gpu if self.dual else self.dc_gpu @ self.dc_gpu.T).div_(m)
            g_dim = gram.shape[0]
            diag_idx = torch.arange(g_dim, device=dev)
            if self.exact_se:
                S_or_K = gram.clone()
            gram[diag_idx, diag_idx] += self.pen
            L, info = torch.linalg.cholesky_ex(gram)
            if int(info.item()) != 0:
                gram[diag_idx, diag_idx] += 1e-4 * scale
                L = torch.linalg.cholesky(gram)
            self.L_gpu = L
            del gram

            if self.exact_se:
                G_inv_S = torch.cholesky_solve(S_or_K, self.L_gpu)
                self.df = float(torch.trace(G_inv_S).item())
                eye_g = torch.eye(g_dim, dtype=tdtype, device=dev)
                G_inv = torch.cholesky_solve(eye_g, self.L_gpu)
                if not self.dual:
                    var_f = torch.clamp((G_inv_S * G_inv).sum(dim=1), min=1e-15) / m
                else:
                    M = (self.dc_gpu @ G_inv) / m
                    var_f = torch.clamp((M * M).sum(dim=1), min=1e-15)
                self.inv_se_col_gpu = (1.0 / torch.sqrt(var_f)).to(tdtype)
                self.denom_df = max(m - self.df, 1.0)
                del S_or_K, G_inv_S, G_inv, eye_g
            else:
                f_sd = torch.sqrt(torch.clamp((self.dc_gpu * self.dc_gpu).mean(dim=1), min=1e-15))
                self.inv_se_col_gpu = (f_sd * np.sqrt(m)).to(tdtype)
                self.denom_df = float(m)

    def predict_z_block_cuda(self, idx: np.ndarray):
        import torch

        dev = self.dc_gpu.device
        tdtype = self.dc_gpu.dtype
        m = self.m
        with torch.no_grad():
            yb = torch.as_tensor(self.y_ref[idx], dtype=tdtype, device=dev)
            yb -= torch.as_tensor(self.y_mean[idx], dtype=tdtype, device=dev)[:, None]
            if not self.dual:
                cross = (self.dc_gpu @ yb.T).div_(m)
                B_blk = torch.cholesky_solve(cross, self.L_gpu).T  # (b, f)
                y_var_b = torch.as_tensor(self.y_var[idx], dtype=torch.float64, device=dev)
                inner = (B_blk.double() * (cross.T.double() + self.pen * B_blk.double())).sum(dim=1)
                res_var = y_var_b - inner
                if self.exact_se:
                    sigma = torch.sqrt(torch.clamp(res_var * (m / self.denom_df), min=1e-15)).to(tdtype)
                else:
                    sigma = torch.sqrt(torch.clamp(res_var, min=1e-12)).to(tdtype)
            else:
                sol = torch.cholesky_solve(yb.T, self.L_gpu)  # (m, b)
                B_blk = (sol.T @ self.dc_gpu.T).div_(m)  # (b, f)
                res_var = (self.pen * self.pen) * (sol.double() ** 2).mean(dim=0)
                if self.exact_se:
                    sigma = torch.sqrt(torch.clamp(res_var * (m / self.denom_df), min=1e-15)).to(tdtype)
                else:
                    sigma = torch.sqrt(torch.clamp(res_var, min=1e-12)).to(tdtype)
            Z_blk = (B_blk / sigma[:, None]) * self.inv_se_col_gpu[None, :]
            return Z_blk

    def predict_z_block(self, idx: np.ndarray):
        if self.backend == "cuda":
            return self.predict_z_block_cuda(idx)
        return self.predict_z_block_cpu(idx)

    def offload_to_cpu(self) -> None:
        if self.backend == "cuda":
            import torch
            if hasattr(self, "dc_gpu"):
                self._dc_offload = self.dc_gpu.cpu()
                del self.dc_gpu
            if hasattr(self, "L_gpu"):
                self._L_offload = self.L_gpu.cpu()
                del self.L_gpu
            torch.cuda.empty_cache()

    def reload_to_cuda(self) -> None:
        if self.backend == "cuda":
            import torch
            dev = torch.device("cuda")
            if hasattr(self, "_dc_offload"):
                self.dc_gpu = self._dc_offload.to(dev)
                del self._dc_offload
            if hasattr(self, "_L_offload"):
                self.L_gpu = self._L_offload.to(dev)
                del self._L_offload

    def release(self) -> None:
        if self.backend == "cuda":
            import torch
            for attr in ("dc_gpu", "L_gpu", "inv_se_col_gpu", "_dc_offload", "_L_offload"):
                if hasattr(self, attr):
                    delattr(self, attr)
            torch.cuda.empty_cache()


# =============================================================================
# Block-Streaming Global-Detrended lag=0 Calcium Channel (Works at ALL N!)
# =============================================================================

class _C0BlockModel:
    """Streaming global-mean-detrended lag-0 innovation correlation channel."""

    def __init__(self, E: np.ndarray, active: np.ndarray, backend: str, dtype: np.dtype):
        self.backend = backend
        self.dtype = dtype
        n, m = E.shape
        self.n = n
        self.m = m
        ix = np.flatnonzero(active)
        if ix.size < 5:
            self.valid = False
            return
        self.valid = True
        g = E[ix].mean(axis=0, dtype=np.float64)
        g -= g.mean()
        gv = float(np.dot(g, g))
        if gv > 1e-12:
            # Project out 1D global mean without duplicating full E in float64
            proj = (E @ g.astype(dtype)) / np.float64(gv)
            Ed = E - np.outer(proj.astype(dtype), g.astype(dtype))
        else:
            Ed = E.copy()
        _standardize_inplace_numba(Ed)
        self.scale_z = float(np.sqrt(max(m - 3, 1)))
        if backend == "cuda":
            import torch
            tdtype = torch.float32 if dtype == np.float32 else torch.float64
            self.Ed_gpu = torch.as_tensor(Ed, dtype=tdtype, device="cuda")
            self.Ed_cpu = Ed
        else:
            self.Ed_cpu = Ed

    def predict_z_block(self, idx: np.ndarray):
        if self.backend == "cuda":
            import torch
            with torch.no_grad():
                eb = self.Ed_gpu[idx]
                c0 = (eb @ self.Ed_gpu.T).div_(self.m)
                return torch.atanh(torch.clamp(c0, -0.999, 0.999)).mul_(self.scale_z)
        else:
            eb = self.Ed_cpu[idx]
            c0 = (eb @ self.Ed_cpu.T) / self.m
            return np.arctanh(np.clip(c0, -0.999, 0.999)) * self.scale_z

    def release(self) -> None:
        if self.backend == "cuda" and hasattr(self, "Ed_gpu"):
            import torch
            del self.Ed_gpu
            torch.cuda.empty_cache()


class _PartialC0BlockModel:
    """Exact Woodbury / Cholesky regularized lag-0 partial correlation of self-whitened E:
        Theta = (E E^T / m + pen * I)^-1,  rho_ij = -Theta_ij / sqrt(Theta_ii * Theta_jj).

    Conditioning on all other N-2 neurons simultaneously strips BOTH 1D sleep slow waves
    AND multi-dimensional awake global behavioral modes (running/whisking/arousal) while
    preserving direct folded lag-0 regional calcium coupling.
    """

    def __init__(self, E: np.ndarray, active: np.ndarray, backend: str, dtype: np.dtype, pen: float = 1.0):
        self.backend = backend
        self.dtype = dtype
        n, m = E.shape
        self.n = n
        self.m = m
        self.dual = n > m
        self.pen = float(max(pen, 0.5))
        ix = np.flatnonzero(active)
        if ix.size < 5:
            self.valid = False
            return
        self.valid = True
        self.scale_z = float(np.sqrt(max(m - 3, 1)))

        if backend == "cuda":
            import torch
            dev = torch.device("cuda")
            tdtype = torch.float32 if dtype == np.float32 else torch.float64
            with torch.no_grad():
                Eg = torch.as_tensor(E, dtype=tdtype, device=dev)
                Eg -= Eg.mean(dim=1, keepdim=True)
                if self.dual:
                    G = (Eg.T @ Eg).div_(m)
                    G.diagonal().add_(self.pen)
                    L, info = torch.linalg.cholesky_ex(G)
                    if int(info.item()) != 0:
                        G.diagonal().add_(1e-3)
                        L = torch.linalg.cholesky(G)
                    U = torch.linalg.solve_triangular(L, Eg.T, upper=False).div_(np.sqrt(m))
                    diag_th = torch.clamp(1.0 - (U * U).sum(dim=0), min=1e-6)
                    self.U_gpu = U
                    self.inv_sd_gpu = (1.0 / torch.sqrt(diag_th)).to(tdtype)
                    del G, L, Eg
                else:
                    G = (Eg @ Eg.T).div_(m)
                    G.diagonal().add_(self.pen)
                    L, info = torch.linalg.cholesky_ex(G)
                    if int(info.item()) != 0:
                        G.diagonal().add_(1e-3)
                        L = torch.linalg.cholesky(G)
                    del G, Eg
                    diag_th = torch.empty(n, dtype=tdtype, device=dev)
                    for i0 in range(0, n, 1024):
                        i1 = min(n, i0 + 1024)
                        eb = torch.zeros((n, i1 - i0), dtype=tdtype, device=dev)
                        eb[torch.arange(i0, i1, device=dev), torch.arange(i1 - i0, device=dev)] = 1.0
                        v = torch.linalg.solve_triangular(L, eb, upper=False)
                        diag_th[i0:i1] = (v * v).sum(dim=0).clamp(min=1e-6)
                    self.L_gpu = L
                    self.inv_sd_gpu = (1.0 / torch.sqrt(diag_th)).to(tdtype)
        else:
            Ec = E - E.mean(axis=1, keepdims=True)
            if self.dual:
                G = (Ec.T @ Ec) / m
                G.flat[:: m + 1] += self.pen
                L = linalg.cholesky(G, lower=True, overwrite_a=True, check_finite=False)
                U = linalg.solve_triangular(L, Ec.T, lower=True, check_finite=False) / np.sqrt(m)
                diag_th = np.maximum(1.0 - np.sum(U * U, axis=0, dtype=np.float64), 1e-6)
                self.U_cpu = U.astype(dtype, copy=False)
                self.inv_sd_cpu = (1.0 / np.sqrt(diag_th)).astype(dtype)
            else:
                G = (Ec @ Ec.T) / m
                G.flat[:: n + 1] += self.pen
                L = linalg.cholesky(G, lower=True, overwrite_a=True, check_finite=False)
                diag_th = np.empty(n, dtype=np.float64)
                for i0 in range(0, n, 1024):
                    i1 = min(n, i0 + 1024)
                    eb = np.zeros((n, i1 - i0), dtype=dtype)
                    eb[np.arange(i0, i1), np.arange(i1 - i0)] = 1.0
                    v = linalg.solve_triangular(L, eb, lower=True, check_finite=False)
                    diag_th[i0:i1] = np.maximum(np.sum(v * v, axis=0, dtype=np.float64), 1e-6)
                self.L_cpu = L
                self.inv_sd_cpu = (1.0 / np.sqrt(diag_th)).astype(dtype)

    def predict_z_block(self, idx: np.ndarray):
        if self.backend == "cuda":
            import torch
            dev = self.inv_sd_gpu.device
            tdtype = self.inv_sd_gpu.dtype
            with torch.no_grad():
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=dev)
                if self.dual:
                    pc = (self.U_gpu[:, idx_t].T @ self.U_gpu) * (self.inv_sd_gpu[idx_t][:, None] * self.inv_sd_gpu[None, :])
                else:
                    b = len(idx)
                    eb = torch.zeros((self.n, b), dtype=tdtype, device=dev)
                    eb[idx_t, torch.arange(b, device=dev)] = 1.0
                    th_b = torch.cholesky_solve(eb, self.L_gpu).T
                    pc = (-th_b) * (self.inv_sd_gpu[idx_t][:, None] * self.inv_sd_gpu[None, :])
                return torch.atanh(torch.clamp(pc, -0.999, 0.999)).mul_(self.scale_z)
        else:
            if self.dual:
                pc = (self.U_cpu[:, idx].T @ self.U_cpu) * (self.inv_sd_cpu[idx][:, None] * self.inv_sd_cpu[None, :])
            else:
                b = len(idx)
                eb = np.zeros((self.n, b), dtype=self.dtype)
                eb[idx, np.arange(b)] = 1.0
                th_b = linalg.cho_solve((self.L_cpu, True), eb, check_finite=False).T
                pc = (-th_b) * (self.inv_sd_cpu[idx][:, None] * self.inv_sd_cpu[None, :])
            return np.arctanh(np.clip(pc, -0.999, 0.999)) * self.scale_z

    def offload_to_cpu(self) -> None:
        if self.backend == "cuda":
            import torch
            for attr in ("U_gpu", "L_gpu"):
                if hasattr(self, attr):
                    setattr(self, f"_{attr}_offload", getattr(self, attr).cpu())
                    delattr(self, attr)
            torch.cuda.empty_cache()

    def reload_to_cuda(self) -> None:
        if self.backend == "cuda":
            import torch
            dev = torch.device("cuda")
            for attr in ("U_gpu", "L_gpu"):
                off = f"_{attr}_offload"
                if hasattr(self, off):
                    setattr(self, attr, getattr(self, off).to(dev))
                    delattr(self, off)

    def release(self) -> None:
        if self.backend == "cuda":
            import torch
            for attr in ("U_gpu", "L_gpu", "inv_sd_gpu", "_U_gpu_offload", "_L_gpu_offload"):
                if hasattr(self, attr):
                    delattr(self, attr)
            torch.cuda.empty_cache()


# =============================================================================
# Channel Calibration Metadata (from Pass-1 Probe)
# =============================================================================

@dataclass
class _ChannelCal:
    med: float
    mad: float
    sig98: float
    zkurt: float
    w_pos: np.ndarray | None
    w_neg: np.ndarray | None
    active: np.ndarray


def _calibrate_channel_from_probe(
    Z_probe_np: np.ndarray,
    probe_idx: np.ndarray,
    active: np.ndarray,
    use_sign_filter: bool,
) -> _ChannelCal:
    """Estimate MAD calibration, excess 98%-quantile SNR, kurtosis, and Dale column weights."""
    b, n = Z_probe_np.shape
    ix_act = np.flatnonzero(active)
    if ix_act.size < 5 or b == 0:
        return _ChannelCal(0.0, 0.0, 0.0, 0.0, None, None, active)

    # Zero exact self-diagonal entries (i == j) in probe block
    Zp = np.array(Z_probe_np, dtype=np.float64, copy=True)
    for r_i, global_i in enumerate(probe_idx):
        Zp[r_i, global_i] = 0.0

    # Extract off-diagonal active entries
    sub = Zp[:, ix_act]
    # Build off-diagonal mask for probe rows
    mask = np.ones((b, ix_act.size), dtype=bool)
    act_pos = np.full(n, -1, dtype=np.int64)
    act_pos[ix_act] = np.arange(ix_act.size, dtype=np.int64)
    for r_i, global_i in enumerate(probe_idx):
        p_col = act_pos[global_i]
        if p_col >= 0:
            mask[r_i, p_col] = False
    vals = sub[mask]
    if vals.size == 0:
        return _ChannelCal(0.0, 0.0, 0.0, 0.0, None, None, active)

    if vals.size > 200_000:
        sample = vals[:: max(1, vals.size // 200_000)]
    else:
        sample = vals
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med))) * 1.4826
    if mad < 1e-8:
        return _ChannelCal(med, 0.0, 0.0, 0.0, None, None, active)

    s_z = (sample - med) / mad
    # Scale-aware tail quantile: exact 0.98 for N <= 10,000, top-200/N tail for sparse N > 10,000
    q_level = 0.98 if n <= 10000 else max(0.98, 1.0 - 200.0 / float(n))
    z_null_q = float(stats.norm.ppf(0.5 + 0.5 * q_level))
    sig98 = max(float(np.quantile(np.abs(s_z), q_level)) - z_null_q, 0.0)
    # Winsorize extreme 0.2% outlier pairs (e.g., overlapping ROI artifacts) before computing bulk kurtosis
    if n > 500:
        lo_q, hi_q = np.quantile(s_z, [0.002, 0.998])
        zkurt = float(stats.kurtosis(np.clip(s_z, max(lo_q, -10.0), min(hi_q, 10.0))))
    else:
        zkurt = float(stats.kurtosis(np.clip(s_z, -12.0, 12.0)))

    w_pos = None
    w_neg = None
    if use_sign_filter and ix_act.size >= 80:
        z_norm = (Zp - med) / mad
        for r_i, global_i in enumerate(probe_idx):
            z_norm[r_i, global_i] = 0.0
        # Scale mass by (n_active / b) so empirical-Bayes prior pseudo-counts stay invariant to probe size
        scale_n = float(ix_act.size) / float(b)
        pos_mass = np.sum(np.maximum(z_norm - 2.0, 0.0), axis=0) * scale_n
        neg_mass = np.sum(np.maximum(-z_norm - 2.0, 0.0), axis=0) * scale_n
        q_pos = (pos_mass + 5.0) / (pos_mass + neg_mass + 10.0)
        w_pos = np.minimum(2.0 * q_pos, 1.0).astype(np.float64)
        w_neg = np.minimum(2.0 * (1.0 - q_pos), 1.0).astype(np.float64)
        w_pos[~active] = 0.0
        w_neg[~active] = 0.0

    return _ChannelCal(med, mad, sig98, zkurt, w_pos, w_neg, active)


def _apply_cal_block_cpu(Z_blk: np.ndarray, row_idx: np.ndarray, cal: _ChannelCal) -> np.ndarray:
    if cal.mad < 1e-8:
        return np.zeros_like(Z_blk, dtype=np.float32)
    z = (Z_blk.astype(np.float32, copy=False) - np.float32(cal.med)) / np.float32(cal.mad)
    z[:, ~cal.active] = 0.0
    z[~cal.active[row_idx], :] = 0.0
    if cal.w_pos is not None and cal.w_neg is not None:
        wp = cal.w_pos.astype(np.float32)[None, :]
        wn = cal.w_neg.astype(np.float32)[None, :]
        z_eff = np.where(z >= 0.0, z * wp, (-z) * wn)
    else:
        z_eff = np.abs(z)
    for r_i, gi in enumerate(row_idx):
        z_eff[r_i, gi] = 0.0
    return z_eff


def _apply_cal_block_cuda(Z_blk_gpu, row_idx: np.ndarray, cal: _ChannelCal, active_gpu, wp_gpu, wn_gpu):
    import torch

    if cal.mad < 1e-8:
        return torch.zeros_like(Z_blk_gpu, dtype=torch.float32)
    z = (Z_blk_gpu.float() - float(cal.med)) / float(cal.mad)
    z *= active_gpu[None, :]
    z *= active_gpu[row_idx][:, None]
    if wp_gpu is not None and wn_gpu is not None:
        z_eff = torch.where(z >= 0.0, z * wp_gpu[None, :], (-z) * wn_gpu[None, :])
    else:
        z_eff = torch.abs(z)
    # Zero self diagonal
    r_arange = torch.arange(len(row_idx), device=z.device)
    c_idx = torch.as_tensor(row_idx, dtype=torch.long, device=z.device)
    z_eff[r_arange, c_idx] = 0.0
    return z_eff


# =============================================================================
# Stage 7: Sparse O(nnz) Permutation-Equivariant Assortative Directed DC-SBM
# =============================================================================

def _block_krylov_eigh(
    matmat,
    n: int,
    k: int,
    seed: int,
    oversample: int = 12,
    q1: int = 6,
    q2: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-cycle thick-restarted Block Krylov Rayleigh-Ritz solver for top-k algebraic eigenvalues.

    Uses BLAS-3 / GPU batched matrix-matrix products (matmat), never stalls on dense bulk spectra
    (e.g., K=20..28 real brains or pure noise), and is deterministic & permutation-equivariant
    when invoked in canonical node order.
    """
    rng = np.random.default_rng(seed)
    b = min(k + oversample, n)
    G = rng.standard_normal((n, b))
    Q, _ = np.linalg.qr(G, mode="reduced")

    def _run_cycle(Q0: np.ndarray, q_steps: int) -> tuple[np.ndarray, np.ndarray]:
        basis_list = [Q0]
        mv_list = []
        Q_cur = Q0
        Q_all = Q0
        for _ in range(q_steps):
            Z = matmat(Q_cur)
            mv_list.append(Z)
            # Double modified Gram-Schmidt against accumulated orthonormal basis
            Z = Z - Q_all @ (Q_all.T @ Z)
            Z = Z - Q_all @ (Q_all.T @ Z)
            Q_next, R = np.linalg.qr(Z, mode="reduced")
            keep = np.abs(np.diag(R)) > 1e-11
            if not np.any(keep):
                break
            Q_cur = Q_next[:, keep]
            basis_list.append(Q_cur)
            Q_all = np.hstack(basis_list)
            if Q_all.shape[1] >= n:
                break
        if len(mv_list) < len(basis_list):
            mv_list.append(matmat(basis_list[-1]))
        MQ_all = np.hstack(mv_list)
        H = Q_all.T @ MQ_all
        H = 0.5 * (H + H.T)
        evals, evecs = linalg.eigh(H, check_finite=False)
        return evals, Q_all @ evecs

    evals, ritz = _run_cycle(Q, q1)
    take = min(b, ritz.shape[1])
    Q_restart, _ = np.linalg.qr(ritz[:, -take:], mode="reduced")
    evals, ritz = _run_cycle(Q_restart, q2)
    top = min(k, evals.size)
    vals = evals[-top:]
    vecs = ritz[:, -top:]
    if top < k:
        pad = k - top
        extra = rng.standard_normal((n, pad))
        extra /= np.maximum(np.linalg.norm(extra, axis=0, keepdims=True), 1e-12)
        vals = np.concatenate([np.zeros(pad), vals])
        vecs = np.hstack([extra, vecs])
    return vals, vecs


def _safe_eigsh(op: LinearOperator, k: int, v0: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Fast, non-stalling ARPACK eigsh for large N or large K (e.g., K=20..28)."""
    tol = 1e-3 if (n > 2000 or k > 8) else 1e-5
    maxiter = 400 if (n > 2000 or k > 8) else None
    try:
        return eigsh(op, k=k, which="LA", tol=tol, maxiter=maxiter, v0=v0)
    except ArpackNoConvergence as exc:
        vals = exc.eigenvalues
        vecs = exc.eigenvectors
        if vals.size >= k:
            return vals[:k], vecs[:, :k]
        pad_n = k - vals.size
        rng = np.random.default_rng(12345)
        extra_v = rng.standard_normal((n, pad_n))
        extra_v /= np.maximum(np.linalg.norm(extra_v, axis=0, keepdims=True), 1e-12)
        if vals.size == 0:
            return np.zeros(k, dtype=np.float64), extra_v
        return np.concatenate([vals, np.zeros(pad_n)]), np.hstack([vecs, extra_v])


def _fast_kmeans(
    U: np.ndarray,
    k: int,
    n_init: int = 10,
    seed: int = 0,
    max_iter: int = 100,
) -> np.ndarray:
    """Fast deterministic k-means++ + BLAS-3 Lloyd clustering (avoids sklearn OpenMP thrashing at high K)."""
    n, d = U.shape
    if n <= 1000 and k <= 6:
        return KMeans(n_clusters=k, n_init=n_init, random_state=seed, max_iter=max_iter).fit_predict(U)

    X = np.ascontiguousarray(U, dtype=np.float64)
    x_norm2 = np.sum(X * X, axis=1)
    rng = np.random.default_rng(seed)
    best_lbl = np.zeros(n, dtype=np.int64)
    best_inertia = np.inf
    n_trials = 2 + int(np.log(max(k, 2)))
    row_ar = np.arange(n)

    for _ in range(n_init):
        centers = np.empty((k, d), dtype=np.float64)
        c0 = int(rng.integers(0, n))
        centers[0] = X[c0]
        min_d2 = np.maximum(x_norm2 + float(x_norm2[c0]) - 2.0 * (X @ centers[0]), 0.0)
        for c_i in range(1, k):
            s = float(min_d2.sum())
            if s <= 1e-15:
                idx = int(rng.integers(0, n))
            else:
                cdf = np.cumsum(min_d2)
                cand_idx = np.minimum(np.searchsorted(cdf, rng.random(n_trials) * s), n - 1)
                best_c, best_pot = int(cand_idx[0]), np.inf
                for ci in cand_idx:
                    d2_cand = np.maximum(x_norm2 + float(x_norm2[ci]) - 2.0 * (X @ X[ci]), 0.0)
                    pot = float(np.minimum(min_d2, d2_cand).sum())
                    if pot < best_pot:
                        best_pot = pot
                        best_c = int(ci)
                idx = best_c
            centers[c_i] = X[idx]
            min_d2 = np.minimum(min_d2, np.maximum(x_norm2 + float(x_norm2[idx]) - 2.0 * (X @ centers[c_i]), 0.0))

        lbl = np.full(n, -1, dtype=np.int64)
        for _it in range(max_iter):
            c_norm2 = np.sum(centers * centers, axis=1)
            scores = c_norm2[None, :] - 2.0 * (X @ centers.T)
            new_lbl = np.argmin(scores, axis=1).astype(np.int64)
            if np.array_equal(new_lbl, lbl):
                break
            lbl = new_lbl
            counts = np.bincount(lbl, minlength=k)
            new_centers = np.empty((k, d), dtype=np.float64)
            for col in range(d):
                new_centers[:, col] = np.bincount(lbl, weights=X[:, col], minlength=k)
            nonempty = counts > 0
            new_centers[nonempty] /= counts[nonempty, None]
            if not np.all(nonempty):
                d2_cur = np.maximum(x_norm2 + scores[row_ar, lbl], 0.0)
                empty_ids = np.flatnonzero(~nonempty)
                farthest = np.argsort(d2_cur)[-empty_ids.size :]
                new_centers[empty_ids] = X[farthest]
            centers = new_centers

        c_norm2 = np.sum(centers * centers, axis=1)
        scores = c_norm2[None, :] - 2.0 * (X @ centers.T)
        lbl = np.argmin(scores, axis=1).astype(np.int64)
        inertia = float(np.sum(np.maximum(x_norm2 + scores[row_ar, lbl], 0.0)))
        if inertia < best_inertia:
            best_inertia = inertia
            best_lbl = lbl

    return best_lbl


def _partition_is_degenerate(lbl: np.ndarray, k: int) -> tuple[bool, float, float]:
    """Check for giant-blob / tiny-shell collapse on high-K partitions (k > 6)."""
    n = lbl.size
    counts = np.bincount(lbl, minlength=k)
    n_nonempty = int(np.sum(counts > 0))
    if n_nonempty < k:
        return True, 1.0, 0.0
    p = counts[counts > 0] / float(n)
    ent = float(-np.sum(p * np.log(p)) / max(np.log(k), 1e-12))
    max_frac = float(counts.max() / float(n))
    if k <= 6:
        return False, max_frac, ent
    max_allow = max(0.45, 4.0 / float(k))
    is_bad = (max_frac > max_allow) or (ent < 0.60)
    return is_bad, max_frac, ent


def _assortative_dcsbm_dense_fast(
    A_dir: np.ndarray,
    k: int,
    seed: int,
    backend: str = "cpu",
    n_restarts: int = 10,
    max_sweeps: int = 25,
    em_refine: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fast contiguous float32 dense Assortative Directed DC-SBM with GPU-accelerated eigsh."""
    A_orig = np.maximum(np.asarray(A_dir, dtype=np.float32), np.float32(0.0))
    np.fill_diagonal(A_orig, 0.0)
    n = A_orig.shape[0]
    if float(A_orig.max()) <= 1e-15:
        return np.zeros(n, dtype=np.int64), np.zeros((n, max(k - 1, 1))), {"reason": "zero_graph", "coverage": 1.0}

    d1 = A_orig.sum(axis=1, dtype=np.float64)
    d2 = A_orig.sum(axis=0, dtype=np.float64)
    m2 = np.sum(A_orig.astype(np.float64) ** 2, axis=1)
    canon = np.lexsort((m2, d2, d1)).astype(np.int64)

    A = np.ascontiguousarray(A_orig[np.ix_(canon, canon)], dtype=np.float32)
    d_in = A.sum(axis=1, dtype=np.float64)
    d_out = A.sum(axis=0, dtype=np.float64)
    tot = max(float(d_in.sum()), 1e-15)
    A_plus = np.ascontiguousarray(A + A.T, dtype=np.float32)

    # Qin-Rohe anti-localization degree regularization for high-K real brains (exact 0.05 preserved for k<=6)
    reg_mod = 0.25 if k > 6 else 0.05
    reg_adj = 0.50 if k > 6 else 0.05
    tau_in = reg_mod * float(d_in.mean()) + 1e-12
    tau_out = reg_mod * float(d_out.mean()) + 1e-12
    inv_in = 1.0 / np.sqrt(d_in + tau_in)
    inv_out = 1.0 / np.sqrt(d_out + tau_out)
    d_sym = 0.5 * (d_in + d_out)
    inv_s = 1.0 / np.sqrt(d_sym + reg_adj * float(d_sym.mean()) + 1e-12)

    if backend == "cuda" and n > 600:
        import torch
        dev = torch.device("cuda")
        with torch.no_grad():
            A_g = torch.as_tensor(A, dtype=torch.float32, device=dev)
            Ap_g = A_g + A_g.T
            d_in_g = torch.as_tensor(d_in, dtype=torch.float32, device=dev)
            d_out_g = torch.as_tensor(d_out, dtype=torch.float32, device=dev)
            inv_in_g = torch.as_tensor(inv_in, dtype=torch.float32, device=dev)
            inv_out_g = torch.as_tensor(inv_out, dtype=torch.float32, device=dev)
            a_in_g = inv_in_g * d_in_g
            a_out_g = inv_out_g * d_out_g
            inv_s_g = torch.as_tensor(inv_s, dtype=torch.float32, device=dev)
            inv_tot = float(1.0 / tot)

            if n > 2000 or k > 6:
                def matmat(V):
                    Vg = torch.as_tensor(V, dtype=torch.float32, device=dev)
                    Vo = inv_out_g[:, None] * Vg
                    Vi = inv_in_g[:, None] * Vg
                    c1 = (d_out_g @ Vo) * inv_tot
                    c2 = (d_in_g @ Vi) * inv_tot
                    t1 = inv_in_g[:, None] * (A_g @ Vo) - a_in_g[:, None] * c1[None, :]
                    t2 = inv_out_g[:, None] * (A_g.T @ Vi) - a_out_g[:, None] * c2[None, :]
                    return (0.5 * (t1 + t2)).cpu().numpy().astype(np.float64)

                vals, vecs = _block_krylov_eigh(matmat, n=n, k=k, seed=seed)

                def matmat_adj(V):
                    Vg = torch.as_tensor(V, dtype=torch.float32, device=dev)
                    return (0.5 * inv_s_g[:, None] * (Ap_g @ (inv_s_g[:, None] * Vg))).cpu().numpy().astype(np.float64)

                va, ve = _block_krylov_eigh(matmat_adj, n=n, k=k, seed=seed + 1)
            else:
                def matvec(v):
                    vg = torch.as_tensor(v, dtype=torch.float32, device=dev)
                    vo = inv_out_g * vg
                    vi = inv_in_g * vg
                    t1 = inv_in_g * torch.mv(A_g, vo) - a_in_g * (torch.dot(d_out_g, vo) * inv_tot)
                    t2 = inv_out_g * torch.mv(A_g.T, vi) - a_out_g * (torch.dot(d_in_g, vi) * inv_tot)
                    return (0.5 * (t1 + t2)).cpu().numpy().astype(np.float64)

                op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
                v0 = np.random.default_rng(seed).standard_normal(n)
                vals, vecs = _safe_eigsh(op, k=k, v0=v0, n=n)

                def matvec_adj(v):
                    vg = torch.as_tensor(v, dtype=torch.float32, device=dev)
                    return (0.5 * inv_s_g * torch.mv(Ap_g, inv_s_g * vg)).cpu().numpy().astype(np.float64)

                op_adj = LinearOperator((n, n), matvec=matvec_adj, dtype=np.float64)
                v0_a = np.random.default_rng(seed + 1).standard_normal(n)
                va, ve = _safe_eigsh(op_adj, k=k, v0=v0_a, n=n)
            del A_g, Ap_g, d_in_g, d_out_g, inv_in_g, inv_out_g, a_in_g, a_out_g, inv_s_g
            torch.cuda.empty_cache()
    else:
        a_in = inv_in * d_in
        a_out = inv_out * d_out

        if n > 2000 or k > 6:
            def matmat(V):
                Vo = (inv_out[:, None] * V).astype(np.float32)
                Vi = (inv_in[:, None] * V).astype(np.float32)
                c1 = (d_out @ (inv_out[:, None] * V)) / tot
                c2 = (d_in @ (inv_in[:, None] * V)) / tot
                t1 = inv_in[:, None] * (A @ Vo).astype(np.float64) - a_in[:, None] * c1[None, :]
                t2 = inv_out[:, None] * (A.T @ Vi).astype(np.float64) - a_out[:, None] * c2[None, :]
                return 0.5 * (t1 + t2)

            vals, vecs = _block_krylov_eigh(matmat, n=n, k=k, seed=seed)

            def matmat_adj(V):
                return 0.5 * inv_s[:, None] * (A_plus @ (inv_s[:, None] * V).astype(np.float32)).astype(np.float64)

            va, ve = _block_krylov_eigh(matmat_adj, n=n, k=k, seed=seed + 1)
        else:
            def matvec(v):
                vo = (inv_out * v).astype(np.float32)
                vi = (inv_in * v).astype(np.float32)
                t1 = inv_in * (A @ vo).astype(np.float64) - a_in * (float(np.dot(d_out, inv_out * v)) / tot)
                t2 = inv_out * (A.T @ vi).astype(np.float64) - a_out * (float(np.dot(d_in, inv_in * v)) / tot)
                return 0.5 * (t1 + t2)

            op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
            v0 = np.random.default_rng(seed).standard_normal(n)
            vals, vecs = _safe_eigsh(op, k=k, v0=v0, n=n)

            def matvec_adj(v):
                return 0.5 * inv_s * (A_plus @ (inv_s * v).astype(np.float32)).astype(np.float64)

            op_adj = LinearOperator((n, n), matvec=matvec_adj, dtype=np.float64)
            v0_a = np.random.default_rng(seed + 1).standard_normal(n)
            va, ve = _safe_eigsh(op_adj, k=k, v0=v0_a, n=n)

    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    U_km1 = vecs[:, : max(k - 1, 1)]
    U_km1 = U_km1 / np.maximum(np.linalg.norm(U_km1, axis=1, keepdims=True), 1e-12)
    U_k = vecs[:, :k]
    U_k = U_k / np.maximum(np.linalg.norm(U_k, axis=1, keepdims=True), 1e-12)
    U_adj = ve[:, np.argsort(va)[::-1]]
    U_adj = U_adj / np.maximum(np.linalg.norm(U_adj, axis=1, keepdims=True), 1e-12)

    if not em_refine:
        lbl_c = _fast_kmeans(U_km1, k, n_init=20, seed=seed, max_iter=300)
        labels = np.empty(n, dtype=np.int64)
        labels[canon] = lbl_c
        emb = np.empty_like(U_km1)
        emb[canon] = U_km1
        return labels, emb, {"eigvals": vals.tolist(), "em_refine": False}

    eps = 1e-12
    rng = np.random.default_rng(seed)

    def eval_ll_and_gamma(lbl):
        D_in = np.bincount(lbl, weights=d_in, minlength=k).astype(np.float64)
        D_out = np.bincount(lbl, weights=d_out, minlength=k).astype(np.float64)
        E_in = max(_eval_e_in_dense_f32_numba(A, lbl), eps)
        E_out = max(tot - E_in, eps)
        N_in = max(float(np.sum(D_in * D_out)) / tot, eps)
        N_out = max(tot - N_in, eps)
        ti, to = E_in / N_in, E_out / N_out
        if ti <= to * 1.0005:
            return -1e18, 1.0, ti, to
        gamma = (ti - to) / np.log(ti / to)
        ll = E_in * np.log(ti) + E_out * np.log(to)
        return ll, gamma, ti, to

    min_sz = max(2, int(0.08 * (n / k))) if (k > 6 and n >= 20 * k) else 2
    eff_sweeps = min(max_sweeps, 10) if (n > 4000 and k > 8) else max_sweeps
    eff_outer = 3 if (n > 4000 and k > 8) else 5

    def refine(init_labels, r_idx):
        lbl = init_labels.astype(np.int64, copy=True)
        _, g0, _, _ = eval_ll_and_gamma(lbl)
        gamma = float(np.clip(g0, 1.0, 25.0)) if k > 6 else 1.0
        for outer in range(eff_outer):
            lbl = _assortative_sweeps_dense_f32_numba(
                A_plus, d_in, d_out, tot, lbl, k, gamma, eff_sweeps, seed + 97 * r_idx + outer, min_sz
            )
            _, g_new, _, _ = eval_ll_and_gamma(lbl)
            g_new = float(np.clip(g_new, 1.0, 25.0)) if k > 6 else g_new
            if abs(g_new - gamma) < 1e-4:
                gamma = g_new
                break
            gamma = g_new
        ll, gamma, ti, to = eval_ll_and_gamma(lbl)
        return lbl, ll, gamma, ti, to

    km_inits = 10 if (n > 4000 or k > 8) else 20
    inits = [
        _fast_kmeans(U_km1, k, n_init=km_inits, seed=seed, max_iter=150),
        _fast_kmeans(U_k, k, n_init=km_inits, seed=seed, max_iter=150),
        _fast_kmeans(U_adj, k, n_init=km_inits, seed=seed, max_iter=150),
    ]
    eff_restarts = min(n_restarts, 3) if (n > 4000 and k > 8) else (min(n_restarts, 4) if n > 1200 else n_restarts)
    for r in range(max(0, eff_restarts - 3)):
        inits.append(
            _fast_kmeans(U_km1 + 0.2 * rng.standard_normal(U_km1.shape), k, n_init=5, seed=seed + 100 * (r + 1), max_iter=150)
        )

    best_lbl, best_ll, best_gamma, best_ti, best_to = inits[0], -np.inf, 1.0, 1.0, 1.0
    fallback_candidates = []
    for r_idx, init in enumerate(inits):
        lbl, ll, gm, ti, to = refine(init, r_idx)
        degen, mf, ent = _partition_is_degenerate(lbl, k)
        fallback_candidates.append((ent, ll, lbl, gm, ti, to))
        if (not degen) and ll > best_ll and len(np.unique(lbl)) == k:
            best_lbl, best_ll, best_gamma, best_ti, best_to = lbl, ll, gm, ti, to
        if k > 6 and r_idx < 3:
            ll_i, gm_i, ti_i, to_i = eval_ll_and_gamma(init)
            degen_i, mf_i, ent_i = _partition_is_degenerate(init, k)
            fallback_candidates.append((ent_i, ll_i, init, gm_i, ti_i, to_i))
            if (not degen_i) and ll_i > best_ll and len(np.unique(init)) == k:
                best_lbl, best_ll, best_gamma, best_ti, best_to = init, ll_i, gm_i, ti_i, to_i
    if best_ll == -np.inf and fallback_candidates:
        fallback_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        _, best_ll, best_lbl, best_gamma, best_ti, best_to = fallback_candidates[0]

    labels = np.empty(n, dtype=np.int64)
    labels[canon] = best_lbl
    emb = np.empty_like(U_km1)
    emb[canon] = U_km1
    return labels, emb, {
        "eigvals": vals.tolist(),
        "dcsbm_ll": float(best_ll),
        "dcsbm_gamma": float(best_gamma),
        "theta_in_over_out": float(best_ti / max(best_to, 1e-12)),
        "em_refine": True,
        "cluster_mode": "dense_f32_fast",
    }


def _assortative_dcsbm_sparse(
    A_dir: sparse.csr_matrix,
    k: int,
    seed: int,
    n_restarts: int = 10,
    max_sweeps: int = 25,
    em_refine: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Permutation-equivariant Sparse Assortative Directed DC-SBM."""
    n = A_dir.shape[0]
    A_orig = A_dir.tocsr().astype(np.float64, copy=False)
    A_orig.setdiag(0.0)
    A_orig.eliminate_zeros()

    if A_orig.nnz == 0 or float(A_orig.data.max()) <= 1e-15:
        return (
            np.zeros(n, dtype=np.int64),
            np.zeros((n, max(k - 1, 1)), dtype=np.float64),
            {"reason": "zero_graph", "coverage": 1.0},
        )

    # Permutation-invariant canonical ordering in O(nnz + N log N)
    d_in_orig = np.asarray(A_orig.sum(axis=1)).ravel()
    d_out_orig = np.asarray(A_orig.sum(axis=0)).ravel()
    if n <= 1200:
        A_csc = A_orig.tocsc()
        sigs = []
        for i in range(n):
            r_vals = np.sort(A_orig.data[A_orig.indptr[i] : A_orig.indptr[i + 1]])
            c_vals = np.sort(A_csc.data[A_csc.indptr[i] : A_csc.indptr[i + 1]])
            sigs.append(hashlib.sha256(r_vals.tobytes() + b"|" + c_vals.tobytes()).digest())
        canon = np.array(sorted(range(n), key=lambda i: sigs[i]), dtype=np.int64)
    else:
        m2_in = np.asarray(A_orig.multiply(A_orig).sum(axis=1)).ravel()
        m2_out = np.asarray(A_orig.multiply(A_orig).sum(axis=0)).ravel()
        canon = np.lexsort((m2_out, m2_in, d_out_orig, d_in_orig)).astype(np.int64)

    # Permute sparse matrix cleanly in O(nnz) via inverse permutation map
    inv_canon = np.empty(n, dtype=np.int64)
    inv_canon[canon] = np.arange(n, dtype=np.int64)
    A_coo = A_orig.tocoo()
    A = sparse.csr_matrix(
        (A_coo.data, (inv_canon[A_coo.row], inv_canon[A_coo.col])),
        shape=(n, n),
        dtype=np.float64,
    )
    A.sum_duplicates()
    A.sort_indices()
    del A_coo

    d_in = np.asarray(A.sum(axis=1)).ravel()
    d_out = np.asarray(A.sum(axis=0)).ravel()
    tot = max(float(d_in.sum()), 1e-15)
    A_T = A.T.tocsr()
    A_plus = (A + A_T).tocsr()
    A_plus.setdiag(0.0)
    A_plus.eliminate_zeros()
    A_plus.sort_indices()

    reg_mod = 0.25 if k > 6 else 0.05
    reg_adj = 0.50 if k > 6 else 0.05
    tau_in = reg_mod * float(d_in.mean()) + 1e-12
    tau_out = reg_mod * float(d_out.mean()) + 1e-12
    inv_in = 1.0 / np.sqrt(d_in + tau_in)
    inv_out = 1.0 / np.sqrt(d_out + tau_out)

    # Spectral embedding of directed modularity operator
    if n <= 600:
        Ad = A.toarray()
        B_norm = (Ad - np.outer(d_in, d_out) / tot) * inv_in[:, None] * inv_out[None, :]
        M = 0.5 * (B_norm + B_norm.T)
        np.fill_diagonal(M, 0.0)
        vals, vecs = linalg.eigh(M, subset_by_index=(max(0, n - k), n - 1), check_finite=False)
    elif n > 2000 or k > 6:
        a_in = inv_in * d_in
        a_out = inv_out * d_out

        def matmat(V):
            Vo = inv_out[:, None] * V
            Vi = inv_in[:, None] * V
            c1 = (d_out @ Vo) / tot
            c2 = (d_in @ Vi) / tot
            t1 = inv_in[:, None] * (A @ Vo) - a_in[:, None] * c1[None, :]
            t2 = inv_out[:, None] * (A_T @ Vi) - a_out[:, None] * c2[None, :]
            return 0.5 * (t1 + t2)

        vals, vecs = _block_krylov_eigh(matmat, n=n, k=k, seed=seed)
    else:
        a_in = inv_in * d_in
        a_out = inv_out * d_out

        def matvec(v):
            vo = inv_out * v
            vi = inv_in * v
            t1 = inv_in * (A @ vo) - a_in * (float(np.dot(d_out, vo)) / tot)
            t2 = inv_out * (A_T @ vi) - a_out * (float(np.dot(d_in, vi)) / tot)
            return 0.5 * (t1 + t2)

        op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
        v0 = np.random.default_rng(seed).standard_normal(n)
        vals, vecs = _safe_eigsh(op, k=k, v0=v0, n=n)

    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    U_km1 = vecs[:, : max(k - 1, 1)]
    U_km1 = U_km1 / np.maximum(np.linalg.norm(U_km1, axis=1, keepdims=True), 1e-12)
    U_k = vecs[:, :k]
    U_k = U_k / np.maximum(np.linalg.norm(U_k, axis=1, keepdims=True), 1e-12)

    if not em_refine:
        lbl_c = _fast_kmeans(U_km1, k, n_init=20, seed=seed, max_iter=300)
        labels = np.empty(n, dtype=np.int64)
        labels[canon] = lbl_c
        emb = np.empty_like(U_km1)
        emb[canon] = U_km1
        return labels, emb, {"eigvals": vals.tolist(), "em_refine": False}

    # Standard normalized symmetric adjacency init (Qin-Rohe regularized for k > 6)
    d_sym = 0.5 * (d_in + d_out)
    inv_s = 1.0 / np.sqrt(d_sym + reg_adj * float(d_sym.mean()) + 1e-12)
    if n <= 600:
        As = 0.5 * A_plus.toarray()
        M_adj = As * inv_s[:, None] * inv_s[None, :]
        va, ve = linalg.eigh(M_adj, subset_by_index=(max(0, n - k), n - 1), check_finite=False)
    elif n > 2000 or k > 6:
        def matmat_adj(V):
            return 0.5 * inv_s[:, None] * (A_plus @ (inv_s[:, None] * V))

        va, ve = _block_krylov_eigh(matmat_adj, n=n, k=k, seed=seed + 1)
    else:
        def matvec_adj(v):
            return 0.5 * inv_s * (A_plus @ (inv_s * v))

        op_adj = LinearOperator((n, n), matvec=matvec_adj, dtype=np.float64)
        v0 = np.random.default_rng(seed + 1).standard_normal(n)
        va, ve = _safe_eigsh(op_adj, k=k, v0=v0, n=n)
    U_adj = ve[:, np.argsort(va)[::-1]]
    U_adj = U_adj / np.maximum(np.linalg.norm(U_adj, axis=1, keepdims=True), 1e-12)

    eps = 1e-12
    rng = np.random.default_rng(seed)

    a_indptr = A.indptr.astype(np.int64)
    a_indices = A.indices.astype(np.int64)
    a_data = A.data.astype(np.float64)

    ap_indptr = A_plus.indptr.astype(np.int64)
    ap_indices = A_plus.indices.astype(np.int64)
    ap_data = A_plus.data.astype(np.float64)

    def eval_ll_and_gamma(lbl):
        D_in = np.bincount(lbl, weights=d_in, minlength=k).astype(np.float64)
        D_out = np.bincount(lbl, weights=d_out, minlength=k).astype(np.float64)
        E_in = max(_eval_e_in_sparse_numba(a_indptr, a_indices, a_data, lbl), eps)
        E_out = max(tot - E_in, eps)
        N_in = max(float(np.sum(D_in * D_out)) / tot, eps)
        N_out = max(tot - N_in, eps)
        ti, to = E_in / N_in, E_out / N_out
        if ti <= to * 1.0005:
            return -1e18, 1.0, ti, to
        gamma = (ti - to) / np.log(ti / to)
        ll = E_in * np.log(ti) + E_out * np.log(to)
        return ll, gamma, ti, to

    min_sz = max(2, int(0.08 * (n / k))) if (k > 6 and n >= 20 * k) else 2
    eff_sweeps = min(max_sweeps, 10) if (n > 4000 and k > 8) else max_sweeps
    eff_outer = 3 if (n > 4000 and k > 8) else 5

    def refine(init_labels, r_idx):
        lbl = init_labels.astype(np.int64, copy=True)
        _, g0, _, _ = eval_ll_and_gamma(lbl)
        gamma = float(np.clip(g0, 1.0, 25.0)) if k > 6 else 1.0
        for outer in range(eff_outer):
            lbl = _assortative_sweeps_sparse_numba(
                ap_indptr, ap_indices, ap_data, d_in, d_out, tot, lbl, k, gamma, eff_sweeps, seed + 97 * r_idx + outer, min_sz
            )
            _, g_new, _, _ = eval_ll_and_gamma(lbl)
            g_new = float(np.clip(g_new, 1.0, 25.0)) if k > 6 else g_new
            if abs(g_new - gamma) < 1e-4:
                gamma = g_new
                break
            gamma = g_new
        ll, gamma, ti, to = eval_ll_and_gamma(lbl)
        return lbl, ll, gamma, ti, to

    km_inits = 10 if (n > 4000 or k > 8) else 20
    inits = [
        _fast_kmeans(U_km1, k, n_init=km_inits, seed=seed, max_iter=150),
        _fast_kmeans(U_k, k, n_init=km_inits, seed=seed, max_iter=150),
        _fast_kmeans(U_adj, k, n_init=km_inits, seed=seed, max_iter=150),
    ]
    if n > 10000 or (n > 4000 and k > 8):
        eff_restarts = min(n_restarts, 3)
    elif n > 1200:
        eff_restarts = min(n_restarts, 4)
    else:
        eff_restarts = n_restarts

    for r in range(max(0, eff_restarts - 3)):
        if r < 4:
            inits.append(
                _fast_kmeans(
                    U_km1 + 0.2 * rng.standard_normal(U_km1.shape), k, n_init=5, seed=seed + 100 * (r + 1), max_iter=150
                )
            )
        else:
            inits.append(rng.integers(0, k, size=n))

    best_lbl, best_ll, best_gamma, best_ti, best_to = inits[0], -np.inf, 1.0, 1.0, 1.0
    fallback_candidates = []
    for r_idx, init in enumerate(inits):
        lbl, ll, gm, ti, to = refine(init, r_idx)
        degen, mf, ent = _partition_is_degenerate(lbl, k)
        fallback_candidates.append((ent, ll, lbl, gm, ti, to))
        if (not degen) and ll > best_ll and len(np.unique(lbl)) == k:
            best_lbl, best_ll, best_gamma, best_ti, best_to = lbl, ll, gm, ti, to
        if k > 6 and r_idx < 3:
            ll_i, gm_i, ti_i, to_i = eval_ll_and_gamma(init)
            degen_i, mf_i, ent_i = _partition_is_degenerate(init, k)
            fallback_candidates.append((ent_i, ll_i, init, gm_i, ti_i, to_i))
            if (not degen_i) and ll_i > best_ll and len(np.unique(init)) == k:
                best_lbl, best_ll, best_gamma, best_ti, best_to = init, ll_i, gm_i, ti_i, to_i
    if best_ll == -np.inf and fallback_candidates:
        fallback_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        _, best_ll, best_lbl, best_gamma, best_ti, best_to = fallback_candidates[0]

    labels = np.empty(n, dtype=np.int64)
    labels[canon] = best_lbl
    emb = np.empty_like(U_km1)
    emb[canon] = U_km1
    return labels, emb, {
        "eigvals": vals.tolist(),
        "dcsbm_ll": float(best_ll),
        "dcsbm_gamma": float(best_gamma),
        "theta_in_over_out": float(best_ti / max(best_to, 1e-12)),
        "em_refine": True,
    }


def _pg_het_dcsbm(
    graph: sparse.csr_matrix | np.ndarray,
    use_dense_fast: bool,
    k: int,
    seed: int,
    backend: str,
    max_sweeps: int = 25,
    kappa_frac: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Permutation-equivariant Exact Conjugate Poisson-Gamma Heterogeneous Assortative DC-SBM."""
    n = graph.shape[0]
    if n <= 512:
        return _assortative_dcsbm_sparse(graph, k, seed=seed, max_sweeps=max_sweeps)

    if use_dense_fast:
        A_orig = np.maximum(np.asarray(graph, dtype=np.float32), np.float32(0.0))
        np.fill_diagonal(A_orig, 0.0)
        if float(A_orig.max()) <= 1e-15:
            return (
                np.zeros(n, dtype=np.int64),
                np.zeros((n, max(k - 1, 1)), dtype=np.float64),
                {"reason": "zero_graph", "coverage": 1.0},
            )
        d1 = A_orig.sum(axis=1, dtype=np.float64)
        d2 = A_orig.sum(axis=0, dtype=np.float64)
        m2 = np.sum(A_orig.astype(np.float64) ** 2, axis=1)
        canon = np.lexsort((m2, d2, d1)).astype(np.int64)
        A = np.ascontiguousarray(A_orig[np.ix_(canon, canon)], dtype=np.float32)
        d_in = A.sum(axis=1, dtype=np.float64)
        d_out = A.sum(axis=0, dtype=np.float64)
        tot = max(float(d_in.sum()), 1e-15)
        A_plus = np.ascontiguousarray(A + A.T, dtype=np.float32)
    else:
        A_orig = graph.tocsr().astype(np.float64, copy=False)
        A_orig.setdiag(0.0)
        A_orig.eliminate_zeros()
        if A_orig.nnz == 0 or float(A_orig.data.max()) <= 1e-15:
            return (
                np.zeros(n, dtype=np.int64),
                np.zeros((n, max(k - 1, 1)), dtype=np.float64),
                {"reason": "zero_graph", "coverage": 1.0},
            )
        d1 = np.asarray(A_orig.sum(axis=1)).ravel()
        d2 = np.asarray(A_orig.sum(axis=0)).ravel()
        m2_in = np.asarray(A_orig.multiply(A_orig).sum(axis=1)).ravel()
        m2_out = np.asarray(A_orig.multiply(A_orig).sum(axis=0)).ravel()
        canon = np.lexsort((m2_out, m2_in, d2, d1)).astype(np.int64)
        inv_c = np.empty(n, dtype=np.int64)
        inv_c[canon] = np.arange(n, dtype=np.int64)
        A_coo = A_orig.tocoo()
        A = sparse.csr_matrix((A_coo.data, (inv_c[A_coo.row], inv_c[A_coo.col])), shape=(n, n), dtype=np.float64)
        A.sum_duplicates()
        A.sort_indices()
        del A_coo
        d_in = np.asarray(A.sum(axis=1)).ravel()
        d_out = np.asarray(A.sum(axis=0)).ravel()
        tot = max(float(d_in.sum()), 1e-15)
        A_T = A.T.tocsr()
        A_plus = (A + A_T).tocsr()
        A_plus.setdiag(0.0)
        A_plus.eliminate_zeros()
        A_plus.sort_indices()

    reg_mod = 0.20 if k > 6 else 0.05
    reg_adj = 0.30 if k > 6 else 0.05
    inv_in = 1.0 / np.sqrt(d_in + reg_mod * float(d_in.mean()) + 1e-12)
    inv_out = 1.0 / np.sqrt(d_out + reg_mod * float(d_out.mean()) + 1e-12)
    d_sym = 0.5 * (d_in + d_out)
    inv_s = 1.0 / np.sqrt(d_sym + reg_adj * float(d_sym.mean()) + 1e-12)

    if use_dense_fast and backend == "cuda":
        import torch
        dev = torch.device("cuda")
        with torch.no_grad():
            Ag = torch.as_tensor(A, dtype=torch.float32, device=dev)
            Apg = Ag + Ag.T
            dig = torch.as_tensor(d_in, dtype=torch.float32, device=dev)
            dog = torch.as_tensor(d_out, dtype=torch.float32, device=dev)
            iig = torch.as_tensor(inv_in, dtype=torch.float32, device=dev)
            iog = torch.as_tensor(inv_out, dtype=torch.float32, device=dev)
            aig, aog = iig * dig, iog * dog
            isg = torch.as_tensor(inv_s, dtype=torch.float32, device=dev)
            itot = float(1.0 / tot)

            def mm_mod(V):
                Vg = torch.as_tensor(V, dtype=torch.float32, device=dev)
                Vo, Vi = iog[:, None] * Vg, iig[:, None] * Vg
                t1 = iig[:, None] * (Ag @ Vo) - aig[:, None] * ((dog @ Vo) * itot)[None, :]
                t2 = iog[:, None] * (Ag.T @ Vi) - aog[:, None] * ((dig @ Vi) * itot)[None, :]
                return (0.5 * (t1 + t2)).cpu().numpy().astype(np.float64)

            def mm_adj(V):
                Vg = torch.as_tensor(V, dtype=torch.float32, device=dev)
                return (0.5 * isg[:, None] * (Apg @ (isg[:, None] * Vg))).cpu().numpy().astype(np.float64)

            vm, vem = _block_krylov_eigh(mm_mod, n=n, k=k, seed=seed)
            va, vea = _block_krylov_eigh(mm_adj, n=n, k=k, seed=seed + 1)
            del Ag, Apg, dig, dog, iig, iog, aig, aog, isg
            torch.cuda.empty_cache()
    elif use_dense_fast:
        a_in, a_out = inv_in * d_in, inv_out * d_out

        def mm_mod(V):
            Vo = (inv_out[:, None] * V).astype(np.float32)
            Vi = (inv_in[:, None] * V).astype(np.float32)
            c1 = (d_out @ (inv_out[:, None] * V)) / tot
            c2 = (d_in @ (inv_in[:, None] * V)) / tot
            return 0.5 * (
                inv_in[:, None] * (A @ Vo).astype(np.float64)
                - a_in[:, None] * c1[None, :]
                + inv_out[:, None] * (A.T @ Vi).astype(np.float64)
                - a_out[:, None] * c2[None, :]
            )

        def mm_adj(V):
            return 0.5 * inv_s[:, None] * (A_plus @ (inv_s[:, None] * V).astype(np.float32)).astype(np.float64)

        vm, vem = _block_krylov_eigh(mm_mod, n=n, k=k, seed=seed)
        va, vea = _block_krylov_eigh(mm_adj, n=n, k=k, seed=seed + 1)
    else:
        a_in, a_out = inv_in * d_in, inv_out * d_out

        def mm_mod(V):
            Vo, Vi = inv_out[:, None] * V, inv_in[:, None] * V
            c1, c2 = (d_out @ Vo) / tot, (d_in @ Vi) / tot
            return 0.5 * (
                inv_in[:, None] * (A @ Vo)
                - a_in[:, None] * c1[None, :]
                + inv_out[:, None] * (A_T @ Vi)
                - a_out[:, None] * c2[None, :]
            )

        def mm_adj(V):
            return 0.5 * inv_s[:, None] * (A_plus @ (inv_s[:, None] * V))

        vm, vem = _block_krylov_eigh(mm_mod, n=n, k=k, seed=seed)
        va, vea = _block_krylov_eigh(mm_adj, n=n, k=k, seed=seed + 1)

    om = np.argsort(vm)[::-1]
    vals = vm[om]
    U_km1 = vem[:, om[: max(k - 1, 1)]]
    U_km1 /= np.maximum(np.linalg.norm(U_km1, axis=1, keepdims=True), 1e-12)
    U_k = vem[:, om[:k]]
    U_k /= np.maximum(np.linalg.norm(U_k, axis=1, keepdims=True), 1e-12)
    U_adj = vea[:, np.argsort(va)[::-1]]
    U_adj /= np.maximum(np.linalg.norm(U_adj, axis=1, keepdims=True), 1e-12)

    km_inits = 10 if (n > 4000 or k > 8) else 20
    inits = [
        _fast_kmeans(U_km1, k, n_init=km_inits, seed=seed, max_iter=150),
        _fast_kmeans(U_k, k, n_init=km_inits, seed=seed, max_iter=150),
        _fast_kmeans(U_adj, k, n_init=km_inits, seed=seed, max_iter=150),
    ]

    min_sz = max(10, int(0.05 * n / k)) if (k > 6 and n >= 20 * k) else 2
    eff_sweeps = min(max_sweeps, 15) if (n > 4000 and k > 8) else max_sweeps
    eps = 1e-12
    kap = kappa_frac * (tot / float(k * k))

    if not use_dense_fast:
        a_indptr = A.indptr.astype(np.int64)
        a_indices = A.indices.astype(np.int64)
        a_data = A.data.astype(np.float64)
        ap_indptr = A_plus.indptr.astype(np.int64)
        ap_indices = A_plus.indices.astype(np.int64)
        ap_data = A_plus.data.astype(np.float64)

    def eval_pg(lbl):
        D_in_c = np.bincount(lbl, weights=d_in, minlength=k).astype(np.float64)
        D_out_c = np.bincount(lbl, weights=d_out, minlength=k).astype(np.float64)
        E_c = _eval_ec_dense_f32_numba(A, lbl, k) if use_dense_fast else _eval_ec_sparse_numba(a_indptr, a_indices, a_data, lbl, k)
        mu_c = np.maximum((D_in_c * D_out_c) / tot, eps)
        e_in = float(E_c.sum())
        mu_in = max(float(mu_c.sum()), eps)
        ti_bar = max(e_in / mu_in, 1.0)
        e_out = max(tot - e_in, eps)
        mu_out = max(tot - mu_in, eps)
        to = e_out / mu_out
        if ti_bar <= to * 1.0005:
            return -1e18, ti_bar / max(to, eps)
        a0 = kap * ti_bar
        nc = np.maximum(E_c + a0, eps)
        dc = np.maximum(mu_c + kap, eps)
        ll = float(np.sum(nc * np.log(nc / dc)) + e_out * np.log(to) - k * a0)
        return ll, float(ti_bar / max(to, eps))

    best_lbl, best_ll, best_ratio = inits[0], -np.inf, 1.0
    cands = []
    for r_idx, init in enumerate(inits):
        if use_dense_fast:
            lbl = _pg_het_sweeps_dense_f32_numba(
                A_plus, d_in, d_out, tot, init, k, eff_sweeps, seed + 97 * r_idx, min_sz, kappa_frac
            )
        else:
            lbl = _pg_het_sweeps_sparse_numba(
                ap_indptr, ap_indices, ap_data, d_in, d_out, tot, init, k, eff_sweeps, seed + 97 * r_idx, min_sz, kappa_frac
            )
        ll, ratio = eval_pg(lbl)
        degen, _, ent = _partition_is_degenerate(lbl, k)
        cands.append((ent, ll, lbl, ratio))
        if (not degen) and ll > best_ll and len(np.unique(lbl)) == k:
            best_lbl, best_ll, best_ratio = lbl, ll, ratio
    if best_ll == -np.inf and cands:
        cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        _, best_ll, best_lbl, best_ratio = cands[0]

    labels = np.empty(n, dtype=np.int64)
    labels[canon] = best_lbl
    emb = np.empty_like(U_km1)
    emb[canon] = U_km1
    return labels, emb, {
        "eigvals": vals.tolist(),
        "dcsbm_ll": float(best_ll),
        "theta_in_over_out": float(best_ratio),
        "em_refine": True,
        "cluster_mode": "pg_het_dense" if use_dense_fast else "pg_het_sparse",
        "kappa_frac": float(kappa_frac),
        "min_sz_floor": int(min_sz),
    }


# =============================================================================
# Public API: fit / fit_predict
# =============================================================================

def fit(
    X: np.ndarray,
    k: int,
    seed: int = 0,
    *,
    device: str = "auto",
    precision: str = "auto",
    top_k: int | str | None = "auto",
    block_size: int = 1024,
    use_self_whiten: bool = True,
    use_multiscale: bool = True,
    use_heavy_tail: bool = True,
    use_sign_filter: bool = True,
    use_c0_gate: bool = True,
    allow_large_c0: bool = True,
    use_dual_timescale: bool = True,
    use_ebw_affinity: bool = True,
    use_pg_het: bool = True,
    use_assortative_em: bool = True,
    n_restarts: int = 10,
    max_sweeps: int = 25,
    return_dense: bool = False,
) -> ScalableSWDGMResult:
    """Fit Scalable SW-DGM (v4 Dual-Timescale) to neural population activity matrix X (N x T)."""
    t_start = time.perf_counter()
    timings: dict[str, float] = {}

    backend = _resolve_device(device)
    n_in, T_in = X.shape
    if precision == "auto":
        dtype = np.float32 if (n_in >= 1500 or np.asarray(X).dtype == np.float32) else np.float64
    elif precision == "float32":
        dtype = np.float32
    elif precision == "float64":
        dtype = np.float64
    else:
        raise ValueError(f"Unknown precision: {precision}")

    if backend == "cuda":
        import torch
        torch.cuda.reset_peak_memory_stats()

    # Stage 0: Standardize rows
    t0 = time.perf_counter()
    Z, active = _standardize_rows(X, dtype=dtype)
    n, T = Z.shape
    ix = np.flatnonzero(active)
    silent_count = int(n - ix.size)

    ac1_row, m4_row, madiff_row = _row_stats_numba(Z, active)
    ac1 = float(np.median(ac1_row[ix])) if ix.size > 0 else 0.0
    timings["standardize"] = time.perf_counter() - t0

    # Stage 1: Parallel Numba AR(p <= 5) self-whitening
    t0 = time.perf_counter()
    if use_self_whiten:
        whiten_p = min(5, max(2, T // 80))
        if T <= whiten_p + 5:
            whiten_p = 1
        if dtype == np.float32:
            E = _self_whiten_numba_f32(Z, active, whiten_p, 1e-3)
        else:
            E = _self_whiten_numba_f64(Z, active, whiten_p, 1e-3)
    else:
        E = Z
        whiten_p = 0
    keep_z_slow = bool(use_dual_timescale and use_self_whiten and (n > 1500) and (T >= 350) and (ac1 > 0.80))
    if not keep_z_slow and (E is not Z):
        del Z
    m_e = E.shape[1]
    timings["whiten"] = time.perf_counter() - t0

    # Canonical probe rows (permutation-invariant)
    probe_idx = _canonical_probe_indices(active, ac1_row, m4_row, madiff_row, max_probe=min(n, 2048 if n > 1500 else 1024))
    cv_probe = _canonical_probe_indices(active, ac1_row, m4_row, madiff_row, max_probe=min(n, 1024))

    # Innovation kurtosis (sampled from canonical probe)
    if probe_idx.size > 0:
        samp_k = probe_idx[:: max(1, probe_idx.size // 100)]
        kurt = float(np.median([stats.kurtosis(E[i].astype(np.float64)) for i in samp_k]))
    else:
        kurt = 0.0

    # Stage 2: Multi-scale causal conditional dynamics on E (exact factorization, zero-GEMM SE)
    t0 = time.perf_counter()
    if use_multiscale and m_e >= 350 and n <= 1500:
        taus = (0.0, 2.5)
        trim = 8
        F_lin = _exp_filter_bank(E, taus)
        D_lin = np.vstack([f[:, trim:] for f in F_lin])
        del F_lin
    else:
        taus = (0.0,)
        trim = 2
        D_lin = E[:, trim - 1 : -1]
    Y_lin = E[:, trim:]
    exact_se = (min(D_lin.shape) <= 1500) and (dtype == np.float64)
    lin_model = _RidgeBlockModel(D_lin, Y_lin, cv_probe, backend, dtype, exact_se=exact_se, n_lags=len(taus))
    del D_lin
    timings["ridge_factor"] = time.perf_counter() - t0

    # Optional Stage 3: Heavy-tail spike-event causal predictors (N <= 1500 parity)
    t0 = time.perf_counter()
    used_heavy_tail = False
    sp_model: _RidgeBlockModel | None = None
    sp_n_feats = 0
    if use_heavy_tail and kurt > 4.0 and m_e >= 350 and n <= 1500:
        E_pos = np.maximum(E - dtype(2.0), dtype(0.0))
        E_neg = np.maximum(-E - dtype(2.0), dtype(0.0))
        feats = []
        if float(np.mean(np.sum(E_pos[ix] > 0, axis=1) >= 5)) > 0.85:
            ep = E_pos - E_pos.mean(axis=1, keepdims=True)
            ps = np.sqrt(np.mean(ep * ep, axis=1, keepdims=True, dtype=np.float64)).astype(dtype)
            ep = np.where(ps > 1e-10, ep / np.where(ps > 1e-10, ps, dtype(1.0)), dtype(0.0))
            feats.append(_exp_filter_bank(ep, (3.0,))[0][:, trim:])
        if float(np.mean(np.sum(E_neg[ix] > 0, axis=1) >= 5)) > 0.85:
            en = E_neg - E_neg.mean(axis=1, keepdims=True)
            ns = np.sqrt(np.mean(en * en, axis=1, keepdims=True, dtype=np.float64)).astype(dtype)
            en = np.where(ns > 1e-10, en / np.where(ns > 1e-10, ns, dtype(1.0)), dtype(0.0))
            feats.append(_exp_filter_bank(en, (3.0,))[0][:, trim:])
        if feats:
            used_heavy_tail = True
            sp_n_feats = len(feats)
            D_sp = np.vstack(feats)
            sp_model = _RidgeBlockModel(D_sp, Y_lin, cv_probe, backend, dtype, exact_se=exact_se, n_lags=sp_n_feats)
            del D_sp
    timings["heavy_tail_factor"] = time.perf_counter() - t0

    # Pass 1: Calibrate primary & heavy-tail channels on canonical probe block
    t0 = time.perf_counter()
    channel_specs: list[tuple[str, int, _ChannelCal]] = []

    Z_lin_probe = lin_model.predict_z_block(probe_idx)
    Z_lin_probe_np = Z_lin_probe.cpu().numpy() if backend == "cuda" else Z_lin_probe
    Z_lin_probe_np = Z_lin_probe_np.reshape(len(probe_idx), len(taus), n)
    for l in range(len(taus)):
        cal = _calibrate_channel_from_probe(Z_lin_probe_np[:, l, :], probe_idx, active, use_sign_filter)
        channel_specs.append(("lin", l, cal))
    del Z_lin_probe, Z_lin_probe_np

    if sp_model is not None:
        Z_sp_probe = sp_model.predict_z_block(probe_idx)
        Z_sp_probe_np = Z_sp_probe.cpu().numpy() if backend == "cuda" else Z_sp_probe
        Z_sp_probe_np = Z_sp_probe_np.reshape(len(probe_idx), sp_n_feats, n)
        for l in range(sp_n_feats):
            cal = _calibrate_channel_from_probe(Z_sp_probe_np[:, l, :], probe_idx, active, use_sign_filter)
            channel_specs.append(("sp", l, cal))
        del Z_sp_probe, Z_sp_probe_np

    # Low-VRAM single-channel offloading for large N >= 10,000 on CUDA (keeps 30k x 30k <= 17 GB!)
    seq_cuda_low_vram = (backend == "cuda" and n >= 10000)
    if seq_cuda_low_vram:
        lin_model.offload_to_cpu()

    # Optional Stage 2b (large N > 1500): Sequential multi-scale tau=2.5 causal conditional ridge on E
    used_large_ms = False
    s_ms = 0.0
    ms_model: _RidgeBlockModel | None = None
    if use_multiscale and n > 1500 and m_e >= 350 and (not used_heavy_tail):
        t_ms = time.perf_counter()
        F_25 = _exp_filter_bank(E, (2.5,))[0]
        trim_ms = 8
        ms_cand = _RidgeBlockModel(F_25[:, trim_ms:], E[:, trim_ms:], cv_probe, backend, dtype, exact_se=False, n_lags=1)
        del F_25
        Z_ms_probe = ms_cand.predict_z_block(probe_idx)
        Z_ms_probe_np = Z_ms_probe.cpu().numpy() if backend == "cuda" else Z_ms_probe
        cal_ms = _calibrate_channel_from_probe(Z_ms_probe_np, probe_idx, active, use_sign_filter)
        del Z_ms_probe, Z_ms_probe_np
        s_ms = cal_ms.sig98
        if s_ms > 0.05:
            used_large_ms = True
            ms_model = ms_cand
            channel_specs.append(("ms", 0, cal_ms))
            if seq_cuda_low_vram:
                ms_model.offload_to_cpu()
        else:
            ms_cand.release()
        timings["multiscale_large_factor"] = time.perf_counter() - t_ms

    causal_s = max(c[2].sig98 for c in channel_specs)

    # Optional Stage 4: Regularized lag-0 innovation correlation channel
    t_c0 = time.perf_counter()
    c0_model: _C0BlockModel | _PartialC0BlockModel | None = None
    used_c0 = False
    s_c0 = 0.0
    c0_eligible = use_c0_gate and (not used_heavy_tail) and ac1 > 0.12 and (allow_large_c0 or n <= 1500)
    if c0_eligible:
        if n > 1500:
            c0_cand = _PartialC0BlockModel(E, active, backend, dtype, pen=max(lin_model.pen, 0.5))
        else:
            c0_cand = _C0BlockModel(E, active, backend, dtype)
        if c0_cand.valid:
            Z_c0_probe = c0_cand.predict_z_block(probe_idx)
            Z_c0_probe_np = Z_c0_probe.cpu().numpy() if backend == "cuda" else Z_c0_probe
            cal_c0 = _calibrate_channel_from_probe(Z_c0_probe_np, probe_idx, active, use_sign_filter)
            del Z_c0_probe, Z_c0_probe_np
            s_c0 = cal_c0.sig98
            if s_c0 > 0.05 and s_c0 > 0.50 * causal_s:
                used_c0 = True
                c0_model = c0_cand
                channel_specs.append(("c0", 0, cal_c0))
                if seq_cuda_low_vram and hasattr(c0_model, "offload_to_cpu"):
                    c0_model.offload_to_cpu()
            else:
                c0_cand.release()
    timings["c0_prep"] = time.perf_counter() - t_c0

    # Optional Stage 4b (v4 Dual-Timescale): Slow-envelope causal conditional ridge on Z (ac1 > 0.80, N > 1500)
    linz_model: _RidgeBlockModel | None = None
    ms4z_model: _RidgeBlockModel | None = None
    used_linz = False
    used_ms4z = False
    if keep_z_slow and (not used_heavy_tail):
        t_sz = time.perf_counter()
        lz_cand = _RidgeBlockModel(Z[:, 1:-1], Z[:, 2:], cv_probe, backend, dtype, exact_se=False, n_lags=1)
        Z_lz_probe = lz_cand.predict_z_block(probe_idx)
        cal_lz = _calibrate_channel_from_probe(
            Z_lz_probe.cpu().numpy() if backend == "cuda" else Z_lz_probe, probe_idx, active, use_sign_filter
        )
        del Z_lz_probe
        if cal_lz.sig98 > 0.05:
            used_linz = True
            linz_model = lz_cand
            channel_specs.append(("linZ", 0, cal_lz))
            if seq_cuda_low_vram:
                linz_model.offload_to_cpu()
        else:
            lz_cand.release()

        F4_Z = _exp_filter_bank(Z, (4.0,))[0]
        m4_cand = _RidgeBlockModel(F4_Z[:, 12:], Z[:, 12:], cv_probe, backend, dtype, exact_se=False, n_lags=1)
        del F4_Z
        Z_m4_probe = m4_cand.predict_z_block(probe_idx)
        cal_m4 = _calibrate_channel_from_probe(
            Z_m4_probe.cpu().numpy() if backend == "cuda" else Z_m4_probe, probe_idx, active, use_sign_filter
        )
        del Z_m4_probe
        if cal_m4.sig98 > 0.05:
            used_ms4z = True
            ms4z_model = m4_cand
            channel_specs.append(("ms4Z", 0, cal_m4))
            if seq_cuda_low_vram:
                ms4z_model.offload_to_cpu()
        else:
            m4_cand.release()
        del Z
        timings["slow_envelope_factor"] = time.perf_counter() - t_sz

    # Excess-SNR squared fusion weights & bounded affinity map parameters
    ws = np.array([max(c[2].sig98, 0.01) ** 2 for c in channel_specs], dtype=np.float64)
    ws /= ws.sum()
    zk_fused = float(sum(w * c[2].zkurt for w, c in zip(ws, channel_specs)))
    tau_g = 1.5 * float(np.tanh(max(zk_fused - 1.5, 0.0) / 5.0))
    width_g = 3.5 - 1.0 * (tau_g / 1.5)
    ebw_active = bool(use_ebw_affinity and (n > 1500))
    c_ebw = width_g * (6.0 / 3.5)
    c_ebw_sq = float(c_ebw * c_ebw)
    timings["calibrate_probe"] = time.perf_counter() - t0

    if top_k == "auto":
        if n <= 512 or (n <= 8500 and tau_g < 0.2):
            eff_top_k = None
        else:
            eff_top_k = min(n - 1, 384)
    elif top_k is None:
        eff_top_k = None
    else:
        eff_top_k = min(n - 1, int(top_k))

    use_dense_fast = (eff_top_k is None) and (512 < n <= 8500) and (tau_g < 0.2)

    # Pass 2: Block-streaming fusion + bounded affinity -> Dense float32 OR Sparse CSR
    t0 = time.perf_counter()
    A_dense_buf = np.zeros((n, n), dtype=np.float32) if use_dense_fast else None
    indptr = np.zeros(n + 1, dtype=np.int64)
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []

    if backend == "cuda":
        import torch
        dev = torch.device("cuda")
        active_gpu = torch.as_tensor(active.astype(np.float32), device=dev)
        cal_gpu_weights = []
        for _, _, cal in channel_specs:
            wp_g = torch.as_tensor(cal.w_pos.astype(np.float32), device=dev) if cal.w_pos is not None else None
            wn_g = torch.as_tensor(cal.w_neg.astype(np.float32), device=dev) if cal.w_neg is not None else None
            cal_gpu_weights.append((wp_g, wn_g))

    if seq_cuda_low_vram and len(channel_specs) > 1:
        # Low-VRAM single-channel streaming at N >= 10,000: at most ONE factorized model on GPU at once!
        import torch
        z_sq_cpu = np.zeros((n, n), dtype=np.float32)
        stream_order = [("c0", c0_model), ("ms", ms_model), ("linZ", linz_model), ("ms4Z", ms4z_model), ("lin", lin_model)]
        for skind, smodel in stream_order:
            matching = [(ci, lag_i, cal) for ci, (knd, lag_i, cal) in enumerate(channel_specs) if knd == skind]
            if not matching or smodel is None:
                continue
            if hasattr(smodel, "reload_to_cuda"):
                smodel.reload_to_cuda()
            with torch.no_grad():
                for i0 in range(0, n, block_size):
                    i1 = min(n, i0 + block_size)
                    row_idx = np.arange(i0, i1, dtype=np.int64)
                    b = len(row_idx)
                    Z_b = smodel.predict_z_block(row_idx)
                    if skind == "lin":
                        Z_b = Z_b.reshape(b, len(taus), n)
                    acc_b = torch.zeros((b, n), dtype=torch.float32, device=dev)
                    for ci, lag_i, cal in matching:
                        w = float(ws[ci])
                        wp_g, wn_g = cal_gpu_weights[ci]
                        raw = Z_b[:, lag_i, :] if skind == "lin" else Z_b
                        z_eff = _apply_cal_block_cuda(raw, row_idx, cal, active_gpu, wp_g, wn_g)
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
                if ebw_active:
                    u2_b = u_b * u_b
                    A_b = u2_b / (u2_b + c_ebw_sq)
                else:
                    A_b = torch.tanh(u_b / width_g)
                r_ar = torch.arange(b, device=dev)
                c_ar = torch.as_tensor(row_idx, dtype=torch.long, device=dev)
                A_b[r_ar, c_ar] = 0.0
                if eff_top_k is not None and eff_top_k < n - 1:
                    top_vals, top_cols = torch.topk(A_b, k=eff_top_k, dim=1, largest=True, sorted=False)
                    tv_np = top_vals.cpu().numpy()
                    tc_np = top_cols.cpu().numpy().astype(np.int32)
                    for r_i in range(b):
                        keep = tv_np[r_i] > 1e-6
                        c_keep = tc_np[r_i, keep]
                        v_keep = tv_np[r_i, keep].astype(np.float32, copy=False)
                        col_chunks.append(c_keep)
                        val_chunks.append(v_keep)
                        indptr[i0 + r_i + 1] = indptr[i0 + r_i] + c_keep.size
                else:
                    A_np = A_b.cpu().numpy()
                    for r_i in range(b):
                        cols = np.flatnonzero(A_np[r_i] > 1e-6).astype(np.int32)
                        vals = A_np[r_i, cols].astype(np.float32, copy=False)
                        col_chunks.append(cols)
                        val_chunks.append(vals)
                        indptr[i0 + r_i + 1] = indptr[i0 + r_i] + cols.size
                del z_sq_g, u_b, A_b
        del z_sq_cpu
    else:
        if seq_cuda_low_vram:
            lin_model.reload_to_cuda()
        model_map = {"lin": lin_model, "sp": sp_model, "ms": ms_model, "c0": c0_model, "linZ": linz_model, "ms4Z": ms4z_model}
        for i0 in range(0, n, block_size):
            i1 = min(n, i0 + block_size)
            row_idx = np.arange(i0, i1, dtype=np.int64)
            b = len(row_idx)

            if backend == "cuda":
                import torch
                with torch.no_grad():
                    z_sq = torch.zeros((b, n), dtype=torch.float32, device=dev)
                    cache_blk: dict[str, Any] = {}
                    for ch_idx, (kind, lag_idx, cal) in enumerate(channel_specs):
                        w = float(ws[ch_idx])
                        wp_g, wn_g = cal_gpu_weights[ch_idx]
                        if kind not in cache_blk:
                            zb = model_map[kind].predict_z_block(row_idx)
                            if kind == "lin":
                                zb = zb.reshape(b, len(taus), n)
                            elif kind == "sp":
                                zb = zb.reshape(b, sp_n_feats, n)
                            cache_blk[kind] = zb
                        raw = cache_blk[kind][:, lag_idx, :] if kind in ("lin", "sp") else cache_blk[kind]
                        z_eff = _apply_cal_block_cuda(raw, row_idx, cal, active_gpu, wp_g, wn_g)
                        z_sq.add_(z_eff * z_eff, alpha=w)
                    cache_blk.clear()
                    u_b = torch.clamp(torch.sqrt(z_sq) - tau_g, min=0.0)
                    if ebw_active:
                        u2_b = u_b * u_b
                        A_b = u2_b / (u2_b + c_ebw_sq)
                    else:
                        A_b = torch.tanh(u_b / width_g)
                    r_ar = torch.arange(b, device=A_b.device)
                    c_ar = torch.as_tensor(row_idx, dtype=torch.long, device=A_b.device)
                    A_b[r_ar, c_ar] = 0.0

                    if use_dense_fast:
                        A_dense_buf[i0:i1] = A_b.cpu().numpy()
                    elif eff_top_k is not None and eff_top_k < n - 1:
                        top_vals, top_cols = torch.topk(A_b, k=eff_top_k, dim=1, largest=True, sorted=False)
                        tv_np = top_vals.cpu().numpy()
                        tc_np = top_cols.cpu().numpy().astype(np.int32)
                        for r_i in range(b):
                            keep = tv_np[r_i] > 1e-6
                            c_keep = tc_np[r_i, keep]
                            v_keep = tv_np[r_i, keep].astype(np.float32, copy=False)
                            col_chunks.append(c_keep)
                            val_chunks.append(v_keep)
                            indptr[i0 + r_i + 1] = indptr[i0 + r_i] + c_keep.size
                    else:
                        A_np = A_b.cpu().numpy()
                        for r_i in range(b):
                            cols = np.flatnonzero(A_np[r_i] > 1e-6).astype(np.int32)
                            vals = A_np[r_i, cols].astype(np.float32, copy=False)
                            col_chunks.append(cols)
                            val_chunks.append(vals)
                            indptr[i0 + r_i + 1] = indptr[i0 + r_i] + cols.size
                    del z_sq, u_b, A_b
            else:
                z_sq = np.zeros((b, n), dtype=np.float32)
                cache_blk = {}
                for ch_idx, (kind, lag_idx, cal) in enumerate(channel_specs):
                    w = np.float32(ws[ch_idx])
                    if kind not in cache_blk:
                        zb = model_map[kind].predict_z_block(row_idx)
                        if kind == "lin":
                            zb = zb.reshape(b, len(taus), n)
                        elif kind == "sp":
                            zb = zb.reshape(b, sp_n_feats, n)
                        cache_blk[kind] = zb
                    raw = cache_blk[kind][:, lag_idx, :] if kind in ("lin", "sp") else cache_blk[kind]
                    z_eff = _apply_cal_block_cpu(raw, row_idx, cal)
                    z_sq += w * (z_eff * z_eff)
                u_b = np.maximum(np.sqrt(z_sq) - np.float32(tau_g), np.float32(0.0))
                if ebw_active:
                    u2_b = u_b * u_b
                    A_b = u2_b / (u2_b + np.float32(c_ebw_sq))
                else:
                    A_b = np.tanh(u_b / np.float32(width_g))
                for r_i, gi in enumerate(row_idx):
                    A_b[r_i, gi] = 0.0

                if use_dense_fast:
                    A_dense_buf[i0:i1] = A_b
                elif eff_top_k is not None and eff_top_k < n - 1:
                    part_idx = np.argpartition(A_b, n - eff_top_k, axis=1)[:, n - eff_top_k :]
                    row_ar = np.arange(b)[:, None]
                    part_vals = A_b[row_ar, part_idx]
                    for r_i in range(b):
                        keep = part_vals[r_i] > 1e-6
                        c_keep = part_idx[r_i, keep].astype(np.int32)
                        v_keep = part_vals[r_i, keep].astype(np.float32, copy=False)
                        col_chunks.append(c_keep)
                        val_chunks.append(v_keep)
                        indptr[i0 + r_i + 1] = indptr[i0 + r_i] + c_keep.size
                else:
                    for r_i in range(b):
                        cols = np.flatnonzero(A_b[r_i] > 1e-6).astype(np.int32)
                        vals = A_b[r_i, cols].astype(np.float32, copy=False)
                        col_chunks.append(cols)
                        val_chunks.append(vals)
                        indptr[i0 + r_i + 1] = indptr[i0 + r_i] + cols.size

    # Release GPU memory before Stage 7
    peak_vram_mb = 0.0
    if backend == "cuda":
        import torch
        peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    for smodel in (lin_model, sp_model, ms_model, c0_model, linz_model, ms4z_model):
        if smodel is not None:
            smodel.release()

    use_pg_het_active = bool(use_pg_het and use_assortative_em and (n > 1500))
    if use_dense_fast:
        timings["stream_affinity"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        if use_pg_het_active:
            labels, emb, cl_info = _pg_het_dcsbm(
                A_dense_buf,
                True,
                k,
                seed=int(seed),
                backend=backend,
                max_sweeps=max_sweeps,
                kappa_frac=0.10,
            )
        else:
            labels, emb, cl_info = _assortative_dcsbm_dense_fast(
                A_dense_buf,
                k,
                seed=int(seed),
                backend=backend,
                n_restarts=n_restarts,
                max_sweeps=max_sweeps,
                em_refine=use_assortative_em,
            )
        timings["cluster_dcsbm"] = time.perf_counter() - t0
        nnz_count = int(n * (n - 1))
        aff_out: sparse.csr_matrix | np.ndarray = A_dense_buf
    else:
        all_cols = np.concatenate(col_chunks) if col_chunks else np.empty(0, dtype=np.int32)
        all_vals = np.concatenate(val_chunks) if val_chunks else np.empty(0, dtype=np.float32)
        A_dir = sparse.csr_matrix((all_vals, all_cols, indptr), shape=(n, n), dtype=np.float32)
        A_dir.sort_indices()
        timings["stream_affinity"] = time.perf_counter() - t0

        # Stage 7: Sparse O(nnz) Assortative Directed DC-SBM (PG-Het for N > 1500, Hom for N <= 1500)
        t0 = time.perf_counter()
        if use_pg_het_active:
            labels, emb, cl_info = _pg_het_dcsbm(
                A_dir,
                False,
                k,
                seed=int(seed),
                backend=backend,
                max_sweeps=max_sweeps,
                kappa_frac=0.10,
            )
        else:
            labels, emb, cl_info = _assortative_dcsbm_sparse(
                A_dir,
                k,
                seed=int(seed),
                n_restarts=n_restarts,
                max_sweeps=max_sweeps,
                em_refine=use_assortative_em,
            )
        timings["cluster_dcsbm"] = time.perf_counter() - t0
        nnz_count = int(A_dir.nnz)
        aff_out = A_dir.toarray() if (return_dense and n <= 2000) else A_dir

    if backend == "cuda":
        import torch
        peak_vram_mb = max(peak_vram_mb, float(torch.cuda.max_memory_allocated() / (1024 * 1024)))
    total_sec = time.perf_counter() - t_start

    diagnostics = {
        "n_neurons": int(n),
        "n_time": int(T),
        "backend": backend,
        "precision": str(dtype.__name__),
        "affinity_map": "ebw_hill2_c6.0" if ebw_active else "tanh1_parity",
        "top_k_used": eff_top_k,
        "nnz": nnz_count,
        "density": float(nnz_count) / max(float(n) * float(n - 1), 1.0),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "silent_neurons": silent_count,
        "coverage": 1.0,
        "raw_ac1": ac1,
        "whiten_order": int(whiten_p),
        "alpha_lin": float(lin_model.alpha),
        "innovation_kurtosis": kurt,
        "used_heavy_tail": used_heavy_tail,
        "used_large_multiscale": used_large_ms,
        "s_large_multiscale": float(s_ms),
        "used_c0": used_c0,
        "c0_mode": "partial_woodbury" if (used_c0 and n > 1500) else ("marginal_detrend" if used_c0 else "none"),
        "s_c0": float(s_c0),
        "used_dual_timescale": bool(used_linz or used_ms4z),
        "channels_used": [c[0] for c in channel_specs],
        "channel_signals": [float(c[2].sig98) for c in channel_specs],
        "channel_weights": [float(w) for w in ws],
        "fused_z_kurtosis": zk_fused,
        "tau_graph": tau_g,
        "c_ebw": float(c_ebw),
        "runtime_seconds": total_sec,
        "stage_timings": {k_t: round(v_t, 3) for k_t, v_t in timings.items()},
        "accesses_ground_truth": False,
        **cl_info,
    }
    return ScalableSWDGMResult(labels=labels, affinity=aff_out, embedding=emb, diagnostics=diagnostics)


def fit_predict(X: np.ndarray, k: int, seed: int = 0, **kwargs: Any) -> np.ndarray:
    return fit(X, k, seed, **kwargs).labels

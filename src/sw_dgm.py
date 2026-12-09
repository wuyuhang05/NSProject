"""SW-DGM: Self-Whitened Directed Graphical Modularity (Assortative DC-SBM)
for Cross-Model Neural Functional Module Identification.

Strict unsupervised interface:
  fit(X, k, seed=0, ...) -> SWDGMResult(labels, affinity, embedding, diagnostics)

Inputs: ONLY activity matrix X (neurons x time), cluster count k, random seed,
and numerical parameters. Never accesses connectivity W, true labels, module sizes,
cell types, or simulator metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Any

import numpy as np
from numba import njit
from scipy import linalg, stats
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans


@dataclass
class SWDGMResult:
    labels: np.ndarray
    affinity: np.ndarray
    embedding: np.ndarray
    diagnostics: dict[str, Any]


@njit(cache=True)
def _exp_filter_numba(S: np.ndarray, tau: float) -> np.ndarray:
    n, t = S.shape
    F = np.zeros((n, t), dtype=np.float64)
    if tau <= 0.0:
        for i in range(n):
            for j in range(1, t):
                F[i, j] = S[i, j - 1]
    else:
        dec = np.exp(-1.0 / tau)
        for i in range(n):
            acc = 0.0
            for j in range(1, t):
                acc = dec * acc + S[i, j - 1]
                F[i, j] = acc
    return F


@njit(cache=True)
def _assortative_sweeps_numba(
    A_plus: np.ndarray,
    d_in: np.ndarray,
    d_out: np.ndarray,
    tot: float,
    labels: np.ndarray,
    k: int,
    gamma: float,
    max_sweeps: int,
    seed: int,
) -> np.ndarray:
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
            W_blk[i, lbl[j]] += A_plus[i, j]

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
            if counts[a] <= 2:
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
                for r in range(n):
                    v = A_plus[r, i]
                    W_blk[r, a] -= v
                    W_blk[r, best_b] += v
                moved += 1
        if moved == 0:
            break
    return lbl


def _standardize_rows(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(X, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 5:
        raise ValueError("X must be 2D (neurons x time) with shape >= (5, 5)")
    if not np.all(np.isfinite(x)):
        raise ValueError("X contains non-finite values")
    xc = x - x.mean(axis=1, keepdims=True)
    sd = xc.std(axis=1, keepdims=True)
    active = sd[:, 0] > 1e-10
    z = np.zeros_like(xc)
    z[active] = xc[active] / sd[active]
    return z, active


def _self_whiten(Z: np.ndarray, active: np.ndarray, lam: float = 1e-3) -> tuple[np.ndarray, int]:
    """Per-neuron AR(p) self-whitening: separates self-history from cross-neuron coupling."""
    n, t = Z.shape
    p = min(5, max(2, t // 80))
    if t <= p + 5:
        p = 1
    E = np.zeros((n, t - p), dtype=np.float64)
    m = t - p
    for i in np.flatnonzero(active):
        D = np.vstack([Z[i, p - 1 - l : t - 1 - l] for l in range(p)])
        y = Z[i, p:]
        gram = (D @ D.T) / m
        gram.flat[:: p + 1] += lam
        coef = linalg.solve(gram, (D @ y) / m, assume_a="pos")
        res = y - coef @ D
        rsd = res.std()
        if rsd > 1e-10:
            E[i] = res / rsd
    return E, p


def _exp_filter_bank(S: np.ndarray, taus: tuple[float, ...]) -> list[np.ndarray]:
    out = []
    for tau in taus:
        F = _exp_filter_numba(S, float(tau))
        F -= F.mean(axis=1, keepdims=True)
        sd = F.std(axis=1, keepdims=True)
        F = np.where(sd > 1e-10, F / np.where(sd > 1e-10, sd, 1.0), 0.0)
        out.append(F)
    return out


def _ridge_cv_with_se(
    D: np.ndarray,
    Y: np.ndarray,
    alphas: tuple[float, ...] = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
    fast_large_n: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Blocked temporal CV ridge alpha selection + exact ridge Wald standard errors SE(B).

    For very large N (e.g., N >= 1500), uses Cholesky path without full eigendecomposition
    and uses fast diagonal residual-variance scaling for SE(B) to keep runtime in seconds.
    """
    f, m = D.shape
    n = Y.shape[0]
    gap = min(20, max(2, m // 20))
    cut = int(0.7 * m)
    val_start = cut + gap

    if cut < 10 or val_start >= m - 5:
        best_alpha = 3.0
    elif fast_large_n or min(f, m) > 1500:
        # Fast blocked CV on a compact alpha grid using Cholesky solves
        D_tr, Y_tr = D[:, :cut], Y[:, :cut]
        D_va, Y_va = D[:, val_start:], Y[:, val_start:]
        dm = D_tr.mean(axis=1, keepdims=True)
        ym = Y_tr.mean(axis=1, keepdims=True)
        dtr, ytr = D_tr - dm, Y_tr - ym
        dva, yva = D_va - dm, Y_va - ym
        m_tr = dtr.shape[1]
        scale_tr = max(float(np.mean(dtr * dtr)), 1e-15)
        dual = f > m_tr
        base_gram = ((dtr.T @ dtr) if dual else (dtr @ dtr.T)) / m_tr
        cross_tr = ytr.T if dual else (dtr @ ytr.T) / m_tr
        k_va = ((dtr.T @ dva) / m_tr) if dual else None
        best_mse, best_alpha = np.inf, 1.0
        for a in (0.1, 0.3, 1.0, 3.0, 10.0):
            G = base_gram.copy()
            G.flat[:: G.shape[0] + 1] += a * scale_tr
            sol = linalg.cho_solve(linalg.cho_factor(G, lower=True, check_finite=False), cross_tr, check_finite=False)
            pred = (sol.T @ k_va) if dual else (sol.T @ dva)
            mse = float(np.mean((yva - pred) ** 2))
            if mse < best_mse:
                best_mse, best_alpha = mse, a
    else:
        D_tr, Y_tr = D[:, :cut], Y[:, :cut]
        D_va, Y_va = D[:, val_start:], Y[:, val_start:]
        dm = D_tr.mean(axis=1, keepdims=True)
        ym = Y_tr.mean(axis=1, keepdims=True)
        dtr, ytr = D_tr - dm, Y_tr - ym
        dva, yva = D_va - dm, Y_va - ym
        m_tr = dtr.shape[1]
        scale_tr = max(float(np.mean(dtr * dtr)), 1e-15)
        if f <= m_tr:
            S = (dtr @ dtr.T) / m_tr
            s, V = linalg.eigh(S, check_finite=False)
            s = np.maximum(s, 0.0)
            VtC = V.T @ ((dtr @ ytr.T) / m_tr)
            VtDva = V.T @ dva
            best_mse, best_alpha = np.inf, alphas[0]
            for a in alphas:
                g = 1.0 / (s + a * scale_tr)
                pred = (VtC * g[:, None]).T @ VtDva
                mse = float(np.mean((yva - pred) ** 2))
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
                mse = float(np.mean((yva - pred) ** 2))
                if mse < best_mse:
                    best_mse, best_alpha = mse, a

    dc = D - D.mean(axis=1, keepdims=True)
    yc = Y - Y.mean(axis=1, keepdims=True)
    scale = max(float(np.mean(dc * dc)), 1e-15)
    pen = best_alpha * scale

    if fast_large_n or min(f, m) > 1500:
        dual = f > m
        gram = ((dc.T @ dc) if dual else (dc @ dc.T)) / m
        gram.flat[:: gram.shape[0] + 1] += pen
        cross = yc.T if dual else (dc @ yc.T) / m
        sol = linalg.cho_solve(linalg.cho_factor(gram, lower=True, check_finite=False), cross, check_finite=False)
        B = (sol.T @ dc.T) / m if dual else sol.T
        res = yc - B @ dc
        sigma = np.sqrt(np.maximum(np.mean(res * res, axis=1), 1e-15))
        f_sd = np.sqrt(np.maximum(np.mean(dc * dc, axis=1), 1e-15))
        SE = np.outer(sigma, 1.0 / f_sd) / np.sqrt(m)
        return B, SE, float(best_alpha)

    if f <= m:
        S = (dc @ dc.T) / m
        G = S.copy()
        G.flat[:: f + 1] += pen
        cf = linalg.cho_factor(G, lower=True, check_finite=False)
        B = linalg.cho_solve(cf, (dc @ yc.T) / m, check_finite=False).T
        res = yc - B @ dc
        G_inv_S = linalg.cho_solve(cf, S, check_finite=False)
        df = float(np.trace(G_inv_S))
        sigma2 = np.sum(res * res, axis=1) / max(m - df, 1.0)
        G_inv = linalg.cho_solve(cf, np.eye(f), check_finite=False)
        var_f = np.maximum(np.sum(G_inv_S * G_inv, axis=1), 1e-15) / m
        SE = np.sqrt(np.outer(np.maximum(sigma2, 1e-15), var_f))
    else:
        K = (dc.T @ dc) / m
        G = K.copy()
        G.flat[:: m + 1] += pen
        cf = linalg.cho_factor(G, lower=True, check_finite=False)
        sol = linalg.cho_solve(cf, yc.T, check_finite=False)
        B = (sol.T @ dc.T) / m
        res = yc - B @ dc
        G_inv_K = linalg.cho_solve(cf, K, check_finite=False)
        df = float(np.trace(G_inv_K))
        sigma2 = np.sum(res * res, axis=1) / max(m - df, 1.0)
        G_inv = linalg.cho_solve(cf, np.eye(m), check_finite=False)
        M = (dc @ G_inv) / m
        var_f = np.maximum(np.sum(M * M, axis=1), 1e-15)
        SE = np.sqrt(np.outer(np.maximum(sigma2, 1e-15), var_f))
    return B, SE, float(best_alpha)


def _calibrate_and_sign_filter(
    Z_signed: np.ndarray,
    active: np.ndarray,
    use_sign_filter: bool = True,
) -> tuple[np.ndarray, float, float]:
    n = Z_signed.shape[0]
    out = np.zeros((n, n), dtype=np.float64)
    ix = np.flatnonzero(active)
    if len(ix) < 5:
        return out, 0.0, 0.0
    sub = Z_signed[np.ix_(ix, ix)].copy()
    mask = ~np.eye(len(ix), dtype=bool)
    vals = sub[mask]
    # Subsample off-diagonal for fast exact quantile/MAD when N > 1000
    if vals.size > 200_000:
        stride = max(1, vals.size // 200_000)
        sample = vals[::stride]
    else:
        sample = vals
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med))) * 1.4826
    if mad < 1e-8:
        return out, 0.0, 0.0
    z = (sub - med) / mad
    np.fill_diagonal(z, 0.0)

    s_z = (sample - med) / mad
    sig98 = max(float(np.quantile(np.abs(s_z), 0.98)) - 2.326, 0.0)
    zkurt = float(stats.kurtosis(np.clip(s_z, -12.0, 12.0)))

    if use_sign_filter and len(ix) >= 80:
        pos_mass = np.sum(np.maximum(z - 2.0, 0.0), axis=0)
        neg_mass = np.sum(np.maximum(-z - 2.0, 0.0), axis=0)
        q_pos = (pos_mass + 5.0) / (pos_mass + neg_mass + 10.0)
        w_pos = np.minimum(2.0 * q_pos, 1.0)
        w_neg = np.minimum(2.0 * (1.0 - q_pos), 1.0)
        z_eff = np.where(z >= 0, z * w_pos[None, :], (-z) * w_neg[None, :])
    else:
        z_eff = np.abs(z)

    np.fill_diagonal(z_eff, 0.0)
    out[np.ix_(ix, ix)] = z_eff
    return out, sig98, zkurt


def _global_detrend_c0(E: np.ndarray, active: np.ndarray) -> np.ndarray:
    n, m = E.shape
    ix = np.flatnonzero(active)
    if len(ix) < 5:
        return np.zeros((n, n), dtype=np.float64)
    g = E[ix].mean(axis=0)
    g = g - g.mean()
    gv = float(np.dot(g, g))
    Ed = E - np.outer((E @ g) / gv, g) if gv > 1e-12 else E.copy()
    sd = Ed.std(axis=1, keepdims=True)
    Ed = np.where(sd > 1e-10, Ed / np.where(sd > 1e-10, sd, 1.0), 0.0)
    C0 = (Ed @ Ed.T) / m
    np.fill_diagonal(C0, 0.0)
    Z0 = np.arctanh(np.clip(C0, -0.999, 0.999)) * np.sqrt(max(m - 3, 1))
    np.fill_diagonal(Z0, 0.0)
    return Z0


def _eb_excess_map(Z_fused: np.ndarray, active: np.ndarray) -> np.ndarray:
    """1D-EM Empirical-Bayes Gaussian Scale Mixture posterior minus P(z=0) floor."""
    n = Z_fused.shape[0]
    ix = np.flatnonzero(active)
    if len(ix) < 5:
        return np.zeros((n, n), dtype=np.float64)
    sub = Z_fused[np.ix_(ix, ix)]
    vals = sub[~np.eye(len(ix), dtype=bool)]
    if vals.size > 200_000:
        sample = vals[:: max(1, vals.size // 200_000)]
    else:
        sample = vals
    med = max(float(np.median(sample)), 1e-8)
    scale = 0.6745 / med
    zv2 = np.minimum((sample * scale) ** 2, 100.0)
    pi1, s2 = 0.2, 4.0
    for _ in range(20):
        lbf = 0.5 * zv2 * (s2 / (1.0 + s2)) - 0.5 * np.log(1.0 + s2)
        lo = np.log(max(pi1, 1e-4) / max(1.0 - pi1, 1e-4)) + lbf
        r = 1.0 / (1.0 + np.exp(-np.clip(lo, -30.0, 30.0)))
        rs = float(np.sum(r))
        pi1 = float(np.clip(rs / len(zv2), 0.01, 0.90))
        if rs > 1.0:
            s2 = float(np.clip(float(np.sum(r * zv2) / rs) - 1.0, 0.5, 40.0))

    z = Z_fused * scale
    lbf = 0.5 * (z ** 2) * (s2 / (1.0 + s2)) - 0.5 * np.log(1.0 + s2)
    lo = np.log(pi1 / (1.0 - pi1)) + lbf
    P = 1.0 / (1.0 + np.exp(-np.clip(lo, -30.0, 30.0)))
    p0 = 1.0 / (1.0 + np.exp(-(np.log(pi1 / (1.0 - pi1)) - 0.5 * np.log(1.0 + s2))))
    P = np.maximum(P - p0, 0.0) / max(1.0 - p0, 1e-6)
    np.fill_diagonal(P, 0.0)
    return P


def _build_affinity(Z_fused: np.ndarray, active: np.ndarray, zkurt: float, graph_mode: str = "hybrid_eb") -> np.ndarray:
    """Adaptive dense-vs-sparse bounded directed edge affinity in [0, 1]."""
    if graph_mode == "th35":
        A = np.tanh(Z_fused / 3.5)
    elif graph_mode == "adapt_kurt":
        tau = 1.5 * float(np.tanh(max(zkurt - 1.5, 0.0) / 5.0))
        width = 3.5 - 1.0 * (tau / 1.5)
        A = np.tanh(np.maximum(Z_fused - tau, 0.0) / width)
    elif graph_mode == "hybrid_eb":
        # Smooth kurtosis-gated blend between:
        #   - Dense Gaussian regime (zkurt <= ~2.0, e.g. Rate): smooth tanh(Z / 3.5)
        #   - Sparse heavy-tail regime (zkurt >= ~3.5, e.g. Spiking): Empirical-Bayes excess posterior P(W!=0|Z)-P(0)
        w_sp = float(np.tanh(max(zkurt - 2.0, 0.0) / 3.0))
        A_dense = np.tanh(Z_fused / 3.5)
        if w_sp <= 1e-3:
            A = A_dense
        elif w_sp >= 0.999:
            A = _eb_excess_map(Z_fused, active)
        else:
            A_sparse = _eb_excess_map(Z_fused, active)
            A = (1.0 - w_sp) * A_dense + w_sp * A_sparse
    elif graph_mode == "eb_only":
        A = _eb_excess_map(Z_fused, active)
    elif graph_mode == "sq_raw":
        A = Z_fused ** 2
    else:
        raise ValueError(f"Unknown graph_mode: {graph_mode}")
    np.fill_diagonal(A, 0.0)
    return A


def _assortative_dcsbm(
    A_dir: np.ndarray,
    k: int,
    seed: int,
    n_restarts: int = 10,
    max_sweeps: int = 25,
    em_refine: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Permutation-equivariant Assortative Directed DC-SBM (planted-partition modularity EM).

    Canonicalizes node order by sorted row+col weight signature before seeded K-means/sweeps
    so clustering is invariant to input neuron permutation.
    """
    A_orig = np.maximum(np.asarray(A_dir, dtype=np.float64), 0.0).copy()
    np.fill_diagonal(A_orig, 0.0)
    n = A_orig.shape[0]
    if A_orig.max() <= 1e-15:
        return np.zeros(n, dtype=np.int64), np.zeros((n, max(k - 1, 1))), {"reason": "zero_graph", "coverage": 1.0}

    # Permutation-invariant canonical ordering (exact for generic continuous graphs)
    if n <= 1200:
        sigs = [
            hashlib.sha256(np.sort(A_orig[i]).tobytes() + np.sort(A_orig[:, i]).tobytes()).digest()
            for i in range(n)
        ]
        canon = np.array(sorted(range(n), key=lambda i: sigs[i]), dtype=np.int64)
    else:
        # Fast O(N log N) permutation-invariant key for large N=5000
        d1 = A_orig.sum(axis=1)
        d2 = A_orig.sum(axis=0)
        m2 = np.sum(A_orig * A_orig, axis=1)
        canon = np.lexsort((m2, d2, d1)).astype(np.int64)

    A = A_orig[np.ix_(canon, canon)]
    d_in = A.sum(axis=1)
    d_out = A.sum(axis=0)
    tot = max(float(A.sum()), 1e-15)
    A_sym = 0.5 * (A + A.T)
    A_plus = A + A.T

    # Directed modularity normalized operator
    tau_in = 0.05 * float(d_in.mean()) + 1e-12
    tau_out = 0.05 * float(d_out.mean()) + 1e-12
    inv_in = 1.0 / np.sqrt(d_in + tau_in)
    inv_out = 1.0 / np.sqrt(d_out + tau_out)

    if n <= 900:
        B_norm = (A - np.outer(d_in, d_out) / tot) * inv_in[:, None] * inv_out[None, :]
        M = 0.5 * (B_norm + B_norm.T)
        np.fill_diagonal(M, 0.0)
        vals, vecs = linalg.eigh(M, subset_by_index=(max(0, n - k), n - 1), check_finite=False)
    else:
        # Matrix-free LinearOperator for large N (avoids allocating dense N x N copies!)
        from scipy.sparse.linalg import LinearOperator
        a_in = inv_in * d_in
        a_out = inv_out * d_out
        def matvec(v):
            # 0.5 * [ inv_in * (A @ (inv_out * v) - d_in * (d_out @ (inv_out * v))/tot)
            #       + inv_out * (A.T @ (inv_in * v) - d_out * (d_in @ (inv_in * v))/tot) ]
            vo = inv_out * v
            vi = inv_in * v
            t1 = inv_in * (A @ vo) - a_in * (float(np.dot(d_out, vo)) / tot)
            t2 = inv_out * (A.T @ vi) - a_out * (float(np.dot(d_in, vi)) / tot)
            return 0.5 * (t1 + t2)
        op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
        v0 = np.random.default_rng(seed).standard_normal(n)
        vals, vecs = eigsh(op, k=k, which="LA", tol=1e-6, v0=v0)

    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    U_km1 = vecs[:, : max(k - 1, 1)]
    U_km1 = U_km1 / np.maximum(np.linalg.norm(U_km1, axis=1, keepdims=True), 1e-12)
    U_k = vecs[:, :k]
    U_k = U_k / np.maximum(np.linalg.norm(U_k, axis=1, keepdims=True), 1e-12)

    if not em_refine:
        lbl_c = KMeans(n_clusters=k, n_init=20, random_state=seed, max_iter=300).fit_predict(U_km1)
        labels = np.empty(n, dtype=np.int64)
        labels[canon] = lbl_c
        emb = np.empty_like(U_km1)
        emb[canon] = U_km1
        return labels, emb, {"eigvals": vals.tolist(), "em_refine": False}

    # Standard normalized adjacency init too
    d_sym = A_sym.sum(axis=1)
    inv_s = 1.0 / np.sqrt(d_sym + 0.05 * float(d_sym.mean()) + 1e-12)
    if n <= 900:
        M_adj = A_sym * inv_s[:, None] * inv_s[None, :]
        va, ve = linalg.eigh(M_adj, subset_by_index=(max(0, n - k), n - 1), check_finite=False)
    else:
        from scipy.sparse.linalg import LinearOperator
        def matvec_adj(v):
            return inv_s * (A_sym @ (inv_s * v))
        op_adj = LinearOperator((n, n), matvec=matvec_adj, dtype=np.float64)
        v0 = np.random.default_rng(seed + 1).standard_normal(n)
        va, ve = eigsh(op_adj, k=k, which="LA", tol=1e-6, v0=v0)
    U_adj = ve[:, np.argsort(va)[::-1]]
    U_adj = U_adj / np.maximum(np.linalg.norm(U_adj, axis=1, keepdims=True), 1e-12)

    eps = 1e-12
    rng = np.random.default_rng(seed)

    def eval_ll_and_gamma(lbl):
        D_in = np.bincount(lbl, weights=d_in, minlength=k).astype(np.float64)
        D_out = np.bincount(lbl, weights=d_out, minlength=k).astype(np.float64)
        # Fast E_in without allocating n x k dense matrix:
        E_in = 0.0
        for c in range(k):
            idx = np.flatnonzero(lbl == c)
            if idx.size > 0:
                E_in += float(A[np.ix_(idx, idx)].sum())
        E_in = max(E_in, eps)
        E_out = max(tot - E_in, eps)
        N_in = max(float(np.sum(D_in * D_out)) / tot, eps)
        N_out = max(tot - N_in, eps)
        ti, to = E_in / N_in, E_out / N_out
        if ti <= to * 1.0005:
            return -1e18, 1.0, ti, to
        gamma = (ti - to) / np.log(ti / to)
        ll = E_in * np.log(ti) + E_out * np.log(to)
        return ll, gamma, ti, to

    def refine(init_labels, r_idx):
        lbl = init_labels.astype(np.int64, copy=True)
        gamma = 1.0
        for outer in range(5):
            lbl = _assortative_sweeps_numba(
                A_plus, d_in, d_out, tot, lbl, k, gamma, max_sweeps, seed + 97 * r_idx + outer
            )
            _, g_new, _, _ = eval_ll_and_gamma(lbl)
            if abs(g_new - gamma) < 1e-4:
                gamma = g_new
                break
            gamma = g_new
        ll, gamma, ti, to = eval_ll_and_gamma(lbl)
        return lbl, ll, gamma, ti, to

    inits = [
        KMeans(n_clusters=k, n_init=20, random_state=seed, max_iter=300).fit_predict(U_km1),
        KMeans(n_clusters=k, n_init=20, random_state=seed, max_iter=300).fit_predict(U_k),
        KMeans(n_clusters=k, n_init=20, random_state=seed, max_iter=300).fit_predict(U_adj),
    ]
    eff_restarts = min(n_restarts, 4) if n > 1200 else n_restarts
    for r in range(max(0, eff_restarts - 3)):
        if r < 4:
            inits.append(
                KMeans(n_clusters=k, n_init=5, random_state=seed + 100 * (r + 1), max_iter=300).fit_predict(
                    U_km1 + 0.2 * rng.standard_normal(U_km1.shape)
                )
            )
        else:
            inits.append(rng.integers(0, k, size=n))

    best_lbl, best_ll, best_gamma, best_ti, best_to = inits[0], -np.inf, 1.0, 1.0, 1.0
    for r_idx, init in enumerate(inits):
        lbl, ll, gm, ti, to = refine(init, r_idx)
        if ll > best_ll and len(np.unique(lbl)) == k:
            best_lbl, best_ll, best_gamma, best_ti, best_to = lbl, ll, gm, ti, to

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


def fit(
    X: np.ndarray,
    k: int,
    seed: int = 0,
    *,
    graph_mode: str = "adapt_kurt",
    use_self_whiten: bool = True,
    use_multiscale: bool = True,
    use_heavy_tail: bool = True,
    use_sign_filter: bool = True,
    use_c0_gate: bool = True,
    use_assortative_em: bool = True,
    n_restarts: int = 10,
) -> SWDGMResult:
    """Fit SW-DGM to neural population activity matrix X (N x T)."""
    t0 = time.perf_counter()
    Z, active = _standardize_rows(X)
    n, T = Z.shape
    ix = np.flatnonzero(active)
    silent_count = int(n - len(ix))

    # Measure raw lag-1 autocorrelation before whitening (detects slow/low-pass observations like calcium)
    if len(ix) > 0:
        sample_ix = ix[:: max(1, len(ix) // 100)]
        ac1 = float(np.median([np.corrcoef(Z[i, :-1], Z[i, 1:])[0, 1] for i in sample_ix]))
    else:
        ac1 = 0.0

    # Stage 1: Per-neuron AR(p) self-whitening
    if use_self_whiten:
        E, whiten_p = _self_whiten(Z, active, lam=1e-3)
    else:
        E, whiten_p = Z, 0
    m_e = E.shape[1]

    # Stage 2: Multi-scale causal conditional dynamics via blocked-CV Ridge + Wald Z-scores
    # For large N (> 1500) or very short T (< 350), use single lag-1 filter (tau=0.0) to control dimensionality
    if use_multiscale and m_e >= 350 and n <= 1500:
        taus = (0.0, 2.5)
        trim = 8
    else:
        taus = (0.0,)
        trim = 2
    F_lin = _exp_filter_bank(E, taus)
    D_lin = np.vstack([f[:, trim:] for f in F_lin])
    Y_lin = E[:, trim:]
    B_lin, SE_lin, alpha_lin = _ridge_cv_with_se(D_lin, Y_lin, fast_large_n=(n > 1500))
    Z_lin = (B_lin / SE_lin).reshape(n, len(taus), n)

    channels: list[tuple[np.ndarray, float, float]] = []
    for l in range(len(taus)):
        np.fill_diagonal(Z_lin[:, l, :], 0.0)
        channels.append(_calibrate_and_sign_filter(Z_lin[:, l, :], active, use_sign_filter=use_sign_filter))

    # Stage 3: Heavy-tail spike-event causal predictors (only on leptokurtic signals like spiking voltage)
    if len(ix) > 0:
        sample_ix = ix[:: max(1, len(ix) // 100)]
        kurt = float(np.median([stats.kurtosis(E[i]) for i in sample_ix]))
    else:
        kurt = 0.0

    used_heavy_tail = False
    if use_heavy_tail and kurt > 4.0 and m_e >= 350 and n <= 1500:
        E_pos = np.maximum(E - 2.0, 0.0)
        E_neg = np.maximum(-E - 2.0, 0.0)
        feats = []
        if float(np.mean(np.sum(E_pos[ix] > 0, axis=1) >= 5)) > 0.85:
            ep = E_pos - E_pos.mean(axis=1, keepdims=True)
            ps = ep.std(axis=1, keepdims=True)
            ep = np.where(ps > 1e-10, ep / np.where(ps > 1e-10, ps, 1.0), 0.0)
            feats.append(_exp_filter_bank(ep, (3.0,))[0][:, trim:])
        if float(np.mean(np.sum(E_neg[ix] > 0, axis=1) >= 5)) > 0.85:
            en = E_neg - E_neg.mean(axis=1, keepdims=True)
            ns = en.std(axis=1, keepdims=True)
            en = np.where(ns > 1e-10, en / np.where(ns > 1e-10, ns, 1.0), 0.0)
            feats.append(_exp_filter_bank(en, (3.0,))[0][:, trim:])
        if feats:
            used_heavy_tail = True
            D_sp = np.vstack(feats)
            B_sp, SE_sp, _ = _ridge_cv_with_se(D_sp, Y_lin)
            Z_sp = (B_sp / SE_sp).reshape(n, len(feats), n)
            for l in range(len(feats)):
                np.fill_diagonal(Z_sp[:, l, :], 0.0)
                channels.append(_calibrate_and_sign_filter(Z_sp[:, l, :], active, use_sign_filter=use_sign_filter))

    # Stage 4: Global-mean-detrended lag-0 innovation correlation (gated strictly to slow-sampled
    # positively-autocorrelated low-kurtosis observations like calcium_proxy where lag-0 dominates!)
    used_c0 = False
    s_c0 = 0.0
    if use_c0_gate and kurt < 2.5 and ac1 > 0.1 and n <= 1500:
        Z_c0_raw = _global_detrend_c0(E, active)
        ch_c0 = _calibrate_and_sign_filter(Z_c0_raw, active, use_sign_filter=use_sign_filter)
        s_c0 = ch_c0[1]
        causal_s = max(c[1] for c in channels)
        if s_c0 > 0.05 and s_c0 > 0.50 * causal_s:
            used_c0 = True
            channels.append(ch_c0)

    # Stage 5: Unsupervised excess-SNR squared-weight channel fusion
    ws = np.array([max(c[1], 0.01) ** 2 for c in channels], dtype=np.float64)
    ws /= ws.sum()
    Z_fused = np.sqrt(sum(w * (c[0] ** 2) for w, c in zip(ws, channels)))
    zk_fused = float(sum(w * c[2] for w, c in zip(ws, channels)))
    np.fill_diagonal(Z_fused, 0.0)

    # Stage 6: Adaptive dense-vs-sparse bounded directed edge affinity
    A_dir = _build_affinity(Z_fused, active, zk_fused, graph_mode=graph_mode)

    # Stage 7: Assortative Directed DC-SBM (planted-partition modularity spectral + EM)
    labels, emb, cl_info = _assortative_dcsbm(
        A_dir, k, seed=int(seed), n_restarts=n_restarts, em_refine=use_assortative_em
    )

    diagnostics = {
        "n_neurons": int(n),
        "n_time": int(T),
        "silent_neurons": silent_count,
        "coverage": 1.0,
        "raw_ac1": ac1,
        "whiten_order": int(whiten_p),
        "alpha_lin": float(alpha_lin),
        "innovation_kurtosis": kurt,
        "used_heavy_tail": used_heavy_tail,
        "used_c0": used_c0,
        "s_c0": float(s_c0),
        "fused_z_kurtosis": zk_fused,
        "graph_mode": graph_mode,
        "channel_signals": [float(c[1]) for c in channels],
        "runtime_seconds": time.perf_counter() - t0,
        "accesses_ground_truth": False,
        **cl_info,
    }
    return SWDGMResult(labels=labels, affinity=A_dir, embedding=emb, diagnostics=diagnostics)


def fit_predict(X: np.ndarray, k: int, seed: int = 0, **kwargs: Any) -> np.ndarray:
    return fit(X, k, seed, **kwargs).labels

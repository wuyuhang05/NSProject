"""Standalone unit & invariance tests for sw_dgm.py and sw_dgm_scalable.py (no simulator dependency)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

import sw_dgm
import sw_dgm_scalable


def _make_modular_ar_data(n: int = 100, t: int = 800, k: int = 5, seed: int = 12345):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(k, dtype=np.int64), n // k)
    if labels.size < n:
        labels = np.concatenate([labels, np.arange(n - labels.size, dtype=np.int64)])
    W = np.zeros((n, n), dtype=np.float64)
    for c in range(k):
        idx = np.flatnonzero(labels == c)
        W[np.ix_(idx, idx)] = 0.16 * rng.standard_normal((idx.size, idx.size))
    # Add cross-module crosstalk
    W += 0.03 * rng.standard_normal((n, n))
    np.fill_diagonal(W, 0.0)
    X = np.zeros((n, t), dtype=np.float64)
    for j in range(1, t):
        X[:, j] = 0.6 * X[:, j - 1] + W @ np.tanh(X[:, j - 1]) + 0.4 * rng.standard_normal(n)
    perm = rng.permutation(n)
    return X[perm], labels[perm]


def test_sw_dgm_permutation_equivariance():
    X, _ = _make_modular_ar_data(n=60, t=400, k=3, seed=101)
    perm = np.random.default_rng(42).permutation(X.shape[0])
    r1 = sw_dgm.fit(X, k=3, seed=7)
    r2 = sw_dgm.fit(X[perm], k=3, seed=7)
    assert np.max(np.abs(r2.affinity - r1.affinity[np.ix_(perm, perm)])) < 1e-9
    assert adjusted_rand_score(r1.labels[perm], r2.labels) == 1.0
    assert r1.diagnostics["accesses_ground_truth"] is False


def test_sw_dgm_affine_invariance():
    X, _ = _make_modular_ar_data(n=50, t=350, k=3, seed=102)
    rng = np.random.default_rng(9)
    scale = np.exp(rng.standard_normal((X.shape[0], 1)))
    shift = rng.standard_normal((X.shape[0], 1)) * 50.0 - 65.0
    r1 = sw_dgm.fit(X, k=3, seed=7)
    r2 = sw_dgm.fit(X * scale + shift, k=3, seed=7)
    assert np.max(np.abs(r2.affinity - r1.affinity)) < 1e-8
    assert adjusted_rand_score(r1.labels, r2.labels) == 1.0


def test_scalable_permutation_equivariance():
    X, _ = _make_modular_ar_data(n=100, t=600, k=5, seed=201)
    perm = np.random.default_rng(42).permutation(X.shape[0])
    r1 = sw_dgm_scalable.fit(X, k=5, seed=0, device="cpu", top_k=48)
    r2 = sw_dgm_scalable.fit(X[perm], k=5, seed=0, device="cpu", top_k=48)
    assert adjusted_rand_score(r1.labels[perm], r2.labels) == 1.0


def test_scalable_affine_invariance():
    X, _ = _make_modular_ar_data(n=100, t=600, k=5, seed=202)
    rng = np.random.default_rng(7)
    scales = rng.uniform(0.2, 50.0, size=(X.shape[0], 1))
    offsets = rng.uniform(-100.0, 100.0, size=(X.shape[0], 1))
    r1 = sw_dgm_scalable.fit(X, k=5, seed=0, device="cpu")
    r2 = sw_dgm_scalable.fit(X * scales + offsets, k=5, seed=0, device="cpu")
    assert adjusted_rand_score(r1.labels, r2.labels) == 1.0


def test_scalable_silent_neurons_and_sparse_csr():
    X, _ = _make_modular_ar_data(n=100, t=500, k=5, seed=203)
    X[[0, 7, 19]] = -65.0
    r = sw_dgm_scalable.fit(X, k=5, seed=0, device="cpu")
    assert r.labels.shape == (100,)
    assert r.diagnostics["coverage"] == 1.0
    assert r.diagnostics["silent_neurons"] == 3
    assert sparse.isspmatrix_csr(r.affinity)
    assert np.all(np.isfinite(r.affinity.data))


def test_scalable_uncoupled_noise_sanity():
    rng = np.random.default_rng(204)
    X = rng.standard_normal((150, 1000))
    true_lbl = np.repeat(np.arange(5), 30)
    r = sw_dgm_scalable.fit(X, k=5, seed=0, device="cpu")
    nmi = normalized_mutual_info_score(true_lbl, r.labels)
    ari = adjusted_rand_score(true_lbl, r.labels)
    assert nmi < 0.08 and abs(ari) < 0.05


def test_scalable_exact_parity_with_frozen_sw_dgm():
    X, true_lbl = _make_modular_ar_data(n=150, t=1000, k=5, seed=205)
    r_orig = sw_dgm.fit(X, k=5, seed=0)
    r_scal = sw_dgm_scalable.fit(X, k=5, seed=0, device="cpu", precision="float64", top_k=None)
    nmi_o = normalized_mutual_info_score(true_lbl, r_orig.labels)
    nmi_s = normalized_mutual_info_score(true_lbl, r_scal.labels)
    assert nmi_o > 0.85 and nmi_s > 0.85
    assert adjusted_rand_score(r_orig.labels, r_scal.labels) > 0.98

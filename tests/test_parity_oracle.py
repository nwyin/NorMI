# -*- coding: utf-8 -*-
"""Exact FP64 parity oracle tests for CPU-accelerated NorMI."""

from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import pytest
from scipy.spatial import KDTree
from scipy.special import digamma
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

from normi import INVMEASURES, NORMS, NormalizedMI
from normi._cpu import _count_1d_sorted, _resolve_n_workers
from normi._estimators import (
    _scale_nearest_neighbor_distance,
    kraskov_estimator,
)


def _oracle_pair(
    x: np.ndarray,
    y: np.ndarray,
    n_neighbors: int,
    invariant_measure: str,
    n_jobs: int = 1,
) -> Tuple[float, float, float, float]:
    """Unmodified SciPy KDTree reference implementation for one pair."""
    n_samples, dx = x.shape
    dy = y.shape[1]
    xy = np.hstack((x, y))
    kdtree_kwargs = {'p': np.inf, 'workers': n_jobs}

    radii = KDTree(xy).query(xy, k=n_neighbors + 1, **kdtree_kwargs)[0][:, 1:]
    radii = np.nextafter(radii[:, -1], 0)
    radii = np.where(radii == 0, np.finfo(radii.dtype).resolution, radii)

    nx, ny = [
        KDTree(z).query_ball_point(z, r=radii, return_length=True, **kdtree_kwargs) - 1
        for z in (x, y)
    ]

    radii = _scale_nearest_neighbor_distance(
        invariant_measure=invariant_measure,
        n_dims=dx + dy,
        radii=radii,
    )

    digamma_N = digamma(n_samples)
    digamma_k = digamma(n_neighbors)
    digamma_nx = np.mean(digamma(nx + 1))
    digamma_ny = np.mean(digamma(ny + 1))
    mean_log_eps = np.mean(np.log(radii))

    return (
        float(np.max([digamma_N + digamma_k - digamma_nx - digamma_ny, 0])),
        float(digamma_N - digamma_k + (dx + dy) * mean_log_eps),
        float(digamma_N - digamma_nx + dx * mean_log_eps),
        float(digamma_N - digamma_ny + dy * mean_log_eps),
    )


def _oracle_matrix(
    X: np.ndarray,
    *,
    n_dims: Union[int, Sequence[int]] = 1,
    k: int = 5,
    invariant_measure: str = 'volume',
    normalize_method: str = 'geometric',
) -> Dict[str, np.ndarray]:
    """Unmodified SciPy KDTree reference implementation for NormalizedMI."""
    X_scaled = StandardScaler().fit_transform(X)
    if isinstance(n_dims, int):
        n_features = X_scaled.shape[1] // n_dims
        X_list: List[np.ndarray] = np.split(X_scaled, n_features, axis=1)
    else:
        X_list = np.split(X_scaled, np.cumsum(n_dims), axis=1)[:-1]
        n_features = len(X_list)

    mi = np.empty((n_features, n_features), dtype=np.float64)
    hxy = np.empty_like(mi)
    hx = np.empty_like(mi)
    hy = np.empty_like(mi)

    for idx_i, xi in enumerate(X_list):
        mi[idx_i, idx_i] = 1.0
        hxy[idx_i, idx_i] = 1.0
        hx[idx_i, idx_i] = 1.0
        hy[idx_i, idx_i] = 1.0
        for idx_j, xj in enumerate(X_list[idx_i + 1 :], idx_i + 1):
            mi_ij, hxy_ij, hx_ij, hy_ij = _oracle_pair(
                xi,
                xj,
                n_neighbors=k,
                invariant_measure=invariant_measure,
            )
            mi[idx_i, idx_j] = mi[idx_j, idx_i] = mi_ij
            hxy[idx_i, idx_j] = hxy[idx_j, idx_i] = hxy_ij
            hx[idx_i, idx_j] = hx[idx_j, idx_i] = hx_ij
            hy[idx_i, idx_j] = hy[idx_j, idx_i] = hy_ij

    denom_map = {
        'joint': hxy,
        'geometric': np.sqrt(hx * hy),
        'arithmetic': 0.5 * (hx + hy),
        'min': np.minimum(hx, hy),
        'max': np.maximum(hx, hy),
    }
    nmi = np.clip(mi / denom_map[normalize_method], a_min=0, a_max=1)
    return {'mi_': mi, 'hxy_': hxy, 'hx_': hx, 'hy_': hy, 'nmi_': nmi}


def _assert_matrix_parity(
    nmi_obj: NormalizedMI,
    oracle: Dict[str, np.ndarray],
    atol: float = 1e-15,
) -> None:
    for attr, expected in oracle.items():
        actual = getattr(nmi_obj, attr)
        max_diff = float(np.max(np.abs(actual - expected)))
        assert max_diff <= atol, f'{attr} max_diff={max_diff} > {atol}'


def _make_correlated(
    rng: np.random.Generator,
    n_samples: int,
    n_features: int,
    d: int,
    rho: float,
) -> np.ndarray:
    if rho == 0.0:
        return rng.standard_normal((n_samples, n_features * d))
    z = rng.standard_normal((n_samples, 1, d))
    eps = rng.standard_normal((n_samples, n_features, d))
    x = np.sqrt(rho) * z + np.sqrt(1.0 - rho) * eps
    return np.ascontiguousarray(x.reshape(n_samples, n_features * d))


@pytest.mark.parametrize('d,n_samples', [(1, 200), (1, 5000), (3, 200), (3, 3000)])
@pytest.mark.parametrize('rho', [0.0, 0.5, 0.9])
def test_parity_gaussian_correlations(d, n_samples, rho):
    rng = np.random.default_rng(100 + d * 17 + n_samples)
    X = _make_correlated(rng, n_samples=n_samples, n_features=4, d=d, rho=rho)
    oracle = _oracle_matrix(X, n_dims=d, k=5, invariant_measure='volume')
    model = NormalizedMI(n_dims=d, k=5, n_jobs=-1, verbose=False).fit(X)
    _assert_matrix_parity(model, oracle, atol=1e-15)


def test_parity_lognormal_and_make_moons():
    rng = np.random.default_rng(77)
    X_log = rng.lognormal(mean=0.0, sigma=2.0, size=(1200, 6))
    oracle_log = _oracle_matrix(X_log, n_dims=2, k=5, invariant_measure='volume_median')
    model_log = NormalizedMI(
        n_dims=2, k=5, invariant_measure='volume_median', verbose=False
    ).fit(X_log)
    _assert_matrix_parity(model_log, oracle_log, atol=1e-15)

    X_moons, _ = make_moons(n_samples=1000, noise=0.05, random_state=42)
    oracle_moons = _oracle_matrix(X_moons, n_dims=1, k=5)
    model_moons = NormalizedMI(verbose=False).fit(X_moons)
    _assert_matrix_parity(model_moons, oracle_moons, atol=1e-15)


def test_parity_mixed_n_dims():
    rng = np.random.default_rng(123)
    n_dims = [1, 3, 1, 2]
    X = rng.standard_normal((800, sum(n_dims)))
    X[:, 1] = 0.8 * X[:, 0] + 0.6 * X[:, 1]
    X[:, 4] = -0.7 * X[:, 0] + 0.7 * X[:, 4]
    oracle = _oracle_matrix(X, n_dims=n_dims, k=5)
    model = NormalizedMI(n_dims=n_dims, verbose=False).fit(X)
    _assert_matrix_parity(model, oracle, atol=1e-15)


@pytest.mark.parametrize('invariant_measure', sorted(INVMEASURES))
@pytest.mark.parametrize('normalize_method', sorted(NORMS))
def test_parity_all_measures_and_norms(invariant_measure, normalize_method):
    rng = np.random.default_rng(321)
    X = _make_correlated(rng, n_samples=400, n_features=3, d=2, rho=0.6)
    oracle = _oracle_matrix(
        X,
        n_dims=2,
        k=5,
        invariant_measure=invariant_measure,
        normalize_method=normalize_method,
    )
    model = NormalizedMI(
        n_dims=2,
        invariant_measure=invariant_measure,
        normalize_method=normalize_method,
        verbose=False,
    ).fit(X)
    _assert_matrix_parity(model, oracle, atol=1e-15)


@pytest.mark.parametrize('k', [1, 5, 10])
def test_parity_varying_k(k):
    rng = np.random.default_rng(999 + k)
    X = _make_correlated(rng, n_samples=500, n_features=3, d=1, rho=0.7)
    oracle = _oracle_matrix(X, n_dims=1, k=k)
    model = NormalizedMI(n_dims=1, k=k, verbose=False).fit(X)
    _assert_matrix_parity(model, oracle, atol=1e-15)


def test_parity_adversarial_ties_and_zero_radii():
    """Exact duplicates force k-NN radius == 0 -> resolution clamp and multi-way ties."""
    rng = np.random.default_rng(2025)
    base = rng.standard_normal((40, 3))
    # Repeat blocks >= 10 times so k=5 nearest-neighbor distance is 0.0 for all points.
    X = np.repeat(base, 12, axis=0)
    # Mix a continuous column with a discrete tied column too.
    X[:, 2] = rng.standard_normal(X.shape[0])

    oracle = _oracle_matrix(X, n_dims=1, k=5, invariant_measure='volume')
    model = NormalizedMI(n_dims=1, k=5, verbose=False).fit(X)
    _assert_matrix_parity(model, oracle, atol=1e-15)

    # Also test 1D/1D both tied in standalone kraskov_estimator.
    x_tied = np.repeat(np.arange(25, dtype=np.float64), 10)[:, None]
    y_tied = np.repeat(np.arange(25, dtype=np.float64)[::-1], 10)[:, None]
    est_cpu = kraskov_estimator(x_tied, y_tied, 5, 'volume', -1)
    est_ref = _oracle_pair(x_tied, y_tied, 5, 'volume', n_jobs=1)
    assert max(abs(a - b) for a, b in zip(est_cpu, est_ref)) == 0.0


def test_count_1d_sorted_one_ulp_boundary_stress():
    """Verify exact 0 count diff where x +- r rounds differently from |x_j - x_i| <= r."""
    rng = np.random.default_rng(42)
    u = rng.uniform(-10.0, 10.0, size=2000)
    # Add large offset so low-order bits of x_i +- r suffer round-off mismatch.
    x = 1e6 + 1e-8 * u
    # Inject duplicate clusters as well to test O(log N) duplicate-run jumps.
    x = np.concatenate([x, np.full(25, x[0]), np.full(25, x[1])])
    x_sorted = np.sort(x)
    x_2d = x[:, None]

    tree = KDTree(x_2d)
    # Build radii that sit right on pairwise distances + nextafter perturbations.
    diffs = np.abs(x[:, None] - x_sorted[None, :50])
    radii_exact = np.max(diffs, axis=1)
    radii_list = [
        radii_exact,
        np.nextafter(radii_exact, 0.0),
        np.nextafter(radii_exact, np.inf),
        np.full_like(x, 5e-8),
    ]

    saw_naive_mismatch = False
    for radii in radii_list:
        radii = np.where(radii == 0, np.finfo(np.float64).resolution, radii)
        ref_counts = (
            tree.query_ball_point(x_2d, r=radii, p=np.inf, return_length=True) - 1
        )
        got_counts = _count_1d_sorted(x_sorted, x, radii)
        assert np.array_equal(got_counts, ref_counts)

        naive_counts = (
            np.searchsorted(x_sorted, x + radii, side='right')
            - np.searchsorted(x_sorted, x - radii, side='left')
            - 1
        )
        if not np.array_equal(naive_counts, ref_counts):
            saw_naive_mismatch = True

    assert saw_naive_mismatch, 'Expected naive searchsorted to hit 1-ULP rounding'

    # Explicit 1-ULP expand-lo and expand-hi cases with duplicate runs.
    eps = np.finfo(np.float64).eps
    for arr, rad in [
        (
            np.array([-0.25 - 0.25 * eps, -0.25 - 0.25 * eps, 1.0]),
            np.full(3, 1.25),
        ),
        (
            np.array([-1.0, 0.25 + 0.25 * eps, 0.25 + 0.25 * eps]),
            np.full(3, 1.25),
        ),
    ]:
        ref = (
            KDTree(arr[:, None]).query_ball_point(
                arr[:, None], r=rad, p=np.inf, return_length=True
            )
            - 1
        )
        assert np.array_equal(_count_1d_sorted(arr, arr, rad), ref)

    assert np.array_equal(
        _count_1d_sorted(np.empty(0), np.empty(0), np.empty(0)),
        np.empty(0, dtype=np.intp),
    )


def test_parity_float32_inputs():
    rng = np.random.default_rng(555)
    X32 = _make_correlated(rng, n_samples=500, n_features=4, d=1, rho=0.7).astype(
        np.float32
    )
    oracle = _oracle_matrix(X32, n_dims=1, k=5, invariant_measure='volume')
    model = NormalizedMI(n_dims=1, k=5, verbose=False).fit(X32)
    _assert_matrix_parity(model, oracle, atol=1e-15)

    X32_3d = _make_correlated(rng, n_samples=400, n_features=3, d=3, rho=0.6).astype(
        np.float32
    )
    oracle_3d = _oracle_matrix(X32_3d, n_dims=3, k=5)
    model_3d = NormalizedMI(n_dims=3, k=5, verbose=False).fit(X32_3d)
    _assert_matrix_parity(model_3d, oracle_3d, atol=1e-15)


def test_parity_standalone_kraskov_estimator():
    rng = np.random.default_rng(888)
    for dx, dy in [(1, 1), (1, 3), (3, 1), (3, 2)]:
        x = rng.standard_normal((600, dx))
        y = 0.7 * x[:, :1] + rng.standard_normal((600, dy))
        got = kraskov_estimator(x, y, 5, 'volume', -1)
        ref = _oracle_pair(x, y, 5, 'volume', n_jobs=1)
        assert max(abs(a - b) for a, b in zip(got, ref)) <= 1e-15


def test_multithreaded_determinism_and_worker_resolution():
    rng = np.random.default_rng(2026)
    X = _make_correlated(rng, n_samples=800, n_features=8, d=1, rho=0.7)
    oracle = _oracle_matrix(X, n_dims=1, k=5)

    for _ in range(4):
        model = NormalizedMI(n_dims=1, k=5, n_jobs=-1, verbose=False).fit(X)
        _assert_matrix_parity(model, oracle, atol=1e-15)

    model_m2 = NormalizedMI(n_dims=1, k=5, n_jobs=-2, verbose=False).fit(X)
    _assert_matrix_parity(model_m2, oracle, atol=1e-15)

    n_cpus = os.cpu_count() or 1
    assert _resolve_n_workers(-1) == n_cpus
    assert _resolve_n_workers(-2) == max(1, n_cpus - 1)
    assert _resolve_n_workers(-10_000) == 1
    assert _resolve_n_workers(0) == 1
    assert _resolve_n_workers(3) == 3

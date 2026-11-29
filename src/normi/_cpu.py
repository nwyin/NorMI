# -*- coding: utf-8 -*-
"""CPU-accelerated Kraskov MI estimation with cached marginals and 1D fast path."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.spatial import KDTree
from scipy.special import digamma
from tqdm import tqdm


@dataclass(frozen=True)
class _MarginalIndex:
    """Cached marginal representation for fast neighbor counting."""

    data_2d: np.ndarray
    is_1d: bool
    sorted_1d: Optional[np.ndarray] = None
    data_1d: Optional[np.ndarray] = None
    tree: Optional[KDTree] = None


def _resolve_n_workers(n_jobs: int) -> int:
    """Resolve ``n_jobs`` using SciPy/sklearn negative-worker semantics."""
    n_cpus = os.cpu_count() or 1
    if n_jobs == 0:
        return 1
    if n_jobs < 0:
        return max(1, n_cpus + 1 + n_jobs)
    return int(n_jobs)


def _count_1d_sorted(
    x_sorted: np.ndarray,
    x_query: np.ndarray,
    radii: np.ndarray,
) -> np.ndarray:
    """Count 1D points within ``radii`` (excluding self) with exact FP64 bounds."""
    n = x_sorted.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.intp)

    lo = np.searchsorted(x_sorted, x_query - radii, side='left')
    hi = np.searchsorted(x_sorted, x_query + radii, side='right')

    # Expand lo left when x_query - radii rounded up past valid points.
    m = (lo > 0) & (x_query - x_sorted[lo - 1] <= radii)
    while np.any(m):
        lo[m] = np.searchsorted(x_sorted, x_sorted[lo[m] - 1], side='left')
        m[m] = (lo[m] > 0) & (x_query[m] - x_sorted[lo[m] - 1] <= radii[m])

    # Shrink lo right when x_query - radii rounded down onto excluded points.
    m = (lo < n) & (x_query - x_sorted[np.minimum(lo, n - 1)] > radii)
    while np.any(m):
        lo[m] = np.searchsorted(x_sorted, x_sorted[lo[m]], side='right')
        idx = lo[m]
        m[m] = (idx < n) & (x_query[m] - x_sorted[np.minimum(idx, n - 1)] > radii[m])

    # Expand hi right when x_query + radii rounded down short of valid points.
    m = (hi < n) & (x_sorted[np.minimum(hi, n - 1)] - x_query <= radii)
    while np.any(m):
        hi[m] = np.searchsorted(x_sorted, x_sorted[hi[m]], side='right')
        idx = hi[m]
        m[m] = (idx < n) & (x_sorted[np.minimum(idx, n - 1)] - x_query[m] <= radii[m])

    # Shrink hi left when x_query + radii rounded up onto excluded points.
    m = (hi > 0) & (x_sorted[hi - 1] - x_query > radii)
    while np.any(m):
        hi[m] = np.searchsorted(x_sorted, x_sorted[hi[m] - 1], side='left')
        m[m] = (hi[m] > 0) & (x_sorted[hi[m] - 1] - x_query[m] > radii[m])

    return (hi - lo) - 1


def _build_marginal_cache(X_list: List[np.ndarray]) -> List[_MarginalIndex]:
    """Build per-feature sorted 1D arrays or KDTree indices in FP64."""
    cache: List[_MarginalIndex] = []
    for x_m in X_list:
        data_2d = np.ascontiguousarray(x_m, dtype=np.float64)
        if data_2d.shape[1] == 1:
            data_1d = np.ascontiguousarray(data_2d[:, 0])
            sorted_1d = np.sort(data_1d)
            cache.append(
                _MarginalIndex(
                    data_2d=data_2d,
                    is_1d=True,
                    sorted_1d=sorted_1d,
                    data_1d=data_1d,
                )
            )
        else:
            cache.append(
                _MarginalIndex(
                    data_2d=data_2d,
                    is_1d=False,
                    tree=KDTree(data_2d),
                )
            )
    return cache


def _query_marginal_counts(
    marginal: _MarginalIndex,
    radii: np.ndarray,
    workers: int,
) -> np.ndarray:
    """Count neighbors within ``radii`` (excluding self) using cached index."""
    if marginal.is_1d:
        assert marginal.sorted_1d is not None and marginal.data_1d is not None
        return _count_1d_sorted(marginal.sorted_1d, marginal.data_1d, radii)
    assert marginal.tree is not None
    return (
        marginal.tree.query_ball_point(
            marginal.data_2d,
            r=radii,
            p=np.inf,
            return_length=True,
            workers=workers,
        )
        - 1
    )


def _estimate_pair_cpu(
    marg_i: _MarginalIndex,
    marg_j: _MarginalIndex,
    n_neighbors: int,
    invariant_measure: str,
    workers: int,
    scale_fn: Callable[[str, int, np.ndarray], np.ndarray],
    digamma_lut: Optional[np.ndarray] = None,
    digamma_N: Optional[float] = None,
    digamma_k: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """Estimate (mi, hxy, hx, hy) for a single feature pair using cached marginals."""
    n_samples, dx = marg_i.data_2d.shape
    dy = marg_j.data_2d.shape[1]
    xy = np.hstack((marg_i.data_2d, marg_j.data_2d))

    radii = KDTree(xy).query(
        xy,
        k=n_neighbors + 1,
        p=np.inf,
        workers=workers,
    )[0][:, -1]
    radii = np.nextafter(radii, 0)
    radii = np.where(radii == 0, np.finfo(radii.dtype).resolution, radii)

    nx = _query_marginal_counts(marg_i, radii, workers)
    ny = _query_marginal_counts(marg_j, radii, workers)

    radii = scale_fn(invariant_measure, dx + dy, radii)

    d_n = float(digamma(n_samples)) if digamma_N is None else digamma_N
    d_k = float(digamma(n_neighbors)) if digamma_k is None else digamma_k
    if digamma_lut is None:
        d_nx = float(np.mean(digamma(nx + 1)))
        d_ny = float(np.mean(digamma(ny + 1)))
    else:
        d_nx = float(np.mean(digamma_lut[nx]))
        d_ny = float(np.mean(digamma_lut[ny]))
    mean_log_eps = float(np.mean(np.log(radii)))

    mi = max(d_n + d_k - d_nx - d_ny, 0.0)
    hxy = d_n - d_k + (dx + dy) * mean_log_eps
    hx = d_n - d_nx + dx * mean_log_eps
    hy = d_n - d_ny + dy * mean_log_eps
    return mi, hxy, hx, hy


def _kraskov_matrix_cpu(
    X_list: List[np.ndarray],
    n_neighbors: int,
    invariant_measure: str,
    n_jobs: int,
    verbose: bool,
    scale_fn: Callable[[str, int, np.ndarray], np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise (mi, hxy, hx, hy) matrices with cached marginals."""
    n_features = len(X_list)
    n_samples = X_list[0].shape[0]
    mi = np.empty((n_features, n_features), dtype=np.float64)
    hxy = np.empty_like(mi)
    hx = np.empty_like(mi)
    hy = np.empty_like(mi)
    np.fill_diagonal(mi, 1.0)
    np.fill_diagonal(hxy, 1.0)
    np.fill_diagonal(hx, 1.0)
    np.fill_diagonal(hy, 1.0)

    marginals = _build_marginal_cache(X_list)
    digamma_lut = digamma(np.arange(1, n_samples + 1, dtype=np.float64))
    digamma_N = float(digamma_lut[n_samples - 1])
    digamma_k = float(digamma(n_neighbors))

    n_workers = _resolve_n_workers(n_jobs)
    pairs = [
        (idx_i, idx_j)
        for idx_i in range(n_features)
        for idx_j in range(idx_i + 1, n_features)
    ]
    n_pairs = len(pairs)

    pb = tqdm(total=n_pairs, disable=not verbose, desc='NMI Estimation')
    # Pair-level threading pays off when 1D marginals use single-threaded
    # searchsorted; multi-D marginals already parallelize inside C++ KDTree.
    use_pair_threads = n_workers > 1 and n_pairs > 1 and all(m.is_1d for m in marginals)
    if use_pair_threads:
        outer = min(n_workers, n_pairs)
        inner = max(1, n_workers // outer)
        with ThreadPoolExecutor(max_workers=outer) as executor:
            futures = {
                executor.submit(
                    _estimate_pair_cpu,
                    marginals[idx_i],
                    marginals[idx_j],
                    n_neighbors,
                    invariant_measure,
                    inner,
                    scale_fn,
                    digamma_lut,
                    digamma_N,
                    digamma_k,
                ): (idx_i, idx_j)
                for idx_i, idx_j in pairs
            }
            for future in as_completed(futures):
                idx_i, idx_j = futures[future]
                mi_ij, hxy_ij, hx_ij, hy_ij = future.result()
                mi[idx_i, idx_j] = mi[idx_j, idx_i] = mi_ij
                hxy[idx_i, idx_j] = hxy[idx_j, idx_i] = hxy_ij
                hx[idx_i, idx_j] = hx[idx_j, idx_i] = hx_ij
                hy[idx_i, idx_j] = hy[idx_j, idx_i] = hy_ij
                pb.update()
    else:
        for idx_i, idx_j in pairs:
            mi_ij, hxy_ij, hx_ij, hy_ij = _estimate_pair_cpu(
                marginals[idx_i],
                marginals[idx_j],
                n_neighbors,
                invariant_measure,
                n_workers,
                scale_fn,
                digamma_lut,
                digamma_N,
                digamma_k,
            )
            mi[idx_i, idx_j] = mi[idx_j, idx_i] = mi_ij
            hxy[idx_i, idx_j] = hxy[idx_j, idx_i] = hxy_ij
            hx[idx_i, idx_j] = hx[idx_j, idx_i] = hx_ij
            hy[idx_i, idx_j] = hy[idx_j, idx_i] = hy_ij
            pb.update()
    pb.close()

    return mi, hxy, hx, hy

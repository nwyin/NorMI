# -*- coding: utf-8 -*-
"""Benchmark and exact FP64 parity oracle suite for NorMI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import platform
import os
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial import KDTree
from scipy.special import digamma
from sklearn.preprocessing import StandardScaler

from normi import NormalizedMI
from normi._estimators import _scale_nearest_neighbor_distance


@dataclass(frozen=True)
class OracleResult:
    """Container matching NormalizedMI fitted matrix attributes."""

    mi_: np.ndarray
    hxy_: np.ndarray
    hx_: np.ndarray
    hy_: np.ndarray
    nmi_: np.ndarray


@dataclass(frozen=True)
class BenchmarkCase:
    """Specification for a single benchmark scenario."""

    name: str
    d: int
    n_samples: int
    n_features: int
    kind: str
    invariant_measure: str
    rho: float = 0.0


BENCHMARK_CASES: Tuple[BenchmarkCase, ...] = (
    BenchmarkCase('d1_N100k_M10_corr07', 1, 100_000, 10, 'corr', 'volume', 0.7),
    BenchmarkCase('d1_N100k_M10_indep', 1, 100_000, 10, 'indep', 'volume'),
    BenchmarkCase('d3_N10k_M10_corr07', 3, 10_000, 10, 'corr', 'volume', 0.7),
    BenchmarkCase('d3_N50k_M6_corr07', 3, 50_000, 6, 'corr', 'volume', 0.7),
    BenchmarkCase('d3_N100k_M6_corr07', 3, 100_000, 6, 'corr', 'volume', 0.7),
    BenchmarkCase('d3_N100k_M6_indep', 3, 100_000, 6, 'indep', 'volume'),
    BenchmarkCase(
        'd3_N10k_M6_lognormal',
        3,
        10_000,
        6,
        'lognormal',
        'volume_median',
    ),
)


def _split_features(
    X_scaled: np.ndarray,
    n_dims: Union[int, Sequence[int]],
) -> List[np.ndarray]:
    if isinstance(n_dims, int):
        n_features = X_scaled.shape[1] // n_dims
        return np.split(X_scaled, n_features, axis=1)
    return np.split(X_scaled, np.cumsum(n_dims), axis=1)[:-1]


def _normalize_mi(
    mi: np.ndarray,
    hxy: np.ndarray,
    hx: np.ndarray,
    hy: np.ndarray,
    normalize_method: str,
) -> np.ndarray:
    if normalize_method == 'joint':
        denom = hxy
    elif normalize_method == 'geometric':
        denom = np.sqrt(hx * hy)
    elif normalize_method == 'arithmetic':
        denom = 0.5 * (hx + hy)
    elif normalize_method == 'min':
        denom = np.minimum(hx, hy)
    elif normalize_method == 'max':
        denom = np.maximum(hx, hy)
    else:
        raise ValueError(f'Unknown normalize_method: {normalize_method}')
    return np.clip(mi / denom, a_min=0, a_max=1)


def _reference_pair(
    x: np.ndarray,
    y: np.ndarray,
    n_neighbors: int,
    invariant_measure: str,
    n_jobs: int,
) -> Tuple[float, float, float, float]:
    """Unmodified vanilla SciPy KDTree pair estimator."""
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
        np.max([digamma_N + digamma_k - digamma_nx - digamma_ny, 0]),
        digamma_N - digamma_k + (dx + dy) * mean_log_eps,
        digamma_N - digamma_nx + dx * mean_log_eps,
        digamma_N - digamma_ny + dy * mean_log_eps,
    )


def reference_kraskov_matrix(
    X: np.ndarray,
    *,
    n_dims: Union[int, Sequence[int]] = 1,
    k: int = 5,
    invariant_measure: str = 'volume',
    normalize_method: str = 'geometric',
    n_jobs: int = -1,
) -> OracleResult:
    """Explicit unmodified SciPy reference oracle for NormalizedMI."""
    X_scaled = StandardScaler().fit_transform(X)
    X_list = _split_features(X_scaled, n_dims)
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
            mi_ij, hxy_ij, hx_ij, hy_ij = _reference_pair(
                xi,
                xj,
                n_neighbors=k,
                invariant_measure=invariant_measure,
                n_jobs=n_jobs,
            )
            mi[idx_i, idx_j] = mi[idx_j, idx_i] = mi_ij
            hxy[idx_i, idx_j] = hxy[idx_j, idx_i] = hxy_ij
            hx[idx_i, idx_j] = hx[idx_j, idx_i] = hx_ij
            hy[idx_i, idx_j] = hy[idx_j, idx_i] = hy_ij

    nmi = _normalize_mi(mi, hxy, hx, hy, normalize_method)
    return OracleResult(mi_=mi, hxy_=hxy, hx_=hx, hy_=hy, nmi_=nmi)


def generate_case_data(case: BenchmarkCase, seed: int = 42) -> np.ndarray:
    """Generate deterministic float64 benchmark input matrix."""
    rng = np.random.default_rng(seed)
    n, m, d = case.n_samples, case.n_features, case.d
    if case.kind == 'corr':
        z = rng.standard_normal((n, 1, d))
        eps = rng.standard_normal((n, m, d))
        x = np.sqrt(case.rho) * z + np.sqrt(1.0 - case.rho) * eps
        return np.ascontiguousarray(x.reshape(n, m * d), dtype=np.float64)
    if case.kind == 'indep':
        return rng.standard_normal((n, m * d))
    if case.kind == 'lognormal':
        return rng.lognormal(0.0, 2.0, size=(n, m * d))
    raise ValueError(f'Unknown case kind: {case.kind}')


def _supports_backend_kwarg() -> bool:
    return 'backend' in inspect.signature(NormalizedMI.__init__).parameters


def _run_estimator(
    backend: str,
    X: np.ndarray,
    case: BenchmarkCase,
    k: int = 5,
    n_jobs: int = -1,
) -> Union[OracleResult, NormalizedMI]:
    if backend == 'baseline':
        return reference_kraskov_matrix(
            X,
            n_dims=case.d,
            k=k,
            invariant_measure=case.invariant_measure,
            normalize_method='geometric',
            n_jobs=n_jobs,
        )
    kwargs: Dict[str, Any] = {
        'n_dims': case.d,
        'invariant_measure': case.invariant_measure,
        'k': k,
        'n_jobs': n_jobs,
        'verbose': False,
    }
    if _supports_backend_kwarg():
        kwargs['backend'] = backend
    elif backend == 'gpu':
        raise RuntimeError("NormalizedMI does not accept backend='gpu' in this branch.")
    return NormalizedMI(**kwargs).fit(X)


def _time_backend(
    backend: str,
    X: np.ndarray,
    case: BenchmarkCase,
    warmup: int,
    repeats: int,
) -> Tuple[Dict[str, Any], Union[OracleResult, NormalizedMI]]:
    last_fit: Optional[Union[OracleResult, NormalizedMI]] = None
    for _ in range(warmup):
        last_fit = _run_estimator(backend, X, case)

    runs: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        last_fit = _run_estimator(backend, X, case)
        runs.append(time.perf_counter() - t0)

    assert last_fit is not None
    stats = {
        'median_s': float(statistics.median(runs)),
        'min_s': float(min(runs)),
        'max_s': float(max(runs)),
        'runs_s': [float(r) for r in runs],
    }
    return stats, last_fit


def _compare_oracle(
    oracle: OracleResult,
    candidate: Union[OracleResult, NormalizedMI],
) -> Dict[str, float]:
    attrs = ('mi_', 'hxy_', 'hx_', 'hy_', 'nmi_')
    diffs = {
        attr: float(np.max(np.abs(getattr(oracle, attr) - getattr(candidate, attr))))
        for attr in attrs
    }
    diffs['max_abs_diff'] = max(diffs.values())
    return diffs


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Benchmark NorMI backends.')
    parser.add_argument(
        '--backends',
        nargs='+',
        choices=['baseline', 'cpu', 'gpu'],
        default=['baseline', 'cpu'],
    )
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--json-out', type=str, default=None)
    parser.add_argument('--verify-parity', action='store_true')
    parser.add_argument('--cases', nargs='*', default=None)
    return parser.parse_args(argv)


def _select_cases(case_names: Optional[Sequence[str]]) -> List[BenchmarkCase]:
    if not case_names:
        return list(BENCHMARK_CASES)
    by_name = {c.name: c for c in BENCHMARK_CASES}
    missing = [name for name in case_names if name not in by_name]
    if missing:
        raise ValueError(f'Unknown benchmark cases: {missing}')
    return [by_name[name] for name in case_names]


def _resolve_backends(requested: Sequence[str]) -> List[str]:
    has_backend_kw = _supports_backend_kwarg()
    backends: List[str] = []
    for backend in requested:
        if backend == 'gpu' and not has_backend_kw:
            print(
                "[gpu] skipped: NormalizedMI does not accept backend='gpu' "
                'in this branch.'
            )
            continue
        backends.append(backend)
    return backends


def _run_case(
    case: BenchmarkCase,
    backends: Sequence[str],
    warmup: int,
    repeats: int,
    verify_parity: bool,
) -> Dict[str, Any]:
    X = generate_case_data(case, seed=42)
    timings: Dict[str, Dict[str, Any]] = {}
    fits: Dict[str, Union[OracleResult, NormalizedMI]] = {}
    for backend in backends:
        stats, fit_obj = _time_backend(backend, X, case, warmup=warmup, repeats=repeats)
        timings[backend] = stats
        fits[backend] = fit_obj

    speedups: Dict[str, float] = {}
    if 'baseline' in timings:
        base_t = timings['baseline']['median_s']
        speedups = {
            f'baseline_over_{b}': base_t / s['median_s']
            for b, s in timings.items()
            if b != 'baseline'
        }

    parity: Dict[str, Dict[str, float]] = {}
    if verify_parity:
        oracle = fits.get('baseline') or _run_estimator('baseline', X, case)
        assert isinstance(oracle, OracleResult)
        parity = {
            b: _compare_oracle(oracle, fit_obj)
            for b, fit_obj in fits.items()
            if b != 'baseline'
        }

    timing_str = '  '.join(f'{b}={timings[b]["median_s"]:.4f}s' for b in backends)
    speedup_str = '  '.join(f'{k}={v:.2f}x' for k, v in speedups.items())
    parity_str = '  '.join(
        f'{b}_max_diff={parity[b]["max_abs_diff"]:.3e}' for b in parity
    )
    print(f'{case.name:24s}  {timing_str}  {speedup_str}  {parity_str}')

    return {
        'name': case.name,
        'd': case.d,
        'n_samples': case.n_samples,
        'n_features': case.n_features,
        'invariant_measure': case.invariant_measure,
        'timings': timings,
        'speedups': speedups,
        'parity': parity,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the benchmark suite and optionally verify FP64 oracle parity."""
    args = _parse_args(argv)
    backends = _resolve_backends(args.backends)
    cases = _select_cases(args.cases)
    results = [
        _run_case(
            case,
            backends=backends,
            warmup=args.warmup,
            repeats=args.repeats,
            verify_parity=args.verify_parity,
        )
        for case in cases
    ]

    report: Dict[str, Any] = {
        'metadata': {
            'python': platform.python_version(),
            'platform': platform.platform(),
            'cpu_count': os.cpu_count(),
            'numpy': np.__version__,
            'seed': 42,
            'k': 5,
            'warmup': args.warmup,
            'repeats': args.repeats,
            'backends': backends,
        },
        'cases': results,
    }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + '\n')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())

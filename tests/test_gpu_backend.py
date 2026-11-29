# -*- coding: utf-8 -*-
"""Tests for the GPU backend (CPU-safe unit tests + CUDA parity suite)."""

import builtins
import sys

import numpy as np
import pytest
from beartype.roar import BeartypeException
from click.testing import CliRunner
from scipy.spatial import KDTree
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

from normi import BACKENDS, INVMEASURES, NORMS, NormalizedMI
from normi.__main__ import main as cli_main
from normi._gpu import _kraskov_pair_diagnostics_gpu, is_gpu_available


def _scipy_pair_diagnostics(x: np.ndarray, y: np.ndarray, k: int):
    """Reference SciPy KDTree computation returning `(radii, nx, ny)`."""
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    y64 = np.ascontiguousarray(y, dtype=np.float64)
    xy = np.hstack((x64, y64))
    tree = KDTree(xy)
    radii = tree.query(xy, k=k + 1, p=np.inf, workers=-1)[0][:, 1:]
    radii = np.nextafter(radii[:, -1], 0)
    radii = np.where(radii == 0, np.finfo(radii.dtype).resolution, radii)
    nx = (
        KDTree(x64).query_ball_point(
            x64,
            r=radii,
            p=np.inf,
            return_length=True,
            workers=-1,
        )
        - 1
    )
    ny = (
        KDTree(y64).query_ball_point(
            y64,
            r=radii,
            p=np.inf,
            return_length=True,
            workers=-1,
        )
        - 1
    )
    return radii, nx, ny


def _assert_pair_exact_parity(
    x: np.ndarray,
    y: np.ndarray,
    k: int,
    mode: str = 'auto',
) -> None:
    """Assert 0-ULP radii parity and 0-diff nx/ny parity vs SciPy."""
    r_cpu, nx_cpu, ny_cpu = _scipy_pair_diagnostics(x, y, k)
    r_gpu, nx_gpu, ny_gpu = _kraskov_pair_diagnostics_gpu(x, y, k, mode=mode)
    ulp_diff = np.abs(r_gpu.view(np.int64) - r_cpu.view(np.int64))
    assert int(np.max(ulp_diff)) == 0
    assert np.array_equal(nx_gpu, nx_cpu)
    assert np.array_equal(ny_gpu, ny_cpu)


def _assert_matrix_parity(
    X: np.ndarray,
    *,
    n_dims=1,
    k: int = 5,
    invariant_measure: str = 'volume',
    normalize_method: str = 'geometric',
    atol: float = 1e-13,
) -> None:
    """Assert end-to-end NormalizedMI parity between CPU and GPU."""
    cpu = NormalizedMI(
        n_dims=n_dims,
        k=k,
        invariant_measure=invariant_measure,
        normalize_method=normalize_method,
        backend='cpu',
        verbose=False,
    ).fit(X)
    gpu = NormalizedMI(
        n_dims=n_dims,
        k=k,
        invariant_measure=invariant_measure,
        normalize_method=normalize_method,
        backend='gpu',
        verbose=False,
    ).fit(X)

    for attr in ('mi_', 'hxy_', 'hx_', 'hy_', 'nmi_'):
        diff = np.max(np.abs(getattr(gpu, attr) - getattr(cpu, attr)))
        assert diff <= atol, f'{attr} max_abs_diff={diff} > {atol}'


# ---------------------------------------------------------------------------
# CPU-safe tests (always execute)
# ---------------------------------------------------------------------------


def test_backends_constant_and_repr():
    """Verify BACKENDS export and unchanged default repr for doctests."""
    assert BACKENDS == {'cpu', 'gpu', 'auto'}
    assert repr(NormalizedMI()) == 'NormalizedMI()'


@pytest.mark.parametrize('bad_backend', ['tpu', 'cuda', 123, None])
def test_invalid_backend_rejected_by_beartype(bad_backend):
    """Invalid backend arguments must be rejected by beartype."""
    with pytest.raises(BeartypeException):
        NormalizedMI(backend=bad_backend)


def test_cpu_and_auto_backend_match():
    """`backend='cpu'` and `backend='auto'` both work cleanly."""
    X = make_moons(n_samples=200, noise=0.05, random_state=7)[0]
    cpu = NormalizedMI(backend='cpu', verbose=False).fit(X)
    auto = NormalizedMI(backend='auto', verbose=False).fit(X)
    assert np.max(np.abs(auto.nmi_ - cpu.nmi_)) <= 1e-13


def test_gpu_backend_missing_cupy_raises_import_error(monkeypatch):
    """Missing CuPy raises a clear ImportError only when GPU is invoked."""
    real_import = builtins.__import__

    def _blocked_cupy_import(name, *args, **kwargs):
        if name == 'cupy' or name.startswith('cupy.'):
            raise ImportError('No module named cupy')
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, 'cupy', raising=False)
    monkeypatch.setattr(builtins, '__import__', _blocked_cupy_import)

    assert is_gpu_available() is False
    X = make_moons(n_samples=100, noise=0.05, random_state=0)[0]

    # `auto` must gracefully fall back to CPU without raising
    auto = NormalizedMI(backend='auto', verbose=False).fit(X)
    assert np.all(np.isfinite(auto.nmi_))

    # `gpu` must fail loudly with ImportError
    with pytest.raises(ImportError, match='CuPy'):
        NormalizedMI(backend='gpu', verbose=False).fit(X)


def test_cli_backend_option(tmp_path):
    """Verify `--backend` CLI flag defaults to cpu and accepts valid choices."""
    data_path = tmp_path / 'data.txt'
    out_base = tmp_path / 'out'
    X = make_moons(n_samples=80, noise=0.05, random_state=3)[0]
    np.savetxt(data_path, X)

    runner = CliRunner()
    res = runner.invoke(
        cli_main,
        [
            '-i',
            str(data_path),
            '-o',
            str(out_base),
            '--precision',
            'double',
            '--backend',
            'cpu',
        ],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / 'out.nmi').exists()


# ---------------------------------------------------------------------------
# GPU parity tests (execute on CUDA/CuPy environments)
# ---------------------------------------------------------------------------

_GPU_SKIP = pytest.mark.skipif(
    not is_gpu_available(),
    reason='CUDA GPU/CuPy required',
)


@_GPU_SKIP
@pytest.mark.parametrize('n_samples', [1000, 10_000, 100_000])
def test_gpu_parity_1d_exact(n_samples):
    """Exact 0-ULP and 0-count parity in 1D across scales."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n_samples, 1))
    y = 0.7 * x + np.sqrt(1 - 0.7**2) * rng.normal(size=(n_samples, 1))
    _assert_pair_exact_parity(x, y, k=5, mode='auto')


@_GPU_SKIP
@pytest.mark.parametrize('n_samples', [1000, 10_000, 50_000, 100_000])
def test_gpu_parity_3d_kdtree_exact(n_samples):
    """Exact 0-ULP and 0-count parity for 3D spatial-indexed KD-tree."""
    rng = np.random.default_rng(123)
    x = rng.normal(size=(n_samples, 3))
    y = 0.7 * x + np.sqrt(1 - 0.7**2) * rng.normal(size=(n_samples, 3))
    _assert_pair_exact_parity(x, y, k=5, mode='kdtree')


@_GPU_SKIP
@pytest.mark.parametrize('n_samples', [1000, 10_000])
def test_gpu_parity_3d_tiled_exact(n_samples):
    """Exact 0-ULP and 0-count parity for 3D tiled shared-memory path."""
    rng = np.random.default_rng(456)
    x = rng.normal(size=(n_samples, 3))
    y = 0.7 * x + np.sqrt(1 - 0.7**2) * rng.normal(size=(n_samples, 3))
    _assert_pair_exact_parity(x, y, k=5, mode='tiled')


@_GPU_SKIP
@pytest.mark.parametrize('mode', ['tiled', 'kdtree'])
def test_gpu_parity_mixed_dims_matrix(mode):
    """Exact matrix parity for mixed `n_dims=[1, 3, 2]`."""
    rng = np.random.default_rng(789)
    n_samples = 1000 if mode == 'tiled' else 10_000
    base = rng.normal(size=(n_samples, 1))
    f1 = base
    f2 = np.hstack([base, rng.normal(size=(n_samples, 2))])
    f3 = np.hstack([
        0.6 * base + 0.4 * rng.normal(size=(n_samples, 1)),
        rng.normal(size=(n_samples, 1)),
    ])
    X = np.hstack([f1, f2, f3])
    _assert_matrix_parity(X, n_dims=[1, 3, 2], k=5, atol=1e-14)


@_GPU_SKIP
def test_gpu_parity_adversarial_duplicates_and_clamp():
    """Adversarial duplicate rows trigger `radii == 0` -> `1e-15` clamp."""
    rng = np.random.default_rng(11)
    x = rng.normal(size=(300, 2))
    y = rng.normal(size=(300, 2))
    # Inject >k identical points so k-NN distance is exactly 0.0
    x[:15] = x[0]
    y[:15] = y[0]
    _assert_pair_exact_parity(x, y, k=5, mode='tiled')
    _assert_pair_exact_parity(x, y, k=5, mode='kdtree')

    # Also test 1D duplicates
    _assert_pair_exact_parity(x[:, :1], y[:, :1], k=5, mode='auto')


@_GPU_SKIP
def test_gpu_parity_one_ulp_boundary_stress():
    """Stress 1-ULP range boundary where `xs_p +- r` diverges from `fabs <= r`."""
    rng = np.random.default_rng(2025)
    x = rng.normal(size=(500, 1))
    # Construct points at exact 1-ULP perturbations from existing coordinates
    x[:50, 0] = np.nextafter(x[50:100, 0], np.inf)
    x[100:150, 0] = np.nextafter(x[50:100, 0], -np.inf)
    y = x + rng.normal(scale=1e-14, size=(500, 1))
    _assert_pair_exact_parity(x, y, k=5, mode='auto')
    _assert_pair_exact_parity(x, y, k=5, mode='kdtree')
    _assert_pair_exact_parity(x, y, k=5, mode='tiled')


@_GPU_SKIP
def test_gpu_parity_lognormal_outliers_and_moons():
    """Test lognormal heavy outliers and make_moons end-to-end."""
    rng = np.random.default_rng(42)
    X_log = rng.lognormal(mean=0.0, sigma=2.0, size=(2000, 4))
    _assert_matrix_parity(X_log, invariant_measure='radius_median', atol=1e-14)
    _assert_matrix_parity(X_log, invariant_measure='volume_median', atol=1e-14)

    X_moons = make_moons(n_samples=1000, noise=0.01, random_state=69)[0]
    _assert_matrix_parity(X_moons, atol=1e-14)


@_GPU_SKIP
@pytest.mark.parametrize('invariant_measure', sorted(INVMEASURES))
def test_gpu_parity_all_invariant_measures(invariant_measure):
    """Parity across all 6 invariant measures."""
    rng = np.random.default_rng(99)
    X = rng.normal(size=(1500, 6))
    _assert_matrix_parity(
        X,
        n_dims=2,
        invariant_measure=invariant_measure,
        atol=1e-13,
    )


@_GPU_SKIP
@pytest.mark.parametrize('normalize_method', sorted(NORMS))
def test_gpu_parity_all_normalize_methods(normalize_method):
    """Parity across all 5 normalization methods."""
    rng = np.random.default_rng(101)
    base = rng.normal(size=(1000, 2))
    X = np.hstack([base, 0.8 * base + 0.2 * rng.normal(size=(1000, 2))])
    _assert_matrix_parity(
        X,
        n_dims=2,
        normalize_method=normalize_method,
        atol=1e-14,
    )


@_GPU_SKIP
@pytest.mark.parametrize('k', [1, 5, 10, 40])
@pytest.mark.parametrize('mode', ['auto', 'tiled', 'kdtree'])
def test_gpu_parity_various_k_including_scratch_fallback(k, mode):
    """Test k in {1, 5, 10, 40} including k=40 (>32) global heap fallback."""
    rng = np.random.default_rng(314)
    x = StandardScaler().fit_transform(rng.normal(size=(1200, 2)))
    y = StandardScaler().fit_transform(0.5 * x + rng.normal(size=(1200, 2)))
    _assert_pair_exact_parity(x, y, k=k, mode=mode)
    if k == 40:
        _assert_pair_exact_parity(x[:, :1], y[:, :1], k=k, mode='auto')


@_GPU_SKIP
def test_gpu_parity_float32_inputs():
    """Float32 inputs match SciPy FP64 conversion cleanly."""
    rng = np.random.default_rng(777)
    X = rng.normal(size=(1000, 4)).astype(np.float32)
    _assert_matrix_parity(X, n_dims=2, k=5, atol=1e-14)

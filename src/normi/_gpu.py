# -*- coding: utf-8 -*-
"""CUDA GPU backend (native FP64 CuPy RawKernel) for NorMI."""

__all__ = ['is_gpu_available', 'kraskov_matrix_gpu']

import math
from dataclasses import dataclass

import numpy as np
from beartype import beartype
from beartype.typing import Dict, List, Optional, Tuple
from scipy.special import digamma
from tqdm import tqdm

from normi._typing import (
    Float2DArray,
    FloatMatrix,
    InvMeasureString,
    PositiveInt,
    PositiveMatrix,
)

# Crossover thresholds tuned empirically on NVIDIA L4.
KDTREE_N_THRESHOLD_SINGLE = 4096
KDTREE_N_THRESHOLD_BATCH = 8192
DEFAULT_LEAF_SIZE = 16
MAX_KDTREE_DEPTH = 20
_MAX_1D_BATCH_BYTES = 256 * 1024 * 1024
_MAX_SHARED_BYTES = 45 * 1024

_CUDA_SOURCE = r"""
#define CUDA_INF_F64 __longlong_as_double(0x7ff0000000000000LL)
#define MAX_REG_K 32
#define MAX_REG_D 32

__device__ __forceinline__ void heap_push_or_replace(
    double* heap,
    int k,
    int& count,
    double& r_max,
    double dist
) {
    if (count < k) {
        int idx = count++;
        heap[idx] = dist;
        while (idx > 0) {
            int parent = (idx - 1) >> 1;
            if (heap[parent] < heap[idx]) {
                double tmp = heap[parent];
                heap[parent] = heap[idx];
                heap[idx] = tmp;
                idx = parent;
            } else {
                break;
            }
        }
        if (count == k) {
            r_max = heap[0];
        }
    } else if (dist < r_max) {
        heap[0] = dist;
        int idx = 0;
        while (true) {
            int left = (idx << 1) + 1;
            if (left >= k) break;
            int right = left + 1;
            int largest = left;
            if (right < k && heap[right] > heap[left]) {
                largest = right;
            }
            if (heap[largest] > heap[idx]) {
                double tmp = heap[idx];
                heap[idx] = heap[largest];
                heap[largest] = tmp;
                idx = largest;
            } else {
                break;
            }
        }
        r_max = heap[0];
    }
}

__device__ __forceinline__ double finalize_radius(double r_max) {
    double r = nextafter(r_max, 0.0);
    if (r == 0.0) {
        r = 1e-15;
    }
    return r;
}

__device__ __forceinline__ int count_within_1d(
    const double* xs,
    int N,
    int pos,
    double r
) {
    double x0 = xs[pos];
    int lo = 0;
    int hi = pos;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (x0 - xs[mid] <= r) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    int left_idx = lo;

    lo = pos;
    hi = N - 1;
    while (lo < hi) {
        int mid = lo + ((hi - lo + 1) >> 1);
        if (xs[mid] - x0 <= r) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    int right_idx = lo;
    return right_idx - left_idx;
}

extern "C" __global__ void gather_1d_batch_kernel(
    const double* __restrict__ x_orig,
    const int* __restrict__ order,
    const int* __restrict__ pair_i,
    const int* __restrict__ pair_j,
    double* __restrict__ y_perm,
    int N,
    int B
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (p >= N || b >= B) return;
    int i = pair_i[b];
    int j = pair_j[b];
    int orig = order[(long long)i * N + p];
    y_perm[(long long)b * N + p] = x_orig[(long long)j * N + orig];
}

extern "C" __global__ void kraskov_1d_batch_kernel(
    const double* __restrict__ x_sorted,
    const int* __restrict__ order,
    const int* __restrict__ inv_order,
    const double* __restrict__ y_perm,
    const int* __restrict__ pair_i,
    const int* __restrict__ pair_j,
    double* __restrict__ heap_scratch,
    double* __restrict__ radii_out,
    int* __restrict__ nx_out,
    int* __restrict__ ny_out,
    int N,
    int B,
    int k
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (p >= N || b >= B) return;

    int i = pair_i[b];
    int j = pair_j[b];
    const double* xs_i = x_sorted + (long long)i * N;
    const double* xs_j = x_sorted + (long long)j * N;
    const int* ord_i = order + (long long)i * N;
    const int* inv_j = inv_order + (long long)j * N;
    const double* yp_arr = y_perm + (long long)b * N;

    double xp = xs_i[p];
    double yp = yp_arr[p];

    double reg_heap[MAX_REG_K];
    long long qid = (long long)b * N + p;
    double* heap = (k <= MAX_REG_K) ? reg_heap : (heap_scratch + qid * k);
    int count = 0;
    double r_max = CUDA_INF_F64;

    int left = p - 1;
    int right = p + 1;
    while (left >= 0 || right < N) {
        double dx_l = (left >= 0) ? (xp - xs_i[left]) : CUDA_INF_F64;
        double dx_r = (right < N) ? (xs_i[right] - xp) : CUDA_INF_F64;
        if (count == k && dx_l >= r_max && dx_r >= r_max) {
            break;
        }
        double dist;
        if (dx_l <= dx_r) {
            double dy = fabs(yp - yp_arr[left]);
            dist = (dx_l > dy) ? dx_l : dy;
            left--;
        } else {
            double dy = fabs(yp - yp_arr[right]);
            dist = (dx_r > dy) ? dx_r : dy;
            right++;
        }
        if (count < k || dist < r_max) {
            heap_push_or_replace(heap, k, count, r_max, dist);
        }
    }

    double r = finalize_radius(r_max);
    int orig = ord_i[p];
    int nx = count_within_1d(xs_i, N, p, r);
    int q = inv_j[orig];
    int ny = count_within_1d(xs_j, N, q, r);

    long long out_idx = (long long)b * N + orig;
    radii_out[out_idx] = r;
    nx_out[out_idx] = nx;
    ny_out[out_idx] = ny;
}

extern "C" __global__ void range_count_1d_kernel(
    const double* __restrict__ x_sorted,
    const int* __restrict__ order,
    const double* __restrict__ radii,
    int* __restrict__ counts_out,
    int N
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    int orig = order[p];
    double r = radii[orig];
    counts_out[orig] = count_within_1d(x_sorted, N, p, r);
}

extern "C" __global__ void tiled_knn_batch_kernel(
    const unsigned long long* __restrict__ x_ptrs,
    const unsigned long long* __restrict__ y_ptrs,
    double* __restrict__ heap_scratch,
    double* __restrict__ radii_out,
    int N,
    int B,
    int dx,
    int dy,
    int k,
    int tile_size
) {
    int tid = threadIdx.x;
    int p = blockIdx.x * blockDim.x + tid;
    int b = blockIdx.y;
    if (b >= B) return;

    const double* xi = (const double*)x_ptrs[b];
    const double* xj = (const double*)y_ptrs[b];

    double q_reg[MAX_REG_D];
    if (p < N) {
        for (int c = 0; c < dx && c < MAX_REG_D; c++) {
            q_reg[c] = xi[(long long)p * dx + c];
        }
        for (int c = 0; c < dy && (dx + c) < MAX_REG_D; c++) {
            q_reg[dx + c] = xj[(long long)p * dy + c];
        }
    }

    double reg_heap[MAX_REG_K];
    long long qid = (long long)b * N + p;
    double* heap = (k <= MAX_REG_K) ? reg_heap : (heap_scratch + qid * k);
    int count = 0;
    double r_max = CUDA_INF_F64;

    extern __shared__ double s_tile[];
    double* s_x = s_tile;
    double* s_y = s_tile + tile_size * dx;

    for (int t0 = 0; t0 < N; t0 += tile_size) {
        int t_len = min(tile_size, N - t0);
        for (int idx = tid; idx < t_len * dx; idx += blockDim.x) {
            int u = idx / dx;
            int c = idx % dx;
            s_x[idx] = xi[(long long)(t0 + u) * dx + c];
        }
        for (int idx = tid; idx < t_len * dy; idx += blockDim.x) {
            int u = idx / dy;
            int c = idx % dy;
            s_y[idx] = xj[(long long)(t0 + u) * dy + c];
        }
        __syncthreads();

        if (p < N) {
            for (int u = 0; u < t_len; u++) {
                if (t0 + u == p) continue;
                double dist = 0.0;
                for (int c = 0; c < dx; c++) {
                    double qv = (c < MAX_REG_D) ? q_reg[c] : xi[(long long)p * dx + c];
                    double d = fabs(qv - s_x[u * dx + c]);
                    if (d > dist) dist = d;
                    if (count == k && dist >= r_max) break;
                }
                if (count == k && dist >= r_max) continue;
                for (int c = 0; c < dy; c++) {
                    double qv = ((dx + c) < MAX_REG_D)
                        ? q_reg[dx + c]
                        : xj[(long long)p * dy + c];
                    double d = fabs(qv - s_y[u * dy + c]);
                    if (d > dist) dist = d;
                    if (count == k && dist >= r_max) break;
                }
                if (count < k || dist < r_max) {
                    heap_push_or_replace(heap, k, count, r_max, dist);
                }
            }
        }
        __syncthreads();
    }

    if (p < N) {
        radii_out[qid] = finalize_radius(r_max);
    }
}

extern "C" __global__ void tiled_range_count_batch_kernel(
    const unsigned long long* __restrict__ feat_ptrs,
    const double* __restrict__ radii_in,
    int* __restrict__ counts_out,
    int N,
    int B,
    int D,
    int tile_size
) {
    int tid = threadIdx.x;
    int p = blockIdx.x * blockDim.x + tid;
    int b = blockIdx.y;
    if (b >= B) return;

    const double* xp = (const double*)feat_ptrs[b];
    double q_reg[MAX_REG_D];
    double r = 0.0;
    if (p < N) {
        r = radii_in[(long long)b * N + p];
        for (int c = 0; c < D && c < MAX_REG_D; c++) {
            q_reg[c] = xp[(long long)p * D + c];
        }
    }

    int cnt = 0;
    extern __shared__ double s_tile[];

    for (int t0 = 0; t0 < N; t0 += tile_size) {
        int t_len = min(tile_size, N - t0);
        for (int idx = tid; idx < t_len * D; idx += blockDim.x) {
            int u = idx / D;
            int c = idx % D;
            s_tile[idx] = xp[(long long)(t0 + u) * D + c];
        }
        __syncthreads();

        if (p < N) {
            for (int u = 0; u < t_len; u++) {
                if (t0 + u == p) continue;
                bool inside = true;
                for (int c = 0; c < D; c++) {
                    double qv = (c < MAX_REG_D) ? q_reg[c] : xp[(long long)p * D + c];
                    if (fabs(qv - s_tile[u * D + c]) > r) {
                        inside = false;
                        break;
                    }
                }
                if (inside) cnt++;
            }
        }
        __syncthreads();
    }

    if (p < N) {
        counts_out[(long long)b * N + p] = cnt;
    }
}

extern "C" __global__ void kdtree_sort_keys_kernel(
    const double* __restrict__ x_a,
    const double* __restrict__ x_b,
    const int* __restrict__ perm,
    unsigned long long* __restrict__ keys,
    int N,
    int da,
    int db,
    int split_dim,
    int level
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    int orig = perm[i];
    double val;
    if (split_dim < da) {
        val = x_a[(long long)orig * da + split_dim];
    } else {
        val = x_b[(long long)orig * db + (split_dim - da)];
    }
    unsigned long long u = (unsigned long long)__double_as_longlong(val);
    unsigned long long mono = (u >> 63) ? ~u : (u ^ 0x8000000000000000ULL);
    if (level == 0) {
        keys[i] = mono;
    } else {
        unsigned long long node_id =
            (((unsigned long long)(i + 1) << level) - 1ULL) / (unsigned long long)N;
        keys[i] = (node_id << (64 - level)) | (mono >> level);
    }
}

extern "C" __global__ void kdtree_gather_pts_kernel(
    const double* __restrict__ x_a,
    const double* __restrict__ x_b,
    const int* __restrict__ perm,
    double* __restrict__ pts_sorted,
    int N,
    int da,
    int db
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= N) return;
    int orig = perm[s];
    int D = da + db;
    for (int c = 0; c < da; c++) {
        pts_sorted[(long long)s * D + c] = x_a[(long long)orig * da + c];
    }
    for (int c = 0; c < db; c++) {
        pts_sorted[(long long)s * D + da + c] = x_b[(long long)orig * db + c];
    }
}

extern "C" __global__ void kdtree_leaf_bbox_kernel(
    const double* __restrict__ pts_sorted,
    double* __restrict__ bbox_min,
    double* __restrict__ bbox_max,
    int* __restrict__ node_start,
    int* __restrict__ node_end,
    int N,
    int D,
    int L
) {
    int leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= L) return;

    int start = (int)(((long long)leaf * N) / L);
    int end = (int)(((long long)(leaf + 1) * N) / L);
    int node = (L - 1) + leaf;
    node_start[node] = start;
    node_end[node] = end;

    for (int c = 0; c < D; c++) {
        double lo = pts_sorted[(long long)start * D + c];
        double hi = lo;
        for (int u = start + 1; u < end; u++) {
            double v = pts_sorted[(long long)u * D + c];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        bbox_min[(long long)node * D + c] = lo;
        bbox_max[(long long)node * D + c] = hi;
    }
}

extern "C" __global__ void kdtree_internal_bbox_kernel(
    double* __restrict__ bbox_min,
    double* __restrict__ bbox_max,
    int* __restrict__ node_start,
    int* __restrict__ node_end,
    int D,
    int level
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_level = 1 << level;
    if (idx >= n_level) return;

    int node = (n_level - 1) + idx;
    int lc = (node << 1) + 1;
    int rc = lc + 1;
    node_start[node] = node_start[lc];
    node_end[node] = node_end[rc];

    for (int c = 0; c < D; c++) {
        double l_lo = bbox_min[(long long)lc * D + c];
        double r_lo = bbox_min[(long long)rc * D + c];
        double l_hi = bbox_max[(long long)lc * D + c];
        double r_hi = bbox_max[(long long)rc * D + c];
        bbox_min[(long long)node * D + c] = (l_lo < r_lo) ? l_lo : r_lo;
        bbox_max[(long long)node * D + c] = (l_hi > r_hi) ? l_hi : r_hi;
    }
}

__device__ __forceinline__ double box_dist_cheb(
    const double* q_reg,
    const double* pts_sorted,
    int s,
    const double* bbox_min,
    const double* bbox_max,
    int node,
    int D,
    int count,
    int k,
    double r_max
) {
    double bd = 0.0;
    for (int c = 0; c < D; c++) {
        double qv = (c < MAX_REG_D) ? q_reg[c] : pts_sorted[(long long)s * D + c];
        double lo = bbox_min[(long long)node * D + c];
        double hi = bbox_max[(long long)node * D + c];
        double d = 0.0;
        if (qv < lo) {
            d = lo - qv;
        } else if (qv > hi) {
            d = qv - hi;
        }
        if (d > bd) bd = d;
        if (count == k && bd >= r_max) break;
    }
    return bd;
}

extern "C" __global__ void kdtree_knn_kernel(
    const double* __restrict__ pts_sorted,
    const int* __restrict__ perm,
    const double* __restrict__ bbox_min,
    const double* __restrict__ bbox_max,
    const int* __restrict__ node_start,
    const int* __restrict__ node_end,
    double* __restrict__ heap_scratch,
    double* __restrict__ radii_out,
    int N,
    int D,
    int L,
    int k
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= N) return;

    double q_reg[MAX_REG_D];
    for (int c = 0; c < D && c < MAX_REG_D; c++) {
        q_reg[c] = pts_sorted[(long long)s * D + c];
    }

    double reg_heap[MAX_REG_K];
    double* heap = (k <= MAX_REG_K) ? reg_heap : (heap_scratch + (long long)s * k);
    int count = 0;
    double r_max = CUDA_INF_F64;

    int leaf_idx = (int)(((long long)(s + 1) * L - 1) / N);
    int own_leaf = (L - 1) + leaf_idx;

    int own_start = node_start[own_leaf];
    int own_end = node_end[own_leaf];
    for (int u = own_start; u < own_end; u++) {
        if (u == s) continue;
        double dist = 0.0;
        for (int c = 0; c < D; c++) {
            double qv = (c < MAX_REG_D) ? q_reg[c] : pts_sorted[(long long)s * D + c];
            double d = fabs(qv - pts_sorted[(long long)u * D + c]);
            if (d > dist) dist = d;
            if (count == k && dist >= r_max) break;
        }
        if (count < k || dist < r_max) {
            heap_push_or_replace(heap, k, count, r_max, dist);
        }
    }

    if (L > 1) {
        int stack_node[32];
        double stack_bd[32];
        int top = 0;
        stack_node[top] = 0;
        stack_bd[top] = 0.0;
        top++;

        while (top > 0) {
            int node = stack_node[--top];
            double bd = stack_bd[top];
            if (count == k && bd >= r_max) continue;

            if (node >= L - 1) {
                if (node == own_leaf) continue;
                int start = node_start[node];
                int end = node_end[node];
                for (int u = start; u < end; u++) {
                    double dist = 0.0;
                    for (int c = 0; c < D; c++) {
                        double qv = (c < MAX_REG_D)
                            ? q_reg[c]
                            : pts_sorted[(long long)s * D + c];
                        double d = fabs(qv - pts_sorted[(long long)u * D + c]);
                        if (d > dist) dist = d;
                        if (count == k && dist >= r_max) break;
                    }
                    if (count < k || dist < r_max) {
                        heap_push_or_replace(heap, k, count, r_max, dist);
                    }
                }
            } else {
                int lc = (node << 1) + 1;
                int rc = lc + 1;
                double bd_l = box_dist_cheb(
                    q_reg, pts_sorted, s, bbox_min, bbox_max, lc, D, count, k, r_max
                );
                double bd_r = box_dist_cheb(
                    q_reg, pts_sorted, s, bbox_min, bbox_max, rc, D, count, k, r_max
                );
                bool vl = (count < k || bd_l < r_max);
                bool vr = (count < k || bd_r < r_max);
                if (vl && vr) {
                    if (bd_l <= bd_r) {
                        stack_node[top] = rc; stack_bd[top] = bd_r; top++;
                        stack_node[top] = lc; stack_bd[top] = bd_l; top++;
                    } else {
                        stack_node[top] = lc; stack_bd[top] = bd_l; top++;
                        stack_node[top] = rc; stack_bd[top] = bd_r; top++;
                    }
                } else if (vl) {
                    stack_node[top] = lc; stack_bd[top] = bd_l; top++;
                } else if (vr) {
                    stack_node[top] = rc; stack_bd[top] = bd_r; top++;
                }
            }
        }
    }

    radii_out[perm[s]] = finalize_radius(r_max);
}

extern "C" __global__ void kdtree_range_count_kernel(
    const double* __restrict__ pts_sorted,
    const int* __restrict__ perm,
    const double* __restrict__ bbox_min,
    const double* __restrict__ bbox_max,
    const int* __restrict__ node_start,
    const int* __restrict__ node_end,
    const double* __restrict__ radii_in,
    int* __restrict__ counts_out,
    int N,
    int D,
    int L,
    int B
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (s >= N || b >= B) return;

    int orig = perm[s];
    double r = radii_in[(long long)b * N + orig];

    double q_reg[MAX_REG_D];
    for (int c = 0; c < D && c < MAX_REG_D; c++) {
        q_reg[c] = pts_sorted[(long long)s * D + c];
    }

    int cnt = 0;
    int stack[32];
    int top = 0;
    stack[top++] = 0;

    while (top > 0) {
        int node = stack[--top];
        bool disjoint = false;
        bool contained = true;

        for (int c = 0; c < D; c++) {
            double qv = (c < MAX_REG_D) ? q_reg[c] : pts_sorted[(long long)s * D + c];
            double lo = bbox_min[(long long)node * D + c];
            double hi = bbox_max[(long long)node * D + c];
            if (qv < lo) {
                if (lo - qv > r) {
                    disjoint = true;
                    break;
                }
            } else if (qv > hi) {
                if (qv - hi > r) {
                    disjoint = true;
                    break;
                }
            }
            if ((qv - lo > r) || (hi - qv > r)) {
                contained = false;
            }
        }

        if (disjoint) continue;
        if (contained) {
            cnt += (node_end[node] - node_start[node]);
            continue;
        }
        if (node < L - 1) {
            int lc = (node << 1) + 1;
            stack[top++] = lc + 1;
            stack[top++] = lc;
        } else {
            int start = node_start[node];
            int end = node_end[node];
            for (int u = start; u < end; u++) {
                bool inside = true;
                for (int c = 0; c < D; c++) {
                    double qv = (c < MAX_REG_D)
                        ? q_reg[c]
                        : pts_sorted[(long long)s * D + c];
                    if (fabs(qv - pts_sorted[(long long)u * D + c]) > r) {
                        inside = false;
                        break;
                    }
                }
                if (inside) cnt++;
            }
        }
    }

    counts_out[(long long)b * N + orig] = cnt - 1;
}
"""

_KERNEL_NAMES = (
    'gather_1d_batch_kernel',
    'kraskov_1d_batch_kernel',
    'range_count_1d_kernel',
    'tiled_knn_batch_kernel',
    'tiled_range_count_batch_kernel',
    'kdtree_sort_keys_kernel',
    'kdtree_gather_pts_kernel',
    'kdtree_leaf_bbox_kernel',
    'kdtree_internal_bbox_kernel',
    'kdtree_knn_kernel',
    'kdtree_range_count_kernel',
)

_KERNEL_CACHE: Dict[int, Dict[str, object]] = {}


@dataclass
class _OneDCache:
    """Cached 1D sorted marginal arrays on GPU."""

    x_orig: object
    x_sorted: object
    order: object
    inv_order: object
    feat_to_slot: Dict[int, int]


@dataclass
class _KDTreeGPU:
    """Flat complete-binary GPU KD-tree."""

    pts_sorted: object
    perm: object
    bbox_min: object
    bbox_max: object
    node_start: object
    node_end: object
    n_samples: int
    n_dims: int
    n_leaves: int


def _import_cupy():
    """Import CuPy or raise a clear ImportError."""
    try:
        import cupy as cp  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            'GPU backend requires CuPy (`pip install normi[gpu]`).',
        ) from exc
    return cp


def _require_gpu():
    """Return CuPy module after verifying an active CUDA device."""
    cp = _import_cupy()
    try:
        device_count = cp.cuda.runtime.getDeviceCount()
    except Exception as exc:
        raise ImportError('CUDA runtime is unavailable for GPU backend.') from exc
    if device_count < 1:
        raise ImportError('No CUDA GPU device detected for GPU backend.')
    return cp


def is_gpu_available() -> bool:
    """Return True if CuPy and at least one CUDA device are available."""
    try:
        _require_gpu()
    except Exception:
        return False
    return True


def _get_kernels(cp) -> Dict[str, object]:
    """Compile and cache CUDA RawKernels for the active CUDA device."""
    device_id = cp.cuda.Device().id
    if device_id not in _KERNEL_CACHE:
        module = cp.RawModule(code=_CUDA_SOURCE, options=('--std=c++14',))
        _KERNEL_CACHE[device_id] = {
            name: module.get_function(name) for name in _KERNEL_NAMES
        }
    return _KERNEL_CACHE[device_id]


def _cdiv(n: int, d: int) -> int:
    return (n + d - 1) // d


def _choose_tile_size(total_dim: int) -> int:
    max_tile = _MAX_SHARED_BYTES // (total_dim * 8)
    if max_tile >= 128:
        return 128
    if max_tile >= 64:
        return 64
    if max_tile >= 32:
        return 32
    return max(1, min(16, max_tile))


def _heap_scratch(cp, n_queries: int, k: int):
    if k <= 32:
        return cp.empty(1, dtype=cp.float64)
    return cp.empty((n_queries, k), dtype=cp.float64)


def _scale_nearest_neighbor_distance_gpu(
    cp,
    invariant_measure: InvMeasureString,
    n_dims: int,
    radii,
):
    """Apply invariant measure rescaling to GPU radii along the last axis."""
    if invariant_measure == 'radius':
        return radii / cp.mean(radii, axis=-1, keepdims=True)
    if invariant_measure == 'radius_median':
        return radii / cp.median(radii, axis=-1, keepdims=True)
    if invariant_measure == 'volume':
        denom = cp.mean(radii**n_dims, axis=-1, keepdims=True) ** (1.0 / n_dims)
        return radii / denom
    if invariant_measure == 'volume_median':
        denom = cp.median(radii**n_dims, axis=-1, keepdims=True) ** (1.0 / n_dims)
        return radii / denom
    if invariant_measure == 'volume_stable':
        n_samples = radii.shape[-1]
        radii_max = cp.max(radii, axis=-1, keepdims=True)
        denom_log = (
            -math.log(n_samples) / n_dims
            + cp.log(radii_max)
            + (1.0 / n_dims)
            * cp.log(
                cp.sum((radii / radii_max) ** n_dims, axis=-1, keepdims=True),
            )
        )
        return radii / cp.exp(denom_log)
    if invariant_measure == 'kraskov':
        return radii
    raise NotImplementedError(
        f'Selected invariant measure {invariant_measure} is not implemented.',
    )


def _compute_metrics_from_counts_gpu(
    cp,
    radii,
    nx,
    ny,
    dx: int,
    dy: int,
    k: int,
    invariant_measure: InvMeasureString,
    digamma_lut,
):
    """Compute (mi, hxy, hx, hy) on GPU from radii and marginal counts."""
    n_samples = radii.shape[-1]
    scaled = _scale_nearest_neighbor_distance_gpu(
        cp,
        invariant_measure=invariant_measure,
        n_dims=dx + dy,
        radii=radii,
    )
    mean_log_eps = cp.mean(cp.log(scaled), axis=-1)
    digamma_n = digamma_lut[n_samples - 1]
    digamma_k = digamma_lut[k - 1]
    digamma_nx = cp.mean(digamma_lut[nx], axis=-1)
    digamma_ny = cp.mean(digamma_lut[ny], axis=-1)

    mi = cp.maximum(digamma_n + digamma_k - digamma_nx - digamma_ny, 0.0)
    hxy = digamma_n - digamma_k + (dx + dy) * mean_log_eps
    hx = digamma_n - digamma_nx + dx * mean_log_eps
    hy = digamma_n - digamma_ny + dy * mean_log_eps
    return mi, hxy, hx, hy


def _build_1d_cache(cp, X_gpu: List[object], feat_ids: List[int]) -> _OneDCache:
    """Precompute sorted arrays and inverse permutations for 1D features."""
    n_1d = len(feat_ids)
    n_samples = X_gpu[feat_ids[0]].shape[0]
    x_orig = cp.empty((n_1d, n_samples), dtype=cp.float64)
    x_sorted = cp.empty((n_1d, n_samples), dtype=cp.float64)
    order = cp.empty((n_1d, n_samples), dtype=cp.int32)
    inv_order = cp.empty((n_1d, n_samples), dtype=cp.int32)
    arange_n = cp.arange(n_samples, dtype=cp.int32)
    feat_to_slot: Dict[int, int] = {}

    for slot, fid in enumerate(feat_ids):
        feat_to_slot[fid] = slot
        col = X_gpu[fid][:, 0]
        ord_col = cp.argsort(col, kind='stable').astype(cp.int32)
        x_orig[slot] = col
        order[slot] = ord_col
        x_sorted[slot] = col[ord_col]
        inv_order[slot, ord_col] = arange_n

    return _OneDCache(
        x_orig=x_orig,
        x_sorted=x_sorted,
        order=order,
        inv_order=inv_order,
        feat_to_slot=feat_to_slot,
    )


def _run_1d_batch(
    cp,
    kernels: Dict[str, object],
    cache_1d: _OneDCache,
    pairs: List[Tuple[int, int]],
    n_samples: int,
    k: int,
):
    """Run batched 1D early-exit sweep + exact binary search on GPU."""
    n_pairs = len(pairs)
    pair_i = cp.asarray(
        [cache_1d.feat_to_slot[i] for i, _ in pairs],
        dtype=cp.int32,
    )
    pair_j = cp.asarray(
        [cache_1d.feat_to_slot[j] for _, j in pairs],
        dtype=cp.int32,
    )
    y_perm = cp.empty((n_pairs, n_samples), dtype=cp.float64)
    radii = cp.empty((n_pairs, n_samples), dtype=cp.float64)
    nx = cp.empty((n_pairs, n_samples), dtype=cp.int32)
    ny = cp.empty((n_pairs, n_samples), dtype=cp.int32)
    scratch = _heap_scratch(cp, n_pairs * n_samples, k)

    block_gather = (256, 1, 1)
    grid_gather = (_cdiv(n_samples, 256), n_pairs, 1)
    kernels['gather_1d_batch_kernel'](
        grid_gather,
        block_gather,
        (
            cache_1d.x_orig,
            cache_1d.order,
            pair_i,
            pair_j,
            y_perm,
            np.int32(n_samples),
            np.int32(n_pairs),
        ),
    )

    block_sweep = (128, 1, 1)
    grid_sweep = (_cdiv(n_samples, 128), n_pairs, 1)
    kernels['kraskov_1d_batch_kernel'](
        grid_sweep,
        block_sweep,
        (
            cache_1d.x_sorted,
            cache_1d.order,
            cache_1d.inv_order,
            y_perm,
            pair_i,
            pair_j,
            scratch,
            radii,
            nx,
            ny,
            np.int32(n_samples),
            np.int32(n_pairs),
            np.int32(k),
        ),
    )
    return radii, nx, ny


def _range_count_1d(
    cp,
    kernels: Dict[str, object],
    cache_1d: _OneDCache,
    feat_id: int,
    radii,
):
    """Exact 1D binary-search range count on cached sorted array."""
    slot = cache_1d.feat_to_slot[feat_id]
    n_samples = radii.shape[0]
    counts = cp.empty(n_samples, dtype=cp.int32)
    block = (256, 1, 1)
    grid = (_cdiv(n_samples, 256), 1, 1)
    kernels['range_count_1d_kernel'](
        grid,
        block,
        (
            cache_1d.x_sorted[slot],
            cache_1d.order[slot],
            radii,
            counts,
            np.int32(n_samples),
        ),
    )
    return counts


def _build_kdtree(
    cp,
    kernels: Dict[str, object],
    x_a,
    x_b=None,
    leaf_size: int = DEFAULT_LEAF_SIZE,
) -> _KDTreeGPU:
    """Build a complete-binary flat GPU KD-tree for `x_a` or `(x_a, x_b)`."""
    n_samples, da = x_a.shape
    if x_b is None:
        db = 0
        x_b_ref = x_a
    else:
        db = x_b.shape[1]
        x_b_ref = x_b
    total_dim = da + db

    raw_depth = int(math.floor(math.log2(max(1, n_samples // leaf_size))))
    depth = max(0, min(MAX_KDTREE_DEPTH, raw_depth))
    n_leaves = 1 << depth
    num_nodes = 2 * n_leaves - 1

    perm = cp.arange(n_samples, dtype=cp.int32)
    keys = cp.empty(n_samples, dtype=cp.uint64)
    block = (256, 1, 1)
    grid_pts = (_cdiv(n_samples, 256), 1, 1)

    for level in range(depth):
        split_dim = level % total_dim
        kernels['kdtree_sort_keys_kernel'](
            grid_pts,
            block,
            (
                x_a,
                x_b_ref,
                perm,
                keys,
                np.int32(n_samples),
                np.int32(da),
                np.int32(db),
                np.int32(split_dim),
                np.int32(level),
            ),
        )
        perm = perm[cp.argsort(keys)]

    pts_sorted = cp.empty((n_samples, total_dim), dtype=cp.float64)
    kernels['kdtree_gather_pts_kernel'](
        grid_pts,
        block,
        (
            x_a,
            x_b_ref,
            perm,
            pts_sorted,
            np.int32(n_samples),
            np.int32(da),
            np.int32(db),
        ),
    )

    bbox_min = cp.empty((num_nodes, total_dim), dtype=cp.float64)
    bbox_max = cp.empty((num_nodes, total_dim), dtype=cp.float64)
    node_start = cp.empty(num_nodes, dtype=cp.int32)
    node_end = cp.empty(num_nodes, dtype=cp.int32)

    kernels['kdtree_leaf_bbox_kernel'](
        (_cdiv(n_leaves, 256), 1, 1),
        block,
        (
            pts_sorted,
            bbox_min,
            bbox_max,
            node_start,
            node_end,
            np.int32(n_samples),
            np.int32(total_dim),
            np.int32(n_leaves),
        ),
    )

    for level in range(depth - 1, -1, -1):
        n_level = 1 << level
        kernels['kdtree_internal_bbox_kernel'](
            (_cdiv(n_level, 256), 1, 1),
            block,
            (
                bbox_min,
                bbox_max,
                node_start,
                node_end,
                np.int32(total_dim),
                np.int32(level),
            ),
        )

    return _KDTreeGPU(
        pts_sorted=pts_sorted,
        perm=perm,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        node_start=node_start,
        node_end=node_end,
        n_samples=n_samples,
        n_dims=total_dim,
        n_leaves=n_leaves,
    )


def _kdtree_knn(cp, kernels: Dict[str, object], tree: _KDTreeGPU, k: int):
    """Run exact Chebyshev k-NN query on a flat GPU KD-tree."""
    n_samples = tree.n_samples
    radii = cp.empty(n_samples, dtype=cp.float64)
    scratch = _heap_scratch(cp, n_samples, k)
    kernels['kdtree_knn_kernel'](
        (_cdiv(n_samples, 128), 1, 1),
        (128, 1, 1),
        (
            tree.pts_sorted,
            tree.perm,
            tree.bbox_min,
            tree.bbox_max,
            tree.node_start,
            tree.node_end,
            scratch,
            radii,
            np.int32(n_samples),
            np.int32(tree.n_dims),
            np.int32(tree.n_leaves),
            np.int32(k),
        ),
    )
    return radii


def _kdtree_range_count(cp, kernels: Dict[str, object], tree: _KDTreeGPU, radii):
    """Run exact closed-ball Chebyshev range counting on a cached GPU KD-tree."""
    if radii.ndim == 1:
        batch_size = 1
        radii_2d = radii[None, :]
    else:
        batch_size = radii.shape[0]
        radii_2d = radii

    counts = cp.empty((batch_size, tree.n_samples), dtype=cp.int32)
    kernels['kdtree_range_count_kernel'](
        (_cdiv(tree.n_samples, 128), batch_size, 1),
        (128, 1, 1),
        (
            tree.pts_sorted,
            tree.perm,
            tree.bbox_min,
            tree.bbox_max,
            tree.node_start,
            tree.node_end,
            radii_2d,
            counts,
            np.int32(tree.n_samples),
            np.int32(tree.n_dims),
            np.int32(tree.n_leaves),
            np.int32(batch_size),
        ),
    )
    return counts[0] if radii.ndim == 1 else counts


def _tiled_knn_batch(
    cp,
    kernels: Dict[str, object],
    x_list: List[object],
    y_list: List[object],
    dx: int,
    dy: int,
    k: int,
):
    """Run batched tiled shared-memory Chebyshev k-NN."""
    n_pairs = len(x_list)
    n_samples = x_list[0].shape[0]
    x_ptrs = cp.asarray([arr.data.ptr for arr in x_list], dtype=cp.uint64)
    y_ptrs = cp.asarray([arr.data.ptr for arr in y_list], dtype=cp.uint64)
    radii = cp.empty((n_pairs, n_samples), dtype=cp.float64)
    scratch = _heap_scratch(cp, n_pairs * n_samples, k)
    tile_size = _choose_tile_size(dx + dy)
    shared_bytes = tile_size * (dx + dy) * 8

    kernels['tiled_knn_batch_kernel'](
        (_cdiv(n_samples, 128), n_pairs, 1),
        (128, 1, 1),
        (
            x_ptrs,
            y_ptrs,
            scratch,
            radii,
            np.int32(n_samples),
            np.int32(n_pairs),
            np.int32(dx),
            np.int32(dy),
            np.int32(k),
            np.int32(tile_size),
        ),
        shared_mem=shared_bytes,
    )
    return radii


def _tiled_range_count_batch(
    cp,
    kernels: Dict[str, object],
    feat_list: List[object],
    radii_batch,
    dim: int,
):
    """Run batched tiled shared-memory closed-ball Chebyshev range counting."""
    n_queries = len(feat_list)
    n_samples = feat_list[0].shape[0]
    feat_ptrs = cp.asarray([arr.data.ptr for arr in feat_list], dtype=cp.uint64)
    counts = cp.empty((n_queries, n_samples), dtype=cp.int32)
    tile_size = _choose_tile_size(dim)
    shared_bytes = tile_size * dim * 8

    kernels['tiled_range_count_batch_kernel'](
        (_cdiv(n_samples, 128), n_queries, 1),
        (128, 1, 1),
        (
            feat_ptrs,
            radii_batch,
            counts,
            np.int32(n_samples),
            np.int32(n_queries),
            np.int32(dim),
            np.int32(tile_size),
        ),
        shared_mem=shared_bytes,
    )
    return counts


def _should_use_kdtree(n_samples: int, n_pairs: int = 1) -> bool:
    threshold = KDTREE_N_THRESHOLD_SINGLE if n_pairs <= 1 else KDTREE_N_THRESHOLD_BATCH
    return n_samples >= threshold


def _marginal_count_gpu(
    cp,
    kernels: Dict[str, object],
    X_gpu: List[object],
    feat_id: int,
    radii,
    cache_1d: Optional[_OneDCache],
    tree_cache: Dict[int, _KDTreeGPU],
    use_kdtree: bool,
):
    """Compute exact marginal range counts `nx` or `ny` for one feature."""
    dim = X_gpu[feat_id].shape[1]
    if dim == 1 and cache_1d is not None:
        return _range_count_1d(cp, kernels, cache_1d, feat_id, radii)
    if use_kdtree and feat_id in tree_cache:
        return _kdtree_range_count(cp, kernels, tree_cache[feat_id], radii)
    return _tiled_range_count_batch(
        cp,
        kernels,
        [X_gpu[feat_id]],
        radii[None, :],
        dim,
    )[0]


@beartype
def _kraskov_pair_diagnostics_gpu(
    x: Float2DArray,
    y: Float2DArray,
    k: PositiveInt,
    mode: str = 'auto',
    leaf_size: PositiveInt = DEFAULT_LEAF_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(radii, nx, ny)` on CPU for parity and ablation diagnostics."""
    if mode not in ('auto', 'tiled', 'kdtree'):
        raise ValueError(f'Unknown diagnostic mode: {mode}')

    cp = _require_gpu()
    kernels = _get_kernels(cp)
    x_gpu = cp.asarray(np.ascontiguousarray(x, dtype=np.float64))
    y_gpu = cp.asarray(np.ascontiguousarray(y, dtype=np.float64))
    n_samples, dx = x_gpu.shape
    dy = y_gpu.shape[1]

    if mode == 'auto' and dx == 1 and dy == 1:
        cache_1d = _build_1d_cache(cp, [x_gpu, y_gpu], [0, 1])
        radii, nx, ny = _run_1d_batch(
            cp,
            kernels,
            cache_1d,
            [(0, 1)],
            n_samples,
            k,
        )
        return cp.asnumpy(radii[0]), cp.asnumpy(nx[0]), cp.asnumpy(ny[0])

    use_kdtree = (mode == 'kdtree') or (
        mode == 'auto' and _should_use_kdtree(n_samples, 1)
    )
    if use_kdtree:
        joint_tree = _build_kdtree(cp, kernels, x_gpu, y_gpu, leaf_size=leaf_size)
        radii = _kdtree_knn(cp, kernels, joint_tree, k)
        tx = _build_kdtree(cp, kernels, x_gpu, leaf_size=leaf_size)
        ty = _build_kdtree(cp, kernels, y_gpu, leaf_size=leaf_size)
        nx = _kdtree_range_count(cp, kernels, tx, radii)
        ny = _kdtree_range_count(cp, kernels, ty, radii)
    else:
        radii = _tiled_knn_batch(cp, kernels, [x_gpu], [y_gpu], dx, dy, k)[0]
        nx = _tiled_range_count_batch(cp, kernels, [x_gpu], radii[None, :], dx)[0]
        ny = _tiled_range_count_batch(cp, kernels, [y_gpu], radii[None, :], dy)[0]

    return cp.asnumpy(radii), cp.asnumpy(nx), cp.asnumpy(ny)


def _process_1d_pairs(
    cp,
    kernels: Dict[str, object],
    cache_1d: _OneDCache,
    pairs_1d: List[Tuple[int, int]],
    n_samples: int,
    k: int,
    invariant_measure: InvMeasureString,
    digamma_lut,
    matrices: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    pb,
) -> None:
    """Process all `(d_i == 1, d_j == 1)` pairs in VRAM-safe batches."""
    mi_mat, hxy_mat, hx_mat, hy_mat = matrices
    batch_cap = max(1, min(len(pairs_1d), _MAX_1D_BATCH_BYTES // (n_samples * 8)))

    for start in range(0, len(pairs_1d), batch_cap):
        batch = pairs_1d[start : start + batch_cap]
        radii, nx, ny = _run_1d_batch(
            cp,
            kernels,
            cache_1d,
            batch,
            n_samples,
            k,
        )
        mi_b, hxy_b, hx_b, hy_b = _compute_metrics_from_counts_gpu(
            cp,
            radii,
            nx,
            ny,
            1,
            1,
            k,
            invariant_measure,
            digamma_lut,
        )
        mi_cpu = cp.asnumpy(mi_b)
        hxy_cpu = cp.asnumpy(hxy_b)
        hx_cpu = cp.asnumpy(hx_b)
        hy_cpu = cp.asnumpy(hy_b)
        for b_idx, (i, j) in enumerate(batch):
            mi_mat[i, j] = mi_mat[j, i] = mi_cpu[b_idx]
            hxy_mat[i, j] = hxy_mat[j, i] = hxy_cpu[b_idx]
            hx_mat[i, j] = hx_mat[j, i] = hx_cpu[b_idx]
            hy_mat[i, j] = hy_mat[j, i] = hy_cpu[b_idx]
            pb.update()


def _process_nd_tiled_batch(
    cp,
    kernels: Dict[str, object],
    X_gpu: List[object],
    batch: List[Tuple[int, int]],
    dx: int,
    dy: int,
    cache_1d: Optional[_OneDCache],
    k: int,
    invariant_measure: InvMeasureString,
    digamma_lut,
    matrices: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    pb,
) -> None:
    """Process a same-(dx, dy) batch of pairs using tiled shared-memory kernels."""
    mi_mat, hxy_mat, hx_mat, hy_mat = matrices
    radii = _tiled_knn_batch(
        cp,
        kernels,
        [X_gpu[i] for i, _ in batch],
        [X_gpu[j] for _, j in batch],
        dx,
        dy,
        k,
    )
    if dx == 1 and cache_1d is not None:
        nx = cp.stack(
            [
                _range_count_1d(cp, kernels, cache_1d, i, radii[b_idx])
                for b_idx, (i, _) in enumerate(batch)
            ],
            axis=0,
        )
    else:
        nx = _tiled_range_count_batch(
            cp,
            kernels,
            [X_gpu[i] for i, _ in batch],
            radii,
            dx,
        )

    if dy == 1 and cache_1d is not None:
        ny = cp.stack(
            [
                _range_count_1d(cp, kernels, cache_1d, j, radii[b_idx])
                for b_idx, (_, j) in enumerate(batch)
            ],
            axis=0,
        )
    else:
        ny = _tiled_range_count_batch(
            cp,
            kernels,
            [X_gpu[j] for _, j in batch],
            radii,
            dy,
        )

    mi_b, hxy_b, hx_b, hy_b = _compute_metrics_from_counts_gpu(
        cp,
        radii,
        nx,
        ny,
        dx,
        dy,
        k,
        invariant_measure,
        digamma_lut,
    )
    mi_cpu = cp.asnumpy(mi_b)
    hxy_cpu = cp.asnumpy(hxy_b)
    hx_cpu = cp.asnumpy(hx_b)
    hy_cpu = cp.asnumpy(hy_b)
    for b_idx, (i, j) in enumerate(batch):
        mi_mat[i, j] = mi_mat[j, i] = mi_cpu[b_idx]
        hxy_mat[i, j] = hxy_mat[j, i] = hxy_cpu[b_idx]
        hx_mat[i, j] = hx_mat[j, i] = hx_cpu[b_idx]
        hy_mat[i, j] = hy_mat[j, i] = hy_cpu[b_idx]
        pb.update()


def _process_nd_pairs(
    cp,
    kernels: Dict[str, object],
    X_gpu: List[object],
    pairs_nd: List[Tuple[int, int]],
    cache_1d: Optional[_OneDCache],
    tree_cache: Dict[int, _KDTreeGPU],
    n_samples: int,
    k: int,
    invariant_measure: InvMeasureString,
    digamma_lut,
    matrices: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    pb,
) -> None:
    """Process pairs with at least one feature of dimension >= 2."""
    mi_mat, hxy_mat, hx_mat, hy_mat = matrices
    tiled_groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    kdtree_pairs: List[Tuple[int, int]] = []

    n_nd = len(pairs_nd)
    for i, j in pairs_nd:
        dx = X_gpu[i].shape[1]
        dy = X_gpu[j].shape[1]
        if _should_use_kdtree(n_samples, n_nd):
            kdtree_pairs.append((i, j))
        else:
            tiled_groups.setdefault((dx, dy), []).append((i, j))

    for (dx, dy), group_pairs in tiled_groups.items():
        batch_cap = max(
            1,
            min(len(group_pairs), _MAX_1D_BATCH_BYTES // (n_samples * 8)),
        )
        for start in range(0, len(group_pairs), batch_cap):
            _process_nd_tiled_batch(
                cp,
                kernels,
                X_gpu,
                group_pairs[start : start + batch_cap],
                dx,
                dy,
                cache_1d,
                k,
                invariant_measure,
                digamma_lut,
                matrices,
                pb,
            )

    for i, j in kdtree_pairs:
        dx = X_gpu[i].shape[1]
        dy = X_gpu[j].shape[1]
        joint_tree = _build_kdtree(cp, kernels, X_gpu[i], X_gpu[j])
        radii = _kdtree_knn(cp, kernels, joint_tree, k)
        nx = _marginal_count_gpu(
            cp,
            kernels,
            X_gpu,
            i,
            radii,
            cache_1d,
            tree_cache,
            True,
        )
        ny = _marginal_count_gpu(
            cp,
            kernels,
            X_gpu,
            j,
            radii,
            cache_1d,
            tree_cache,
            True,
        )
        mi_ij, hxy_ij, hx_ij, hy_ij = _compute_metrics_from_counts_gpu(
            cp,
            radii,
            nx,
            ny,
            dx,
            dy,
            k,
            invariant_measure,
            digamma_lut,
        )
        mi_mat[i, j] = mi_mat[j, i] = float(mi_ij)
        hxy_mat[i, j] = hxy_mat[j, i] = float(hxy_ij)
        hx_mat[i, j] = hx_mat[j, i] = float(hx_ij)
        hy_mat[i, j] = hy_mat[j, i] = float(hy_ij)
        pb.update()


@beartype
def kraskov_matrix_gpu(
    X: List[Float2DArray],
    n_neighbors: PositiveInt,
    invariant_measure: InvMeasureString,
    verbose: bool = True,
) -> Tuple[PositiveMatrix, FloatMatrix, FloatMatrix, FloatMatrix]:
    """Estimate pairwise MI and entropy matrices on CUDA GPU in FP64."""
    cp = _require_gpu()
    kernels = _get_kernels(cp)

    n_features = len(X)
    n_samples = X[0].shape[0]
    X_gpu = [cp.asarray(np.ascontiguousarray(xi, dtype=np.float64)) for xi in X]
    digamma_lut = cp.asarray(digamma(np.arange(1, n_samples + 1, dtype=np.float64)))

    mi = np.ones((n_features, n_features), dtype=np.float64)
    hxy = np.ones((n_features, n_features), dtype=np.float64)
    hx = np.ones((n_features, n_features), dtype=np.float64)
    hy = np.ones((n_features, n_features), dtype=np.float64)
    matrices = (mi, hxy, hx, hy)

    feat_1d = [idx for idx, xi in enumerate(X_gpu) if xi.shape[1] == 1]
    cache_1d = _build_1d_cache(cp, X_gpu, feat_1d) if feat_1d else None

    pairs_1d: List[Tuple[int, int]] = []
    pairs_nd: List[Tuple[int, int]] = []
    for i in range(n_features):
        for j in range(i + 1, n_features):
            if X_gpu[i].shape[1] == 1 and X_gpu[j].shape[1] == 1:
                pairs_1d.append((i, j))
            else:
                pairs_nd.append((i, j))

    tree_cache: Dict[int, _KDTreeGPU] = {}
    if pairs_nd and _should_use_kdtree(n_samples, len(pairs_nd)):
        needed_nd = {
            idx for pair in pairs_nd for idx in pair if X_gpu[idx].shape[1] >= 2
        }
        for fid in sorted(needed_nd):
            tree_cache[fid] = _build_kdtree(cp, kernels, X_gpu[fid])

    pb = tqdm(
        total=len(pairs_1d) + len(pairs_nd),
        disable=not verbose,
        desc='NMI Estimation',
    )
    if pairs_1d and cache_1d is not None:
        _process_1d_pairs(
            cp,
            kernels,
            cache_1d,
            pairs_1d,
            n_samples,
            n_neighbors,
            invariant_measure,
            digamma_lut,
            matrices,
            pb,
        )
    if pairs_nd:
        _process_nd_pairs(
            cp,
            kernels,
            X_gpu,
            pairs_nd,
            cache_1d,
            tree_cache,
            n_samples,
            n_neighbors,
            invariant_measure,
            digamma_lut,
            matrices,
            pb,
        )
    pb.close()
    return mi, hxy, hx, hy

from collections.abc import Iterator
from contextlib import contextmanager

import cupy as cp
import numpy as np
from cupy._core import _accelerator
from numba import njit


@njit(fastmath=False)
def dot_product_scalar(a: np.ndarray, b: np.ndarray) -> float:
    """Plain loop. One multiply-add per instruction: no SIMD."""
    acc = np.float32(0.0)
    for i in range(a.shape[0]):
        acc += a[i] * b[i]
    return acc


@njit(fastmath=True)
def dot_product_avx(a: np.ndarray, b: np.ndarray) -> float:
    """Same loop, but the compiler may reorder the additions,
    which lets it use AVX2 (8 floats per instruction)."""
    acc = np.float32(0.0)
    for i in range(a.shape[0]):
        acc += a[i] * b[i]
    return acc


def dot_product_gpu(a: cp.ndarray, b: cp.ndarray) -> float:
    """CuPy's built-in dot on the GPU. a and b must already be on the GPU (cp.asarray).

    Run with CUPY_ACCELERATORS=cub: on this ROCm build, the default reduction
    path is ~17x slower (65 ms vs 3.9 ms for 50M float32).
    """
    # float() copies the result to the CPU, which waits for the GPU to finish.
    return float(cp.dot(a, b))


@contextmanager
def _cub_accelerators() -> Iterator[None]:
    """Temporarily route CuPy reductions and routines through CUB (hipCUB on ROCm).

    Same effect as CUPY_ACCELERATORS=cub, but switched at runtime and only inside
    the `with` block. Uses CuPy's private _accelerator module (no public API exists).
    """
    old_routine = _accelerator.get_routine_accelerators()
    old_reduction = _accelerator.get_reduction_accelerators()
    _accelerator.set_routine_accelerators(["cub"])
    _accelerator.set_reduction_accelerators(["cub"])
    try:
        yield
    finally:
        _accelerator.set_routine_accelerators([_ACCELERATOR_NAMES[x] for x in old_routine])
        _accelerator.set_reduction_accelerators([_ACCELERATOR_NAMES[x] for x in old_reduction])


# get_*_accelerators() returns integer ids, but set_*_accelerators() takes names.
_ACCELERATOR_NAMES = {
    _accelerator.ACCELERATOR_CUB: "cub",
    _accelerator.ACCELERATOR_CUTENSOR: "cutensor",
    _accelerator.ACCELERATOR_CUTENSORNET: "cutensornet",
}


def dot_product_gpu_rocm_fixed(a: cp.ndarray, b: cp.ndarray) -> float:
    """cp.dot with CUB enabled, so it is fast on ROCm without setting CUPY_ACCELERATORS."""
    with _cub_accelerators():
        return float(cp.dot(a, b))

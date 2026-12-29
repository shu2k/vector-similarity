"""CPU implementations. No GPU imports here, so this module loads on every machine."""

import numpy as np
from numba import njit


@njit(fastmath=False)
def dot_product_scalar(a: np.ndarray, b: np.ndarray) -> float:
    """Plain loop. One multiply-add per instruction: no SIMD."""
    acc = np.float32(0.0)
    for i in range(a.shape[0]):
        acc += a[i] * b[i]
    return acc


@njit(fastmath=True)
def dot_product_simd(a: np.ndarray, b: np.ndarray) -> float:
    """Same loop, but the compiler may reorder the additions, which lets it use SIMD.
    LLVM picks the width for the CPU it runs on: AVX2 (8 floats per instruction) or
    AVX-512 (16) on x86, NEON (4) on Apple silicon."""
    acc = np.float32(0.0)
    for i in range(a.shape[0]):
        acc += a[i] * b[i]
    return acc

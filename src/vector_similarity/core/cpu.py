"""CPU implementations. No GPU imports here, so this module loads on every machine."""

import math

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


@njit(fastmath=False)
def cosine_similarity_scalar(a: np.ndarray, b: np.ndarray) -> float:
    """Plain loop: a·b / (|a| |b|), with all three sums in one pass. No SIMD."""
    dot = np.float32(0.0)
    norm_a = np.float32(0.0)
    norm_b = np.float32(0.0)

    for i in range(a.shape[0]):
        dot += a[i] * b[i]
        norm_a += a[i] * a[i]
        norm_b += b[i] * b[i]

    if norm_a == 0.0 or norm_b == 0.0:
        return np.float32(0.0)  # undefined for a zero vector

    return dot / (np.sqrt(norm_a) * np.sqrt(norm_b))


@njit(fastmath=True)
def cosine_similarity_simd(a: np.ndarray, b: np.ndarray) -> float:
    """Same loop, but the compiler may reorder the additions, which lets it use SIMD."""
    dot = np.float32(0.0)
    norm_a = np.float32(0.0)
    norm_b = np.float32(0.0)

    for i in range(a.shape[0]):
        dot += a[i] * b[i]
        norm_a += a[i] * a[i]
        norm_b += b[i] * b[i]

    if norm_a == 0.0 or norm_b == 0.0:
        return np.float32(0.0)  # undefined for a zero vector

    return dot / (np.sqrt(norm_a) * np.sqrt(norm_b))


def cosine_similarity_numpy(a: np.ndarray, b: np.ndarray) -> float:
    """a·b / (|a| |b|), built from three np.dot calls. No @njit: BLAS does the work."""
    dot = np.dot(a, b)
    norm_a = math.sqrt(np.dot(a, a))
    norm_b = math.sqrt(np.dot(b, b))

    if norm_a == 0 or norm_b == 0:
        return np.float32(0.0)  # undefined for a zero vector

    return float(dot / (norm_a * norm_b))


@njit(fastmath=False)
def euclidean_distance_scalar(a: np.ndarray, b: np.ndarray) -> float:
    """Plain loop: sqrt(sum((a - b)^2)). No SIMD."""
    acc = np.float32(0.0)

    for i in range(a.shape[0]):
        diff = a[i] - b[i]
        acc += diff * diff

    return np.sqrt(acc)


@njit(fastmath=True)
def euclidean_distance_simd(a: np.ndarray, b: np.ndarray) -> float:
    """Same loop, but the compiler may reorder the additions, which lets it use SIMD."""
    acc = np.float32(0.0)

    for i in range(a.shape[0]):
        diff = a[i] - b[i]
        acc += diff * diff

    return np.sqrt(acc)


def euclidean_distance_numpy(a: np.ndarray, b: np.ndarray) -> float:
    """Subtract into a temporary array, then dot it with itself."""
    diff = a - b
    return math.sqrt(np.dot(diff, diff))


@njit(fastmath=False)
def manhattan_distance_scalar(a: np.ndarray, b: np.ndarray) -> float:
    """Plain loop: sum(|a - b|). No SIMD."""
    acc = np.float32(0.0)

    for i in range(a.shape[0]):
        diff = a[i] - b[i]
        acc += abs(diff)

    return acc


@njit(fastmath=True)
def manhattan_distance_simd(a: np.ndarray, b: np.ndarray) -> float:
    """Same loop, but the compiler may reorder the additions, which lets it use SIMD."""
    acc = np.float32(0.0)

    for i in range(a.shape[0]):
        diff = a[i] - b[i]
        acc += abs(diff)

    return acc


def manhattan_distance_numpy(a: np.ndarray, b: np.ndarray) -> float:
    """Subtract, take absolute values, then sum: three passes over the data."""
    diff = a - b

    return float(np.sum(np.abs(diff)))

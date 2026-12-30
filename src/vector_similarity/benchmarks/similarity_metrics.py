import os

import numpy as np
import simsimd

from vector_similarity.benchmarks._utils import bench, make_vectors, print_header, print_results
from vector_similarity.core.backends import get_backend
from vector_similarity.core.cpu import (
    cosine_similarity_numpy,
    cosine_similarity_scalar,
    cosine_similarity_simd,
    dot_product_scalar,
    dot_product_simd,
    euclidean_distance_numpy,
    euclidean_distance_scalar,
    euclidean_distance_simd,
    manhattan_distance_numpy,
    manhattan_distance_scalar,
    manhattan_distance_simd,
)

BASELINE = "numba scalar (no SIMD)"

# Memory-bound, cache-bound, and a typical embedding length.
SIZES = [(50_000_000, 1), (100_000, 10_000), (1_536, 10_000)]

# Algorithm -> label -> function(a, b). Each group needs a BASELINE entry.
CPU_IMPLEMENTATIONS = {
    "dot product": {
        BASELINE: dot_product_scalar,
        "numba fastmath (SIMD)": dot_product_simd,
        "numpy dot": np.dot,
        "simsimd": simsimd.dot,
    },
    "cosine similarity": {
        BASELINE: cosine_similarity_scalar,
        "numba fastmath (SIMD)": cosine_similarity_simd,
        "numpy (3 dots)": cosine_similarity_numpy,
        "simsimd (distance)": simsimd.cosine,
    },
    "euclidean distance (l2)": {
        BASELINE: euclidean_distance_scalar,
        "numba fastmath (SIMD)": euclidean_distance_simd,
        "numpy (diff + dot)": euclidean_distance_numpy,
        "simsimd": simsimd.euclidean,
    },
    "manhattan distance (l1)": {
        BASELINE: manhattan_distance_scalar,
        "numba fastmath (SIMD)": manhattan_distance_simd,
        "numpy (sum of abs)": manhattan_distance_numpy,
    },
}


def run_group(algorithm, backend, n, repeats, params):
    """Time every implementation of one algorithm at one size and print a table."""

    a, b = make_vectors(n)
    options = {"repeats": repeats, "bytes_read": a.nbytes + b.nbytes}
    results = [bench(name, fn, a, b, **options) for name, fn in CPU_IMPLEMENTATIONS[algorithm].items()]

    gpu_implementations = backend.implementations.get(algorithm, {})
    if gpu_implementations:
        a_dev, b_dev = backend.to_device(a, b)  # copied once, outside the timer
        results += [
            bench(name, fn, a_dev, b_dev, sync=backend.sync, **options) for name, fn in gpu_implementations.items()
        ]

    print_header(algorithm, n=n, repeats=repeats, dtype=a.dtype, **params)
    print_results(results, baseline=BASELINE)


def main():
    backend = get_backend()
    params = {"backend": backend.name, "device": backend.device}
    if backend.name in ("cuda", "rocm"):
        params["cupy_accelerators"] = os.environ.get("CUPY_ACCELERATORS") or "none"

    # Memory-bound, cache-bound, and a typical embedding length.
    for algorithm in CPU_IMPLEMENTATIONS:
        for n, repeats in SIZES:
            run_group(algorithm, backend, n, repeats, params)


if __name__ == "__main__":
    main()

import os

import numpy as np
import simsimd

from vector_similarity.benchmarks._utils import bench, make_vectors, print_header, print_results
from vector_similarity.core.backends import get_backend
from vector_similarity.core.cpu import dot_product_scalar, dot_product_simd

BASELINE = "numba scalar (no SIMD)"


def main():
    backend = get_backend()
    params = {"backend": backend.name, "device": backend.device}
    if backend.name in ("cuda", "rocm"):
        params["cupy_accelerators"] = os.environ.get("CUPY_ACCELERATORS") or "none"

    # Memory-bound, cache-bound, and a typical embedding length.
    for n, repeats in [(50_000_000, 1), (100_000, 10_000), (1_536, 10_000)]:
        a, b = make_vectors(n)
        bytes_read = a.nbytes + b.nbytes

        print_header("dot product", n=n, repeats=repeats, dtype=a.dtype, **params)
        results = [
            bench(BASELINE, dot_product_scalar, a, b, repeats=repeats, bytes_read=bytes_read),
            bench("numba fastmath (SIMD)", dot_product_simd, a, b, repeats=repeats, bytes_read=bytes_read),
            bench("numpy dot", np.dot, a, b, repeats=repeats, bytes_read=bytes_read),
            bench("simsimd", simsimd.dot, a, b, repeats=repeats, bytes_read=bytes_read),
        ]
        if backend.dot_products:
            a_dev, b_dev = backend.to_device(a, b)  # copied once, outside the timer
            results += [
                bench(name, fn, a_dev, b_dev, repeats=repeats, sync=backend.sync, bytes_read=bytes_read)
                for name, fn in backend.dot_products.items()
            ]
        print_results(results, baseline=BASELINE)


if __name__ == "__main__":
    main()

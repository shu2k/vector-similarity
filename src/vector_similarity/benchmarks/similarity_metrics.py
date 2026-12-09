import os

from vector_similarity.benchmarks._utils import bench, gpu_sync, make_vectors, print_header, print_results, to_gpu
from vector_similarity.core.similarity_metrics import (
    dot_product_avx,
    dot_product_gpu,
    dot_product_gpu_rocm_fixed,
    dot_product_scalar,
)


def main():
    accelerators = os.environ.get("CUPY_ACCELERATORS") or "none"

    for n, repeats in [(50_000_000, 1), (100_000, 10_000)]:
        a, b = make_vectors(n)
        a_gpu, b_gpu = to_gpu(a, b)  # copied once, outside the timer

        print_header("dot product", n=n, repeats=repeats, dtype=a.dtype, cupy_accelerators=accelerators)
        results = [
            bench("numba scalar (no SIMD)", dot_product_scalar, a, b, repeats=repeats),
            bench("numba fastmath (AVX2)", dot_product_avx, a, b, repeats=repeats),
            bench("cupy", dot_product_gpu, a_gpu, b_gpu, repeats=repeats, sync=gpu_sync),
            bench("cupy rocm_fixed (cub)", dot_product_gpu_rocm_fixed, a_gpu, b_gpu, repeats=repeats, sync=gpu_sync),
        ]
        print_results(results)


if __name__ == "__main__":
    main()

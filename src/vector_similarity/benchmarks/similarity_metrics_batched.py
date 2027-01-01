import numpy as np
import simsimd
from numba import njit, prange

from vector_similarity.benchmarks._utils import bench, print_header, print_results
from vector_similarity.core.backends import get_backend
from vector_similarity.core.cpu import (
    cosine_similarity_simd,
    dot_product_simd,
    euclidean_distance_simd,
    manhattan_distance_simd,
)

BASELINE = "numba SIMD (1 core)"
DIM = 1_536
TOP_K = 10

# (number of stored vectors, calls per timed run)
SIZES = [(1_000, 200), (10_000, 20), (100_000, 1)]

# For these a larger score is a better match; for the distances, smaller is better.
HIGHER_IS_BETTER = {"dot product", "cosine similarity"}


def numba_batch(pair_fn, parallel):
    """Build a batch version of a pairwise function: call it on every row."""

    @njit(parallel=parallel)
    def batch(query, vectors):
        scores = np.empty(vectors.shape[0], dtype=np.float32)
        for i in prange(vectors.shape[0]):  # a plain range unless parallel=True
            scores[i] = pair_fn(query, vectors[i])
        return scores

    return batch


def simsimd_batch(metric):
    """SimSIMD's one-to-many call. It expects two matrices, so the query becomes a 1-row matrix."""

    def batch(query, vectors):
        return np.asarray(simsimd.cdist(query[None, :], vectors, metric=metric)).ravel()

    return batch


def dot_numpy(query, vectors):
    return vectors @ query


def cosine_numpy(query, vectors):
    row_norms = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
    return (vectors @ query) / (row_norms * np.sqrt(query @ query))


def euclidean_numpy(query, vectors):
    diff = vectors - query
    return np.sqrt(np.einsum("ij,ij->i", diff, diff))


def manhattan_numpy(query, vectors):
    return np.abs(vectors - query).sum(axis=1)


# Algorithm -> label -> function(query, vectors) returning one score per stored vector.
CPU_IMPLEMENTATIONS = {
    "dot product": {
        BASELINE: numba_batch(dot_product_simd, parallel=False),
        "numba SIMD (all cores)": numba_batch(dot_product_simd, parallel=True),
        "numpy": dot_numpy,
        "simsimd": simsimd_batch("dot"),
    },
    "cosine similarity": {
        BASELINE: numba_batch(cosine_similarity_simd, parallel=False),
        "numba SIMD (all cores)": numba_batch(cosine_similarity_simd, parallel=True),
        "numpy": cosine_numpy,
        "simsimd (distance)": simsimd_batch("cosine"),
    },
    "euclidean distance (l2)": {
        BASELINE: numba_batch(euclidean_distance_simd, parallel=False),
        "numba SIMD (all cores)": numba_batch(euclidean_distance_simd, parallel=True),
        "numpy": euclidean_numpy,
        "simsimd": simsimd_batch("euclidean"),
    },
    "manhattan distance (l1)": {
        BASELINE: numba_batch(manhattan_distance_simd, parallel=False),
        "numba SIMD (all cores)": numba_batch(manhattan_distance_simd, parallel=True),
        "numpy": manhattan_numpy,
    },
}


def make_data(n, dim, seed=42):
    """One query and n stored vectors."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(dim, np.float32), rng.standard_normal((n, dim), np.float32)


def top_k(scores, k, largest):
    """Indices of the k best scores, best first."""
    keys = -scores if largest else scores
    best = np.argpartition(keys, k)[:k]  # finds the k best without sorting everything
    return best[np.argsort(keys[best])]


def run_group(algorithm, backend, query, vectors, repeats, params):
    options = {"repeats": repeats, "bytes_read": query.nbytes + vectors.nbytes}
    largest = algorithm in HIGHER_IS_BETTER
    results, matches = [], {}

    def run(name, fn, q, v, sync=None):
        results.append(bench(name, fn, q, v, sync=sync, **options))
        is_distance = "(distance)" in name
        matches[name] = top_k(np.array(fn(q, v)), TOP_K, largest and not is_distance)

    for name, fn in CPU_IMPLEMENTATIONS[algorithm].items():
        run(name, fn, query, vectors)

    gpu_implementations = backend.batch_implementations.get(algorithm, {})
    if gpu_implementations:
        query_dev, vectors_dev = backend.to_device(query, vectors)  # copied once outside the timer
        for name, fn in gpu_implementations.items():
            run(name, fn, query_dev, vectors_dev, sync=backend.sync)

    print_header(f"batch {algorithm}", vectors=len(vectors), dim=vectors.shape[1], repeats=repeats, **params)
    print_results(results, baseline=BASELINE)
    wrong = [name for name, best in matches.items() if set(best) != set(matches[BASELINE])]
    print(f"  top {TOP_K}: " + (f"MISMATCH in {', '.join(wrong)}" if wrong else "all implementations agree"))


def main():
    backend = get_backend()
    params = {"backend": backend.name, "device": backend.device}

    for n, repeats in SIZES:
        query, vectors = make_data(n, DIM)
        for algorithm in CPU_IMPLEMENTATIONS:
            run_group(algorithm, backend, query, vectors, repeats, params)


if __name__ == "__main__":
    main()

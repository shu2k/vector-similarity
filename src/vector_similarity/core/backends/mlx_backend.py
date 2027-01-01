"""MLX backend for Apple silicon GPUs (Metal).

MLX is lazy: an operation only records work, and nothing runs until the result is needed.
.item() forces the computation and copies the scalar back. Without it, a benchmark would
time building the graph instead of the dot product.
"""

from collections.abc import Callable

import mlx.core as mx
import numpy as np

from vector_similarity.core.backends import Backend, BackendUnavailable


def to_device(*arrays: np.ndarray) -> list[mx.array]:
    out = [mx.array(a) for a in arrays]
    mx.eval(*out)
    return out


def dot_product_mlx_sum(a: mx.array, b: mx.array) -> float:
    """Elementwise multiply, then sum."""
    return mx.sum(a * b).item()


def dot_product_mlx_inner(a: mx.array, b: mx.array) -> float:
    """MLX's built-in inner product."""
    return mx.inner(a, b).item()


def cosine_similarity_mlx(a: mx.array, b: mx.array) -> float:
    """a·b / (|a| |b|), built from three inner products."""
    dot = mx.inner(a, b)
    norm_a = mx.sqrt(mx.inner(a, a))
    norm_b = mx.sqrt(mx.inner(b, b))
    denom = norm_a * norm_b

    return mx.where(denom == 0, 0.0, dot / denom).item()


def euclidean_distance_mlx(a: mx.array, b: mx.array) -> float:
    """sqrt(diff·diff), with the difference computed on the GPU."""
    diff = a - b
    return mx.sqrt(mx.inner(diff, diff)).item()


@mx.compile
def _manhattan(a: mx.array, b: mx.array) -> mx.array:
    return mx.sum(mx.abs(a - b))


def manhattan_distance_mlx(a: mx.array, b: mx.array) -> float:
    """sum(|a - b|), compiled so the three steps run as one GPU pass."""
    return _manhattan(a, b).item()


def _batch(fn: Callable) -> Callable:
    """Compile a batch function and run it to completion, since MLX is lazy."""

    compiled = mx.compile(fn)

    def run(query: mx.array, vectors: mx.array) -> mx.array:
        scores = compiled(query, vectors)
        mx.eval(scores)
        return scores

    return run


@_batch
def dot_product_batch(query: mx.array, vectors: mx.array) -> mx.array:
    return vectors @ query


@_batch
def cosine_similarity_batch(query: mx.array, vectors: mx.array) -> mx.array:
    row_norms = mx.sqrt(mx.sum(vectors * vectors, axis=1))
    return (vectors @ query) / (row_norms * mx.sqrt(mx.inner(query, query)))


@_batch
def euclidean_distance_batch(query: mx.array, vectors: mx.array) -> mx.array:
    return mx.sqrt(mx.sum(mx.square(vectors - query), axis=1))


@_batch
def manhattan_distance_batch(query: mx.array, vectros: mx.array) -> mx.array:
    return mx.sum(mx.abs(vectros - query), axis=1)


def create(name: str) -> Backend:
    # MLX also has CPU-only builds, which would silently time the CPU as if it were a GPU.
    if mx.default_device().type != mx.DeviceType.gpu:
        raise BackendUnavailable("mlx is installed but has no GPU to run on")
    return Backend(
        name=name,
        device=str(mx.device_info().get("device_name", mx.default_device())),
        to_device=to_device,
        sync=mx.synchronize,
        implementations={
            "dot product": {
                "mlx sum(a*b)": dot_product_mlx_sum,
                "mlx inner": dot_product_mlx_inner,
            },
            "cosine similarity": {"mlx": cosine_similarity_mlx},
            "euclidean distance (l2)": {"mlx": euclidean_distance_mlx},
            "manhattan distance (l1)": {"mlx": manhattan_distance_mlx},
        },
        batch_implementations={
            "dot product": {"mlx": dot_product_batch},
            "cosine similarity": {"mlx": cosine_similarity_batch},
            "euclidean distance (l2)": {"mlx": euclidean_distance_batch},
            "manhattan distance (l1)": {"mlx": manhattan_distance_batch},
        },
    )

"""MLX backend for Apple silicon GPUs (Metal).

MLX is lazy: an operation only records work, and nothing runs until the result is needed.
.item() forces the computation and copies the scalar back. Without it, a benchmark would
time building the graph instead of the dot product.
"""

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
    )

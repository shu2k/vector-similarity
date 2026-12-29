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


def create(name: str) -> Backend:
    # MLX also has CPU-only builds, which would silently time the CPU as if it were a GPU.
    if mx.default_device().type != mx.DeviceType.gpu:
        raise BackendUnavailable("mlx is installed but has no GPU to run on")
    return Backend(
        name=name,
        device=str(mx.device_info().get("device_name", mx.default_device())),
        to_device=to_device,
        sync=mx.synchronize,
        dot_products={
            "mlx sum(a*b)": dot_product_mlx_sum,
            "mlx inner": dot_product_mlx_inner,
        },
    )

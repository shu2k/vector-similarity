"""CuPy backend for NVIDIA (CUDA) and AMD (ROCm) GPUs.

CuPy keeps its cp.cuda names on AMD, so the same code drives both. A given CuPy build
supports only one of them, which cp.cuda.runtime.is_hip reports.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import cupy as cp
import numpy as np
from cupy._core import _accelerator

from vector_similarity.core.backends import Backend, BackendUnavailable


def to_device(*arrays: np.ndarray) -> list[cp.ndarray]:
    out = [cp.asarray(a) for a in arrays]
    sync()  # make sure the copy finished before timing starts
    return out


def sync() -> None:
    cp.cuda.Stream.null.synchronize()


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


def create(name: str) -> Backend:
    built_for = "rocm" if cp.cuda.runtime.is_hip else "cuda"
    if built_for != name:
        raise BackendUnavailable(f"{name} was requested, but the installed cupy is built for {built_for}")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as e:
        raise BackendUnavailable(f"cupy cannot reach a {name} GPU: {e}") from e
    if count == 0:
        raise BackendUnavailable(f"cupy found no {name} GPU")

    dot_products = {"cupy": dot_product_gpu}
    if name == "rocm":
        dot_products["cupy rocm_fixed (cub)"] = dot_product_gpu_rocm_fixed
    return Backend(
        name=name,
        device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
        to_device=to_device,
        sync=sync,
        implementations={"dot product": dot_products},
    )

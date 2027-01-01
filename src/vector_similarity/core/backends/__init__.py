"""Pick the GPU library at runtime.

Set VECTOR_BACKEND to auto (default), cuda, rocm, mlx or cpu. An explicit choice raises
BackendUnavailable if it cannot run here; auto takes the first one that works.

CUDA and ROCm share one module because both run through CuPy. Backend modules are imported
only when tried, so a machine needs just the library it uses.
"""

import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

ENV_VAR = "VECTOR_BACKEND"
GPU_BACKENDS = ("cuda", "rocm", "mlx")
CHOICES = ("auto", *GPU_BACKENDS, "cpu")


class BackendUnavailable(RuntimeError):
    """The requested backend is not installed or has no usable GPU."""


@dataclass(frozen=True)
class Backend:
    name: str
    device: str
    # Copies NumPy arrays to the device and waits until the copies have finished.
    to_device: Callable[..., list[Any]]
    # Blocks until all queued GPU work is done.
    sync: Callable[[], None]
    # Algorithm -> label -> function(a, b). Each returns a Python float, so it waits for its own result.
    implementations: dict[str, dict[str, Callable[[Any, Any], float]]] = field(default_factory=dict)
    # Algorithm -> label -> function(query, vectors), returning one score per stored vector.
    batch_implementations: dict[str, dict[str, Callable[[Any, Any], Any]]] = field(default_factory=dict)


def _load(name: str) -> Backend:
    if name == "cpu":
        return Backend(name="cpu", device="CPU", to_device=lambda *arrays: list(arrays), sync=lambda: None)

    library = "mlx" if name == "mlx" else "cupy"
    try:
        if name == "mlx":
            from vector_similarity.core.backends import mlx_backend as module
        else:
            from vector_similarity.core.backends import cupy_backend as module
    except ModuleNotFoundError as e:
        if e.name is None or e.name.split(".")[0] != library:
            raise
        raise BackendUnavailable(f"{library} is not installed. Run: uv sync --extra {name}") from e
    except ImportError as e:
        # Installed but broken, e.g. CuPy built for CUDA on a ROCm machine.
        warnings.warn(f"{library} is installed but failed to import: {e}", stacklevel=2)
        raise BackendUnavailable(f"{library} is installed but failed to import: {e}") from e

    return module.create(name)


def get_backend(name: str | None = None) -> Backend:
    """Return the backend called `name`, falling back to $VECTOR_BACKEND, then auto."""
    name = (name or os.environ.get(ENV_VAR) or "auto").strip().lower()
    if name not in CHOICES:
        raise ValueError(f"Unknown backend {name!r}. Choose one of: {', '.join(CHOICES)}")
    if name != "auto":
        return _load(name)

    for candidate in GPU_BACKENDS:
        try:
            return _load(candidate)
        except BackendUnavailable:
            continue
    return _load("cpu")

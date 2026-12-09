import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BenchResult:
    name: str
    best: float  # seconds per call, best run
    median: float  # seconds per call, mediu run
    runs: int
    repeats: int


def bench(
    name: str,
    fn: Callable,
    *args,
    repeats: int = 1,
    runs: int = 7,
    warmup: int = 1,
    sync: Callable[[], None] | None = None,
):
    """Time fn(*args).

    repeats: calls inside one timed run (use many for very fast functions,
             so the timer's own overhead doesn't dominate).
    runs:    how many timed runs; we report best and median across them.
    warmup:  untimed calls first (JIT compile, GPU context, cache warm-up).
    sync:    called before stopping the clock. Needed for GPU code that
             returns before the work is done, e.g. cp.cuda.Stream.null.synchronize.
    """

    for _ in range(warmup):
        fn(*args)

    if sync:
        sync()

    times = []

    for _ in range(runs):
        t0 = time.perf_counter()

        for _ in range(repeats):
            fn(*args)

        if sync:
            sync()

        times.append((time.perf_counter() - t0) / repeats)

    return BenchResult(name=name, best=min(times), median=statistics.median(times), runs=runs, repeats=repeats)


def make_vectors(
    n: int,
    count: int = 2,
    dtype=np.float32,
    seed: int = 42,
) -> list[np.ndarray]:
    """Return `count` random vectors of length n on the CPU (reproducible via seed)."""
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(n, dtype) for _ in range(count)]


def to_gpu(*arrays: np.ndarray):
    """Copy arrays to the GPU. Imported lazily so CPU-only machines still work."""

    import cupy as cp

    out = [cp.asarray(a) for a in arrays]
    cp.cuda.Stream.null.synchronize()  # make sure the copy finished before timing starts
    return out


def gpu_sync() -> None:
    """Pass as bench(..., sync=gpu_sync) for GPU functions."""
    import cupy as cp

    cp.cuda.Stream.null.synchronize()


def _fmt_time(seconds: float) -> str:
    """Pick a readable unit."""
    if seconds >= 1:
        return f"{seconds:8.3f} s "
    if seconds >= 1e-3:
        return f"{seconds * 1e3:8.3f} ms"
    if seconds >= 1e-6:
        return f"{seconds * 1e6:8.3f} µs"
    return f"{seconds * 1e9:8.3f} ns"


def print_header(title: str, **params) -> None:
    """print_header("dot product", n=50_000_000, dtype="float32")"""
    details = "  ".join(f"{k}={v:,}" if isinstance(v, int) else f"{k}={v}" for k, v in params.items())
    print(f"\n=== {title} ===  {details}")


def print_results(results: list[BenchResult], baseline: str | None = None) -> None:
    """Print a table sorted fastest-first, with speedup relative to `baseline`
    (defaults to the slowest result, so every speedup is >= 1x)."""
    if not results:
        return
    ordered = sorted(results, key=lambda r: r.best)
    base = next((r for r in results if r.name == baseline), ordered[-1])

    width = max(len(r.name) for r in results)
    print(f"  {'impl':<{width}}  {'best':>11}  {'median':>11}  {'speedup':>8}")
    print(f"  {'-' * width}  {'-' * 11}  {'-' * 11}  {'-' * 8}")
    for r in ordered:
        speedup = base.best / r.best
        print(f"  {r.name:<{width}}  {_fmt_time(r.best)}  {_fmt_time(r.median)}  {speedup:7.2f}x")

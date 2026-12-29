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
    bytes_read: int | None = None  # input bytes read per call

    @property
    def gb_per_s(self) -> float | None:
        """Read bandwidth of the best run, in decimal GB/s like hardware specs."""
        return self.bytes_read / self.best / 1e9 if self.bytes_read else None


def bench(
    name: str,
    fn: Callable,
    *args,
    repeats: int = 1,
    runs: int = 7,
    warmup: int = 1,
    sync: Callable[[], None] | None = None,
    bytes_read: int | None = None,
) -> BenchResult:
    """Time fn(*args).

    repeats: calls inside one timed run (use many for very fast functions,
             so the timer's own overhead doesn't dominate).
    runs:    how many timed runs; we report best and median across them.
    warmup:  untimed calls first (JIT compile, GPU context, cache warm-up).
    sync:    called before stopping the clock. Needed for GPU code that
             returns before the work is done: pass the backend's sync.
    bytes_read: input bytes one call reads, used to report GB/s.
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

    return BenchResult(
        name=name,
        best=min(times),
        median=statistics.median(times),
        runs=runs,
        repeats=repeats,
        bytes_read=bytes_read,
    )


def make_vectors(
    n: int,
    count: int = 2,
    dtype=np.float32,
    seed: int = 42,
) -> list[np.ndarray]:
    """Return `count` random vectors of length n on the CPU (reproducible via seed)."""
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(n, dtype) for _ in range(count)]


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
    print(f"  {'impl':<{width}}  {'best':>11}  {'median':>11}  {'GB/s':>7}  {'speedup':>8}")
    print(f"  {'-' * width}  {'-' * 11}  {'-' * 11}  {'-' * 7}  {'-' * 8}")
    for r in ordered:
        speedup = base.best / r.best
        bandwidth = "-" if r.gb_per_s is None else f"{r.gb_per_s:.1f}"
        print(f"  {r.name:<{width}}  {_fmt_time(r.best)}  {_fmt_time(r.median)}  {bandwidth:>7}  {speedup:7.2f}x")

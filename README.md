Source code for the article Vector Similarity from Scratch: Python, NumPy, Numba, and the GPU

## Setup

Install the extra that matches your GPU:

| Machine | Install |
| --- | --- |
| Apple silicon | `uv sync --extra mlx` |
| NVIDIA, CUDA 13 | `uv sync --extra cuda` |
| AMD, ROCm | Follow the [AMD setup guide](docs/setup_guide_amd_gpy.md): CuPy is pinned and built from source |
| CPU only | `uv sync` |

## Run the benchmark

```bash
uv run python -m vector_similarity.benchmarks.similarity_metrics
```

It uses the first GPU backend that works, or only the CPU if there is none. Set `VECTOR_BACKEND` to `cuda`, `rocm`, `mlx` or `cpu` to choose one; it then fails with an error if that backend is unavailable.

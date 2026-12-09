# CuPy on an AMD GPU (ROCm): Setup Guide

CuPy 14.2.0 runs on an AMD Radeon RX 6700S after a 5½-minute source build against ROCm, with `HSA_OVERRIDE_GFX_VERSION=10.3.0` GPU-architecture override. The PyPI install alone does not work on AMD. This guide records the exact steps and the one runtime setting that makes CuPy's reductions fast.

## My setup

| Component | Value |
| --- | --- |
| CPU | AMD Ryzen 7 6800HS (AVX2, no AVX-512) |
| Discrete GPU | AMD Radeon RX 6700S, architecture `gfx1032` (RDNA 2, Navi 23) |
| Integrated GPU | AMD Radeon 680M, architecture `gfx1035` |
| OS | CachyOS Linux, kernel 7.3.8 |
| ROCm | Installed at `/opt/rocm`; `/opt/rocm/.info/version` reports 10.2.0; HIP runtime `libamdhip64.so.7` |
| Python | 3.14, project managed with `uv` |
| Packages | `cupy` 14.2.0 (built from source), `numpy` 2.5.5, `numba` 0.68.1, `simsimd` 6.5.16 |

There is no NVIDIA GPU, CUDA toolkit or `nvidia-smi` on this machine. Every CuPy call runs through AMD's HIP layer, which accepts CUDA-style code.

## Why the default install fails

The `cupy` package on PyPI is a source distribution that assumes NVIDIA CUDA. Without CUDA, the build finished but left an empty compiled module, so the first `import cupy` failed.

- **Symptom:** `ImportError: Failed to import CuPy` ending in `_softlink.cpython-314-x86_64-linux-gnu.so: file too short`.
- **Cause:** that `.so` file in `.venv/lib/python3.14/site-packages/cupy_backends/cuda/` was 0 bytes.
- **Prebuilt alternatives:** CuPy publishes `cupy-cuda12x`-style wheels for NVIDIA and `cupy-rocm-X-X` wheels for specific ROCm versions. A prebuilt wheel must match both your ROCm version and your Python version. Building from source avoids that constraint, and it is what worked here.

The fix is to tell CuPy's build to target HIP instead of CUDA, and to point it at the ROCm install and the GPU architecture.

## Pre-flight checks

Run these before building to confirm ROCm sees the GPU and to read its architecture name. The architecture string (`gfx1032` here) is what the build needs.

```bash
# 1. GPU names and architectures known to ROCm
rocminfo | grep -E 'Marketing Name|gfx'

# 2. ROCm version
cat /opt/rocm/.info/version

# 3. The HIP runtime and BLAS libraries CuPy links against
ls /opt/rocm/lib | grep -E 'libamdhip64|libhipblas|librocblas'

# 4. The build compiler
ls /opt/rocm/bin/hipcc
```

On this machine, step 1 lists two GPUs: `gfx1032` (AMD Radeon RX 6700S) and `gfx1035` (Radeon 680M). Build for the discrete card, `gfx1032`. Step 3 should show `libamdhip64.so`, `libhipblas.so` and `librocblas.so`.

## Build and install

One command, run from the project folder, rebuilds CuPy for HIP and installs it into the project's `.venv`. It took 5 minutes 27 seconds here.

```bash
CUPY_INSTALL_USE_HIP=1 \
ROCM_HOME=/opt/rocm \
HCC_AMDGPU_TARGET=gfx1032 \
CUPY_NUM_BUILD_JOBS=$(nproc) \
  uv pip install --reinstall --no-cache --no-binary cupy "cupy>=14.2.0"
```

| Setting | What it does |
| --- | --- |
| `CUPY_INSTALL_USE_HIP=1` | Builds against AMD HIP instead of NVIDIA CUDA |
| `ROCM_HOME=/opt/rocm` | Where the build finds `hipcc`, headers and libraries |
| `HCC_AMDGPU_TARGET=gfx1032` | GPU architecture to compile for; use your own from `rocminfo` |
| `CUPY_NUM_BUILD_JOBS=$(nproc)` | Compiles in parallel on every CPU core |
| `--no-binary cupy` | Forces a source build instead of any prebuilt wheel |
| `--no-cache` | Skips uv's cache, which still held the broken build |
| `--reinstall` | Replaces the CuPy already in `.venv` |

The reinstall also replaced `numpy` 2.5.5 and `cuda-pathfinder` 1.9.1 with the same versions. A warning about failed hardlinks is harmless: it only means uv's temp folder and `.venv` are on different filesystems.

## Verify the install

This snippet confirms CuPy was built for HIP, sees the GPU and can compute on it. Run it with the project's own Python.

```bash
CUPY_ACCELERATORS=cub .venv/bin/python -c "
import cupy as cp
print('HIP build:', cp.cuda.runtime.is_hip)
print('GPUs:', cp.cuda.runtime.getDeviceCount())
print('Device 0:', cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
a = cp.arange(1_000_000, dtype=cp.float32) / 1_000_000
print('dot:', float(cp.dot(a, a)))
"
```

Output on this machine:

```text
HIP build: True
GPUs: 2
Device 0: AMD Radeon RX 6700S
dot: 333332.8125
```

The exact answer is about 333,333.2. The small gap is float32 rounding, not an error. CuPy keeps its `cp.cuda` names on AMD, so code written for NVIDIA, such as `cp.cuda.Stream.null.synchronize()`, runs unchanged.

## Required at runtime: CUPY\_ACCELERATORS=cub

Set `CUPY_ACCELERATORS=cub` for every run, or CuPy's reductions run about 17× slower on this build. The setting routes `cp.dot`, `.sum()` and similar calls to AMD's hipCUB library instead of CuPy's generic reduction code.

| Operation (50M float32, timed on the GPU) | Default | With `CUPY_ACCELERATORS=cub` |
| --- | --- | --- |
| `cp.dot(a, b)` | 65.1 ms | 3.9 ms |
| `(a * b).sum()` | 58.0 ms | 3.9 ms |
| `cp.sum(a)` | 149.0 ms | 0.94 ms |
| `cp.ReductionKernel` dot | 65.0 ms | 65.5 ms (not affected) |


## Keeping it working

Normal `uv run` and `uv sync` keep the ROCm build: `uv sync --dry-run` reports "Would make no changes". These actions bring back a CUDA-only CuPy and break the import again:

- `uv sync --reinstall` or `uv pip install --reinstall cupy` without the build variables
- Upgrading CuPy to a new version
- Deleting `.venv` and recreating it

After any of these, rerun the build command above. To make the build variables permanent, uv 0.13.5 (the version here) supports per-package build variables in `pyproject.toml`. This has not been tested on this project yet:

```toml
[tool.uv.extra-build-variables]
cupy = { CUPY_INSTALL_USE_HIP = "1", ROCM_HOME = "/opt/rocm", HCC_AMDGPU_TARGET = "gfx1032" }
```

## Troubleshooting and other AMD GPUs

| Situation | What to do |
| --- | --- |
| `import cupy` fails with `file too short` | CuPy was built for CUDA. Rerun the build command. |
| A different AMD GPU | Read its architecture from `rocminfo` and set `HCC_AMDGPU_TARGET` to it. |
| GPU errors such as "invalid device function" on a GPU ROCm doesn't officially support | Try `HSA_OVERRIDE_GFX_VERSION=10.3.0` for RDNA 2 cards.|
| Code runs on the integrated Radeon 680M | Device 0 is the RX 6700S here. Pin it with `HIP_VISIBLE_DEVICES=0` or `cp.cuda.Device(0).use()`. |
| `cp.dot` or `.sum()` is unexpectedly slow | Check that `CUPY_ACCELERATORS=cub` is set. |

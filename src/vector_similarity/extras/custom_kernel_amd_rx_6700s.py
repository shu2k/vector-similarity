import cupy as cp

_DOT_SRC = r"""
extern "C" __global__
void dot_kernel(const float* a, const float* b, float* out, const long long n) {
    // Step 1: each thread adds up its own share of a[i]*b[i].
    // "Grid-stride loop": thread t handles i = t, t + total_threads, t + 2*total_threads...
    float sum = 0.0f;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < n;
         i += (long long)blockDim.x * gridDim.x) {
        sum += a[i] * b[i];
    }

    // Step 2: combine the threads' partial sums within each block, using fast
    // on-chip shared memory. Each round halves the number of active threads:
    // 256 -> 128 -> 64 -> ... -> 1.
    extern __shared__ float cache[];
    cache[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) cache[threadIdx.x] += cache[threadIdx.x + s];
        __syncthreads();   // wait until every thread has finished this round
    }

    // Step 3: one thread per block adds the block's total to the final result.
    if (threadIdx.x == 0) atomicAdd(out, cache[0]);
}
"""
_dot_kernel = cp.RawKernel(_DOT_SRC, "dot_kernel")


def dot_product_gpu_kernel(a: cp.ndarray, b: cp.ndarray) -> float:
    """Hand-written GPU reduction. float32 only."""
    assert a.dtype == b.dtype == cp.float32 and a.shape == b.shape
    out = cp.zeros(1, dtype=cp.float32)

    threads = 256  # threads per block (power of 2 for the halving loop)
    blocks = min((a.size + threads - 1) // threads, 1024)  # enough blocks to fill the GPU, capped

    _dot_kernel(
        (blocks,),
        (threads,),  # grid size, block size
        (a, b, out, cp.int64(a.size)),  # kernel arguments; int64 matches "long long"
        shared_mem=threads * a.itemsize,  # bytes for cache[]
    )
    return float(out[0])

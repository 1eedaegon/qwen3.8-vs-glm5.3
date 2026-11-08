// Achievable memory read bandwidth on this GPU (decode is a streaming read of weights).
// Reads a large buffer repeatedly with 16-byte loads; prints the best of N trials.
#include <cstdio>
#include <cuda_runtime.h>
__global__ void read_sum(const uint4* __restrict__ p, size_t n, unsigned long long* out) {
    unsigned long long acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = p[i]; acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x123456789ULL) atomicAdd(out, acc);  // keep the loads alive
}
int main() {
    const size_t bytes = 8ull << 30, n = bytes / sizeof(uint4);
    uint4* p; unsigned long long* out;
    if (cudaMalloc(&p, bytes) != cudaSuccess || cudaMalloc(&out, 8) != cudaSuccess) { puts("BW FAIL alloc"); return 1; }
    cudaMemset(p, 1, bytes);
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    float best = 0;
    for (int t = 0; t < 10; ++t) {
        cudaEventRecord(a); read_sum<<<sms * 8, 512>>>(p, n, out); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); float gbs = bytes / (ms / 1e3) / 1e9; if (gbs > best) best = gbs;
    }
    int clk; cudaDeviceGetAttribute(&clk, cudaDevAttrMemoryClockRate, 0);
    printf("BW read_best_GBps=%.1f buffer_GiB=8 sms=%d\n", best, sms);
    return 0;
}

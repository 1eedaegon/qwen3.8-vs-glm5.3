// Keeps the Thor GPU busy enough that runtime autosuspend (500 ms idle) never
// triggers between server restarts. One 1-thread kernel every 100 ms.
#include <cstdio>
#include <unistd.h>
#include <cuda_runtime.h>

__global__ void tick(int* counter) { *counter += 1; }

int main() {
    int* counter = nullptr;
    if (cudaMalloc(&counter, sizeof(int)) != cudaSuccess) { std::puts("KEEPALIVE FAIL"); return 1; }
    std::puts("KEEPALIVE READY");
    std::fflush(stdout);
    for (;;) {
        tick<<<1, 1>>>(counter);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::puts("KEEPALIVE FAIL"); return 1; }
        usleep(100000);
    }
}

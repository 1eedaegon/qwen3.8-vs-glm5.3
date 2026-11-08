#include <cuda_runtime.h>
#include <cstdio>

__global__ void write_answer(int *value) { *value = 42; }

int main() {
    int count = 0, driver = 0, runtime = 0;
    cudaError_t error = cudaGetDeviceCount(&count);
    if (error != cudaSuccess || count < 1) {
        std::fprintf(stderr, "CUDA device check failed: %s\n", cudaGetErrorString(error));
        return 1;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 2;
    if (prop.major != 11 || prop.minor != 0) {
        std::fprintf(stderr, "Expected Thor SM110, got SM%d%d\n", prop.major, prop.minor);
        return 3;
    }
    int *device = nullptr, answer = 0;
    if (cudaMalloc(&device, sizeof(int)) != cudaSuccess) return 4;
    write_answer<<<1, 1>>>(device);
    error = cudaDeviceSynchronize();
    if (error == cudaSuccess) error = cudaMemcpy(&answer, device, sizeof(int), cudaMemcpyDeviceToHost);
    const auto free_error = cudaFree(device);
    if (error != cudaSuccess || free_error != cudaSuccess || answer != 42) {
        std::fprintf(stderr, "CUDA kernel/copy/free failed: %s\n", cudaGetErrorString(error));
        return 5;
    }
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    std::printf("PASS GPU=%s SM=%d%d driver=%d runtime=%d answer=%d\n",
                prop.name, prop.major, prop.minor, driver, runtime, answer);
    return 0;
}

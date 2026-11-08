# ARM64 CUDA 13.0.0 digest. Driver libraries are injected by the NVIDIA runtime.
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:38c2598ded0fd3ed2b0b13351543fde493faba43ae580f81f0a9ab58d76fdd2d AS probe
RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake g++ git ca-certificates libssl-dev && rm -rf /var/lib/apt/lists/*
COPY cuda_probe.cu /tmp/cuda_probe.cu
RUN nvcc -arch=sm_110 -o /usr/local/bin/thor-cuda-probe /tmp/cuda_probe.cu
ENTRYPOINT ["/usr/local/bin/thor-cuda-probe"]

FROM probe AS server
ARG LLAMA_COMMIT=13ec8f614cfef964fe97bbf872bc436dbc484a1f
RUN git init /src && cd /src && \
    git remote add origin https://github.com/ggml-org/llama.cpp.git && \
    git fetch --depth 1 origin "$LLAMA_COMMIT" && git checkout --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "$LLAMA_COMMIT"
# libcuda.so (driver API) is absent at build time; the NVIDIA runtime injects it
# when the container runs. Same approach as llama.cpp's .devops/cuda.Dockerfile.
RUN cmake -S /src -B /src/build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=110 -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined && \
    cmake --build /src/build --target llama-server -j "$(nproc)"
ENTRYPOINT ["/src/build/bin/llama-server"]

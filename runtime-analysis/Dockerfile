# Analysis tools on top of the exact benchmark build (same llama.cpp commit, same libs):
# llama-bench for step time vs tokens-per-step, ncu (already in the CUDA image) for kernel timing.
FROM thorbench-server:8b9324a05a59
RUN cmake --build /src/build --target llama-bench -j 8
ENTRYPOINT ["/src/build/bin/llama-bench"]
# Nsight Systems: real-clock kernel timeline (ncu serializes kernels and lets Thor's EMC clock
# drop between them, inflating bandwidth-bound kernels ~4x; nsys does not perturb clocks).
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-nsight-systems-13-0 >/dev/null \
    && rm -rf /var/lib/apt/lists/* && ln -sf "$(ls -d /opt/nvidia/nsight-systems/*/bin | head -1)/nsys" /usr/local/bin/nsys

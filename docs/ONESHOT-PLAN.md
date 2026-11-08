# One-shot design

## Goal
`scripts/oneshot.sh start` (= detached `nix run .#oneshot`) checks this Thor without
changing its driver, builds a pinned CUDA llama.cpp image, proves a real GPU
kernel and a real llama-server, selects RAM-fitting GGUF quants, downloads them in
the background, benchmarks strictly one server at a time, and writes one report.
A rerun of the same command resumes.

## Boundaries
- Nix pins only the CPU-side Python tooling and the docker CLI.
- Docker (`runtime/Dockerfile`) pins CUDA 13.0.0, SM110 and a llama.cpp commit.
  `libcuda` is absent at build time and injected by the NVIDIA runtime, so the
  executable links with `--allow-shlib-undefined` (as in llama.cpp's own CUDA image).
- No driver/daemon/swap/power-mode changes, no OS cache eviction, no model deletion.

## Memory policy
- Selection: checkpoint bytes + 8 GiB <= MemAvailable, decided once (`selection.json`).
- Per attempt: weights (+ MTP draft) + 6 GiB <= MemAvailable, else `skipped`.
- Live: server stopped if MemAvailable < 4 GiB.
- Release: after each server, owned containers (label `thorbench.managed=true`) must be
  gone and MemAvailable back within 3 GiB of the pre-start value (5 min timeout).
  Otherwise `ReleaseError` stops the pipeline rather than stacking servers.

## Downloads
Background daemon thread, sequential, in stage order (baseline, MTP, then
alternatives). 5 attempts with backoff; size/SHA256 verified; a corrupt file the
harness owns is deleted and refetched. Every run records `concurrent_download`.

## Stages
options (baseline flags x option axis) -> quants (alternative quants) -> full
(baseline + fastest valid, 6 workloads). A failing full job marks the model
`partial` but the other finalist still runs. Model failures are isolated; release
failures and interrupts stop everything.

## Not executed
NVFP4 (checkpoints exceed 122 GiB physical RAM; fixed bit width) and the vLLM PLE
mmap patch (no SM110 vLLM). GGUF PLE is covered by `--lazy-mode on`.

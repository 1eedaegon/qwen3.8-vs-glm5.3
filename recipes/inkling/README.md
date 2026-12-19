# Inkling 2 Mini on Thor

Status: baseline and DSpark GPU startup, Korean chat, conversation history and automatic tool-call round trip passed on 2026-11-26. The final cache-enabled baseline restart and an8,839-token input also passed. Host memory recovery remains a limitation; see below.

```sh
sh run.sh
```

Endpoint: `http://localhost:18091/v1`, model alias: `inkling`.

`run.sh` embeds its preparation code, so it can be copied and used on its own. The same readable code is included under [runtime/](runtime/) for review; those files are not mounted or read by the launcher. Editing them does not automatically update the embedded launcher.

This uses the community Mjolnir image at digest `sha256:d29566a9b783a846b79ee01b62b427d0976e9c4235ed2dff1b190125a28d57ca`, with its existing SM110 patches. It is not a stock vLLM image. The checkpoint is pinned to `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`; [model-lock.json](model-lock.json) records every downloaded file and SHA256. The runtime download is about 18.805GiB, including the bundled DSpark drafter. No weight transformation is performed.

The image's reported uncompressed size is 25.82GiB; Docker layer sharing and extraction affect actual disk use. Budget about 70GiB free on a clean machine for image, weights, reserve and initial caches, and allow more headroom if pulling/extracting concurrently.

The conservative baseline uses 32K context, one sequence, batch 2048, 8GiB BF16 KV and no speculative decoding. The image's optional FP8 output-head conversion is explicitly disabled. Image input is disabled for this initial text baseline. `THOR_ACTION=prepare sh run.sh` downloads and verifies the model without starting inference. `THOR_PROFILE=dspark sh run.sh` selects the separately smoke-tested DSpark7 profile. These tests do not establish which profile is fastest or best for coding.

The explicit `kv-cache-memory-bytes` setting takes precedence over `gpu-memory-utilization`; the latter is not a total-memory cap in this mode. The container has a 96GiB cgroup memory limit and no extra swap allowance, in addition to the host memory guard. GPU/unified-memory accounting has platform-specific limits, so these settings do not replace an actual load test.

## CUDA compatibility detail

The pinned image's toolkit is CUDA 13.2.1 (`nvcc` 13.2), while PyTorch is `2.14.0+cu130`. Its default NVIDIA container constraint rejects this Thor's 580.00 driver before Python starts. This recipe sets that constraint to `NVIDIA_REQUIRE_CUDA=cuda>=13.0`; it does not disable all requirements or change host drivers. A real SM110 BF16 operation, Inkling registry check, GPU `torch.compile` kernel and actual model inference passed with that setting. This establishes the tested combination, not universal compatibility with every CUDA13.x host or PTX kernel.

The installed vLLM package identifies itself as `0.34.0rc1.dev1133+g647a76866`, despite the community image's `0.35.0rc0.dev` tag. The digest and observed package version, rather than the tag alone, define this recipe.

## Thor bandwidth workaround

Full weight loading exposed a second problem: Humming's CUDA device-info path reports memory clock, bus width and bandwidth as zero on this host. Its tuning heuristic then divides by zero. At startup this recipe patches the pinned `humming/device.py`, guarded by its original SHA256. Only a nonpositive bandwidth report on an SM110 device named Thor uses a 273GB/s fallback, from [NVIDIA's Thor specification](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/). Valid reports and other devices are unchanged.

This value is a theoretical input to kernel selection, **not a measured performance result**. The patch does not change weights, GPU clocks, host drivers or memory allocations. Its receipt is saved as `inkling-data/runtime-patch.json`. An unexpected Humming source hash stops startup instead of applying the patch to another version. This is an additional local compatibility patch, beyond the community image's patches; it is not claimed to be an upstream merged fix.

```sh
curl http://localhost:18091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling","messages":[{"role":"user","content":"한국어로 짧게 인사해줘."}],"max_tokens":1024,"chat_template_kwargs":{"reasoning_effort":"none"}}'
```

Inkling uses its own `inkling` reasoning/tool parsers and attention backend. Do not copy Qwen's attention or draft-model settings into this recipe. Small weight storage does not imply small KV/cache memory at long context. The default 8GiB KV budget is explicit; increasing the context requires a new capacity test.

## Measured validation scope

| Run | API ready | Minimum host available memory during startup | Model-loader allocation reported by vLLM |
|---|---:|---:|---:|
| Initial baseline | 204.12s | 79.88GiB | 17.64GiB |
| DSpark7 | 291.20s | 78.58GiB | 18.37GiB |
| Final baseline, persistent caches present | 147.08s | 79.69GiB | 17.64GiB |

These are single startup observations after verified model download, not TTFT measurements or comparable throughput benchmarks. The initial baseline preceded the explicit persistent Humming/Triton cache settings; DSpark and the final baseline use the final launcher. All three runs passed the same Korean conversation/history and automatic function-call round trip. Final baseline also processed8,839 input tokens through the2048-token prefill batch and returned the expected marker. The full32K request limit, concurrent requests, vision and coding quality were not evaluated.

Startup logs confirmed an8GiB KV pool:54,449 token capacity for baseline and47,350 for DSpark, with the served context capped at32,768 and concurrency at1. Extra draft cache groups account for different usable capacity.

Container removal and inference-process termination passed. **Complete host memory recovery did not:** after DSpark shutdown and45s of observation, `MemAvailable` was83.49GiB; after final baseline shutdown and45s it was83.68GiB, compared with roughly111GiB before the experiments. The final restart's startup minimum was similar to the first baseline, but this does not prove absence of a long-running leak. The cause is unresolved; host drivers were not reset and unrelated services were left running. Do not publish these runs as a full memory-recovery or endurance pass.

[Machine-readable validation](validation.json) includes observations and limitations. The related automated tests passed64 cases; new recipe/patch/generator code coverage was96.33%.

[Shared usage](../README.md) · [Sources](../THIRD-PARTY.md)

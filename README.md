# Qwen3.8, GLM-5.3 and DeepSeek V4.1 on Jetson AGX Thor

## 1. Why I started measuring inference on Thor

I’ve spent a lot of time trying to understand how inference works on edge devices where the CPU and GPU share the same physical memory. I read [Ghidorah](https://arxiv.org/abs/2505.23219) to see how the two processors share the work, [UMLoad](https://arxiv.org/abs/2611.04253) to understand what makes loading a model expensive, and [DistServe](https://arxiv.org/abs/2401.09670) to learn how prefill and decoding interfere with each other.

I was especially curious about how [Qwen3.8](https://qwen.ai/blog?id=qwen3.8) and DeepSeek handle knowledge across different fields. I followed DeepSeek’s work from the way [DeepSeekMoE](https://arxiv.org/abs/2401.06066) splits experts into smaller units to the KV compression described in the [V4.1 Flash technical report](https://arxiv.org/abs/2609.19969). The attention design and N-gram embeddings in [Qwen3.8-Flash-Next](https://github.com/QwenLM/Qwen3.8-Flash-Next) gave me a lot of ideas for my own work.

I’ve been measuring prefill and decoding separately on a single Jetson AGX Thor, using [NemoClaw-Thor](https://github.com/pastoriomarco/NemoClaw-Thor) as a reference for the settings. I’m sketching out a new tool based on what I’ve learned. I’ll share it separately when it’s ready.

Prefill went much as I expected. What surprised me was how many things could affect decoding, and how little some of them mattered in practice. With the draft length fixed at three tokens, switching the DFlash draft from Q4 to Q8 barely changed the speed.

I also found it hard to explain the wait for the first token from prompt length alone. The papers gave me a few other things to look at, including how requests are batched, how [prefill is split into chunks](https://arxiv.org/abs/2403.02310) and how much of the prompt the server can reuse from its cache. I haven’t measured each of those effects separately on Thor.

That got me interested in coding agents. When GLM finished a task sooner, how much time had it saved by generating tokens faster, and how much by getting the code right on the first try? I started counting requests and generated tokens alongside the time it took to pass the tests. I also tried [RadixArk](https://www.radixark.com/)’s [SGLang](https://arxiv.org/abs/2312.07104) with the same input and output lengths.

Below are a few examples of research I did with the help of AI agents. I’m currently working with Qwen4-35B-A3B.

## 2. Qwen and GLM by component

![Qwen and GLM throughput, time to first token, coding time and answer checks](docs/analysis-assets/20261109-qwen-glm/figures/01-overview.png)

In the November 8 runs, DFlash2 increased end-to-end throughput by 23.7% on Qwen and 46.0% on GLM over generation without a draft. Time to first token (TTFT) barely changed. At the same draft length of three tokens, switching between Q4 and Q8 draft weights changed throughput by only 0.4–0.5% in a single run per setting.

GLM finished the coding tasks 33% sooner with DFlash2 than with MTP, even though fixed-length throughput rose only 4.3%. It passed the Korean slug test on the first try, made four fewer requests and generated 910 fewer tokens.

The [seven comparison charts](docs/BENCHMARK-COMPARISON.md) break down prefill, decoding, coding requests, draft precision and kernel profiles. The [CSV files and plotting scripts](docs/analysis-assets/20261109-qwen-glm/README.md) reproduce the PNG and SVG figures.

## 3. Four models on the same tasks

In the November 10 comparison, Qwen3.8, GLM-5.3 and DeepSeek V4.1 all passed the same three coding tasks. Qwen finished in **87 seconds**, GLM in **107 seconds** and DeepSeek in **293 seconds**.

Qwen also passed all 12 answer and formatting checks. DeepSeek missed one because it wrapped JSON in a Markdown code block. GLM passed six and hit the output limit on one of the scored prompts. These results apply to the configurations tested on one Thor. Qwen used IQ3 weights, while GLM and DeepSeek used IQ1.

On November 10, 2026, I restarted each model three times. After two warmups per start, I sent six requests one at a time, each with 512 input and 256 output tokens. Throughput includes the wait for the first token. The table reports the median of the three server medians.

| Configuration | End-to-end tok/s | Answer and format | Extraction | Coding | Total coding time |
|---|---:|---:|---:|---:|---:|
| Qwen IQ3 + DFlash2 Q8 n2 | 24.66 | 12/12 | 2/2 | 3/3 | 86.93 s |
| GLM IQ1 + DFlash2 Q8 n5 | 17.02 | 6/12 | 1/2 | 3/3 | 107.14 s |
| DeepSeek IQ1 + DSpark Q8 n5 + 2 GiB cache | 10.05 | 11/12 | 2/2 | 3/3 | 293.07 s |
| Nemotron Lightning NVFP4, no draft | 57.34 | 9/12 | 0/2 | 2/3 | 32.51 s including one failure |

Nemotron generated tokens fastest but failed one coding task and both extraction checks.

- [Full experiment summary](docs/MODEL-EXPERIMENTS-SUMMARY.md) covers model placement, KV cache limits, unified memory and context length.
- [Four-model results](docs/FOUR-MODEL-BENCHMARK-RESULTS.md) include TTFT, run-to-run variation, memory use and failed responses. The [test plan](docs/FOUR-MODEL-BENCHMARK-PLAN.md) describes the controls.

### DeepSeek V4.1 Flash 1017

The baseline used Engram reads from SSD, 16 MoE layers on the CPU and no draft. Across three starts and 18 requests, throughput was 5.06 tok/s and repeated outputs had matching hashes. DeepSeek passed 11/12 answer checks, 2/2 extraction checks and all three coding tasks in 324.9 seconds.

For OpenCode I settled on 12 CPU layers, DSpark Q8 n5 and a 2 GiB expert cache. In the tuning runs, throughput reached 8.05 tok/s (range 7.996–9.992) and coding time fell 22.2% to 252.95 seconds. A larger cache reached 12.61 tok/s in a short synthetic test but took longer on the coding tasks. The table above reports a separate rerun.

[Baseline results](docs/DEEPSEEK-V41-1017-RESULTS.md) · [Cache and CPU tuning](docs/DEEPSEEK-OPTIMIZATION-RESULTS.md)

### Nemotron 3.5 Lightning 30B-A3B

In the [initial test](docs/NEMOTRON-BENCHMARK-RESULTS.md) of the official Thor NVFP4 recipe, Nemotron reached 57.55 tok/s across three starts and 18 requests. TTFT was 193 ms after warmup with 512 input tokens. It passed 9/12 answer checks, 0/2 extraction checks and 2/3 coding tasks in 32.18 seconds. The failed coding task changed on the rerun.

Setting the KV cache explicitly to BF16 left the answer and extraction scores unchanged. The earlier `auto` run used FP8. See the [test plan](docs/NEMOTRON-BENCHMARK-PLAN.md).

## 4. Coding agents

On November 12, I connected Codex and Claude Code to the Qwen server using `scripts/codex-local.sh qwen` and `scripts/claude-local.sh qwen`. Both clients read and edited files and passed four Python tests.

See the [local client guide](docs/LOCAL-CLIENTS.md) for both launch commands.

## 5. Round 7 — SGLang and NemoClaw

On November 9, SGLang delivered 18.5% higher fixed-length throughput and 26.41% lower TTFT than NemoClaw with drafting disabled. Both passed all three coding tasks. NemoClaw finished in 98.34 seconds and SGLang in 102.56 seconds. Each coding run took place once and included file edits and tests. Request counts, output length and JIT compilation varied.

| Configuration | Server starts | End-to-end tok/s | Median TTFT |
|---|---:|---:|---:|
| SGLang FP4-Local, no draft | 3 | 21.94 | 366.43 ms |
| NemoClaw FP8 hybrid, no draft | 3 | 18.51 | 497.96 ms |
| NemoClaw FP8 hybrid, MTP4 | 1 | 36.58 | 558.91 ms |

Each start used two warmups and six serial requests of 512 input and 256 output tokens. The weights, quantization, backend and PLE path differed. SGLang’s radix cache was off and NemoClaw’s prefix cache was on. This round did not test MTP, EAGLE or prefix caching on SGLang.

At temperature zero with a fixed seed, none of the six SGLang prompts produced identical output hashes across all three starts. All six did on NemoClaw without drafting.

SGLang passed the 12 scored Chat32 checks. The other 20 prompts were unscored. Four responses hit the length limit before producing a final answer under the default policy. With thinking off, one long code response hit the output limit.

[Configuration guide](docs/ROUND7-FINAL-GUIDE.md) · [Results](docs/ROUND7-RESULTS.md) · [Run settings](docs/ROUND7-SETTINGS.md) · [JSON results](runs/round7-20261109-radixark/results-summary.json)

## 6. Round 6 — MTP and DFlash2 in llama.cpp

On November 8, I kept each model’s target weights and runtime fixed and varied the draft method, precision and length. MTP and DFlash2 propose tokens for the target model to verify. The number after `n` caps the proposal length. IQ3 and IQ1 describe the target weights. Q4 and Q8 describe the draft weights.

| Target | Draft | End-to-end tok/s | Answer checks | Coding tasks | Coding time |
|---|---|---:|---:|---:|---:|
| Qwen IQ3_XXS | None | 20.20 | 12/12 | 3/3 | 110.31 s |
| Qwen IQ3_XXS | MTP Q8, n1 | 24.12 | 12/12 | 3/3 | 87.70 s |
| Qwen IQ3_XXS | DFlash2 Q8, n2 | 24.98 | 12/12 | 3/3 | 82.17 s |
| GLM IQ1_S | None | 11.74 | 4/12 | 3/3 | 185.30 s |
| GLM IQ1_S | MTP Q4, n4 | 16.43 | 6/12 | 3/3 | 160.44 s |
| GLM IQ1_S | DFlash2 Q8, n5 | 17.15 | 6/12 | 3/3 | 106.99 s |

The coding tasks covered a statistics bug, Korean slug generation and a shopping cart change across several files. Each task ran once on a separate coding server. Timing includes edits and tests, excluding server startup. Each task had four public tests and five hidden tests.

Qwen passed both extraction checks in every configuration. GLM passed one each time. Four additional code and story prompts were unscored.

- **Qwen** gained 3.6% in median throughput with DFlash2 over MTP. The ranges overlapped at 24.08–25.67 and 23.76–24.59 tok/s respectively. MTP sometimes finished short stories sooner.
- **GLM** used 12 requests and 1,437 tokens with DFlash2, down from 16 requests and 2,347 tokens with MTP. Some general responses included extra text or hit the output cap.

[Full results and responses](docs/ROUND6-RESULTS.md) · [JSON results](runs/round6-20261108-dflash/results-summary.json)

### Choosing a profile

For standalone llama.cpp, start with `qwen-dflash-q8-n2`. If you already use MTP1, the small difference may be hard to notice. For GLM coding tests, `glm-dflash-q8-n5` finished fastest.

The earlier Round 4 Nemo FP8 hybrid run reached 37.88 tok/s with CUTLASS, MTP4 and a 2,601 MHz CPU floor. It used a different engine, quantization and CPU policy. Neither round reached the original 40 tok/s target.

[Profile guide](docs/ROUND6-FINAL-GUIDE.md) · [Model revisions and commands](docs/ROUND6-SETTINGS.md) · [Earlier Nemo settings](docs/FINAL-GUIDE.md)

### Hardware and method

| Setting | Value |
|---|---|
| Hardware | NVIDIA Jetson AGX Thor, 128 GB unified memory |
| Power and CPU | 120 W, schedutil 972–2,601 MHz, 14 threads |
| Runtime | Linux aarch64, CUDA 13, llama.cpp `13ec8f6` |
| Qwen | Qwen3.8-Flash-Next UD-IQ3_XXS, mmap |
| GLM | GLM-5.3-Flash UD-IQ1_S, direct I/O |
| Shared settings | FP16 KV, Flash Attention on, fit off, batch 2048, microbatch 512 |
| Throughput | 1,024 context, 512 in, 256 out, concurrency 1, seed 20261104, temperature 0, ignore EOS |
| Answers and coding | Natural stop, 4,096 context for answers and 16,384 for code, concurrency 1 |

Each selected configuration ran on three fresh servers, including the initial screening run. I alternated the order of later runs. Each server handled two warmups and six timed requests. Reported rates use the median of the server medians and include TTFT.

GLM’s draft model needed a [patch to capture features from five layers](docs/ROUND6-GLM-PATCH.md). I reran all three GLM configurations with the same patched image. Output hashes matched across repeats within each configuration but varied across methods.

The [Round 6 plan](docs/ROUND6-PLAN.md) documents the search range and changes. This round used 34 benchmark servers and 320 measured requests, excluding warmups and connection checks.

### Connecting OpenCode

Start the selected profile with the [service commands](docs/ROUND6-FINAL-GUIDE.md#실행과-확인) and use these settings.

| Setting | Value |
|---|---|
| OpenAI-compatible base URL | `http://127.0.0.1:18080/v1` |
| Model ID | `qwen` or `glm` |
| Context / output tokens | 16384 / 2048 |
| OpenCode provider/model | `thor-local/qwen` or `thor-local/glm` |

The native tool evaluator edited files and ran tests on both models. I also checked model discovery and tool calls on a persistent GLM DFlash service. Round 6 skipped the persistent Qwen check and the OpenCode app itself.

See the [OpenCode configuration](runs/round5-20261108-independent/opencode-coding-project-example/opencode.json) and [integration notes](docs/ROUND6-FINAL-GUIDE.md#코딩-에이전트-연결).

### Earlier experiments and benchmark reviews

- [Round 5 results](docs/ROUND5-RESULTS.md)
- [atdev benchmark review](docs/ATDEV-BENCHMARK-REVIEW.md) and [decoding methods](docs/DECODING-METHODS-REVIEW.md)

This snapshot includes the benchmark code, selected configurations and result summaries. Raw logs and private machine settings are omitted. Before running the examples, replace `/home/benchmark` with your home directory and update the Python interpreter path.

## 7. Qwen3.8 FP4-Local on Thor

### Single-request measurements, November 17

Each row is one uncached request to vLLM with MTP4, a 262,144-token context, vision disabled and 128 output tokens.

| Input tokens | Estimated prefill tok/s | Estimated decode tok/s | TTFT (ms) |
|---:|---:|---:|---:|
| 2,048 | 1,351.54 | 53.75 | 1,515.31 |
| 8,192 | 2,112.39 | 37.02 | 3,878.08 |
| 32,768 | 2,663.73 | 57.74 | 12,301.56 |
| 131,072 | 3,032.37 | 64.64 | 43,224.21 |

Prefill divides input tokens by TTFT. Decode uses server-sent event timestamps. Both estimates include timing effects that llama-benchy’s isolated prompt processing and token generation metrics exclude. See the [benchmark table, definitions and CSV](docs/THOR-BENCHMARK-TABLE.md).

The [comparison with NemoClaw-Thor](docs/THOR-ALIGNED-BENCHMARK-RESULTS.md) used the same Qwen FP4-Local weights across three independent starts and covered 128K history and CPU clocks. Vision and HumanEval were outside that run.

### Batch size and concurrent requests, November 20–21

The [first seven starts](docs/THOR-EXPLORATION-RESULTS.md) covered 448 requests. A batch size of 4,096 reduced streaming stalls by about 51% when a long prompt arrived during generation. MTP4 behaved differently with one and four concurrent requests. Each setting ran once at this stage. The [optimization backlog](docs/THOR-OPTIMIZATION-BACKLOG.md) lists 20 follow-up ideas.

| Checkpoint | Server starts | Accepted cases | Reason for exclusions |
|---|---:|---:|---|
| [November 20 interim results, 18:02 KST](docs/THOR-VALIDATION-INTERIM.md) | 66/93 | 144/246 | 14 groups with four requests arriving one second apart missed the required overlap |
| [Final results, published November 21](docs/THOR-VALIDATION-FINAL.md) | 93/93 | 210/246 | 36 cases lacked the required overlap during generation |
| [Follow-up timed from generation start](docs/THOR-GENERATION-RELATIVE-RESULTS.md) | 6/6 | 18/18 | None |

Based on the [validation runs](docs/THOR-VALIDATION-RESULTS.md), I use **MTP3 with batch 8192** by default and **MTP3 with batch 4096** when shorter pauses matter more. Both [container profiles](docs/THOR-QWEN-CONTAINER.md) passed [coding and chat checks](docs/THOR-AGENT-CHECK.md).

The [validation guide](docs/THOR-VALIDATION-AUTOMATION.md) shows how to use `scripts/validate-thor.sh` to plan 82 cases over three rounds and export CSV, PNG and SVG files. The smaller batch comparison takes six starts and covers four cases.

### Running Qwen in Docker

The [public vLLM image](docs/THOR-PUBLIC-IMAGE.md) applies patches at startup and stores weights and caches in `./qwen-data`. You can skip the image build. The [earlier local image instructions](docs/THOR-ONE-COMMAND.md) remain available.

## 8. Qwen and Inkling, November 26–30

The [November 26 comparison](docs/QWEN-INKLING-COMPARISON.md) covered 54 measurements. Inkling generated tokens about 1.35–1.41 times as fast as Qwen. Its model and draft occupied 18.37 GiB versus Qwen’s 72.34 GiB. In follow-up requests that stopped naturally, Inkling took 7.6–15.0 seconds to show the first text of the final answer.

The [November 30 comparison](docs/QWEN-INKLING-OPTIMIZED-COMPARISON.md) covered nine valid starts and 108 requests. Qwen MTP3 and MTP4 differed by 0.9% overall. I chose MTP3 for mixed use and MTP4 for code, where it was 6.7% faster. Inkling used DSpark7, an FP8 head and BF16 KV. It generated tokens faster and used less memory, while Qwen showed the answer sooner.

The [standalone Docker recipes](recipes/README.md) cover both models. Inkling’s baseline and DSpark configurations passed chat and tool call checks. See the [Inkling research notes](docs/INKLING-MINI-RESEARCH.md) and [commands for the tuned runs](docs/analysis-assets/20261130-qwen-inkling-optimized/README.md).

## 9. Qwen3.8 and Qwen4, December 7

### HumanEval+ and coding speed

On December 7, I ran all 164 HumanEval+ problems once per configuration with thinking off and a 2,048-token output limit. **Qwen3.8 MTP3 solved seven more problems than Qwen4 DFlash2.** Qwen4 DFlash2 generated the answers in 473.54 seconds, 27.8% less time than Qwen3.8’s 655.76 seconds.

| Configuration | HumanEval+ passed |
|---|---:|
| Qwen3.8 MTP3 | 153/164 (93.29%) |
| Qwen4 without drafting | 144/164 |
| Qwen4 MTP | 141/164 |
| Qwen4 DFlash2 | 146/164 (89.02%) |

[HumanEval+ results and scoring](docs/QWEN4-ACCURACY-RESULTS.md) cover generated functions. The local coding tasks also require tool calls, file edits and tests.

### Throughput by input length

Qwen4 on SGLang NVFP4 with DFlash2 (block size 8) was the fastest Qwen4 configuration tested. Each request generated 256 tokens at concurrency one.

| Configuration | 512 input tokens | 4,096 input tokens | 16,384 input tokens | Three local coding tasks |
|---|---:|---:|---:|---:|
| Qwen3.8 MTP3 | 51.00 tok/s | 43.68 tok/s | 28.06 tok/s | 38.52–38.93 s |
| Qwen4 DFlash2 | 88.51 tok/s | 52.18 tok/s | 31.79 tok/s | 28.17–29.61 s |

Both configurations passed all three tasks on both starts. The [December 7 benchmarks](docs/QWEN4-BENCHMARK-RESULTS.md) report median end-to-end rates, run-to-run variation and output reproducibility.

## 10. Open questions

The [measurement inventory](docs/BENCHMARK-FACTOR-COVERAGE.md) and [research notes](docs/INFERENCE-RESEARCH-GAPS.md) cover three open questions.

- How much of GLM’s formatting trouble comes from IQ1 quantization, the chat template or the output policy?
- What causes SGLang’s output variation, and how much does a fused MTP metadata update cost on the fixed QSA path?
- Can adaptive draft length and prefix caching reduce stalls when drafts, KV, PLE and tool calls compete for shared memory? Longer workloads and energy measurements would help answer this.

## 11. Vision and media generation

- [Qwen vision](docs/QWEN-VISION.md) explains mmproj, browser attachments and switching back to DFlash text mode.
- [ComfyUI from Qwen chat](docs/COMFY-CHAT.md) covers launching, checking and cancelling image and video jobs.
- [Local image generation](docs/IMAGE-GENERATION.md) runs ComfyUI and FLUX.2 Klein 4B on port 8188.
- [Moody Gal and Wan](docs/MOODY-GAL.md) covers post-processing and memory use alongside Qwen.
- [MiniMax H3](docs/H3-LOCAL.md) covers local video, audio tracks and shared memory use.
- [Earlier Wan runs](docs/VIDEO-GENERATION.md) retain measurements after the wrestling outputs and workflow were deleted.
- [Moody-Moss](docs/MOODY-MOSS.md) lists pinned models and earlier tests.

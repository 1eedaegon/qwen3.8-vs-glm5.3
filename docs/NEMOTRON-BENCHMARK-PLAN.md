# Nemotron recipe benchmark — 2026-11-10

## PRD

Test whether a smaller Nemotron model can retain the existing local task accuracy while reducing first-token latency and coding completion time on Jetson AGX Thor. Similar accuracy is an experimental acceptance criterion, not a pretrained-model equivalence claim. Preserve all existing weights, benchmark fixtures, staged changes, and prior failures.

## Architecture

Use NVIDIA Nemotron 3.5 Lightning 30B-A3B NVFP4, selected from the current official Thor recipe rather than the older 9B example. Pin the target, optional matching DSpark draft, recipe source, and local runtime image. Reuse thorbench's guarded process/container lifecycle and frozen Round6 Chat18 and Round5 coding3 evaluators. No changes to benchmark questions, expected answers, tools, sandbox, or time accounting.

## System design

Only one GPU model server, localhost:18080, C1. Stop DeepSeek gracefully and verify release before model startup. Download and verify artifacts before timed runs. Keep 20GiB disk reserve, 6GiB startup memory reserve, 4GiB live guard, and release verification. CPU policy remains unchanged. No automatic model deletion or OS upgrade.

## Technical design

- Official recipe source: NVIDIA-AI-Blueprints/nemotron-voice-agent commit `1f5bd71050d79d94890675800b20533178f28abe`, `docker/docker-compose.nemotron35-lightning.yaml`. Thor branch: NVFP4, Marlin MoE, FP8 KV, GPU memory utilization0.35, FlashInfer Mamba, align Mamba cache, prefix caching, async scheduling, native nemotron_v3 reasoning and qwen3_coder tools.
- Existing ARM64 CUDA13 vLLM image commit `3af35c188` avoids another large image download. Record its image ID, probe support, and explicitly report that it differs from the recipe's v0.31.0. Retain existing documented SM110 kernel exclusions. Verify startup on the installed JetPack; do not assume the recipe's newer platform requirement is satisfied.
- Target revision `bee7596271d1495f6992ae224aefde4410e816b8`; matching DSpark revision `6d127b50ecd98562cea85d0087680b7d86091fb0`. About21.36GiB total. Download using existing huggingface_hub/verified assets code; preserve SHA256 receipts.
- Baseline without speculative decoding first. A DSpark n5 candidate follows only after baseline startup/quality works; it comes from NVIDIA's deployment blog and matching model card, not the current Thor compose branch. Keep both results separate.
- Fixed-length screen: exact P512/O256, context1024, temperature0, seed20261104, ignore EOS, two warmups then six measured requests, three independent server starts. Raw completion API with each model's own tokenizer; identical token count does not mean identical tokenization/text.
- Chat18: existing quality12 plus extraction2 and ungraded code/story4, context4096, thinking disabled. Coding3: original sandbox and public/hidden tests, context16384, same seed and tool budget. Native template defaults may be configured, but fixture prompts and scoring remain unchanged.
- Select only if quality12 >=11/12 (DeepSeek reference), extraction2/2, coding3/3, no protocol/reasoning leakage, and observed minimum available memory >=6GiB. Qwen's stricter reference is12/12. If candidates differ, disclose individual failed cases and prefer real coding elapsed time over synthetic throughput.
- Add an actual OpenCode first-request check after a candidate passes; distinguish startup, uncached input processing, and warmed synthetic measurements. If a 16K first-request comparison is added, use a separately labelled fixed token workload and never combine it with P512/O256 scores.

## Task list

1. Archive recipe/model/runtime metadata; stop DeepSeek; verify downloads and available disk.
2. Write focused configuration/command/protocol tests first; implement a thin campaign wrapper; review command construction and cleanup inline.
3. Run baseline startup, screen, Chat18 and coding3; test DSpark when baseline permits.
4. Repeat the selected screen on three fresh servers and report quality, time, memory, startup failures and limits beside historical Qwen/GLM/DeepSeek results.
5. Keep a reproducible local command and raw receipts. Do not register an unvalidated model as the default.

## Research and reuse

GitHub repository/code search located the official compose recipe. NVIDIA's [Jetson deployment article](https://developer.nvidia.com/blog/frontier-reasoning-reaches-the-edge-how-to-deploy-and-optimize-models-on-nvidia-jetson) and pinned Hugging Face target/draft model cards supply the model-specific options. Existing thorbench.assets uses huggingface_hub and SHA256 verification; thorbench.engines already provides exact-token OpenAI completion measurements. No new dependency is needed.

## Adaptive KV control

The initial FP8 KV Chat18 completed but scored quality9/12 and extraction0/2. The runtime warned about uncalibrated FP8 q/prob scales. The first intended control used `--kv-cache-dtype auto`, incorrectly expecting model BF16. Inspection of the engine configuration and FlashInfer logs showed that this checkpoint resolves auto to FP8 E4M3. That run is retained as an auto-configuration observation and is not a precision control. A subsequent pre-recorded decision uses explicit `--kv-cache-dtype bfloat16` and requires checking the resolved dtype before interpretation. All other options and fixtures remain unchanged. Preserve implementation versions in `harness-v1/` and `harness-v2/` for source-hash correspondence. DSpark remains conditional on acceptable baseline quality. Failed-quality candidates may still receive coding/speed measurements to document the tradeoff, but cannot be called a validated replacement.

# DeepSeek V4.1 Flash 1017 speed tuning

## PRD

Find the fastest measured stable DeepSeek configuration on this Thor for single-user coding. Stop the local Qwen service, preserve all model weights, and retain the existing fixed benchmark and quality tasks. This is a bounded empirical search, not a claim of a global optimum.

## Architecture

Reuse the pinned DeepSeek baseline campaign, the existing memory guard and server lifecycle, and Round6 Chat18 / Round5 coding3 evaluators. Keep the original model, quantization, runtime, reasoning mode, and benchmark seed unchanged. Add the matching pinned Q8 DSpark drafter; verify size and SHA256 before use. No downloads during timed runs.

## System design

One server at a time, port 18080, C1. Preserve reserve 6 GiB and live guard 4 GiB. Verify cleanup and memory recovery after every attempt. Reject failed starts, incomplete token counts, or quality regressions when selecting a usable winner. Keep Qwen stopped during the campaign.

## Technical design

- Probe: P512/O256/context1024, two warmups and two measured requests, one fresh server; screening evidence only.
- Final screen: same workload, two warmups and six measured requests, three fresh servers.
- Factors: DSpark off / n2 / n3 / n5; CPU MoE layers 16 then 12/14/8 if memory permits; CPU threads and expert GPU cache conditional on measurements.
- Preserve the SSD-lazy Engram placement. Do not assume CPU offload creates additional RAM on a unified-memory system.
- Final validation: Chat18 (4K) and coding3 (16K), with baseline results and limitations reported separately.
- Record full argv, model identities, request timings, memory samples, acceptance statistics in server logs, failures and exclusions.

## Task list

1. Stop Qwen and verify cleanup; download and verify the matched DSpark module.
2. Add and test a thin tuning harness over the existing campaign; review filesystem and command construction inline.
3. Measure DSpark and placement candidates, then explore secondary factors only where evidence supports them.
4. Repeat the winner, run quality/tool tasks, save reproducible settings and report measured limits.

## Research and reuse

GitHub repository/code searches located llama.cpp's existing `draft-dspark` implementation. Pinned runtime help and `docs/speculative.md` confirm the flag. The pinned Unsloth `dspark/README.md` recommends n3, caps the trained block at 5, and requires the matching 1017 drafter. Existing `thorbench.assets` and `huggingface_hub` provide pinned downloads and digest verification; no new dependency is needed.

## Adaptive cache search and final selection

CPU12/n5/cache2GiB improved the two-request probe from 9.14 to 10.46 tok/s. Cache logs reported a 17.68% hit rate, motivating CPU12/cache4GiB and CPU16/cache16GiB probes. This decision is recorded before their results. Poll100, threads8 and ubatch128 were slower than their respective baselines. CPU governors remain `schedutil`; changing them requires credentials unavailable to this session.

Final selection requires successful fresh restarts, observed available RAM of at least 6 GiB in final validation (the emergency live guard remains 4 GiB), quality12 at least the original 11/12, and coding3 at 3/3. Compare actual coding time for promising cache finalists; fixed-length synthetic throughput alone does not establish the best OpenCode configuration. If speed differs by less than 5% without repeated evidence, prefer the configuration with more observed memory headroom.

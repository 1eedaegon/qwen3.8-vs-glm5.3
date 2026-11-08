# Round2 실측 기준 권장 설정 — 2026-11-07

Qwen C1의 CUTLASS·CPU 및 실제 대화 추가 검증은 [Round3 설정](ROUND3-SETTINGS.md)을 참조한다. 아래는 Round2 당시 결과이며, GGUF·GLM·긴 문맥·동시성4 근거는 계속 이 문서에 남긴다.

**Round2의 짧은 C1 권장은 Qwen FP8 hybrid + NemoClaw vLLM + MTP4/graph5, e2e 36.48 tok/s였다.** GGUF에서는 Qwen IQ3 + MTP3 **23.35**, GLM IQ1 + MTP3 **16.26 tok/s**를 확인했다. 수치는 각 재시작의 요청 6개 중앙값을 다시 3회에 걸쳐 중앙값으로 집계한 것이다.

| 경로 | 3회 e2e tok/s | 권장 범위 |
|---|---|---|
| Qwen NemoClaw MTP4 + graph5 | 36.67 / 36.33 / 36.48 | 현재 P512/O256/C1 속도 우선 설정 |
| Qwen GGUF UD-IQ3_XXS + MTP3 | 22.23 / 23.85 / 23.35 | llama.cpp 사용 시 확인된 설정 |
| GLM GGUF UD-IQ1_S + MTP3 | 16.21 / 16.32 / 16.26 | GLM에서 확인된 설정 |

위 단기 권장은 screen·추가 탐색·GGUF의 **유효 20회, 120요청** 기준이다. 모두 입력 512 / 출력 256토큰을 확인했다. 긴 문맥·C4까지 합하면 **유효 32회·264요청**을 완료했다. 품질은 측정하지 않았고 **3회 각각 e2e ≥40 목표는 미달**이다. 설정 간 출력도 달라 모델·양자화의 품질 동등성을 뜻하지 않는다. 전체 실측 표, [검토](ROUND2-REVIEW.md), GGUF 검토.

## Qwen 속도 우선 설정

| 항목 | 실제 적용값 |
|---|---|
| 모델 | `RadixArk/Qwen3.8-Flash-Next-NVFP4`, revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594`에서 준비한 로컬 `-fp8hybrid` snapshot |
| 로컬 Docker image ID | `sha256:582de206cd5f6cde5d47f6922285c8784c3ba6c154561a1d57a24db786b00498` |
| speculative | `--speculative-config '{"method":"mtp","num_speculative_tokens":4}'` |
| CUDA graph | `-cc.cudagraph_mode=PIECEWISE`, `-cc.cudagraph_capture_sizes=[1,2,4,5,8]`; splitting ops는 실제 launch에 보존 |
| 문맥·동시성 | `--max-model-len 1024 --max-num-seqs 1` |
| KV | `--kv-cache-dtype auto`, `--mamba-ssm-cache-dtype bfloat16` |
| 실행 | safetensors, prefix caching·chunked prefill 활성화, `--max-num-batched-tokens 8192`, `--moe-backend flashinfer_cutlass`, FlashInfer autotune 비활성화 |
| 호스트·측정 | Thor 120W, warmup 2회, 고정 seed 20261104, temperature 0, ignore_eos, 새 HTTP 연결, 측정 6회 × 재시작 3회 |

경로·모든 인자의 기준은 실제 graph5 3회차 launch와 manifest다. 체크포인트 준비 기록에서 원본·hybrid shard 검증을 확인할 수 있다. image 값은 현재 호스트의 고정 로컬 ID다.

현재 CLI가 주입하는 환경은 다음과 같다. SM110에서 제외한 kernel 이름과 PLE 옵션도 실제 launch 값이다.

```text
VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel,CutlassInt8ScaledMMLinearKernel,CutlassFp8BlockScaledMMKernel
HF_HUB_OFFLINE=1
VLLM_DISABLE_COMPILE_CACHE=1
VLLM_USE_AOT_COMPILE=1
CUTE_DSL_ARCH=sm_110a
TORCH_CUDA_ARCH_LIST=11.0a
VLLM_PLE_MMAP=1
VLLM_PLE_MMAP_WORKERS=14
VLLM_PLE_MMAP_PREWARM=0
VLLM_PLE_MMAP_MADV_RANDOM=1
VLLM_PLE_MMAP_FAST_ROWS=0
VLLM_PLE_MMAP_PREFETCH=1
VLLM_PLE_MMAP_PREFETCH_MIN_ROWS=512
VLLM_QSA_DET_TOPK=1
VLLM_QSA_DET_LIB=/opt/llm/kernel-det/_C_det.so
VLLM_QSA_EXACT_TOPK=0
VLLM_USE_FLASHINFER_SAMPLER=1
VLLM_GDN_DECODE_KERNEL=cuda
VLLM_MTP_DRAFT_VOCAB=/opt/llm/draft_vocab_code_47149.npy
VLLM_FP8_HYBRID=1
VLLM_USE_DEEP_GEMM=0
```

**메모리 fraction은 고정 0.85가 아니다.** 하네스는 재사용 가능한 가용 메모리에서 12 GiB를 뺀 값을 MemTotal로 나누고, 0.30~0.85로 제한한 뒤 소수 셋째 자리로 반올림한다. graph5의 실제 3회 값은 모두 **0.846**이었다. 다음 실행 값은 달라질 수 있으므로 `launch.json`을 확인한다. resident 추정 77 GiB·사전 reserve 6 GiB·실행 중 MemAvailable 4 GiB guard를 함께 사용한다.

## GGUF 설정

공통 image ID는 `sha256:68b923110f886bb17d54349c430d94cd029de5525859f0ec751cef3cc5de3412`다. 둘 다 MTP3(`draft-mtp`), draft GPU layers 999, 본체 GPU layers 999, `--fit off`, context 1024, C1, KV K/V f16, FA on, batch 2048, ubatch 512, threads 14, lazy off다.

| 모델 | 본체·MTP 고정 revision | load |
|---|---|---|
| Qwen | 본체 `UD-IQ3_XXS`, draft `Q8_0`; 모두 `766911a6b7369840a91dbcd95f9f997acaab6cd6` | `mmap` |
| GLM | 본체 `UD-IQ1_S`: `a38483c8cd5df544f53d70fb281afe97369d5ab6`; draft `Q4_0`: `119034bc3d9d76eb41f91508e6f9fb19fde42672` | `dio` |

정확한 파일명·경로: Qwen launch / manifest, GLM launch / manifest. 비교 지표는 TTFT 포함 e2e다. 저장된 llama decode는 내부 시간으로 계산한 별도 지표이며 256/255 정의 차이도 구분한다.

## 현재 환경에서 재측정

현재 Thor의 Nix 환경, 로컬 image·체크포인트·기존 source manifest를 재사용한다. 저장소 루트에서 아래 명령을 순차 실행한다. `qwen-screen`은 MTP0/3/4/4+graph5 네 후보를, `gguf`는 Qwen·GLM 두 설정을 실행한다. `qwen-full`은 같은 출력 경로의 screen 결과에서 고른 설정과 MTP0를 여섯 workload에 각각 한 번 실행한다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
nix develop --command python -m thorbench.refine --phase qwen-screen \
  --out runs/round2-recheck --requests 6 --repeats 3 --port 18080
nix develop --command python -m thorbench.refine --phase gguf \
  --out runs/round2-recheck --requests 6 --repeats 3 --port 18080
nix develop --command python -m thorbench.refine --phase qwen-full \
  --out runs/round2-recheck --requests 6 --repeats 1 --port 18080
```

새 재측정에는 새 `--out` 경로를 사용한다. 같은 경로로 재실행하면 fingerprint를 확인하고 미완료 항목을 이어서 처리한다. 각 단계가 서버 종료·메모리 회복을 확인하고 report를 작성한다. CLI 정의는 [refine.py](../thorbench/refine.py), 입력 source는 Qwen engine manifest와 Qwen·GLM GGUF manifest다.

## 긴 문맥·C4 완료 결과와 적용 범위

graph5와 MTP0를 여섯 workload에서 **각 1회 재시작**, 총 12회·144요청으로 비교했다. C1은 각 6요청, C4는 각 24요청이며 입력·출력 토큰 수와 release를 모두 확인했다. 아래는 TTFT를 포함한 요청별 e2e 중앙값이다. 원본 manifest, 전체 검토.

| 입력/출력/C | graph5 e2e tok/s | MTP0 e2e tok/s | 실제 context |
|---|---:|---:|---:|
| 512/256/1 | 36.3165 | 17.8792 | 1024 |
| 2048/512/1 | 29.9621 | 23.6081 | 2816 |
| 8192/256/1 | 21.0056 | 15.2280 | 8704 |
| 32768/256/1 | 12.1342 | 9.9864 | 33280 |
| 512/256/4 | 17.8245 | 15.8882 | 1024 |
| 2048/256/4 | 14.8429 | 13.3840 | 2560 |

C4 aggregate는 P512에서 graph5 **69.4612** / MTP0 **59.4938**, P2048에서 **54.2707 / 50.5349 tok/s**였다. 마지막 workload의 aggregate 우위는 **7.39%**지만 대응 요청은 22/24쌍에서만 graph5가 빨랐다. 전체 대응 요청은 70/72쌍에서 graph5가 빨랐고 출력 hash는 0/72 일치했다. MTP0는 여섯 workload 모두 TTFT p50이 더 낮았다. 따라서 속도·첫 응답의 이점을 구분하고, 한 재시작의 결과를 3회 재현성이나 품질 동등성으로 확대하지 않는다. C4는 요청 4개씩 여섯 wave를 순서대로 보내는 측정이며 aggregate를 C1 목표 40과 비교하지 않는다.

32K 입력은 context **33,280**에서 두 설정 모두 실제 요청을 통과했다. graph5의 KV 14.83 GiB·표시 용량 349,696토큰은 현재 context에서 계산한 메모리 용량이며 단일 요청 최대 context를 뜻하지 않는다. prefix hit rate 로그는 0.0%였지만 정확한 miss counter는 기록되지 않았다. 현재 **1024 context 권장은 짧은 C1용**이며 긴 입력은 위 실제 context로 기동했다. 긴 문맥·C4의 최적 설정이나 재시작 간 안정성을 확정할 반복 수는 아니다.

MTP5/block48과 text-only는 각각 1회 성공했지만 graph5보다 높은 중앙값을 보이지 않았다. MTP 동작 분석. FP4-Local/b12x는 baseline·MTP3 각각 3번 시도했으나 기동에 실패했다. 이는 **실패 설정 state 2개·물리적 실패 시도 6회**, 측정 요청 0개이며 성능값이 없다. 실패·release 기록.

264개는 유효 benchmark의 측정 요청만 센 값으로 smoke·warmup·별도 verify 활동은 제외했다. full의 추가 1회 결과를 위 short의 3회 점수에 섞지 않았다. [과거 추천 문서](BENCHMARK-RECOMMENDATION.md)는 당시 기록으로 보존한다.

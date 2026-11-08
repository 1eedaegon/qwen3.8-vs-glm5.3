# 실험 목록과 결정 (2026-11-05)

> 후속 실측·실패 재시도는 [2026-11-07 두 번째 사이클](ROUND2-RESULTS.md)을 참조한다. 아래의 계획·후보 표는 최초 사이클 시점이며, b12x 전용 이미지가 있다는 사실만으로 Thor 지원이 입증되지는 않는다.

> 설정별 성능의 **원인**(바이트/토큰, 커널 분해, MTP 단계 비용)은 [ANALYSIS.md](ANALYSIS.md)에 기록한다.

> **2026-11-07: 1사이클 종료.** 결과는 `runs/campaign/report.md`, 원인 분석과 실패 목록은 [ANALYSIS.md](ANALYSIS.md) 9절을 본다.

목표: Jetson Thor 한 대에서 Qwen3.8-Flash-Next / GLM-5.3-Flash로 단일 요청 40 tok/s 이상.
원칙:
- 서버는 한 번에 하나만 띄운다.
- 서버를 끌 때마다 메모리가 반환될 때까지 기다린다.
- GPU 깨짐을 최소화한다.

자세한 판정 기준은 README에 있다.
- 실험마다 서버를 3번 새로 띄워 측정한다.
- 짧은 벤치: 입력 512 / 출력 256 / 동시 1.
- 긴 벤치: 6개 워크로드.

## 메모리 판정

물리 메모리와 가용량:
- 물리 메모리 122.8 GiB.
- 재부팅 직후 MemAvailable 116 GiB.
- 다른 앱은 1.1 GiB뿐이라, 앱을 종료해도 판정은 바뀌지 않는다.

| 모델 | 메모리에 올라가는 크기 | 판정 |
|---|---:|---|
| Qwen IQ3_XXS / Q2_K_XL / IQ4_XS | 76 / 73 / 87 GiB | 가능 |
| Qwen Q4_K_XL | 104 GiB | 가능 (디스크 확보 후) |
| Qwen NVFP4 + PLE mmap (`--lazy-mode on`) | 약 67 GiB (expert NVFP4 56 + BF16 10, PLE FP8 50 GiB는 디스크) | 가능 (변환 + 디스크 확보 후) |
| Qwen NVFP4 전부 메모리에 올림 | 약 117 GiB | 불가 |
| GLM IQ1_S / IQ1_M / IQ2_XXS | 87 / 91 / 95 GiB | 가능 (GPU 상주, DirectIO 로드 필요) |
| GLM IQ3_XXS | 112 GiB | 제외: 여유 4 GiB, GPU 깨짐 위험 |
| GLM NVFP4 | 약 173 GiB (PLE 없음) | 불가: 물리 메모리 초과 |
| GLM Q4_K_XL 이상 | 186 GiB 이상 | 불가 |

GLM IQ1_S를 mmap으로 로드했을 때 생긴 일:
- 가용 메모리가 116 → 1.1 GiB까지 떨어졌다. 보호 장치가 서버를 내렸고, GPU는 무사했다.
- 그래서 GLM의 GPU 상주 실험은 `--load-mode dio`로 로드한다.

MoE expert를 CPU로 옮겨도 메모리 한계는 넘을 수 없다.
- Thor는 CPU와 GPU가 같은 메모리를 쓴다.
- 실제로 Qwen에서 측정한 결과 모두 더 느렸다 (decode 6.9–16 tok/s, baseline 23.8).

## 실행 단계 A: 지금 돌고 있는 one-shot (`runs/oneshot`)

| 단계 | 실험 수 × 반복 | 서버 실행 수 | 상태 |
|---|---|---:|---|
| Qwen IQ3 옵션 | 12 × 3 | 36 | 완료 (36/36 성공) |
| GLM IQ1_S 옵션 | 11 × 3 | 33 | 실행 중 (DirectIO 적용 후 재시작) |
| Qwen 양자화 비교 (Q2_K_XL, IQ4_XS) | 2 × 3 | 6 | 대기 |
| GLM 양자화 비교 (IQ1_M) | 1 × 3 | 3 | 대기 |
| 긴 벤치: 모델별 baseline + 가장 빠른 설정 | ≤2 × 6 워크로드 × 3 × 2 모델 | ≤72 | 대기 |
| **합계** | | **≤150** | |

옵션 12종:
- baseline
- kv-q8, kv-q4
- no-mmap
- flash-off
- moe-cpu, moe-first8, moe-cache
- ubatch128
- threads8
- mtp3
- ple-lazy (Qwen만 해당; GLM은 PLE가 없어 11종)

## 실행 단계 B: 단계 A가 끝난 뒤 추가 (결정)

NVFP4 체크포인트는 고정된 llama.cpp 변환기로 GGUF NVFP4로 바꾼 뒤 같은 하네스로 돌린다.
- 변환 설정: `--outtype auto`로 FP8 PLE를 FP8 그대로 유지한다.
- 변환 실행: 메모리를 48 GiB로 제한한 컨테이너 안에서 서버와 서버 사이에 돌린다.
- 원본 safetensors: 변환이 끝나면 지운다.

| 실험 | 서버 실행 수 | 조건 |
|---|---:|---|
| **Qwen NVFP4** (nvidia/Qwen3.8-Flash-Next-NVFP4) 옵션 | 10 × 3 = 30 | 아래 참고 |
| Qwen NVFP4 긴 벤치 (baseline + 가장 빠른 설정) | ≤36 | |
| **GLM REAP50 NVFP4** (patrickbdevaney/GLM-5.3-Flash-REAP50-NVFP4-v2) 옵션 | 11 × 3 = 33 | 아래 참고 |
| GLM REAP50 NVFP4 긴 벤치 | ≤36 | |
| Qwen Q4_K_XL (baseline, mtp3) | 2 × 3 = 6 | |
| GLM IQ2_XXS (baseline, mtp3) | 2 × 3 = 6 | |
| **합계** | **≤147** | |

Qwen NVFP4 옵션은 MoE 3종(cpu / first8 / cache), KV, MTP 등 10종이다.
- PLE는 모든 실험에서 디스크에 두고 필요한 행만 읽는다 (`--lazy-mode on`).
- PLE를 메모리에 다 올리는 설정(117 GiB)과 no-mmap은 메모리를 넘어 제외했다.

GLM REAP50 NVFP4 옵션은 MoE 3종을 포함한 11종이다.
- DirectIO로 로드한다.
- REAP50은 층마다 expert를 288개 중 144개만 남긴 버전이다 (157B total, 12.5B active).
- 체크포인트 크기는 98 GiB이고, 공개자가 Jetson AGX Thor용 빌드라고 밝힌다.
- GLM NVFP4 원본(190 GiB)은 Thor 한 대의 메모리에 들어가지 않는다.

### 분석: 40 tok/s의 조건

REAP50 카드에 공개된 Thor 수치이다 (제3자 측정, 미검증).
- 토큰당 메모리 읽기가 14.1 GB이고, Thor 대역폭은 273 GB/s이다.
- 그래서 MTP 없이 토큰을 하나씩 생성하면 이론상 최대가 약 19 tok/s이다.
- llama.cpp로는 13.5–14.7 tok/s가 나왔다.
- 전용 CUDA 서버에서 MTP를 쓰면 일반 문장 28 tok/s, JSON·코드 38.8–42.4 tok/s가 나왔다.

우리 측정에서 얻은 결론:
- Thor는 CPU와 GPU가 같은 메모리를 쓴다. 그래서 MoE를 CPU로 옮겨도 메모리 한계를 넘지 못하고 속도만 떨어진다 (Qwen decode 6.9–16 tok/s, baseline 23.8).
- 40 tok/s에 필요한 레버는 두 가지다.
  1. 토큰당 읽는 바이트를 줄인다: NVFP4, expert pruning.
  2. MTP draft 적중률을 높인다.
- 현재 벤치 입력은 숫자 레코드라 MTP에 불리하다. 실제 업무 프롬프트로 MTP를 다시 측정하는 것을 권장한다.

실행 안 함:
- GLM NVFP4 원본: 물리 메모리 초과.
- GLM IQ3_XXS 이상: GPU 깨짐 위험 또는 메모리 초과.
- vLLM PLE mmap 패치: 이 장비(SM110)용 vLLM이 없다.
- nvidia *-FP4-Local: scale factor가 새 형식이라 전용 vLLM 컨테이너가 필요하다.
- REAP50 전용 CUDA 서버: 별도 런타임이다.

## 런타임 검증과 엔진별 비교 (단계 B 안에서 실행)

문서만 보고 "지원/미지원"을 판정하지 않는다. 런타임마다 이 Thor에서 아래 순서를 실제로 실행한다.

1. 설치 또는 빌드
2. GPU 커널 실행
3. 모델 변환·로드
4. 서버 기동
5. 벤치

각 단계의 성공·실패, 걸린 시간, 로그 끝부분을 `runs/campaign/verify/<런타임>.json`에 남긴다. 통과한 런타임은 llama.cpp와 같은 방식으로 측정한다.
- 서버는 하나씩 띄운다.
- 메모리 반환을 확인한 뒤 다음 서버를 띄운다.
- 실패하면 메모리를 비우고 최대 3회 시도한다.

| 런타임 | 고정 버전 | 대상 | 실험 | 서버 실행 수 |
|---|---|---|---|---:|
| llama.cpp (기준) | 13ec8f6, SM110 빌드 | 위 GGUF 전부 | 옵션 10–12종 | (위 표) |
| vLLM | vllm-openai nightly-dev-arm64-cu130-3af35c1 | Qwen NVFP4, GLM REAP50 NVFP4 | baseline, kv-fp8, mtp3 | 18 |
| SGLang | lmsysorg/sglang nightly-dev-cu13-20261103-797af717 | 같음 | 같음 | 18 |
| vLLM-b12x (PLE disk) | eugr/spark-vllm-b12x nightly-20261102, CUTE_DSL_ARCH=sm_110a | nvidia Qwen FP4-Local | 같음 | 9 |
| NemoClaw-Thor 레시피 | pastoriomarco/NemoClaw-Thor dd07dcc (자체 빌드한 SM110 vLLM) | RadixArk Qwen NVFP4 (FP8 혼합 / 원본) | recipe, MTP 끔, original | 9 |
| TensorRT Edge-LLM | NGC tensorrt 25.10 + wheel 0.11.1 | Qwen NVFP4, GLM REAP50 | baseline (동시 1만) | 6 |
| Strata (Qwen) | sergqwer/strata-nvfp4 586dc5e, sm_110 소스 빌드 | qwen-nvidia-nvfp4 | baseline (chat API) | 3 |
| Strata (GLM) | lighttransport/Strata 232f89a, sm_110 빌드 | REAP50 Q23 | 도구의 자체 보고 속도 (하네스 측정 아님) | – |

NemoClaw-Thor에서 가져온 GPU 깨짐 방지 설정:
- 모든 vLLM에 `VLLM_DISABLED_KERNELS`(CUTLASS FP8/INT8 3종)를 넣는다. SM110 Xid 43 크래시를 막는다.
- Edge-LLM은 동시 요청을 보내면 엔진이 깨진다는 기록이 있어, 동시 1 요청만 측정한다.

비교 가능한 범위와 차이:
- 엔진별 비교는 `runs/campaign/report.md`의 "By engine / setting / load mode / MoE / MTP" 표에서 본다.
- Strata와 Edge-LLM은 chat API로 측정한다. 입력 토큰 수에 chat template이 더해지므로, 그 수를 기록하고 차이를 성능 요인으로 남긴다.
- NemoClaw 레시피가 공개한 값은 C1 46.7 tok/s(JetPack 7.1, swap 32 GiB)이다. 이 장비는 JetPack 7.0(L4T 38.2.2)에 swap이 없으며, 이 차이도 성능 요인 열(l4t, swap_gib)로 기록한다.

## 회귀 1회 (단계 B 다음)

중간에 멈추면서 빠진 실험까지 포함해, 모든 실험을 1회씩 다시 돌린다.
- 조건: 서버를 1번 새로 띄워 측정하고, 워크로드는 입력 512 / 출력 256 / 동시 1이다.
- 결과는 본 측정의 중앙값과 나란히 비교한다 (`runs/campaign/report.md`의 change 열).

| 대상 | 서버 실행 수 |
|---|---:|
| Qwen IQ3 옵션 | 12 |
| GLM IQ1_S 옵션 | 11 |
| Qwen NVFP4 옵션 | 10 |
| GLM REAP50 NVFP4 옵션 | 11 |
| Qwen Q4_K_XL (baseline, mtp3) | 2 |
| GLM IQ2_XXS (baseline, mtp3) | 2 |
| 비교용 양자화: Qwen Q2/IQ4, GLM IQ1_M | 3 |
| 엔진 (단계 B에서 성공한 것만): vLLM, SGLang, b12x, NemoClaw, Strata | 최대 약 20 |
| **합계** | **약 71** |

비교용 양자화는 하나씩 다시 받아 측정한 뒤 바로 지운다.
- 이렇게 해서 디스크 한도를 넘지 않는다.
- 한 단계가 실패하면 기록하고 다음 단계로 넘어간다.
- GPU 이상이나 메모리 반환 실패가 나면 전체를 즉시 멈춘다.

실행:
- `scripts/oneshot.sh campaign`: 실행 중인 one-shot이 끝나면 자동으로 시작한다.
- 같은 명령을 다시 실행하면 이어서 진행한다.
- 로그는 `runs/campaign/campaign.log`에 남는다.

## 디스크 계획 (2026-11-05, 정리 후 여유 258 GiB)

정리한 것은 아래 두 가지다. 롤백용 예전 nix 세대는 유지했다.
- 안 쓰는 uv 캐시: 8 GiB
- 참조되지 않는 nix store 경로: 약 84 GiB

이 프로젝트가 받은 파일만 아래 순서로 지운다. 모두 다시 받을 수 있는 파일이다.

| 단계 | 작업 | 남는 여유 |
|---|---|---:|
| 1 | 비교용 Q2/IQ4/IQ1_M 삭제 (+253 GiB) | 약 511 GiB |
| 2 | Qwen NVFP4 원본 124 → 변환 120 → 원본 삭제 | 약 391 GiB |
| 3 | GLM REAP50 원본 98 → 변환 약 95 → 원본 삭제 | 약 296 GiB |
| 4 | Q4_K_XL 104, IQ2_XXS 95 받기 | 약 97 GiB |
| 5 | 회귀: Q4/IQ2 측정 후 삭제 | |
| 6 | 회귀: 비교용 양자화를 하나씩 받아 측정한 뒤 삭제 | |

디스크가 부족하면 그 단계만 기록하고 건너뛴다. 단계마다 최대 3번 시도하고, 시도 사이에 메모리를 비운다.

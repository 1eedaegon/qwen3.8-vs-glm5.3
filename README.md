# Jetson Thor one-shot: Qwen3.8-Flash-Next vs GLM-5.3-Flash

처음 확인할 문서는 [Round5 최종 가이드: 설정·선택 이유·코딩·연동](docs/ROUND5-FINAL-GUIDE.md)입니다.
후속 조사: [atdev 벤치 방식과 비교 한계](docs/ATDEV-BENCHMARK-REVIEW.md),
[MTP·DFlash2와 후속 디코딩 후보](docs/DECODING-METHODS-REVIEW.md),
2026-11-08 Qwen 우선·GLM 후속 검증은 **20개 벤치 서버·218회 측정 호출**을 완료했습니다.
[설정과 재현 명령](docs/ROUND5-SETTINGS.md), [원문 기반 결과](docs/ROUND5-RESULTS.md),
[코딩 에이전트 연동](runs/round5-20261108-independent/CODING-AGENT-INTEGRATION.md),
[최종 환경 복원 확인](runs/round5-20261108-independent/final-environment.json)을 확인하세요.
독립 Qwen IQ3/MTP1은 고정 길이24.4779 tok/s·코딩3/3, GLM IQ1/MTP4는16.4578 tok/s입니다.
GLM은 별도 budget0 설정에서 코딩3/3이지만 대화 회귀6/12와 본문 오류가 남아 일반 대화용 권장으로 승격하지 않았습니다.
같은 로컬 코딩3과제의 준비 후 평가 시간은 Nemo Qwen51.93초, 독립 Qwen90.30초, GLM budget0 160.05초였습니다.
각1회·작은 과제의 관측이며 SWE-bench 점수나 일반 코딩 능력 순위가 아닙니다. OpenCode는 양 모델의 텍스트 연결까지 검증했습니다.

기존 속도 기준선은 [Round4 최종 가이드](docs/FINAL-GUIDE.md), [Round4 설정·벤치 목록](docs/ROUND4-SETTINGS.md),
[결과](docs/ROUND4-RESULTS.md), [고정 환경과 재현 명령](runs/round4-20261107/REPRODUCIBILITY.md)을 확인하세요.
현재 고정 길이 C1 권장은 CPU 최소2601 MHz + CUTLASS + MTP4이며, 세 재시작 중앙값은37.8825 tok/s입니다.
MTP5 thinking-off 대화는 세 재시작 중앙값64.9063 tok/s로, 작업별 장단점이 있는 별도 선택지입니다.
Round4의13서버·208요청은 이번 Round5 집계와 별개이며 고정 길이40 tok/s 목표는 여전히 미달입니다.
이전 CUTLASS·CPU 검증과 실패 복구 이력은 [Round3 설정](docs/ROUND3-SETTINGS.md)과 [결과](docs/ROUND3-RESULTS.md)에 있습니다.
전체 모델 비교·실패 경로 재시도와 기존 긴 문맥/C4 결과는 [Round2 설정](docs/ROUND2-SETTINGS.md),
[결과](docs/ROUND2-RESULTS.md), [실측 표](runs/round2-20261107/report.md)에 있습니다.
[추천 목록](docs/BENCHMARK-RECOMMENDATION.md)은 첫 분석 시점의 근거이고,
[실험 설계](docs/ROUND2-PLAN.md)는 후속 재측정의 조건입니다.
아래 one-shot은 초기 llama.cpp 캠페인용이며, 새 NemoClaw 프로필 재현에는 위 Round4 명령을 사용합니다.
아래 NVFP4·vLLM 지원 제한도 초기 llama.cpp 실험 범위에 해당합니다.
후속 NemoClaw의 PLE mmap·FP8 hybrid 경로는 실제 실행에 성공했습니다.

명령 하나로 **GPU 검사 → RAM에 맞는 양자화 선택 → (백그라운드) 다운로드 → 벤치 → 리포트**까지
진행합니다. 목표는 단일 요청 **40 tok/s 이상**인 설정을 찾는 것입니다.

```bash
scripts/oneshot.sh smoke     # 가벼운 검사: GPU kernel + llama-server 이미지 + tiny 모델 (수 분)
scripts/oneshot.sh start     # 전체 실행. 터미널과 분리되어 SSH가 끊겨도 계속 진행
scripts/oneshot.sh status    # 실행 여부, 다운로드 상태(downloads.json), 로그 끝부분
scripts/oneshot.sh logs      # 로그 따라보기
scripts/oneshot.sh stop      # 정상 종료(현재 서버 종료, 컨테이너 제거). 다시 start하면 이어서 실행
scripts/oneshot.sh plan      # 무엇을 받을지 선택만 (GPU, 다운로드 없음)
```

결과는 `runs/oneshot/report.md`에 남습니다. 중간에 끊겨도 **같은 명령으로 다시 실행하면 이어서** 진행합니다.
다운로드 파일은 `~/.cache/thorbench/models`에 보관하며 자동으로 지우지 않습니다.

## 누가 무엇을 실행하나

- **nix**: Python 오케스트레이터(httpx, huggingface_hub)와 docker CLI를 버전 고정해서 띄우는 역할만 합니다.
- **Docker**: `runtime/Dockerfile`로 CUDA 13.0 + llama.cpp(커밋 고정, SM110)를 빌드하고,
  호스트 NVIDIA 드라이버/런타임으로 실행합니다. 호스트 드라이버, 데몬, swap, 전원 모드는 바꾸지 않습니다.

## 실행 순서

1. 호스트 검사 + CUDA probe(실제 kernel/할당/복사).
2. 양자화 선택(`selection.json`). 선택 직후 **다운로드가 백그라운드에서 시작**합니다.
3. llama-server 이미지 빌드 → tiny 모델로 실제 서버 프로토콜과 GPU offload 확인.
4. 벤치. **서버는 항상 하나만 실행**합니다. 실험마다 시작 → 측정 → 종료 후,
   컨테이너가 사라지고 사용 가능 RAM이 시작 전 수준(허용 오차 3 GiB)으로 돌아온 것을 확인해야
   다음 서버를 띄웁니다. 확인되지 않으면 서버를 겹쳐 띄우지 않고 실행을 멈춥니다.
   - `<model>-1-options`: 기준 양자화에서 옵션 하나씩 변경
   - `<model>-2-quants`: RAM에 맞는 다른 양자화를 기준 설정으로 비교
   - `<model>-3-full-*`: 기준 설정과 가장 빠른 설정을 긴 입력과 동시 요청으로 검증
5. `report.md`: 모델별 상태, 가장 빠른 설정 순위, 각 단계 리포트 링크, 실행하지 않은 항목과 이유.

다운로드 순서는 단계가 필요로 하는 순서입니다: Qwen 기준 → Qwen MTP → GLM 기준 → GLM MTP → 대체 양자화.
Qwen 옵션 벤치가 도는 동안 GLM과 대체 양자화를 받습니다. 다운로드는 최대 5번 재시도하고
SHA256을 검증합니다. 긴 벤치(3단계) 전에 모든 다운로드가 끝나므로 최종 측정은 다운로드와 겹치지 않습니다.

## 양자화 선택 (이 장비: MemAvailable 약 99 GiB)

선택 기준: 파일 크기 + 8 GiB ≤ MemAvailable. 실험마다 다시 하는 검사는 + 6 GiB이며,
실행 중 MemAvailable이 4 GiB 밑으로 떨어지면 서버를 종료합니다.

| 모델 | 기준 | MTP draft | 대체 양자화 | 제외 |
|---|---|---|---|---|
| Qwen | UD-IQ3_XXS 76.3 GiB | Q8_0 3.9 GiB | UD-Q2_K_XL 73.5, UD-IQ4_XS 87.3 | UD-Q4_K_XL 103.7 |
| GLM | UD-IQ1_S 86.7 GiB | Q4_0 4.6 GiB (ggml-org) | UD-IQ1_M 90.9 | UD-IQ2_XXS 94.9 이상 |

다운로드 합계 약 423 GiB입니다. 디스크 여유 20 GiB를 남기지 못하면 대체 양자화부터 제외합니다.
**NVFP4는 실행하지 않습니다.** 체크포인트가 Qwen 123.6 GiB, GLM 190.4 GiB로 물리 RAM(122 GiB)보다 크고,
약 4.5비트로 고정된 형식이라 RAM에 맞게 줄일 수 없습니다. vLLM PLE paging 패치도 이 장비(SM110)에 없습니다.

## 실험 목록 (llama.cpp, 기준에서 한 축씩 변경)

| suffix | 변경 |
|---|---|
| `baseline` | GPU layers 999, `--fit off`, mmap, lazy off, KV f16, FA on, ubatch 512, threads=코어 수 |
| `kv-q8`, `kv-q4` | KV cache q8_0 / q4_0 |
| `no-mmap` | `--load-mode none` |
| `ple-lazy` (Qwen) | `--lazy-mode on`: PLE 같은 큰 tensor를 필요한 row만 디스크에서 읽음 |
| `flash-off` | Flash Attention off |
| `moe-cpu`, `moe-first8`, `moe-cache` | 전체 / 앞 8개 층 expert CPU, CPU expert + GPU 캐시 4 GiB |
| `ubatch128`, `threads8` | prefill 배치 / CPU 스레드 |
| `mtp3` | MTP draft로 speculative decoding, draft 3 토큰, draft도 전부 GPU |
| `<quant>` | 대체 양자화 (기준 설정 그대로) |

설정마다 서버를 3번 새로 띄워 측정합니다. 짧은 벤치는 입력 512 / 출력 256 / 동시 1이고,
긴 벤치는 2048/512, 8192/256, 32768/256 (동시 1)과 512/256, 2048/256 (동시 4)를 추가합니다.

## 판정과 읽는 법

- `e2e_tps_median`(출력 토큰 / 요청~stream 종료, TTFT 포함)이 **3회 모두 40 이상**이어야 YES입니다.
  출력·입력 토큰 수가 정확하지 않거나, stream이 끊기거나, 반복이 실패하면 통과로 보지 않습니다.
- `summary.csv`의 `concurrent_download=True`는 백그라운드 다운로드와 겹쳐 측정된 실행입니다.
  GPU에 올라간 가중치는 영향이 없지만(Thor에서 llama.cpp는 가중치를 GPU 버퍼로 복사),
  `moe-cpu`, `no-mmap`, `ple-lazy`처럼 디스크를 읽는 실험은 영향을 받을 수 있습니다.
- `gpu_layers`, `fa_on_cpu`는 서버 로그에서 읽은 실제 배치입니다. `fa_on_cpu=True`면 llama.cpp가 그 설정에서
  Flash Attention을 CPU로 돌렸다는 뜻입니다(예: 지원되지 않는 head size + KV 양자화 조합).
- 입력은 고정 seed의 합성 숫자 레코드이고 속도만 잽니다. **IQ1/IQ2와 KV q4의 정확도는 따로 확인하세요.**
- 결과가 YES여도 종료 코드만 보지 말고 `report.md`를 읽으세요. 모든 모델이 measured일 때만 종료 코드가 0입니다.

## 개발

```bash
nix develop -c python -m pytest --cov=thorbench   # 단위, fake server 통합, 파이프라인 E2E (모델 성능 증거 아님)
nix flake check                                   # 같은 테스트를 nix sandbox에서
```

출처: [docs/RESEARCH.md](docs/RESEARCH.md). 설계: [docs/ONESHOT-PLAN.md](docs/ONESHOT-PLAN.md).
이전 수동 하네스(CLI, vLLM/NVFP4 경로, configs)는 `runs/backup-before-oneshot-only-20261104.tar.gz`에 보관했습니다.

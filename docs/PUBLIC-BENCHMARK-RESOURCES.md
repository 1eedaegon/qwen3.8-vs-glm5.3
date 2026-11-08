# 공개 코딩·성능 벤치의 자원과 실행 범위

2026년 11월 9일 조사. **공개 벤치라고 모두 수백 GB의 추가 디스크가 필요한 것은 아니다.** 함수·프로그램의 정답 평가, 실제 저장소 이슈 해결, 모델 서버의 처리량 측정은 필요한 실행 환경이 다르다. 현재 공간은 SWE-bench의 공식 안내 기준보다 적지만, 기존 모델 서버를 재사용하는 함수 단위 평가까지 디스크 때문에 불가능하다고 판단할 근거는 없다.

이 문서의 자원 조사 단계에서는 문서·공식 소스와 파일 크기·파일시스템 정보를 읽기만 했다. 공개 벤치 실행, 모델·데이터 다운로드, 삭제·prune는 하지 않았다. 별도로 진행한 Round7의 SGLang 런타임 이미지 빌드는 빌드 기록에 남겼다. 아래 공개 벤치 실행 순서는 다음 작업을 위한 제안이며 완료 실적이 아니다.

## 현재 장비에서 확인한 자원

2026-11-09 00:07 KST의 `df -B1 .`, `docker system df`, `uname -m` 기준이다. 여유 공간은 이후 작업에 따라 달라지므로 실행 직전에 다시 확인해야 한다.

| 항목 | 확인 결과 | 해석 |
|---|---|---|
| 작업 디스크 | `/dev/nvme0n1p1`, `/`, 사용률 95% | 작업 폴더와 `/var/lib/docker`가 같은 파일시스템을 사용 |
| 사용 가능한 디스크 | 51,435,274,240 bytes = 약 **51.4GB / 47.9GiB** | GB와 GiB를 섞어 비교하지 않음 |
| CPU 아키텍처·수 | `aarch64`, 논리 CPU 14개 | x86_64 전용 이미지·패키지를 그대로 쓸 수 있다고 가정하지 않음 |
| 메모리 | 128GB급 통합 메모리, OS 표시 `MemTotal: 128790768 kB` | 모델·GPU 작업·CPU 평가가 같은 메모리를 공유 |
| Docker 이미지 | 19개, 141.3GB; reclaimable 표시 111.4GB | 현재 여유 공간이 아니며, 보존할 로컬 이미지도 포함될 수 있음 |
| Docker build cache | 331.7kB | 이것만 정리해서 의미 있는 공간을 확보하기 어려움 |
| 다른 마운트 | 큰 영구 데이터 볼륨 없음; EFI 약63MiB | `/dev/shm`의 약62GiB는 RAM이며 별도 SSD 공간이 아님 |

메모리 총량만으로 평가를 병행할 수 있다고 판단하지 않는다. 이전 GLM 코딩 실행의 최소 available RAM은 MTP에서 13.818GiB, DFlash에서 20.971GiB였다. 서버와 테스트 worker를 함께 실행할 때는 해당 조합의 실제 여유를 확인해야 한다. [Round6 메모리·코딩 기록](ROUND6-RESULTS.md)

## 벤치 종류별로 필요한 것

| 구분 | 대표 벤치와 측정 대상 | 공식 문서에서 확인한 자원·실행 방식 | 이 장비에서의 판단 |
|---|---|---|---|
| 함수 단위 코드 정답 | EvalPlus의 HumanEval+·MBPP+: 생성 코드를 테스트해 pass@k 측정 | 기존 OpenAI 호환 API 또는 저장된 생성물을 사용할 수 있음. 기본 메모리 제한은 **프로세스마다 `min(4GB, system_maximum)`**이며 전체 RAM 최소 요구량은 아님 | 새 모델 복제가 필수는 아님. 선택 버전의 의존성·격리 환경·ARM64 실행을 작은 pilot으로 확인 |
| 대회형 프로그램 생성·수정 | LiveCodeBench: 코드 생성, self-repair, 실행·출력 예측 | 공식 설치 안내는 Python 3.11과 uv, 저장된 생성물을 평가하는 `custom_evaluator`를 제공 | 확인한 README에는 고정 disk/RAM 요구량이나 ARM64 호환 보장이 없음. 데이터 release와 실행 환경을 고정해야 함 |
| 실제 저장소 이슈 해결 | SWE-bench: 저장소·이슈를 받아 patch 생성, 해당 저장소 테스트로 검증 | **여유 디스크 120GB 이상, RAM 16GB, CPU 8코어 이상**을 안내. x86_64 권장, ARM64는 실험적. 저장소·과제별 Docker 환경을 사용 | 현재 여유 51.4GB는 공식 안내 기준보다 적음. 별도 공간과 ARM64 이미지·테스트 호환성 검증이 필요 |
| 모델 서버 성능·부하 | llama.cpp SPEED-Bench 등: 요청 지연, 처리량, draft 수락률, 동시 요청 | 이미 실행 중인 서버에 요청하는 클라이언트이며 서버를 직접 기동하지 않음. 데이터·클라이언트·결과 저장 공간과 서버의 모델/KV 메모리를 구분 | 기존 서버·가중치를 재사용할 수 있음. 데이터 종류·요청 수·context·동시성에 맞춰 추가 공간과 메모리를 확인 |

근거: [EvalPlus CLI](https://github.com/evalplus/evalplus/blob/master/docs/cli.md), [프로그램 실행·메모리 제한](https://github.com/evalplus/evalplus/blob/master/docs/execution.md), [LiveCodeBench 공식 README](https://github.com/LiveCodeBench/LiveCodeBench), [SWE-bench 자원·캐시 안내](https://www.swebench.com/SWE-bench/reference/harness/), [SWE-bench ARM 안내](https://github.com/SWE-bench/SWE-bench), [llama.cpp SPEED-Bench 클라이언트](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/bench/speed-bench/README.md).

SWE-bench의 120GB는 데이터셋 텍스트 크기가 아니라 평가 환경을 포함한 여유 공간 안내다. 공식 캐시 설명은 기본 `env`를 약100GB, 전체 `instance` 캐시를 약2,000GB로 제시한다. 현재 v5 README는 ARM 계열에서 task repository와 Docker Buildx로 이미지를 로컬 빌드하도록 안내한다. 소수 과제가 실제로 쓰는 공간은 선택한 저장소와 이미지 공유에 따라 달라지므로, 모든 단일 과제가 반드시 120GB를 쓴다고 해석하지 않는다. [공식 harness 설명](https://www.swebench.com/SWE-bench/reference/harness/)

EvalPlus와 LiveCodeBench에서 고정 디스크 요구량을 확인하지 못했다는 것은 추가 공간이 전혀 필요 없다는 뜻이 아니다. 선택한 패키지·컨테이너·데이터·출력의 실제 크기는 아직 측정하지 않았다. 또한 EvalPerf는 **생성된 코드의 실행 효율**을 평가하므로 LLM 서버의 tok/s 측정과 구분한다. [EvalPlus 평가 범위](https://github.com/evalplus/evalplus)

## 이전에는 왜 공개 벤치를 실행하지 않았나

**R5·R6에서 공개 벤치를 실행하다 디스크 부족으로 실패했다는 기록은 찾지 못했다.** 따라서 과거 미실행을 디스크 부족이나 권한 문제로 설명하면 부정확하다. 당시에는 모델·draft 비교와 실제 도구 연결을 우선하면서 코딩 평가를 작은 로컬 3과제로 제한했고, 공개 벤치 전체의 통합·실행까지 범위를 확장하지 않았다.

- [Round5 계획](ROUND5-PLAN.md)은 stats 버그 수정·한국어 slug 기능·cart 다중 파일 수정의 작은 저장소 3과제를 명시했다. [공개 벤치 추천](BENCHMARK-RECOMMENDATION.md)에는 EvalPlus가 있었지만, 추천·조사와 실제 실행은 다르다.
- [Round6 계획](ROUND6-PLAN.md)은 같은 3과제와 fixture를 재사용하고, 계열별 첫 모델 시작부터 공통 2시간을 적용했다. 선별·반복·품질·코딩·정리를 이 안에 배치한 범위 선택이었다.
- 명시적으로 시간 때문에 중단한 증거는 **Qwen 추가 foreground 서비스 검사**다. 남은 134.025초가 시작 기준 600초보다 짧아 모델 기동 전에 `not_run_budget`으로 남겼다. 이 기록을 SWE-bench나 EvalPlus 실행 실패로 바꿔 설명하지 않는다. 미실행 영수증

Round6의 코딩 3/3은 실제 read/write/test와 공개·숨김 검사를 통과한 **작은 로컬 회귀 결과**다. SWE-bench, HumanEval+, LiveCodeBench의 공식 점수나 일반 코딩 능력 순위가 아니다. 지금의 디스크 부족 가능성과 당시 평가 범위를 좁힌 결정을 구분해야 한다. [결과·한계](ROUND6-RESULTS.md)

## 현실적인 다음 순서

1. **EvalPlus부터 기존 서버를 재사용한다.** harness release/commit과 HumanEval+ 데이터 버전·해시를 먼저 고정하고, 현재 OpenAI 호환 endpoint로 생성하는 경로와 격리된 CPU 실행 경로를 분리한다. 전체 vLLM 모델 환경을 새로 설치하는 경로를 기본 전제로 삼을 필요는 없다.
2. 사전에 정한 작은 pilot으로 API 출력 형식, 코드 추출, timeout/OOM 처리, ARM64 의존성, 격리·정답 검사를 확인한다. pilot은 호환성 확인이며 공개 순위 점수가 아니다. 문제가 없으면 **고정한 HumanEval+ 전체 과제**, 다음으로 필요에 따라 MBPP+ 전체 과제로 확대한다.
3. 서버 성능은 별도 평가한다. 같은 입력·출력 정책에서 TTFT·요청 완료시간·처리량·동시성을 기록하고, 작은 코드 정답 점수나 에이전트 완료시간과 합쳐 하나의 점수로 만들지 않는다.
4. **SWE-bench는 별도 준비 단계로 둔다.** 충분한 디스크 공간을 먼저 확보하고 ARM64의 소수 과제로 이미지 빌드·기준 patch·테스트 환경이 정상인지 확인한다. 이후 선택한 dataset split 전체로 확대한다. 테스트 실행 환경을 별도 x86_64 머신으로 분리한다면 모델 서버와 평가 머신의 위치·자원·시간 측정 경계를 함께 기록한다.

일부 과제만 실행하면 `HumanEval+ 사전 지정 subset N개`, `SWE-bench Verified subset N개`처럼 표시한다. **subset의 통과율을 전체 공식 점수로 보고하지 않으며**, 실패하거나 환경 준비가 안 된 과제를 조용히 분모에서 빼지 않는다. 실행 이후 잘 나온 과제만 골라 subset을 만들지 않는다.

## 공개 결과에 남길 최소 재현 정보

| 항목 | 기록할 내용 |
|---|---|
| 평가 대상 | dataset 이름·release/revision·split·파일 해시, 전체 task ID, subset 선정 규칙·seed |
| 모델·생성 정책 | 본체·draft 파일 해시와 양자화, tokenizer·chat template, temperature·seed·samples/task, reasoning·stop 정책 |
| 실행 환경 | harness commit·패치, 컨테이너 digest·CPU 아키텍처, 모델 서버 build·GPU·CPU 정책, context·동시성 |
| 예산 | 입력·출력 토큰 상한, agent turn·tool 호출·과제 timeout·재시도 상한, 전체 실행 시간 제한 |
| 정답 검증 | 공식 판정 코드와 테스트 버전, 기준 답안/patch의 환경 검증, sandbox·worker·메모리 제한, 코드 추출·후처리 규칙 |
| 원문·실패 | 생성 답변·patch·도구 기록·토큰·시간, test log·종료 원인, timeout/OOM·인프라 실패와 정답 실패의 구분 |
| 집계 | 계획·시도·완료·채점 가능·통과 수, 실패·미실행 ID, pass@k 정의와 samples/task, 반복·오차 범위 |

과거 출력이나 테스트 캐시를 재사용했다면 그 범위를 남긴다. 특히 SWE-bench는 같은 run ID와 instance ID에서 patch가 달라도 기존 결과를 재사용할 수 있다고 안내하므로, 다른 예측을 평가할 때 새 run ID를 사용해야 한다. [공식 결과 캐시 설명](https://www.swebench.com/SWE-bench/reference/harness/)

## 부록: 삭제 없이 확인한 캐시 후보

아래는 모델 가중치·원본 실험 결과·로컬 빌드 이미지를 제외하고 찾은 재생성 후보다. 실제 사용 여부와 필요한 재현 자료가 남아 있는지를 확인하기 전의 목록이며 **아무것도 삭제하지 않았다.** Docker의 reclaimable 이미지 용량도 이 합계에 넣지 않았다.

| 경로 | 확인 용량 |
|---|---:|
| `/tmp/nix-shell.{wKmIzs,0JJkyl,GwjpIl,c9Fc7y,fxOPNU,jQU0zZ}/pytest-of-benchmark` — Nsight 도구를 복제한 테스트 임시 폴더 6개 | 6.351GiB |
| `~/.cache/thorbench/engine-cache/vllm-nemoclaw*/vllm/torch_compile_cache` | 3.503GiB |
| `~/.cache/nix` | 3.171GiB |
| `~/.cache/npm` | 0.789GiB |
| `~/.cache/ms-playwright` | 0.933GiB |
| `~/.cache/uv` | 0.018GiB |
| 합계 | **14.767GiB** |

`~/.cache/thorbench/engine-cache/sglang/sglang`은 읽기 권한이 없어 용량을 확인하지 못했고, 비대화형 sudo도 암호가 필요했다. 따라서 위 합계는 전체 캐시의 확정 상한이 아니다.

별도로 검토한 PLE 파일 생성 경로가 추가47.7GiB를 요구한다면, 현재47.9GiB에 위 후보14.767GiB를 전부 회수한다고 가정해도 예비 공간20GiB를 유지하기에는 약5GiB가 더 부족하다. 이는 해당 파일 생성 경로의 조건부 계산이며, 공개 코딩·성능 벤치 자체가 PLE 파일을 요구한다는 뜻은 아니다.

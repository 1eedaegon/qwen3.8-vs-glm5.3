# atdev-serve 벤치 검토

확인일: 2026-11-08. 검토 커밋은 [`05825bd2470c932611fee514df2769f182ca10e4`](https://github.com/atdev-company/atdev-serve/commit/05825bd2470c932611fee514df2769f182ca10e4)이다. 공개 소스·결과를 조사했으며 이 설정을 Thor에서 실행한 결과는 없다. 우리 실측은 [Round5 결과](ROUND5-RESULTS.md), 후속 알고리즘 검토는 [디코딩 방식 비교](DECODING-METHODS-REVIEW.md)를 본다.

## 무엇이 다른가

우리의 e2e 지표는 디코딩 알고리즘이 아니다. 요청 시작부터 스트림 종료까지의 전체 시간을 재며 TTFT도 포함한다. MTP는 초안을 제안하고 대상 모델이 검증하는 알고리즘이다. atdev C1은 별도 DFlash2 모델의 병렬 초안과 트리 검증을 쓴다. 구성의 복잡성이나 논문 발표 시점만으로 실제 속도 우위를 판정할 수 없다.

| 항목 | 우리 완료 실험 | atdev 공개 실험 |
|---|---|---|
| 장비 | Jetson Thor, aarch64, SM110 | A100-SXM4-80GB, x86_64, SM80 |
| 대상 | Qwen3.8-Flash-Next / GLM-5.3-Flash | Qwen3.8-27B |
| 주요 경로 | Nemo FP8 hybrid/MTP, 독립 llama.cpp GGUF/MTP | C1 DFlash2 + 트리, C32 내장 MTP3 + 검증 예산 배분 |
| C1 속도 지표 | 고정 P512/O256 요청의 e2e tok/s | 자연 출력의 요청별 decode tok/s 평균 |
| 반복 | 주요 후보 fresh server 3회 | C1 96프롬프트 × 2회 |
| 코드 평가 | 로컬 3과제 read/write/test, hidden tests; 소규모 | HumanEval/MBPP 및 EvalPlus; 도구 실행 에이전트 평가 확인 안 됨 |

따라서 **atdev 408.9와 우리 37.8825 tok/s의 비율은 속도 개선 배수가 아니다.** 모델·장비·입출력·지표가 모두 다르다. atdev의 검증 환경은 [환경 기록](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/docs/ENVIRONMENT.md)에 한정된다.

## atdev 측정 조건과 비교 기준

고정 채팅 96개 중 한국어39개이며 coding/agentic/general/math를 포함한다. OpenAI 호환 스트리밍, temperature0, max_tokens1024, 측정 전 warmup을 사용한다. C1은 `(출력 토큰 수−1)/(마지막 토큰 시각−첫 토큰 시각)`의 요청별 평균, C32는 전체 출력 토큰 수/전체 벽시계 시간이다. 개발 단계에서는 같은 세션의 프롬프트별 짝 비교와 신뢰구간도 사용했다.

**96개 원문 프롬프트와 벤치 클라이언트는 배포하지 않았다.** SSE 묶음, 실패·재시도, 특수 토큰과 reasoning 토큰의 처리까지 독립 재현할 수 있는 공개 하네스는 아니다. 우리 `decode_estimate_tps`도 스트림 content chunk 시간에 기반한 추정치이므로 실제 개별 토큰 시각과 구분해야 한다. [측정 설명](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/docs/BENCHMARKS.md)

| 공개 설정 | 속도 | 해석 |
|---|---:|---|
| C1 fast | 408.9 decode tok/s | W3 overlay + 재학습 DFlash2 d16 + 트리 |
| C1 accuracy | 357.1729 decode tok/s | W3 제외, 양자화 verify head 등은 유지; 2회 |
| 현재 C32 Hadamard | 2688.1288 aggregate tok/s | W4A4 + MTP3; **1회** |
| 이전 C32 | 2730.9 aggregate tok/s | 비회전 W4A4; 현재 배포 설정과 다름 |

C1의 14.2배는 기본 BF16 대비이며, 최적 stock vLLM 대비는 2.08배이다. 같은 target 가중치를 쓴 engine-only 단계는 1.45배였다. 기본 BF16과 최적화 단계는 모든 플래그가 같지 않다. C1 accuracy도 stock INT4와 비트 단위 일치를 의미하지 않는다. 현재 C32 한 번의 결과와 과거 다른 설정의 네 번 교대 실험을 합쳐 반복 근거로 쓰면 안 된다. [결과 및 제한](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/docs/ACCURACY.md)

## 설정과 품질

C1 launcher는 `RedHatAI/Qwen3.8-27B-INT4`, `z-lab/Qwen3.8-27B-DFlash2`, speculative15, context8192, BF16 KV/SSM, `TRITON_ATTN`, GPU memory0.90, prefix cache off를 사용한다. atdev는 이를 16노드·최대 깊이15 트리 검증으로 처리한다. Fast 프로필은 target400개 선형층에 W3 overlay도 적용한다. Drafter가 제안만 한다는 성질과 target 양자화가 출력을 바꾸는 효과를 분리해야 한다. [C1 실행 설정](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/serve_c1.sh)

C32는 DFlash2 대신 MTP3을 사용하고 confidence에 따라 32요청당 검증96행 예산을 배분한다. 넓은 tree24/32/48, C1 W4A4, 일부 overlap 등이 이득을 주지 못한 기록도 있다. **새 기법·큰 draft 수가 항상 더 빠르지는 않는다.** [C32 실행 설정](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/serve_c32.sh), [개선 및 실패 이력](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/docs/HOW_IT_WORKS.md)

| 공개 품질 지표 | stock INT4 | C1 fast | C1 accuracy | C32 Hadamard |
|---|---:|---:|---:|---:|
| MMLU-Pro, 1400 | 71.71% | 69.14% | 71.43% | 72.79% |
| KMMLU, 1125 | 66.84% | 63.91% | 66.22% | 65.07% |
| HumanEval+, 164 | 90.85% | 88.41% | 91.46% | 89.63% |
| MBPP+, 378 | 76.46% | 75.66% | 76.98% | 78.04% |
| WikiText-2 PPL | 7.2987 | 8.2200 | 7.3000 | 7.2093 |

Fast는 속도와 품질의 교환이 관측된다. 공개 JSON에는 `_trunc`도 있으며, 예를 들어 fast의 MMLU-Pro230/1400, KMMLU106/1125가 기록되어 있다. 판정 구현과 평가별 출력 예산이 공개되지 않아 정확한 원인은 단정하지 않는다. 원시 생성물·평가 하네스 대신 요약 결과와 실험 식별자가 제공된다. `agentic` 프롬프트와 HumanEval 통과는 실제 저장소 수정·도구 실패 복구 성공률을 뜻하지 않는다. [기계 판독 결과](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/docs/accuracy_results.json)

## Thor 적용의 선행 조건

1. atdev의 Python3.12/vLLM0.31.0 의존성과 현재 Thor 런타임을 분리해 검증한다. 일부 모듈은 버전을 정확히 검사한다. [패키지 설정](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/pyproject.toml), [런타임 검사](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/src/atdev_serve/drafter_w4.py#L118)
2. SM80을 직접 지정한 CUDA 빌더를 수정·재컴파일해야 한다. 검사한 15개 Python 빌더는 `compute_80,sm_80`만 지정하며 PTX 출력을 포함하지 않는다. 명시적 arch 플래그가 있으면 PyTorch가 자동 arch 생성을 건너뛰므로 `TORCH_CUDA_ARCH_LIST=11.0`만으로 해결되지 않는다. [대표 빌더](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/src/atdev_serve/marlin_c1_build.py), [PyTorch 구현](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/utils/cpp_extension.py#L2643), [NVIDIA 호환성](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html#application-compatibility-on-blackwell-architecture)
3. 27B 전용 drafter/overlay는 Flash-Next나 GLM의 모델 이름만 바꿔 적용할 수 없다. 같은 Qwen 계열 범위에서 27B를 **별도 후보**로 검토할 수 있으나 원래 모델의 가속 실험과 구분해야 한다. [대상 모델 검사](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/src/atdev_serve/drafter_w4.py#L48)

## 다음 벤치에 반영할 항목 — 미실행 제안

| 목적 | 적용안 |
|---|---|
| 기존 속도 결과 연속성 | P512/O256/C1, 동일 warmup, fresh server3회 유지; e2e 주지표 보존 |
| decode 분석 | 같은 요청의 TTFT·decode 추정치·총 지연·실제 출력 수·수락 길이·draft/verify 비용을 함께 기록 |
| 실사용 채팅 | 독립96프롬프트를 공개하고 SHA 고정; atdev 원문 재현이라고 표기하지 않음 |
| 동시성 | C1→4→8→16→32; aggregate, p50/p95, 오류율, 메모리; 무조건 최대동시성 승격 금지 |
| 양자화 품질 | HumanEval+/MBPP+ 실행 평가, KMMLU·IFEval, 기존 회귀; GSM8K만으로 품질 보존 판정 금지 |
| 코딩 에이전트 | 현재 로컬3과제와 hidden tests 유지·확장; 성공률·완주시간·도구 호출·재시도·종료 원인 |
| 최적점 선정 | target 가중치 고정 엔진 비교와 양자화 변경 비교를 분리; 속도 최대와 품질 우선 후보 각각 선정 |

여기 적힌 atdev 및 후속 알고리즘 수치는 외부 공개 결과이며 Round5의 20서버·218회 실측에 포함하지 않는다.

## 후속 실제 비교

위 조사는 작성 시점의 기록이다. 이후 같은 Thor에서 Qwen·GLM의 off/MTP/DFlash2를 실제 비교했고, 결과와 설정은 [Round6 결과](ROUND6-RESULTS.md)와 [최종 가이드](ROUND6-FINAL-GUIDE.md)에 별도로 남겼다. 외부 atdev 수치와 이번 로컬 수치를 같은 조건의 속도 배수로 계산하지 않는다.

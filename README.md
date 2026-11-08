# Jetson Thor: Qwen3.8-Flash-Next / GLM-5.3-Flash 벤치마크

Jetson AGX Thor 한 대에서 두 모델을 돌리고, 초안 없이 생성할 때와 MTP·DFlash2를 사용할 때를 비교했다. 같은 계열에서는 본체 가중치와 실행 환경을 고정하고 초안 방식·정밀도·개수만 바꿨다. 2026년 11월 8일 측정한 Round6 결과다.

MTP와 DFlash2는 초안을 먼저 제안하고 본체가 검증하는 생성 가속 방식이다. 아래 표의 n은 한 번에 제안하는 초안 토큰 수의 상한이다. IQ3·IQ1은 본체의 양자화이고, Q4·Q8은 초안의 양자화다.

이번에 돌려본 독립 llama.cpp 설정 중에서는 **Qwen IQ3_XXS + DFlash2 Q8 초안 2**가 가장 쓰기 좋은 선택이었다. 속도는 24.98 tok/s였고, 정해 둔 답변 검사와 코딩 과제를 통과했다. GLM IQ1_S는 **DFlash2 Q8 초안 5**에서 17.15 tok/s를 기록했다. 코딩 과제는 통과했지만 일반 답변의 형식과 정답에 문제가 남았다.

## 결과

속도는 입력 512·출력 256토큰, 동시 요청 1개에서 측정했다. 요청을 보낸 시점부터 응답이 끝날 때까지의 시간으로 계산하므로 첫 토큰 대기도 포함한다. 표의 속도는 새 서버 3회의 중앙값이다. 코딩 시간은 별도 서버에서 세 과제를 한 번씩 수행한 전체 시간이며, 서버 기동은 제외하고 파일 수정·테스트는 포함한다.

| 본체 | 초안 설정 | 속도, tok/s | 답변 검사 12개 | 코딩 3과제 | 코딩 완료시간 |
|---|---|---:|---:|---:|---:|
| Qwen IQ3_XXS | 없음 | 20.20 | 12/12 | 3/3 | 110.31초 |
| Qwen IQ3_XXS | MTP Q8, n1 | 24.12 | 12/12 | 3/3 | 87.70초 |
| Qwen IQ3_XXS | **DFlash2 Q8, n2** | **24.98** | **12/12** | **3/3** | **82.17초** |
| GLM IQ1_S | 없음 | 11.74 | 4/12 | 3/3 | 185.30초 |
| GLM IQ1_S | MTP Q4, n4 | 16.43 | 6/12 | 3/3 | 160.44초 |
| GLM IQ1_S | **DFlash2 Q8, n5** | **17.15** | 6/12 | **3/3** | **106.99초** |

정보 추출 2문항은 Qwen 세 설정이 모두 2/2, GLM 세 설정이 모두 1/2였다. 코드·이야기 생성 4문항은 응답을 보존했지만 정답 점수에 합치지 않았다. 코딩 과제는 통계 함수 버그 수정, 한국어 slug 기능 추가, 장바구니 여러 파일 수정이다. 각 과제에서 실제 파일을 읽고 고친 뒤 공개 4개·숨김 5개 테스트를 실행했다. 작은 로컬 과제이며 SWE-bench 점수는 아니다.

Qwen에서 DFlash의 고정 길이 중앙값은 MTP보다 3.6% 높았다. 다만 반복 범위가 DFlash 24.08–25.67, MTP 23.76–24.59 tok/s로 겹쳤고, 짧은 이야기 생성에서는 MTP가 더 빠른 경우도 있었다. 이 정도 차이를 모든 작업의 확실한 우위로 보기는 어렵다.

GLM의 고정 길이 차이는 4.3%였다. 코딩 완료시간은 더 크게 줄었지만, DFlash가 한국어 slug 과제의 첫 테스트를 통과하면서 재수정이 줄어든 영향도 있었다. MTP는 16회 요청·2,347토큰, DFlash는 12회·1,437토큰을 생성했다. **코딩 시간이 33% 줄었다고 디코더 자체가 33% 빨라졌다고 해석하면 안 된다.**

GLM의 일반 답변에서는 JSON만 요구했는데 설명이나 도구 호출처럼 보이는 문자열이 섞였고, 일부 응답은 출력 상한에서 잘렸다. 그래서 이번 GLM 구성은 일반 대화용 기본값으로 권하지 않는다. 이 결과는 여기서 사용한 IQ1 본체·런타임·정책의 관측이며 GLM 계열 전체의 능력을 평가한 것은 아니다.

[전체 결과와 원문 근거](docs/ROUND6-RESULTS.md) · [JSON 집계](runs/round6-20261108-dflash/results-summary.json)

## 어떤 설정을 쓰면 되나

NemoClaw 없이 일반 작업과 코딩을 함께 쓸 목적이면 `qwen-dflash-q8-n2`부터 시작하면 된다. 이미 MTP1을 쓰고 있다면 이번 차이가 작다는 점을 감안해도 된다. GLM을 꼭 써야 하는 코딩 실험에는 `glm-dflash-q8-n5`가 이번 비교에서 가장 짧은 시간을 기록했지만, 일반 답변의 품질 문제는 그대로 남는다.

기존 측정에서 고정 길이 속도가 가장 높았던 것은 여전히 **Nemo FP8 hybrid / CUTLASS / MTP4 / CPU 최소 2601MHz의 37.88 tok/s**다. 이것은 Round4의 과거 결과로 엔진·양자화·CPU 정책이 다르다. 이번 DFlash와 같은 조건의 대조군으로 묶지는 않았다. NemoClaw-Thor는 기존 설정을 참고하는 기준으로 사용했고, 이번 실행은 별도의 llama.cpp 경로로 진행했다. 고정 길이 40 tok/s 목표는 아직 달성하지 못했다.

- [지금 사용할 설정과 선택 이유](docs/ROUND6-FINAL-GUIDE.md)
- [정확한 설정 파일·모델 revision·실행 명령](docs/ROUND6-SETTINGS.md)
- [기존 Nemo 설정과 결과](docs/FINAL-GUIDE.md)

## 장비와 측정 방법

| 항목 | 조건 |
|---|---|
| 장비 | NVIDIA Jetson AGX Thor, 128GB급 통합 메모리 |
| 전원·CPU | 120 W 모드, schedutil 972–2601 MHz, threads 14 |
| 실행 환경 | Linux aarch64, CUDA 13, llama.cpp `13ec8f6` |
| Qwen 본체 | Qwen3.8-Flash-Next UD-IQ3_XXS, mmap |
| GLM 본체 | GLM-5.3-Flash UD-IQ1_S, dio |
| 공통 설정 | KV f16, Flash Attention on, fit off, batch 2048 / ubatch 512 |
| 속도 측정 | context 1024, P512/O256/C1, seed 20261104, temperature 0, ignore EOS |
| 답변·코딩 | 자연 종료, 답변 context 4096 / 코딩 context 16384, 동시 요청 1개 |

고정 길이 속도 측정은 서버마다 워밍업 2회 뒤 6개 요청을 실행했다. 선별한 세 방식은 각각 새 서버 3회로 확인했고, 추가 반복은 순서를 교대했다. Qwen을 마치고 자원 반환을 확인한 뒤 GLM을 시작했다. 모델 서버는 항상 하나씩 실행했으며 성능 측정과 다운로드·빌드를 겹치지 않았다.

GLM DFlash에는 초안이 참조하는 다섯 층의 특징을 전달하는 작은 패치가 필요했다. 공정하게 비교하기 위해 GLM의 off·MTP·DFlash 모두 같은 패치 이미지에서 다시 측정했다. [패치와 실행 확인](docs/ROUND6-GLM-PATCH.md)에 코드를 남겼다.

총 **벤치 서버 34개, 측정 모델 요청 320개**를 기록했다. 워밍업·연결 확인은 별도다. 같은 설정의 반복 출력 해시는 같았지만 방식 사이의 출력은 달랐다. 초안 방식의 순수 계산비용만 분리한 실험이나 모든 출력의 동일성을 증명한 결과는 아니다. 선별에 사용한 첫 실행도 세 반복에 포함돼 있으며, 탐색 범위와 변경 이유는 [실험 계획](docs/ROUND6-PLAN.md)에 공개했다.

## 코딩 에이전트에 연결하기

선택한 profile을 [서비스 실행 명령](docs/ROUND6-FINAL-GUIDE.md#실행과-확인)으로 띄우고 다음 값으로 연결한다.

| 항목 | 값 |
|---|---|
| OpenAI 호환 base URL | `http://127.0.0.1:18080/v1` |
| model | Qwen은 `qwen`, GLM은 `glm` |
| context / output | 16384 / 2048 |
| OpenCode provider/model | `thor-local/qwen` 또는 `thor-local/glm` |

양 모델 모두 자체 native 도구 평가기로 실제 코드 수정·테스트를 실행했다. GLM DFlash는 별도 상주 서비스의 모델 조회와 도구 호출 응답도 확인했다. Qwen의 추가 상주 서비스 검사는 시간 예산 때문에 생략했다. Round6에서 OpenCode 앱 자체를 다시 실행한 것은 아니다.

[OpenCode 설정 예시](runs/round5-20261108-independent/opencode-coding-project-example/opencode.json)와 [연동 범위·주의점](docs/ROUND6-FINAL-GUIDE.md#코딩-에이전트-연결)을 함께 보면 된다. 서비스 사용 후에는 Ctrl+C로 종료하고 로그의 메모리 반환·정책 복원 결과를 확인한다.

## 기록과 재현

실행 후 GPU·CPU·메모리 정책을 복원했고 벤치 컨테이너도 모두 정리했다. 기존 `agent-app`만 남았다. 추가 하네스의 CPU 테스트 153개가 통과했으며 커버리지는 94.34%다. CPU 테스트 통과와 모델 답변 품질은 별개의 결과다.

- [환경 복원 기록](runs/round6-20261108-dflash/final-environment.json), [하네스 검증](runs/round6-20261108-dflash/harness/final-validation.json)
- [이전 독립 모델 비교와 실패 이력](docs/ROUND5-RESULTS.md)
- [atdev 벤치 검토](docs/ATDEV-BENCHMARK-REVIEW.md), [디코딩 방식 조사](docs/DECODING-METHODS-REVIEW.md)

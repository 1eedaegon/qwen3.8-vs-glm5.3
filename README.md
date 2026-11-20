# Jetson Thor: Qwen / GLM / DeepSeek / Nemotron 벤치마크

> **11월20일 중간 결과:** [Thor 반복 검증 고정 스냅샷·CSV·그래프](docs/THOR-VALIDATION-INTERIM.md). 18:02 KST 기준66/93기동 완료, 144/246조건 채택. 동시성4·1초 도착의 겹침 미충족14묶음을 제외했으며 전체 검증과 최종 설정 선정은 진행 중이다.

> **실험 전체 정리:** [Qwen·GLM·DeepSeek — 가설·검증·측정 지표·결과·주의사항](docs/MODEL-EXPERIMENTS-SUMMARY.md). 같은 프로토콜의 대표 비교와 과거 최적화 이력, KV·통합 메모리·컨텍스트 실패의 구분을 한 문서에 모았다.

저는 엣지 머신의 통합 메모리에서 추론이 실제로 어떻게 돌아가는지 들여다보는 데 꽤 많은 시간을 썼습니다. CPU와 GPU가 같은 물리 메모리를 공유할 때의 실행을 다룬 [Ghidorah](https://arxiv.org/abs/2505.23219), 모델 적재 비용을 줄이는 [UMLoad](https://arxiv.org/abs/2611.04253), prefill과 decoding의 간섭을 분석한 [DistServe](https://arxiv.org/abs/2401.09670)를 함께 읽었습니다. 이 논문들의 실험 장비와 조건은 아래 Thor 측정과 다릅니다.

제가 살펴본 모델 계열 가운데 여러 분야의 지식을 다루는 방식이 특히 흥미로웠던 것은 [Qwen3.8](https://qwen.ai/blog?id=qwen3.8)과 DeepSeek였습니다. [DeepSeekMoE](https://arxiv.org/abs/2401.06066)의 expert 분할부터 [V4.1-Flash 기술보고서](https://arxiv.org/abs/2609.19969)(2026년 9월)의 KV 압축까지 살펴봤습니다. 그중에서도 [Qwen3.8-Flash-Next](https://github.com/QwenLM/Qwen3.8-Flash-Next)의 attention과 N-gram embedding 설계는 제게 많은 아이디어를 줬습니다.

지금은 Jetson AGX Thor 한 대로 prefill과 decoding을 나눠 측정하고 있습니다. [NemoClaw-Thor](https://github.com/pastoriomarco/NemoClaw-Thor)의 설정도 참고했습니다. 이 경험을 바탕으로 새 도구를 구상 중입니다. 준비가 되면 이곳에 이어서 공개하겠습니다.

Prefill은 대체로 예상한 범위였지만 decoding에는 생각보다 많은 변수가 있었습니다. 이번에는 같은 초안 길이 n3에서 **DFlash 초안의 Q4와 Q8**을 비교했을 때 속도 차이가 약 0.4~0.5%에 그쳤습니다. 각각 한 번의 탐색 결과이며, 본체 모델의 양자화까지 차이가 없다는 뜻은 아닙니다.

TTFT도 입력 길이만으로 설명하기는 어렵습니다. 문헌을 보면 요청 대기와 배칭, [prefill을 나누는 방식](https://arxiv.org/abs/2403.02310), prefix·KV 캐시 재사용, 메모리 배치와 복사, 커널과 CPU·GPU 실행 경로를 함께 봐야 합니다. 이 요인을 이번 실험에서 하나씩 검증한 것은 아닙니다. 모델을 처음 불러오는 비용도 이미 기동한 서버의 TTFT와 따로 구분합니다.

관심은 자연스럽게 코딩 에이전트로 이어졌습니다. **과제를 빨리 끝냈다고 디코딩 자체가 그만큼 빨라진 것은 아닙니다.** 이번 GLM 세 과제에서 DFlash는 MTP보다 고정 길이 생성 속도가 4.3% 높았지만 완료시간은 33.3% 짧았습니다. 생성 토큰과 재수정 횟수도 함께 줄었습니다. 이번에는 [RadixArk](https://www.radixark.com/)의 추론 스택인 [SGLang](https://arxiv.org/abs/2312.07104)으로도 같은 길이의 요청을 실행해 비교했습니다. 양자화와 캐시 설정도 달라 구성 전체의 차이로 해석했습니다.

## Qwen과 GLM을 요소별로 보면

![Qwen과 GLM의 속도, TTFT, 코딩 시간, 답변 검사](docs/analysis-assets/20261109-qwen-glm/figures/01-overview.png)

기존 원자료로 [일곱 장의 비교 그래프](docs/BENCHMARK-COMPARISON.md)를 만들었다. 속도·TTFT 외에 prefill과 생성 구간, 메모리 여유, 코딩 요청·토큰 수, 초안 Q4/Q8, 이전 커널 프로파일과 옵션 실험을 따로 볼 수 있다. PNG·SVG와 [재생성용 CSV·스크립트](docs/analysis-assets/20261109-qwen-glm/README.md)도 남겼다. 새 모델 실행 결과를 추가한 것은 아니다.

Qwen IQ3와 GLM IQ1은 본체 정밀도가 다르다. 같은 모델에서 DFlash를 썼을 때 off 대비 e2e 속도는 각각23.7%,46.0% 높아졌지만 TTFT는 크게 달라지지 않았다. 코딩 시간의 변화는 생성 길이와 재수정 횟수까지 함께 봐야 한다.

아직 남은 일은 분명하다. GLM 답변 품질의 원인을 양자화·template·출력 정책으로 나눠 확인해야 하고, SGLang의 출력 변동과 QSA 경고도 해결되지 않았다. SGLang FP4-Local의 MTP/DFlash 연동, 고정 QSA 경로의 fused MTP metadata 갱신, 기존 adaptive 정책·prefix cache의 효과 비교도 남아 있다. 실제 긴 입력·공개 코딩 평가·에너지 측정 역시 더 필요하다.

동적 초안 길이와 confidence 조정, 비용 기반 검증, 캐싱은 이미 있는 알고리즘이다. 새 연구로 이어질 질문은 **Thor의 공유 DRAM에서 초안·KV·PLE·도구 실행이 경쟁하는 비용까지 고려하면 기존 정책보다 나아지는가**다. [측정한 요소와 빈칸](docs/BENCHMARK-FACTOR-COVERAGE.md), [구현 공백·선행연구·다음 실험](docs/INFERENCE-RESEARCH-GAPS.md)에 구분해서 적었다.

## DeepSeek V4.1 Flash 1017 추가 측정

2026년 11월 10일, NemoClaw와 FP4-local을 정리해 공간을 확보하고 DeepSeek UD-IQ1_S 216.98GiB를 받아 측정했다. **초안 없는 초기 기준선**인 Engram SSD 읽기·CPU MoE 16개 층 구성에서 **5.06 tok/s**, 정답·형식 **11/12**, 정보 추출 **2/2**, 도구 호출 코딩 **3/3·324.9초**였다. 속도는 새 서버3회·18개 요청이며 반복 출력 해시도 일치했다.

추가 최적화에서는 **CPU12 + DSpark Q8 n5 + 전문가 캐시2GiB**를 OpenCode용으로 선택했다. 최종 새 서버3회·18개 요청의 E2E 중앙값은 **8.05 tok/s**(반복7.996~9.992), 코딩3과제는 **252.95초·3/3**로 기준선보다22.2% 짧았다. 짧은 합성 탐색 최고값12.61 tok/s의 큰 캐시 구성은 실제 코딩에서 더 느렸다. 첫 토큰 지연·품질·메모리·탐색 범위는 [최적화 결과](docs/DEEPSEEK-OPTIMIZATION-RESULTS.md)에 구분했다.

현재 이 Thor의 일반 작업·코딩용 선택은 **Qwen IQ3 + DFlash Q8 n2**를 유지한다. 기존 Qwen24.98·GLM17.15 tok/s는 11월8일 측정값으로, 이번에 함께 재측정한 대조군은 아니다. CPU8 설정의 로딩 중 메모리 가드 종료와 코딩 sandbox 설정 오류·재실행도 [전체 결과와 비교 조건](docs/DEEPSEEK-V41-1017-RESULTS.md)에 기록했다. [디스크 정리·준비 기록](docs/DEEPSEEK-V41-1017-PREFLIGHT.md).

## Nemotron Thor 레시피 추가 측정

2026년11월10일, 공식 Thor 레시피 기반 **Nemotron 3.5 Lightning 30B-A3B NVFP4**를 기존 고정 길이·Chat18·도구 호출 코딩3과제로 비교했다. 새 서버3회·18개 측정의 E2E 중앙값은 **57.55 tok/s**, 워밍업 후512토큰 입력의 TTFT는 **0.193초**였다. 하지만 정답·형식 **9/12**, 추출 **0/2**, 코딩 **2/3**로 비슷한 정확도라는 선정 기준을 충족하지 못했다. 코딩32.18초에는 실패1개가 포함된다.

KV를 명시적으로 BF16으로 바꿔도 정답·형식9/12·추출0/2였다. `auto`가 FP8로 해석됐던 중간 실행도 별도로 보존했다. 전체 관측 최소 가용 RAM70.27GiB, OOM 증가 없음, 모든 테스트 서버 종료·메모리 반환을 확인했다. [설정 차이·실패 원문·기존 모델 비교](docs/NEMOTRON-BENCHMARK-RESULTS.md) · [실험 계획](docs/NEMOTRON-BENCHMARK-PLAN.md).

## 네 모델을 같은 프로토콜로 다시 측정했다

2026년11월10일, Qwen·GLM·DeepSeek·Nemotron을 모두 새로 실행해 비교했다. 속도는 각각 새 서버3회·18요청, 정확도는 Chat18, 코딩은 같은3과제다.

| 구성 | E2E tok/s | 정답·형식 | 추출 | 코딩 | 코딩 총시간 |
|---|---:|---:|---:|---:|---:|
| Qwen IQ3 + DFlash Q8 n2 | 24.66 | 12/12 | 2/2 | 3/3 | 86.93초 |
| GLM IQ1 + DFlash Q8 n5 | 17.02 | 6/12 | 1/2 | 3/3 | 107.14초 |
| DeepSeek IQ1 + DSpark Q8 n5 + 캐시2GiB | 10.05 | 11/12 | 2/2 | 3/3 | 293.07초 |
| Nemotron Lightning NVFP4, 초안 없음 | 57.34 | 9/12 | 0/2 | 2/3 | 32.51초·실패1개 포함 |

이번 고정 과제에서도 **Qwen이 속도와 정확도의 균형이 가장 좋았다.** DeepSeek은 최초 로딩에서 메모리 가드에 걸린 뒤 같은 설정의 재시도로 평가를 완료했다. Nemotron은 이전과 다른 코딩 과제에서 실패했다. 전체21시도 메모리 반환과 OOM 증가 없음을 확인했다. [TTFT·반복 범위·메모리·실패 원문·검증 범위](docs/FOUR-MODEL-BENCHMARK-RESULTS.md) · [재측정 계획](docs/FOUR-MODEL-BENCHMARK-PLAN.md).

## Codex / Claude Code에서도 Qwen 연결 확인

2026년11월12일, `scripts/codex-local.sh qwen`과 `scripts/claude-local.sh qwen`을 추가했다. 기존 Qwen 서버의 native API에 연결해 두 CLI 모두 파일 읽기·실제 수정·Python 테스트4개 통과를 확인했다. Codex는 이 호스트의 Bubblewrap 오류 때문에 프로젝트 폴더를 마운트한 Docker에서 실행한다. Claude Code는16K에서 자동 압축 반복이 발생해 로컬 모드의 자동 압축을 끄고 수동 `/compact`를 유지한다.

[서버 시작·클라이언트 실행법·검증 기록과 제한 사항](docs/LOCAL-CLIENTS.md). 기존 전역 로그인·설정 파일을 수정하지 않으며, 이번 실검증 모델은 Qwen이다.

## Round7: SGLang으로도 실행했다

2026년 11월 9일, 초안 없는 두 구성을 새 서버에서 각각 세 번 비교했다. **SGLang FP4-Local은 21.94 tok/s로 NemoClaw FP8 hybrid의 18.51 tok/s보다 18.50% 높았다.** TTFT는 26.41% 짧았다. 별도로 한 번 측정한 Nemo MTP4는 36.58 tok/s로 더 빨랐다.

| 구성 | 새 서버 | e2e 속도 | TTFT p50 |
|---|---:|---:|---:|
| SGLang FP4-Local, 초안 없음 | 3회 | 21.94 tok/s | 366.43 ms |
| NemoClaw FP8 hybrid, 초안 없음 | 3회 | 18.51 tok/s | 497.96 ms |
| NemoClaw FP8 hybrid, MTP4 참고 | 1회 | 36.58 tok/s | 558.91 ms |

입력 512·출력 256토큰, C1, 서버마다 워밍업 2회 뒤 6개 요청이다. 표는 서버별 중앙값의 중앙값이며 e2e 속도에는 첫 토큰 대기도 포함한다. 양자화·가중치·cache 정책·backend·PLE 경로가 다른 구성 전체의 비교다. SGLang radix cache는 껐고 Nemo prefix cache는 켰으므로, 18.50%를 엔진만의 효과나 stock RadixAttention의 가속률로 해석하지 않는다.

실행까지 NVFP4 PLE·CSF 지원 패치, 초기 메모리 할당 수정, KV 예산·allocator 조정이 필요했다. prefill graph를 끄고 decode graph를 유지한 SGLang 설정에서 최소 메모리 여유는 6.99–7.03GiB였다. 다섯 번의 실패도 보존했다.

실제 파일 수정·테스트가 포함된 로컬 코딩 3과제는 두 구성 모두 통과했다. **SGLang은 102.56초, Nemo off는 98.34초**로 고정 길이 속도와 순위가 달랐다. 각각 한 번의 평가이며 요청 수와 생성 토큰, 요청 중 JIT 비용도 함께 봐야 한다. SGLang의 고정 답변 12문항도 통과했다.

다만 같은 seed·temperature0에서도 세 번 모두 출력 해시가 같았던 입력은 SGLang 0/6, Nemo off 6/6이었다. SGLang에는 QSA prefill 관련 정적 데이터레이스 경고도 남았다. 두 현상의 인과는 확인하지 않았으며, 속도 측정과 제한된 과제 통과만으로 일반 운영을 권하지 않고 연구용 구성으로 남긴다.

Chat32도 완료했다. 채점한 것은 위 12문항이고, 나머지 20개는 응답 관찰이다. 기본 정책에서는 4개가 최종 본문 없이 길이 제한에 도달했고, thinking-off에서도 긴 코드 1개가 잘렸다. 이를 32문항 정답 통과로 세지 않는다.

SGLang은 이번 패치에서 초안 없이 본체만 실행했다. SGLang MTP/EAGLE·prefix cache는 미측정이므로 이 값을 엔진의 최대 속도로 보지는 않는다.

모델 서버 기동은 16회(준비 실패 5회 포함), 측정 요청은 105개다. 모두 종료·자원 반환을 확인했고, 최종 하네스 236개 테스트가 통과했다(문장·분기 합산 coverage 96.75%). 별도 foreground 서비스와 OpenCode 앱 자체는 실행하지 않았다. [환경 복원 기록](runs/round7-20261109-radixark/final-environment.json), [최종 하네스 검증](runs/round7-20261109-radixark/harness/final-validation.json)

[설정 선택 가이드](docs/ROUND7-FINAL-GUIDE.md) · [실제 결과·실패 원인](docs/ROUND7-RESULTS.md) · [패치·재현 명령](docs/ROUND7-SETTINGS.md) · [JSON 집계](runs/round7-20261109-radixark/results-summary.json)

## Round6: MTP와 DFlash2 비교

Jetson AGX Thor 한 대에서 두 모델을 돌리고, 초안 없이 생성할 때와 MTP·DFlash2를 사용할 때를 비교했다. 같은 계열에서는 본체 가중치와 실행 환경을 고정하고 초안 방식·정밀도·개수만 바꿨다. 2026년 11월 8일 측정한 Round6 결과다.

MTP와 DFlash2는 초안을 먼저 제안하고 본체가 검증하는 생성 가속 방식이다. 아래 표의 n은 한 번에 제안하는 초안 토큰 수의 상한이다. IQ3·IQ1은 본체의 양자화이고, Q4·Q8은 초안의 양자화다.

이번에 돌려본 독립 llama.cpp 설정 중에서는 **Qwen IQ3_XXS + DFlash2 Q8 초안 2**가 가장 쓰기 좋은 선택이었다. 속도는 24.98 tok/s였고, 정해 둔 답변 검사와 코딩 과제를 통과했다. GLM IQ1_S는 **DFlash2 Q8 초안 5**에서 17.15 tok/s를 기록했다. 코딩 과제는 통과했지만 일반 답변의 형식과 정답에 문제가 남았다.

### 결과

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

### 어떤 설정을 쓰면 되나

NemoClaw 없이 일반 작업과 코딩을 함께 쓸 목적이면 `qwen-dflash-q8-n2`부터 시작하면 된다. 이미 MTP1을 쓰고 있다면 이번 차이가 작다는 점을 감안해도 된다. GLM을 꼭 써야 하는 코딩 실험에는 `glm-dflash-q8-n5`가 이번 비교에서 가장 짧은 시간을 기록했지만, 일반 답변의 품질 문제는 그대로 남는다.

기존 측정에서 고정 길이 속도가 가장 높았던 것은 여전히 **Nemo FP8 hybrid / CUTLASS / MTP4 / CPU 최소 2601MHz의 37.88 tok/s**다. 이것은 Round4의 과거 결과로 엔진·양자화·CPU 정책이 다르다. 이번 DFlash와 같은 조건의 대조군으로 묶지는 않았다. NemoClaw-Thor는 기존 설정을 참고하는 기준으로 사용했고, Round6 실행은 별도의 llama.cpp 경로로 진행했다. 고정 길이 40 tok/s 목표는 아직 달성하지 못했다.

- [지금 사용할 설정과 선택 이유](docs/ROUND6-FINAL-GUIDE.md)
- [정확한 설정 파일·모델 revision·실행 명령](docs/ROUND6-SETTINGS.md)
- [기존 Nemo 설정과 결과](docs/FINAL-GUIDE.md)

### 장비와 측정 방법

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

Round6에는 총 **벤치 서버 34개, 측정 모델 요청 320개**를 기록했다. Round7은 이 수에 포함하지 않는다. 워밍업·연결 확인은 별도다. Round6의 같은 설정에서는 반복 출력 해시가 같았지만 방식 사이의 출력은 달랐다. 초안 방식의 순수 계산비용만 분리한 실험이나 모든 출력의 동일성을 증명한 결과는 아니다. 선별에 사용한 첫 실행도 세 반복에 포함돼 있으며, 탐색 범위와 변경 이유는 [실험 계획](docs/ROUND6-PLAN.md)에 공개했다.

### 코딩 에이전트에 연결하기

선택한 profile을 [서비스 실행 명령](docs/ROUND6-FINAL-GUIDE.md#실행과-확인)으로 띄우고 다음 값으로 연결한다.

| 항목 | 값 |
|---|---|
| OpenAI 호환 base URL | `http://127.0.0.1:18080/v1` |
| model | Qwen은 `qwen`, GLM은 `glm` |
| context / output | 16384 / 2048 |
| OpenCode provider/model | `thor-local/qwen` 또는 `thor-local/glm` |

양 모델 모두 자체 native 도구 평가기로 실제 코드 수정·테스트를 실행했다. GLM DFlash는 별도 상주 서비스의 모델 조회와 도구 호출 응답도 확인했다. Qwen의 추가 상주 서비스 검사는 시간 예산 때문에 생략했다. Round6에서 OpenCode 앱 자체를 다시 실행한 것은 아니다.

[OpenCode 설정 예시](runs/round5-20261108-independent/opencode-coding-project-example/opencode.json)와 [연동 범위·주의점](docs/ROUND6-FINAL-GUIDE.md#코딩-에이전트-연결)을 함께 보면 된다. 서비스 사용 후에는 Ctrl+C로 종료하고 로그의 메모리 반환·정책 복원 결과를 확인한다.

### 기록과 재현

Round6 실행 후 GPU·CPU·메모리 정책을 복원했고 해당 벤치 컨테이너도 모두 정리했다. 당시 기존 `agent-app`만 남았다. Round6 추가 하네스의 CPU 테스트 153개가 통과했으며 커버리지는 94.34%다. CPU 테스트 통과와 모델 답변 품질은 별개의 결과다.

- [환경 복원 기록](runs/round6-20261108-dflash/final-environment.json), [하네스 검증](runs/round6-20261108-dflash/harness/final-validation.json)
- [이전 독립 모델 비교와 실패 이력](docs/ROUND5-RESULTS.md)
- [atdev 벤치 검토](docs/ATDEV-BENCHMARK-REVIEW.md), [디코딩 방식 조사](docs/DECODING-METHODS-REVIEW.md)


## 공개 코딩 벤치는 왜 아직 없나

지금까지는 실행 설정을 비교하고 도구 연결을 확인하는 데 집중해 코딩 평가를 작은 로컬 3과제로 제한했다. EvalPlus나 SWE-bench를 실행하다 디스크 부족으로 실패한 것은 아니다. 공개 평가까지 진행하지 않은 범위 선택이었다.

Round7 종료 뒤 디스크 여유는 약 51.1GB(47.6GiB)다. SWE-bench가 안내하는 여유 공간 120GB에는 못 미치지만, 기존 모델 서버를 쓰는 EvalPlus까지 같은 공간이 필요한 것은 아니다. 데이터셋보다 저장소별 테스트 이미지와 캐시가 공간을 많이 쓴다. Thor의 ARM64 환경도 함께 확인해야 한다. 다음 공개 평가는 작은 호환성 검사 후 고정한 전체 HumanEval+ 과제로 진행하는 것이 현실적이다. [벤치별 자원·이전 미실행 이유·재현 조건](docs/PUBLIC-BENCHMARK-RESOURCES.md)에 근거를 정리했다.

## 이미지 입력과 생성

- [Qwen·ComfyUI 동시 운영과 메모리 회수](docs/QWEN-COMFY-MEMORY.md): 재시작 전후 측정과 최신 서비스 상태.

- [Qwen 이미지 입력](docs/QWEN-VISION.md): mmproj 설정, 브라우저 첨부, 텍스트 DFlash 모드 전환.
- [로컬 이미지 생성](docs/IMAGE-GENERATION.md): ComfyUI + FLUX.2 Klein 4B, 8188 포트에서 실행.
- [Moody Gal 이미지·Wan 영상·후처리](docs/MOODY-GAL.md): 사용자 워크플로를 적용한 생성 결과와 Qwen 동시 사용 메모리 측정.
- [MiniMax H3 로컬 영상·음성](docs/H3-LOCAL.md): Qwen 동시 실행과 실제 오디오 트랙, 통합 메모리 측정.
- [이전 Wan 동시 사용 기록](docs/VIDEO-GENERATION.md): 레슬링 출력·워크플로는 사용자 요청으로 삭제, 측정 기록만 보존.
- [Moody-Moss 모델 구성과 이전 시험](docs/MOODY-MOSS.md): 모델 핀과 과거 측정 기록.

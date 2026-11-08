# Qwen과 GLM: 무엇이 빨라졌고, 무엇이 남았나

2026년 11월 9일에 **이미 측정한 원자료를 다시 집계해 만든 그림**이다. 이번 정리에서 모델을 새로 실행하지 않았다. Round6의 Qwen·GLM 비교, Round7의 Qwen 엔진 구성 비교, 초기 커널 프로파일을 서로 다른 실험으로 다룬다.

현재 근거가 가장 분명한 것은 **speculative decoding이 첫 토큰 이후의 시간을 줄였다는 점**이다. 코딩 에이전트의 완료시간에는 이 효과 외에 생성 길이와 재수정 횟수도 들어간다. 반면 엔진·양자화·캐시·메모리 배치의 효과를 모두 하나씩 분리한 상태는 아니다.

## 1. 실제 사용 구성: Qwen 대 GLM

![속도, TTFT, 코딩 시간, 답변 검사](analysis-assets/20261109-qwen-glm/figures/01-overview.png)

Qwen 본체는 **UD-IQ3_XXS**, GLM 본체는 **UD-IQ1_S**다. 따라서 이 그림은 이 장비에서 실행한 두 구성의 비교다. 모델 구조만 비교한 실험이나 같은 품질 수준에서의 속도 비교가 아니다. 모델마다 tokenizer도 달라 같은 토큰 수가 같은 문장량을 뜻하지 않는다.

고정 길이 요청은 P512/O256/C1이다. 설정마다 새 서버 3회, 서버마다 워밍업 2회 뒤 측정 6회다. 막대는 서버별 통계의 중앙값이고 선은 세 서버의 최소–최대다. **신뢰구간이 아니며 최초 선별 실행도 포함한다.** 코딩·답변 평가는 각 설정에서 한 번씩 실행했다.

| 모델·본체 | off | MTP | DFlash2 | DFlash의 off 대비 변화 |
|---|---:|---:|---:|---:|
| Qwen IQ3, e2e tok/s | 20.20 | 24.12 | 24.98 | +23.7% |
| GLM IQ1, e2e tok/s | 11.74 | 16.43 | 17.15 | +46.0% |

Qwen은 MTP Q8 n1 / DFlash Q8 n2, GLM은 MTP Q4 n4 / DFlash Q8 n5다. 방식뿐 아니라 초안 길이와 정밀도도 다른 **선택된 설정끼리의 비교**다. DFlash가 MTP보다 높았던 중앙값 차이는 각각 3.6%, 4.3%다. Qwen의 세 서버 범위는 겹친다. 이 차이를 모든 작업에서의 확실한 우위로 확대하지 않는다.

답변 12문항은 Qwen 모두 12/12, GLM은 off 4/12·MTP 6/12·DFlash 6/12였다. 별도 정보 추출 2문항은 Qwen 2/2, GLM 1/2였고, 로컬 코딩 3과제는 여섯 설정 모두 통과했다. 서로 다른 평가를 합쳐 하나의 정답률로 만들지 않았다. GLM의 점수가 낮은 원인을 IQ1 하나로 확정하지도 않았다.

## 2. Prefill, 첫 토큰 이후 시간, 메모리

![서버 timing과 클라이언트 요청 구간 및 메모리 여유](analysis-assets/20261109-qwen-glm/figures/02-phases-memory.png)

서버가 보고한 prefill 속도는 Qwen 약254–270 input tok/s, GLM 약117–121 input tok/s였다. 초안 설정을 바꿔도 TTFT 중앙값은 Qwen 약2초, GLM 약4.3–4.4초에 머물렀다. 이 짧은 입력 조건에서 큰 변화는 **생성 구간**에 있었다.

서버 원문의 generation timing은 Qwen off 23.90 → DFlash 30.63 tok/s, GLM off 14.60 → DFlash 24.16 tok/s다. 이 값은 전체 요청 시간을 쓰는 e2e 속도보다 높다. 또한 서버의 draft·검증·스케줄링을 포함하는 측정이므로 순수 GPU 커널 처리량은 아니다. 서버 원문의 `predicted_per_second`는 이 요청에서 출력 256개 중 첫 토큰을 제외한 255개 기준이다. 기존 client의 `server_decode_tps` 계산은 256개를 사용해 약0.39% 높았다. 두 정의를 데이터에 따로 보존하고 그림에는 서버 원문 값을 사용했다.

왼쪽 아래는 **평균 TTFT + 평균(전체 요청시간−TTFT)**를 더했다. 서로 다른 중앙값을 더해 가짜 시간 분해를 만들지 않았다. 첫 토큰 이후에도 네트워크·스트리밍 등 클라이언트가 관측하는 비용이 포함된다.

오른쪽 아래는 서버 생명주기 중 관측한 호스트 `MemAvailable`의 최소다. 모델이 사용한 VRAM이 아니다. GLM MTP의 여유17.4GiB와 DFlash의23.3GiB 차이는 긴 입력이나 다른 프로세스와 공존할 때 확인할 가치가 있지만, 이 그래프만으로 두 설정의 정확한 GPU 할당 차이를 역산할 수는 없다.

## 3. 코딩 에이전트: 토큰 속도와 완료시간은 다르다

![코딩 완료시간, 생성 토큰, 요청 수](analysis-assets/20261109-qwen-glm/figures/03-coding.png)

GLM에서 DFlash는 MTP보다 고정 길이 생성이 4.3% 빨랐지만 코딩 완료시간은 **160.4 → 107.0초**, 약33.3% 줄었다. 출력도 **2,347 → 1,437토큰**, 모델 요청은 **16 → 12회**로 줄었다. MTP에서 공개 테스트 실패 후 재수정한 호출은 2회였고 DFlash는 0회였다. 최종 공개·숨김 테스트는 둘 다 통과했다.

Qwen은 MTP 87.7초, DFlash 82.2초였다. DFlash의 총 출력 토큰은 오히려 더 많았다. 즉, 토큰 수 하나만으로도 전체 시간을 설명할 수 없다. 과제별 턴 길이, prefill, 도구 실행, 조기 종료, 재수정을 같이 봐야 한다.

이 평가는 read/write/test를 실행한 로컬 3과제다. 서버 기동은 제외하고 도구 실행은 포함한다. 설정당 한 번의 suite이므로 코딩 시간의 반복 변동은 아직 모른다. 공개 SWE-bench 점수도 아니다. 시간은 최종 `coding-agent.json`으로 집계했다. 이전 진행 기록과 약1ms 차이가 있어 Qwen DFlash의 두 자리 반올림이82.17에서82.18로 달라질 수 있지만 새 성능 측정은 아니다.

## 4. 초안의 Q4와 Q8

![같은 n3에서 DFlash 초안의 Q4와 Q8 비교](analysis-assets/20261109-qwen-glm/figures/04-draft-quantization.png)

같은 n3에서 Q8 초안은 Q4보다 Qwen 약0.4%, GLM 약0.5% 높았다. **각각 서버 한 번의 탐색값**이다. 이 정도 차이로 Q8의 우위를 확정할 수 없다. 본체 양자화의 영향이 작다는 근거도 아니다. 양자화, 수락률, 초안·검증 비용을 분리하려면 같은 n의 반복과 step별 시간 측정이 필요하다.

## 5. SGLang 비교는 별도의 Qwen 실험이다

![Round7 Qwen의 SGLang과 NemoClaw 비교](analysis-assets/20261109-qwen-glm/figures/05-r7-qwen-stacks.png)

초안 없는 SGLang FP4-Local은21.94 tok/s로 Nemo FP8 hybrid off의18.51 tok/s보다18.5% 높았다. TTFT도 짧았다. 그러나 코딩은102.56초 대98.34초로 순위가 바뀌었다. 코딩은 구성당 한 번이며 요청 수·토큰 수와 요청 중 JIT 비용도 달랐다.

본체 정밀도·가중치·cache·backend·PLE 경로가 다르므로18.5%를 SGLang 엔진만의 가속률로 부르지 않는다. Nemo MTP4의36.58 tok/s는 같은 round의 **단발 참고값**이며, 이 반복 두 구성 그림에는 섞지 않았다. GLM의 SGLang 대조도 없다.

SGLang은 고정 입력6개의 재시작3회 전체 출력 해시 일치가0/6이었다. Nemo off는6/6이었다. 별도로 QSA prefill의 정적 data-race 경고도 남았다. 두 현상의 인과나 경고의 무해함은 확인되지 않았다. 따라서 이 구성은 정확성 원인을 더 확인할 연구 대상으로 남긴다.

## 6. 이전 커널 분석에서 얻은 단서

![초기 nsys 프로파일과 가중치 바이트 추정](analysis-assets/20261109-qwen-glm/figures/06-historical-profile.png)

초기 target-only llama-bench trace의 대표 decode step은 Qwen41.29ms, GLM73.98ms였다. 가중치 matvec 커널 시간 합은35.66ms,61.93ms였다. routed expert는 추정 가중치 바이트의 약19%·27%지만 가중치 커널 시간 합에서는 약33%·43%를 차지했다. 이 경로에서는 expert의 작은 행렬 처리와 양자화 해제 비용을 더 살펴볼 이유가 있다.

단, **커널 시간 합을 wall time의 서로 겹치지 않는 조각으로 볼 수 없다.** 커널 중첩과 device activity 집계 범위 차이 때문에 합계가 다를 수 있어 누적 막대를 쓰지 않았다. `wall−busy`도 CPU 계산시간을 직접 잰 값이 아니다. 추정 bytes/시간으로 계산한 모델 대역폭 역시 DRAM hardware counter의 실측이 아니다.

이것은 최신 MTP·DFlash·SGLang의 병목을 측정한 결과가 아니다. 별도 프로파일 스크립트는 체크포인트 다운로드 병행도 허용했고,160개 trace interval은160번의 독립 서버 실험이 아니다. 따라서 현 단계에서는 **최신 경로에서 다시 확인할 단서**로 쓰는 편이 맞다.

## 7. KV·스레드·배치·CPU 배치 옵션

![초기 옵션별 실제 결과와 실패](analysis-assets/20261109-qwen-glm/figures/07-earlier-options.png)

초기 R1 실험의 같은 stage와 P512/O256/C1 요청만 모았다. 막대는 유효한 서버 상태별 e2e 속도의 중앙값이며, 선은 그 관측 범위다. 점선은 모델별 기본 설정이다. 재시작마다 seed와 입력이 달랐고 최신 R6의 프로토콜과도 다르므로 엄격한 단일 원인 실험으로 읽지 않는다.

이 짧은 문맥에서 KV Q4/Q8과 스레드8의 차이는 작았고, ubatch128이나 Flash Attention off는 e2e 속도가 낮았다. CPU에 expert를 배치한 경로도 느렸다. 다만 GLM의 CPU 배치 옵션은 기본 dio에서 mmap으로 로딩 방식도 바뀌었다. 배치 위치만의 효과라고 분리할 수 없다.

GLM의 전체 CPU expert 옵션은 계획한 서버 상태3개 중1개만 유효하고2개는 실패했다. 그1개의 속도3.01 tok/s를 세 번 성공한 중앙값처럼 표시하지 않았다. 실패 상태 안에 재시도가 있으므로1/3을 전체 실행 attempt의 성공률로 해석해서도 안 된다.

## 8. 무엇이 남았나

| 구분 | 구체적으로 남은 부분 | 다음 비교가 답해야 할 질문 |
|---|---|---|
| 원인 미해결 | GLM 답변 품질, SGLang 출력 변동·QSA 경고 | 본체 정밀도·template·출력 정책을 분리하면 품질이 회복되는가? SG의 첫 token/logit 차이는 어디서 시작하는가? |
| 구현·연동 공백 | SGLang FP4-Local의 MTP/DFlash, 고정 QSA 경로의 fused MTP metadata 갱신 | 같은 본체에서 정확성을 유지하며 off보다 빨라지는가? fallback이 실제로 얼마나 비싼가? |
| 기능은 있지만 효과 미분리 | 동적 초안 길이, confidence 정책, prefix/session cache, chunk 크기 | 잘 조정한 정적 n·cache off 기준보다 실제 작업시간이 줄어드는가? |
| 측정 확대 필요 | 실제 긴 입력, 혼합 동시 부하, 공개 코딩 평가, phase별 에너지·DRAM 접근 | 짧은 C1 결과가 긴 코딩 세션에서도 유지되는가? 같은 정답을 더 적은 시간·에너지로 얻는가? |
| 연구 가설 | 통합 메모리의 자원 경쟁을 고려한 speculation, 도구 대기를 이용한 cache/PLE 준비 | 기존 adaptive 정책과 캐시를 넘는 추가 이득이 있는가? 예측 실패·메모리 중복 비용까지 포함해도 남는가? |

**“아직 없는 알고리즘”이라고 확인한 것은 없다.** 동적 초안 길이, confidence 조정, 비용 기반 검증, prefix 캐싱은 이미 공개 구현과 논문이 있다. 이 저장소에 빠진 연결과 아직 검증하지 않은 조합이 있다는 뜻이다. 새 연구의 유력한 질문은 **Thor의 같은 DRAM을 나눠 쓰는 초안·KV·PLE·도구 프로세스의 비용을 함께 보면 기존 정책보다 나아지는가**다.

바로 다음 순서는 GLM 품질 원인과 SG 정확성을 먼저 확인하고, 성공한 경로에서 고정 n 대 기존 adaptive 정책을 비교하는 것이다. 그다음 고정된 코딩 trace로 cache off/on을 나누고 실제 긴 입력·공개 평가·에너지로 범위를 넓히는 편이 결과를 해석하기 쉽다. 이는 다음 실험 제안이며 이번 정리에서 실행한 작업은 아니다.

세부 근거와 조건은 [요소별 측정 범위](BENCHMARK-FACTOR-COVERAGE.md), [구현·알고리즘 공백과 공식 자료](INFERENCE-RESEARCH-GAPS.md)에 있다. 이전 결과의 “원인을 확인했다”는 표현도 이 문서의 측정 범위와 제한을 함께 읽어야 한다.

## 그림과 숫자를 다시 확인하려면

- [분석 자료·재생성 안내](analysis-assets/20261109-qwen-glm/README.md)
- [원자료 경로·SHA·집계 정의](analysis-assets/20261109-qwen-glm/data/comparison.json)
- [설정별 속도·TTFT·메모리 CSV](analysis-assets/20261109-qwen-glm/data/screen_profiles.csv), [요청별 CSV](analysis-assets/20261109-qwen-glm/data/screen_requests.csv)
- [코딩 과제·시간 CSV](analysis-assets/20261109-qwen-glm/data/coding_profiles.csv), [품질 CSV](analysis-assets/20261109-qwen-glm/data/quality_profiles.csv)
- [R6 재현 설정](ROUND6-SETTINGS.md), [R7 재현 설정](ROUND7-SETTINGS.md)

PNG와 확대 가능한 SVG를 함께 보관한다. 그림에 사용하지 않은 p95·기동시간·서버별 값도 CSV에 남겼다. 이 분석에 포함한 요청 수는 전체 실험의 요청 수와 다르며, 그림에서 쓴 선정·탐색 묶음만 집계했다.

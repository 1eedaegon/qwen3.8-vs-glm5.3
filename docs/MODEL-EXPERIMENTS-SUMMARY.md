# Qwen·GLM·DeepSeek 실험 종합 — 가설, 검증, 지표, 결과와 주의사항

작성 기준: **2026-11-12 KST**. Jetson AGX Thor 한 대에서 수행한 기존 실험과 원자료를 정리한 문서다. 이번 문서 작성에서 새 모델 벤치를 실행하지 않았다. 성능 비교의 대표값은 **2026-11-10 동일 프로토콜 재측정**으로 통일하고, 이전 탐색·최적화·실사용 관측은 별도로 표시한다.

이 문서는 아래 질문에 답한다.

- 통합 메모리에서 어떤 실행 구성이 실제로 동작했고, 어디에서 실패했는가?
- 양자화·CPU/GPU 배치·초안 생성·캐시가 속도와 품질에 어떤 차이를 보였는가?
- 무엇을 같은 조건으로 비교했고, 무엇은 아직 가설인가?
- 다음 실험에서 어떤 지표·판정·증거를 동일하게 남겨야 하는가?

## 1. 확인한 결론과 적용 범위

**이번 고정 과제에서는 Qwen IQ3 + DFlash Q8 n2가 속도·정답 형식·코딩 완료시간의 균형이 가장 좋았다.** GLM IQ1 + DFlash Q8 n5는 코딩 3과제를 통과했으나 일반 답변의 형식·정확도 문제가 남았다. DeepSeek IQ1 + DSpark Q8 n5는 제한된 정확도·코딩 평가를 통과했지만 긴 입력 지연과 로딩 안정성이 제약이었다.

이는 **모델 가중치·양자화·런타임·메모리 배치·출력 정책을 포함한 구성 전체**의 결과다. Qwen 계열 전체가 GLM·DeepSeek 계열보다 우수하다거나, 특정 아키텍처가 모든 통합 메모리 장치의 최적해라는 결론은 아니다. 가장 낮은 비트 수, 가장 높은 초안 수락률, 가장 높은 단발 tok/s가 최종 작업 완료시간의 최선과 일치하지 않았다.

**현재 브라우저에서 사용하는 Qwen 이미지 입력 모드는 별도 구성이다.** 같은 본체에 mmproj를 연결하고 DFlash를 껐다. 아래 DFlash 텍스트 벤치의 24.66 tok/s를 현재 이미지 모드의 성능으로 표시하면 안 된다. [이미지 입력 검증](QWEN-VISION.md).

## 2. 장비·모델·고정 조건

| 항목 | 실험에서 사용한 조건 / 해석 |
|---|---|
| 장비 | NVIDIA Jetson AGX Thor, 128GB급 통합 메모리; `/proc/meminfo`의 MemTotal 약122.82GiB |
| 메모리 구조 | CPU·GPU가 같은 물리 RAM을 공유한다. CPU RAM과 GPU 사용량을 독립 용량처럼 더하지 않는다. Swap 없음 |
| 운영 환경 | Linux aarch64, JetPack7.0/L4T38.2.2, CUDA13, SM110 |
| 기본 전력·CPU | 120W mode1, schedutil 972–2601MHz, threads14. 최신 세 모델 비교는 활성 클록을 고정한 실험이 아님 |
| 런타임 | llama.cpp `13ec8f614cfef964fe97bbf872bc436dbc484a1f`; GLM은 같은 기반의 feature-capture 패치 이미지 |
| 공통 주요 설정 | KV f16, Flash Attention on, fit off, batch2048/ubatch512, C1. 실제 `launch.json`이 선언된 case 필드보다 우선 |
| 생성 정책 | 고정 길이 속도: temperature0·seed20261104·ignore EOS. 답변/코딩: 자연 종료·동결된 출력 제한과 reasoning 정책 |
| 단위 | tok/s는 해당 모델 토크나이저 기준. GiB는2^30 bytes, GB는10^9 bytes |

| 모델 구성 | 본체 revision | 선택한 실행 방식 |
|---|---|---|
| Qwen3.8-Flash-Next UD-IQ3_XXS | `766911a6b7369840a91dbcd95f9f997acaab6cd6` | mmap, DFlash2 Q8 n2, 텍스트 벤치 |
| GLM-5.3-Flash UD-IQ1_S | `a38483c8cd5df544f53d70fb281afe97369d5ab6` | 실제 DIO, DFlash2 Q8 n5, 패치 이미지로 off/MTP/DFlash 모두 재측정 |
| DeepSeek-V4.1-Flash-1017 UD-IQ1_S | `2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba` | mmap·lazy Engram SSD 읽기, CPU MoE12층, DSpark Q8 n5, 전문가 캐시2GiB, poll50 |

Qwen/DeepSeek 기본 이미지: `sha256:68b923110f886bb17d54349c430d94cd029de5525859f0ec751cef3cc5de3412`. GLM 패치 이미지: `sha256:123c19851215489496d52dcc6bf16d515f8edb85662280bfa66ea2ea41bb8797`.

본체 정밀도 IQ3/IQ1과 초안 정밀도 Q4/Q8은 다른 변수다. `n2`, `n5`는 한 번에 제안하는 초안 토큰 수 상한이며 reasoning effort가 아니다. 본체·초안은 대응 모델과 tokenizer/feature 경로를 맞춰야 한다. 정확한 초안 revision·SHA256·패치는 [Round6 설정](ROUND6-SETTINGS.md), [DeepSeek 설정](DEEPSEEK-OPTIMIZATION-RESULTS.md)에 보존했다.

DeepSeek 본체는 디스크216.98GiB, DSpark 초안은 약7.43GiB다. 본체의 Engram 테이블만 약103GiB이며 SSD의 mmap/lazy 경로를 사용했다. **디스크에 파일이 있다는 것, 주소 공간에 매핑됐다는 것, 전체 가중치가 물리 RAM/GPU에 동시에 상주한다는 것은 다르다.**

## 3. 가설과 검증 상태

아래 가설은 당시 계획과 결과를 종합한 것이다. 모두 처음부터 동일한 사전등록 실험으로 설계됐다는 뜻은 아니다. `반복 지지`는 시험 조건 내 관측을, `부분 지지`는 인과 요인이나 적용 범위를 더 분리해야 함을 뜻한다.

| 질문·가설 | 대조·검증 | 관측 결과 | 판정과 남은 한계 |
|---|---|---|---|
| 통합 메모리에서는 CPU/GPU 배치와 모델 구조가 적합성을 좌우한다 | MoE 배치·로드 방식·양자화 비교, DeepSeek CPU8→16 및 최적화 CPU12 | CPU8은 작은 요청 성공 뒤 다음 로딩에서 보호 종료; CPU16 기준선과 CPU12+캐시2GiB 구성은 평가 완료 | **부분 지지.** CPU offload는 별도 RAM을 만드는 방법이 아니다. 실제 DRAM traffic을 분리 계측하지 않아 병목 원인을 하나로 확정할 수 없음 |
| 초안 검증으로 decoding 비용을 줄일 수 있다 | Round6 같은 본체·계열별 같은 이미지의 off/MTP/DFlash | Qwen20.20→24.98, GLM11.74→17.15 tok/s | **반복 지지.** 같은 방식 내 출력 SHA는 같았지만 방식 사이 출력은 달랐다. 토큰 단위 동일 출력의 순수 커널 비교는 아님 |
| 더 긴 초안·더 높은 수락률이면 항상 빠르다 | Qwen n1/2/3/4, GLM n3/5, DeepSeek n2/3/4/5의 제한 탐색 | 선택점이 모델별로 달랐고, 수락률 증가가 단계 비용을 상쇄하지 못한 경우도 있음 | **일반 명제로 성립하지 않음.** 수락률과 함께 실제 E2E·TTFT·작업 완료시간을 봐야 함 |
| DFlash Q4가 Q8보다 확실히 유리하다 | Round6 동일 n3에서 초안 Q4/Q8 단발 대조 | 속도 차이는 약0.4–0.5% | **미확정.** 반복·동등성 검증 아님. 본체 양자화의 영향까지 작다는 뜻도 아님 |
| CPU 정책·커널 경로 최적화가 효과를 낸다 | Qwen Nemo FP8 hybrid, Triton/CUTLASS, CPU minimum2601MHz, MTP/graph 탐색 | Round4 CUTLASS+CPU minimum+MTP4 반복 중앙값37.8825 tok/s | **해당 조합 관측.** 최신 llama.cpp 구성과 엔진·정밀도·정책이 달라 직접 가속률로 묶을 수 없음 |
| 큰 전문가 캐시가 최종 작업에서도 최선이다 | DeepSeek CPU18/cache16GiB와 CPU12/cache2GiB 등 비교 | 짧은 합성 최고12.61 tok/s의 큰 캐시보다, 2GiB 구성의 코딩 완료가 더 짧았음 | **이번 과제에서는 기각.** CPU 배치도 바뀐 구성 비교이므로 캐시 크기만의 인과 효과는 아님 |
| KV 캐시 증가가 메모리 실패를 설명한다 | 초기 Qwen/GLM KV f16/q8/q4, 긴 입력·C4 실험; DeepSeek 실패 로그의 실행 단계 확인 | KV·길이·동시성은 실제 실험 축이었다. 그러나 DeepSeek 최신 로딩 실패는 추론/KV 할당 전 발생 | **위험 가설에 포함됐으나 해당 실패 원인은 아님.** 최신 선택 구성의 긴 입력·C4 안전성은 미확정 |
| warm TTFT가 실제 에이전트 첫 요청 시간도 대표한다 | P512 screen과 실제 DeepSeek OpenCode 첫 요청 비교 | 최적화 최종 warm TTFT11.87초; 약10,972토큰의 실제 CLI 연결 요청은433.69초 | **대표하지 못함.** 입력 길이·도구 정의·캐시·경로가 다르고 단일 CLI 관측임 |
| 고정 tok/s가 높으면 코딩 과제도 그 비율로 빨라진다 | 고정 길이 요청과 파일 수정·테스트 포함 과제 비교 | GLM DFlash의 MTP 대비 속도 차이4.3%, 코딩 시간 차이33.3%; 생성량·재수정 수도 감소 | **같은 지표가 아님.** 모델 요청 수, 생성 토큰, 도구 시간과 실패를 분리해야 함 |
| 서버 종료 뒤 낮은 MemAvailable은 영구 누수다 | Qwen 정상 종료·기존 캐시 정리·같은 설정 재시작 | 여유25.92→종료 후115.88→Qwen+ComfyUI 대기59.84GiB | **해당 관측만으로 누수 단정 불가.** Qwen 할당·드라이버 보유·캐시의 원인은 이 시험에서 분리하지 않음 |
| Qwen의 한 토큰 종료가 홑낱말 이해 실패를 증명한다 | 당시 서버·프록시·새 브라우저 채팅 점검 | 서버는 정상, 해당 요청은1.67초·출력1토큰으로 종료; 진단 채팅은 정상 응답 | **미검증 가설.** 원래 입력·응답과 사용자 브라우저 상태를 확보한 반복 최소쌍 평가가 필요 |

근거: [요인별 실제 검증 범위](BENCHMARK-FACTOR-COVERAGE.md), [Round4](ROUND4-RESULTS.md), [Round6](ROUND6-RESULTS.md), [DeepSeek 최적화](DEEPSEEK-OPTIMIZATION-RESULTS.md), [동일 프로토콜 재측정](FOUR-MODEL-BENCHMARK-RESULTS.md), [메모리 회수](QWEN-COMFY-MEMORY.md), [대화 진단 원자료](../runs/qwen-chat-check-20261112/summary.json).

## 4. 측정 표준: 지표의 정의와 분모

여기서 말하는 표준은 **이 저장소에서 재현할 측정 계약**이다. 공인 벤치 인증이나 다른 도구의 동명 지표와 자동으로 호환되는 표준은 아니다. 실제 계산은 [client.py](../thorbench/client.py), [metrics.py](../thorbench/metrics.py), [replay.py](../thorbench/replay.py)에 있다.

`t0`=요청 시작, `t1`=첫 비어 있지 않은 본문 수신, `tlast`=마지막 본문 수신, `tend`=응답 완료, `Nout`=서버가 보고한 출력 토큰 수로 정의한다.

| 지표 | 정의·단위 | 반드시 함께 기록할 사항 |
|---|---|---|
| 서버 기동 시간 | 시작 절차의 타이머부터 서버 준비까지, 초 | 가중치·페이지·JIT/compile/graph 캐시 상태. 다운로드·최초 설치 시간과 다름 |
| TTFT | `t1−t0`, 초; 첫 본문까지의 클라이언트 지연 | 기동 시간 제외. 대기·prefill·전송이 섞이며 순수 GPU prefill이 아님 |
| 첫 delta | 본문 또는 reasoning이 처음 도착할 때까지, 초 | reasoning만 먼저 나온 경우 TTFT와 별도. reasoning을 최종 답변으로 세지 않음 |
| 요청 E2E 지연 | `tend−t0`, 초 | 서버 기동 제외, 요청 처리·전체 생성·스트림 완료 포함 |
| 요청 E2E 처리량 | `Nout / (tend−t0)`, tok/s | TTFT 포함. 자연 종료와 강제256토큰 출력은 분리 |
| 대표 E2E 값 | 서버별6요청 E2E의 `statistics.median` → 새 서버3개 중앙값의 중앙값 | 18요청 전체를 합친 중앙값이나 pooled 처리량과 다름 |
| wall aggregate | 전체 출력 토큰 합 / 측정 wave 전체 wall time, tok/s | C1/C4·배칭·대기 조건. 개별 처리량의 단순 평균과 다름 |
| pooled 처리량 | 출력 토큰 합 / 요청 소요시간 합, tok/s | 자연 종료 대화 등에서 사용한 별도 지표; 동시성 있는 wall aggregate와 다름 |
| 서버 prefill | `prompt_n×1000/prompt_ms`, tok/s | 캐시 처리분 `cache_n`과 구분. 전체 입력 길이만 나눠 계산하지 않음 |
| 서버 decode | 이 하네스는 `predicted_n×1000/predicted_ms`, tok/s | 관측 llama 원문의 `(Nout−1)/시간`과256토큰에서 약0.392% 차이. 같은 이름만 보고 혼용 금지 |
| stream decode 추정 | `(Nout−1)/(마지막 본문 시각−첫 본문 시각)`, tok/s | speculative 출력은 여러 토큰이 한 chunk에 묶일 수 있어 실제 토큰 간격 계측이 아님 |
| TPOT / ITL | TPOT 추정은 `(tlast−t1)/(Nout−1)`초/토큰, ITL은 인접 토큰 도착 시간 차이; Nout>1 | 현재 collector의 `chunk_gap_p95_s`는 SSE chunk 간격이다. 이를 token ITL p95로 부르지 않음 |
| p50/p95 | 저장소 `percentile()`은 nearest-rank: 정렬값의 `ceil(q×n)−1` 인덱스 | E2E 중앙값 함수와 다름. 6요청 p95는 최대값이며 운영 tail 보장은 아님 |
| 초안 수락률 | 수락 토큰 / 제안 토큰 | llama의 token counter와 다른 엔진의 draft-step counter를 혼용하지 않음. 속도·품질 점수 자체가 아님 |
| 정확도·형식 | 동결된 정답/형식 검사 통과 수 / 채점 대상 수 | Chat18 중12개와 추출2개만 채점. JSON fence·설명 추가도 계약 위반이면 실패 |
| 코딩 성공·시간 | 과제 통과 수/3, 과제별·전체 wall time | 실제 read/write/test 포함, 기동 제외. 요청 수·입출력 토큰·재수정·실패 종류 병기 |
| 메모리 | 최소 MemAvailable, MemFree, 시스템 사용량 추정 `MemTotal−MemAvailable`, bytes/GiB | 로딩/워밍업/추론/종료 범위, 표본 간격, KV·가중치·드라이버·파일 캐시를 구분 |
| 신뢰성 | 완료/실패/재시도/보호 종료 수, OOM 카운터 차이, 종료·정책 복원 | 보호 종료와 커널 OOM은 별개. 실패를 삭제하거나0 tok/s 성공 표본으로 넣지 않음 |
| 재현성 | 같은 설정·대응 입력의 출력 SHA256, source/config/model/image 식별자 | SHA 일치는 의미 정답 증명이 아니며 seed 고정도 모든 경로의 결정성을 보장하지 않음 |
| 에너지·대역폭 | J/token은 전력의 시간 적분과 토큰 수가 필요; 실제 DRAM traffic은 별도 counter 필요 | 기존 power p90은 에너지가 아님. 단계별 J/token·모델 DRAM traffic·UM fault는 충분히 계측하지 않음 |

### 공통 평가 프로토콜

| 평가 | 입력·출력·문맥 | 반복·종료 규칙 | 해석 범위 |
|---|---|---|---|
| 고정 길이 screen | P512/O256/C1, context1024 | 새 서버3회, 서버당 warmup2+측정6, temperature0, seed20261104, ignore EOS | 생성 길이를 맞춘 합성 속도. 실제토큰 수512/256 검증; 같은 토큰 수가 모델 간 같은 문자열이라는 뜻은 아님 |
| Chat18 | context4096, 문항별 고정 출력 cap | 별도 새 서버1회, 자연 종료, thinking-off 계약 | 정답·형식12 + 추출2 + 미채점 code/story4. 18/18 정답률로 합치지 않음 |
| coding3 | context16384, C1, 동결된 과제·도구·sandbox | 구성당 별도 서버1회, 실제 파일 읽기·수정·공개/숨김 테스트 | `stats-bugfix`, `korean-slug-feature`, `cart-multifile`; SWE-bench/HumanEval 점수 아님 |
| 앱·멀티모달 smoke | 실제 도구 정의·대화·이미지를 포함한 요청 | 개별 성공/실패 사례와 원문 보존 | 연결·기능 검증. 위 screen/Chat18/coding3 대표값에 합산하지 않음 |

속도 측정은 다운로드·빌드·다른 GPU 생성 작업과 겹치지 않게 하고 모델 서버를 하나씩 실행했다. 새 연결·서로 다른 prefix·`cache_prompt=false` 등 입력 생성 규칙은 해당 manifest/실행기를 따른다. 초기 R1에는 이후와 다른 seed·요청 수 규칙이 있었으므로 R1 수치를 최신 고정6요청 프로토콜과 합산하지 않는다.

## 5. 대표 결과: 같은 날짜·프로토콜의 재측정

**2026-11-10 네 모델 재측정 중 요청한 세 모델만 발췌했다.** 각 모델의 속도는 새 서버3회·18요청, Chat18과 coding3은 각각 한 서버의 한 평가다. 본체 정밀도·토크나이저·엔진·CPU 배치는 모델별로 다르므로 동일 구성의 한 변수 실험이 아니다.

| 구성 | E2E tok/s | warm TTFT p50¹ | 정답·형식 | 추출 | 코딩 | 코딩 총시간 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen IQ3 + DFlash Q8 n2 | **24.66** | **1.945초** | **12/12** | **2/2** | 3/3 | **86.93초** |
| GLM IQ1 + DFlash Q8 n5 | 17.02 | 4.408초 | 6/12 | 1/2 | 3/3 | 107.14초 |
| DeepSeek IQ1 + DSpark Q8 n5 + CPU12/cache2GiB | 10.05 | 7.372초 | 11/12 | 2/2 | 3/3 | 293.07초 |

¹ 서버별TTFT p50의 중앙값이다. 서버 기동이나 실제 에이전트 첫 요청 시간은 포함하지 않는다.

| 구성 | 서버별 E2E tok/s | 기동 시간 중앙값 | 완료한 전체 평가의 최저 MemAvailable | 출력 SHA 재현 |
|---|---|---:|---:|---|
| Qwen | 24.802 / 24.297 / 24.656 | 76.87초 | 26.96GiB | 대응6출력 모두3서버에서 일치 |
| GLM | 16.941 / 17.017 / 17.139 | 20.85초 | 18.14GiB | 동일 |
| DeepSeek 재시도 | 10.416 / 8.454 / 10.048 | 111.82초 | 7.35GiB | 동일 |

메모리 열은 로딩·워밍업·추론을 포함한 호스트 전체의 표본 최저치다. GLM의18.14GiB는 chat 단계에서 관측됐으며 screen만의 최저치는23.35GiB다. DeepSeek **별도 최초 실패 시도**의2.04GiB는 완료 표본의7.35GiB와 분리한다. 반복 범위는 신뢰구간이 아니다.

세 모델 코딩 요청은 각각12회였고, 출력 토큰 합은 Qwen2076·GLM1437·DeepSeek1473이었다. 완료시간에는 모델별 생성량 차이와 도구 실행이 포함되므로 tok/s의 역수만으로 예측할 수 없다.

실패 내용도 점수와 함께 봐야 한다. GLM은 일부 지시·JSON 형식·추출 오류와 출력 제한 종료가 있었다. DeepSeek의11/12는 C2의 JSON 코드블록 위반이며 해당 사례의 배열 내용 자체는 맞았다. 작은 형식 검사 통과율을 일반 지능이나 광범위한 한국어 이해력으로 확대하지 않는다.

보조 비교인 Nemotron Lightning NVFP4는 같은 캠페인에서57.34 tok/s였지만 정답9/12·추출0/2·코딩2/3이었다. 32.51초에는 실패 과제가 포함돼 성공3과제 시간과 동일하게 순위를 매기지 않는다. 네 모델 전체 캠페인은 완료20회+DeepSeek 로딩 실패1회였으며, 이21회를 위 세 모델만의 실행 수로 쓰지 않는다.

근거: [전체 결과](FOUR-MODEL-BENCHMARK-RESULTS.md), 로컬 원자료 [screen](../runs/four-models-20261110/screen-summary.json) · [chat](../runs/four-models-20261110/chat-summary.json) · [coding](../runs/four-models-20261110/coding-summary.json) · [memory](../runs/four-models-20261110/memory-summary.json).

## 6. 최적화 이력: 대표 비교와 섞지 않을 값

### Qwen·GLM의 초안 가속: Round6, 2026-11-08

| 본체 | 방식 | E2E tok/s | 정답·형식 | 코딩 성공·총시간 |
|---|---|---:|---:|---|
| Qwen IQ3 | off | 20.20 | 12/12 | 3/3 ·110.31초 |
| Qwen IQ3 | MTP Q8 n1 | 24.12 | 12/12 | 3/3 ·87.70초 |
| Qwen IQ3 | DFlash Q8 n2 | 24.98 | 12/12 | 3/3 ·82.17초 |
| GLM IQ1 | off | 11.74 | 4/12 | 3/3 ·185.30초 |
| GLM IQ1 | MTP Q4 n4 | 16.43 | 6/12 | 3/3 ·160.44초 |
| GLM IQ1 | DFlash Q8 n5 | 17.15 | 6/12 | 3/3 ·106.99초 |

DFlash의 off 대비 E2E 증가는 Qwen 약23.7%, GLM 약46.0%였다. Qwen DFlash와 MTP의 차이는 약3.6%이고 반복 범위가 겹쳤다. GLM DFlash와 MTP의 차이는 약4.3%였으나 코딩은33.3% 짧았다. GLM 코딩의 요청 수16→12, 생성 토큰2347→1437 및 재수정 감소를 함께 해석한다. [Round6 결과](ROUND6-RESULTS.md).

### DeepSeek: 기준선 → 탐색 → 선택 → 새 비교

| 단계 | 구성 | E2E tok/s | TTFT 대표값 | 코딩3 총시간 |
|---|---|---:|---:|---:|
| 초기 기준선 | CPU16, 초안·전문가 캐시 없음 | 5.06 ·새 서버3회 | 6.60초 | 324.94초 |
| 짧은 탐색 최고 | CPU18, DSpark n5, cache16GiB | 12.61 ·새 서버1회/측정2 | 최종 반복 대표값으로 사용하지 않음 | 306.67초 |
| 최적화 최종 선택 | CPU12, DSpark n5, cache2GiB | 8.05 ·별도 새 서버3회 | 11.87초 | 252.95초 |
| 같은 프로토콜 재측정 | 위 선택 구성 유지 | 10.05 ·새 서버3회 | 7.372초 | 293.07초 |

최적화 선택은 기준선보다 E2E59.1% 증가, 코딩 시간22.2% 감소였지만 TTFT는 악화됐다. 이후 변경 없는 재측정에서 E2E는 높아지고 코딩은 느려졌다. **8.05→10.05를 새 최적화의 인과적 성과로 표시하지 않는다.** 클록·메모리·캐시 상태의 원인을 분리하지 못했고, 순차적 적응 탐색의 선택 편향도 남는다. 최종 초안 수락률83.41%와 server decode 약12.79 tok/s는 E2E8.05와 다른 지표다. [기준선](DEEPSEEK-V41-1017-RESULTS.md), [탐색·선정](DEEPSEEK-OPTIMIZATION-RESULTS.md).

### 앞선 런타임 실험에서 남긴 교훈

| 구간 | 확인한 내용 | 이후 비교에서의 취급 |
|---|---|---|
| R1 초기 탐색 | 양자화·KV dtype·threads·ubatch·로드·MoE 배치·입력 길이·C1/C4 | 이후와 프로토콜이 다름. 실제 launch를 다시 읽어야 하며 미실행 자리의0.0을 성능값으로 쓰지 않음 |
| R2 재측정 | Qwen Nemo MTP4/graph5 반복36.48 tok/s; 과거41.4는 다른 입력의9요청 집계 | 40 tok/s 목표 달성으로 해석하지 않음 |
| R3/R4 | CUTLASS·CPU 정책·MTP/graph 탐색, 최종37.8825 tok/s; Triton cold 승격0/10 | microbenchmark 후보를 전체 모델 가속으로 부르지 않음. 삭제된 모델/캐시와 보존된 결과를 구분 |
| R5 | 독립 llama.cpp·native 도구 호출 코딩; GLM 출력 정책 변경 영향 확인 | 처리 성공, 정책 준수, 정답, 앱 연동을 분리 |
| R7 | SGLang FP4-Local21.94 vs Nemo FP8 hybrid off18.51 tok/s; 별도 Nemo MTP4 단발36.58 | 다른 양자화·캐시·PLE·backend의 구성 비교. SGLang 출력 해시 변동·QSA 경고가 남아 일반 운영 우위로 확정하지 않음 |

근거: [R1 요인 감사](BENCHMARK-FACTOR-COVERAGE.md), [R2](ROUND2-RESULTS.md), [R3](ROUND3-RESULTS.md), [R4](ROUND4-RESULTS.md), [R5](ROUND5-RESULTS.md), [R7](ROUND7-RESULTS.md).

## 7. 메모리·컨텍스트·운영 실패를 구분하는 법

### KV 캐시와 통합 메모리

일반적인 고정 구조 attention의 KV는 저장 토큰 수·동시 시퀀스·KV dtype 등에 따라 증가한다. 그러나 여기의 모델은 혼합 attention/재귀 상태/압축 경로와 런타임 예약 정책이 다르다. **모든 모델의 총 메모리가 같은 기울기로 선형 증가한다고 가정하지 않는다.** 최대 context 예약, 실제 입력 사용량, prefill 임시 버퍼, 본체·초안 가중치, 이미지 토큰과 projector를 따로 봐야 한다.

KV 위험은 초기 실험의 dtype·긴 입력·동시성 축에 포함돼 있었다. 하지만 최신 세 모델 선택점에서 최대 입력 길이×동시성의 전체 행렬을 다시 검증한 것은 아니다. 16K 코딩 서버가 작은 과제를 통과했다고16K 입력을 꽉 채운 부하까지 통과한 것으로 세지 않는다.

DeepSeek CPU8 실패의 최소 여유는1.17GiB, 최신 CPU12 구성의 최초 로딩 실패는2.04GiB였다. 후자는 KV 할당에 도달하지 않았다. 같은 인자 재시도는 완료됐지만 원인은 확정되지 않았다. 따라서 "KV 폭증을 해결했다" 또는 "한 번 성공했으니 항상 로드된다"고 쓰지 않는다.

### 보호 기준과 종료 검증

- LLM 벤치: 사전 reserve6GiB, 실행 중 MemAvailable4GiB 가드, 종료 후 반환 tolerance3GiB와 안정 구간 확인을 사용했다. 각 캠페인의 실제 설정을 우선한다.
- 영상 동시 실행 시험: 별도 host8GiB/cgroup38GiB 가드를 사용했다. 일반 ComfyUI 실행기의4GiB 감시와 같지 않다. 컨테이너40GiB 제한이 통합 GPU 메모리 전체를 제한한다고 가정하지 않는다.
- OOM 카운터는 누적값이 아니라 **실험 전후 차이**를 본다. 최신 네 모델 캠페인의2→2는 새 OOM0회다. 보호 종료나 CUDA 할당 오류가 없었다는 뜻은 아니다.
- MemAvailable은 회수 가능한 OS 캐시를 고려한 추정값이다. Cached를 다시 더하지 않는다. 프로세스 RSS·cgroup·`nvidia-smi`만으로 Thor 전체 GPU 할당을 설명하지 않는다.
- 드라이버가 반환한 페이지를 보유할 수 있다는 기존 관측은 있지만, 실행 중인 모델 메모리를 재사용 가능한 여유로 가산하면 안 된다. 정상 종료·정리·다음 실행 전 안정화를 확인한다.

[실제 메모리 정책과 반환 구현](../thorbench/runtime.py), [Qwen 재시작 측정](QWEN-COMFY-MEMORY.md).

### 증상별 주의사항

| 증상 | 확인한 사실 / 대응 원칙 |
|---|---|
| `request 64589 exceeds ... 16384` | 서버 문맥 제한 초과이며 OOM과 별개. 시스템 지침·도구·스킬·첨부도 입력에 포함된다. 별도 진단에서는 스킬 목록 축소로63575→11133토큰; 원래 오류의 요청과 동일한 샘플은 아님 |
| 클라이언트 context 숫자만 변경 | 서버의 실제16K 제한은 바뀌지 않는다. 서버 설정·전체 입력·출력 예산을 함께 맞춤 |
| 첫 요청이 매우 느림 | 서버 기동, 첫 prefill, 긴 도구 정의, 캐시 상태를 구분. DeepSeek CLI10972토큰·433.69초는 P512 TTFT와 다른 사례 |
| 도구 호출/JSON 형식 실패 | 모델 내장 template·parser·출력 정책·fixture를 확인. 모든 모델에 ChatML을 강제로 적용하는 해결책은 검증하지 않았음 |
| Qwen 이미지 입력+초안 HTTP500 | 고정 런타임에서 DFlash와 이미지 위치 처리 오류 확인; OOM 아님. 이미지 지원 기본 모드에서는 DFlash off |
| 응답이 빈 채 끝나거나 UI가 멈춘 것처럼 보임 | 서버 health·slot·종료 이유·SSE 본문·프록시·브라우저를 분리 검사. 한 토큰 종료만으로 한국어 홑낱말 이해력이나 PC 문제를 확정하지 않음 |
| 종료했는데 메모리 사용이 높음 | 남은 프로세스·드라이버·파일 캐시·정리 완료 여부를 확인. 낮은 MemAvailable만으로 누수/안전 중 어느 쪽도 단정하지 않음 |
| 모델 가중치를 삭제해 디스크 확보 | 과거 결과는 유효하지만 해당 모델/엔진 캐시가 없는 새 checkout에서 즉시 재현된다는 뜻은 아님 |

실사용 앱의 세부 개발은 별도 작업으로 둔다. 관련 사례는 [OpenCode 문맥 진단](LOCAL-OPENCODE.md), [Codex/Claude 연결 범위](LOCAL-CLIENTS.md), [이미지 입력](QWEN-VISION.md)에 있다.

### Qwen+영상 생성은 별도의 공존 시험

2026-11-12 Qwen 이미지 입력 모드를 유지한 채 Wan·H3 생성도 완료했다. Wan704×1056/49프레임의 최대 시스템 사용량93.82GiB, 후처리101.71GiB였다. H3는512×768/107프레임·음성 포함 첫 실행106.19GiB/최소 여유16.64GiB, 재시작 후 추가 실행102.73GiB/최소 여유20.10GiB였고 두 실행 모두 OOM 증가0이었다.

이는 **Qwen과 생성 작업 하나의 공존** 검증이다. Qwen·GLM·DeepSeek 세 LLM 동시 상주, 모든 이미지·영상 가중치 GPU 고정 상주, 복수 영상 병렬 생성, 최대 해상도·길이의 안전성 검증이 아니다. 이 실행 시간과 메모리를 독립 LLM 속도 표에 합치지 않는다. [Wan 파이프라인](MOODY-LAKE.md), [H3 시험](H3-LOCAL.md), [H3 추가 실행 원자료](../runs/h3-repeat-20261112/summary.json).

## 8. 다음 실험의 공통 실행·보고 규칙

1. **질문과 승격 기준을 먼저 기록한다.** 기준선, 한 번에 바꿀 변수, 품질 하한, 메모리 여유, 시간 예산, 중단 조건을 정한다. 탐색 중 변경은 실행 전에 별도 결정 기록으로 남긴다.
2. **모든 식별자를 고정한다.** 모델/초안 revision·SHA256, tokenizer/template, 이미지 digest, 코드 commit/패치, 실제 argv, seed·sampler·reasoning, context·출력 cap, fixture·sandbox를 기록한다.
3. **작업 종류를 분리한다.** screen → 독립 재시작 확인 → Chat18 → coding3 → 필요하면 앱/장문/멀티모달 시험. 미실행을 완료로 표시하지 않는다.
4. **측정 부하를 통제한다.** 다운로드·빌드·다른 GPU 작업을 겹치지 않고 전원·클록 정책·온도·캐시 상태를 기록한다. 가능하면 후보 순서를 교차하고, 불가능하면 순서 효과를 한계로 남긴다.
5. **유효 표본과 실패를 함께 보존한다.** 실제 P/O 토큰 수·완결된 SSE·종료 이유를 확인한다. 로딩 실패, 가드 종료, 통신/계측 오류, 출력 정책 실패, 정답 실패를 구분한다.
6. **대표값을 미리 정한 방식으로 집계한다.** 새 서버3회 각각6요청 중앙값 → 세 중앙값의 중앙값을 사용한다. 단발 최고·서로 다른 날·서로 다른 출력 정책을 섞지 않는다. 표본이 적으면 p95·통계적 유의성·장기 안정성을 과장하지 않는다.
7. **정확한 종료를 확인한다.** 소유 서버만 종료하고 메모리 반환·GPU 상태·CPU/GPU 정책 복원을 확인한 뒤 다음 모델을 시작한다. 일반 서비스의 상시 실행과 벤치 종료 절차는 구분한다.
8. **재현 가능성의 범위를 밝힌다.** 아래 원자료와 소스가 모두 존재하는지 확인한다. 코드 테스트 통과율/coverage는 모델 정확도 점수가 아니다.

최소 기록 묶음은 `manifest/config/source SHA`, `launch.json`, `server.log`, 요청별 토큰·지연·종료·출력 SHA, `memory.jsonl`, 품질 실패 원문, 코딩 diff·테스트, `result.json`, 종료/정책 복원 영수증이다. 추후 새 실험에서는 실제 입력 payload 또는 재생성 가능한 토큰 ID·해시도 남기는 것이 좋다. 일부 과거 screen은 출력 SHA·샘플만 보존했으므로 그때의 전체 입력/출력을 새로 확보했다고 주장할 수 없다.

다음 우선 검증 후보는 **최신 선택 설정의 긴 입력×동시성×KV**, **홑낱말·짧은 문장·문맥 포함 질문의 반복 최소쌍**, **prefix cache hit/miss 대조**, **동일 조건 초안 Q4/Q8 반복**, **GLM 형식 실패의 양자화/template/출력 정책 분리**다. 이 항목들은 완료 결과가 아니라 후속 계획이다. 공개 코딩 평가·실제 DRAM traffic·UM migration/fault·단계별 에너지 적분도 남아 있다.

## 9. 근거와 재현 자료 찾기

| 용도 | 우선 읽을 자료 |
|---|---|
| 대표 비교의 계획·판정·실패 | [네 모델 계획](FOUR-MODEL-BENCHMARK-PLAN.md), [네 모델 결과](FOUR-MODEL-BENCHMARK-RESULTS.md) |
| Qwen/GLM 가설·초안·재현 설정 | [Round6 계획](ROUND6-PLAN.md), [결과](ROUND6-RESULTS.md), [설정·모델 핀](ROUND6-SETTINGS.md) |
| DeepSeek 실행 가능성·초기 실패 | [사전 준비](DEEPSEEK-V41-1017-PREFLIGHT.md), [초기 결과](DEEPSEEK-V41-1017-RESULTS.md) |
| DeepSeek 추가 탐색·선정 | [최적화 계획](DEEPSEEK-OPTIMIZATION-PLAN.md), [결과](DEEPSEEK-OPTIMIZATION-RESULTS.md) |
| 무엇을 측정하지 않았는가 | [요인별 검증 범위](BENCHMARK-FACTOR-COVERAGE.md), [연구 공백](INFERENCE-RESEARCH-GAPS.md) |
| 그래프와 재생성 데이터 | [비교 그래프](BENCHMARK-COMPARISON.md), [CSV·분석 코드](analysis-assets/20261109-qwen-glm/README.md) |
| 공개 코딩 벤치의 범위 | [자원·미실행 이유·후속 조건](PUBLIC-BENCHMARK-RESOURCES.md) |
| 지표·보호 조건의 구현 | [HTTP client](../thorbench/client.py), [metrics](../thorbench/metrics.py), [chat 평가](../thorbench/replay.py), [메모리 lifecycle](../thorbench/runtime.py) |

`runs/four-models-20261110/`, `runs/deepseek-opt-20261110/` 등 **일부 원자료·고정 실행기는 로컬 Git ignore 대상**이다. 이 문서의 상대 경로가 현재 작업공간에서 존재하더라도 공개 저장소에 함께 배포됐다고 보장하지 않는다. 가중치·실험 캐시를 포함하지 않은 새 clone만으로 모든 명령이 실행되지는 않는다. 공개 문서의 수치와 로컬 증거의 위치를 구분해 사용한다.

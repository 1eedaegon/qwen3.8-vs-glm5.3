# Thor Qwen 성능 개선 후보 20개

작성: 2026-11-19. 상태: **1차 탐색 완료, 반복 검증과 나머지 실험은 남음. 미지원 구현은 추후 개발로 보류**. [실행 계약](THOR-EXPLORATION-PLAN.md) · [탐색 결과](THOR-EXPLORATION-RESULTS.md).

11월21일 갱신: [93기동 반복 검증](THOR-VALIDATION-FINAL.md)을 실행해210/246조건을 채택했다.03의 배치 비교·05의 MTP 대화/코드 비교·01/02의 합성 prefix/cache off 대조군·지속 부하를 독립3기동으로 측정했다.03의 C4·1초 도착 조건은 생성 시작 전 투입으로 제외됐다. 생성 시작 기준의 [별도 후속6기동·18조건](THOR-GENERATION-RELATIVE-RESULTS.md)은 모두 통과했다. 두 프로필의 [작은 코드·대화 도구 연결 검사](THOR-AGENT-CHECK.md)도 통과했다. 실제 사용자 trace 연구·일반 코딩 품질 평가·미지원 엔진 구현은 완료한 것으로 세지 않는다. 아래11월19일 표는 당시의 탐색 기록이다.

목표는 동일 Qwen FP4-Local에서 첫 응답 지연, 생성 속도, 동시 처리량을 개선하는 것이다. [11월17일 재측정 결과](THOR-ALIGNED-BENCHMARK-RESULTS.md)를 기준선으로 사용한다. 초기 후보 정리 이후 별도 실행 계약에 따라 실험을 시작했다. 아래 체크리스트는 전체 검증이 끝난 경우에만 완료한다. HumanEval과 비전 인코더는 이번 우선순위에서 제외한다.

20개는 가속이 보장된 기능 목록이 아니라, 병목 증거와 지원 여부에 따라 선별할 작업 목록이다. 공개 프로젝트가 제안한 항목과 우리의 적용 가설을 구분하며 예상 가속률을 합산하지 않는다. 최신 문서의 기능이 고정 vLLM 0.33 이미지에서 지원된다고 가정하지 않는다.

## 11월19일 탐색 반영

7기동·448요청(워밍업·sanity 포함)을 완료하고 기존 Qwen·채팅·Comfy 서비스의 HTTP와 Qwen 실제 응답을 확인했다. 아래는 부분 진척이며 후보별 전체 체크리스트를 완료한 것은 아니다.

| 후보 | 이번에 확인한 범위 | 남은 실험 |
|---|---|---|
| 01·02 | 고정 fixture의 앞부분 변경으로 cached2496→0, 동일 반복 TTFT 약0.39초 대 변경 반복1.35초 | 실제 대화 trace, cache off/on, 생성 답변의 block 경계와 state 재사용 |
| 03 | batch8192→4096에서 32K 입력 간섭 시 최대 chunk 간격 중앙값2.480→1.205초, 긴 요청 TTFT는11.193→12.026초 | 독립3기동, 8K/128K와 도착 간격·queue 분리 |
| 05 | K1/2/3/4의 C1/C2/C4, 수락률·step 로그 확보. MTP4는 고정 +7.5%, C4 −15.2% | 요청 종류별 독립3기동, 지연·수락 비용의 구간별 비교 |
| 14·17 | PLE0.5/1GiB 비교에서 일관된 이득 없음. 행 캐시 축출·KV preemption0 | 실제 용량 압박 부하가 있을 때 재시험; KV 풀 A/B는 미실행 |
| 06·18 | dynamic draft와 adaptive verification의 별도 필드, 일부 FP8 indexer 선언 확인 | 현재 모델 실행·전체 cache group·정밀도 검증 |
| 09·10 | 실제 QSA eager metadata fallback, SM110에서 native CuteDSL GDN을 선택하지 않는 고정 selector 확인 | 비용 계측·장치 호환성 연구; 미지원 구현은 보류 |
| 11·12·15·16 | 일부 HC fusion, M-bucket tactic, packed PLE reader/repack, reader·worker·pread 경계 옵션 존재 확인 | trace·microbench·값 검증·I/O 비교 |

04의 admission, 07/08/13/19와 20의 추가 실험은 이번에 실행하지 않았다. CPU 최소 클럭의 이전 결과를 새 affinity/worker 실험 완료로 세지 않는다. 다음 실측 우선순위는 03 반복 검증 → 05 반복 검증 → 01/02 실제 trace이며, 지원되는 다른 경로는 병목 관측 후 선택한다. 자세한 원본·한계는 [탐색 결과](THOR-EXPLORATION-RESULTS.md)에 있다.

## 실험과 추후 개발의 구분

- **실험:** 벤치 하네스, 부하 생성기, replay, 계측·집계, 프로필·설정 노출, calibration·데이터 변환, microbench 등 실험용 코드 작성까지 포함한다. 코드를 작성한다는 이유만으로 개발 백로그에 넣지 않는다.
- **추후 개발:** 원하는 기능을 현재 vLLM/SGLang 모델 runner·backend·kernel 또는 Jetson CUDA/드라이버가 지원하지 않아 실행 경로를 구현·포팅해야 하는 작업이다. 지원하는 경로의 실험을 먼저 진행하고, 미지원 기능 구현은 별도 작업으로 남긴다.
- **지원 확인:** 미검증은 미지원과 다르다. 고정 버전·모델·SM110 조합의 소스/로그/작은 재현으로 판별한다. 지원되면 실험으로, 실제 구현 공백이 확인되면 추후 개발로 옮긴다. 단순 계측 훅·실험용 설정 override는 실험에 속한다.
- **미지원 기록:** 엔진 버전·커밋, 모델/shape/dtype, 실패 재현, 막힌 계층, 필요한 구현을 남긴다. 엔진 미구현, FlashInfer/CUDA kernel의 장치 제한, Jetson 드라이버/API 미지원, 메모리 부족을 구분한다. 현재 자료로 확정한 Jetson 드라이버 미지원 항목은 없으며, SM110 kernel 제한이나 SGLang 메모리 가드 종료를 드라이버 미지원으로 분류하지 않는다.

## 기준선과 선택 기준

- 본체·revision·이미지·패치 SHA는 [기존 결과](THOR-ALIGNED-BENCHMARK-RESULTS.md)의 값을 고정한다. 출발점은 텍스트 전용 R8b MTP3, context16K, slots4, KV8GiB, PLE CLOCK0.5GiB다. 긴 입력은 별도 context256K 프로필로 비교한다.
- 이미 적용: CuTe DSL NVFP4 MoE, C3 tactic256:8, HC FP8, draft dense/head FP8, 축소 draft vocabulary, screened target head, draft FULL/target PIECEWISE graph, prefix caching, PLE prefetch.
- 측정한 값: 공개 C1 기본63.93tok/s, C2 합산84.48, C4 합산129.69. C1은 독립 기동3회, C2·C4는 첫 기동의2라운드이므로 후속 비교에서 독립 기동을 보강한다.
- P512/O256 첫 생성 TTFT0.445초는 워밍업 후 값이다. 본문 시작·전체 답변 완료·서버 적재 시간과 다르다. 128K 새 prefix43.22초와 반복0.56초는 별도 긴 입력 실험이다.
- P1: 먼저 측정할 8개. P2: 병목·지원 확인 후 진행할 8개. P3: 호환성 또는 정밀도 검증이 선행되는 4개. 이는 실험 우선순위이며 개발/실험 분류와 독립적이다.

## 후보 목록

| ID | 후보 | 우선 | 현재 할 일 | 미지원일 때만 남길 추후 개발 |
|---|---|---|---|---|
| 01 | 실제 대화 prefix 안정화 | P1 | 실험: replay·직렬화·계측 | 없음 |
| 02 | 이전 답변의 상태 재사용 | P2 | 지원 확인·재계산 계측 | hybrid state 저장·복원 |
| 03 | 긴 prefill과 decode의 스케줄링 | P1 | 실험: 혼합 부하·지원 설정 비교 | 현재 hybrid 경로에 없는 scheduler 동작 |
| 04 | 요청 진입·동시 실행 수 제한 | P1 | 실험: 외부 queue·부하 생성 | 없음 |
| 05 | 동시성별 MTP1/2/3/4 비교 | P1 | 실험: 프로필·수락률 계측 | 없음 |
| 06 | 비용 기반 동적 MTP 길이 | P2 | 지원 확인·05 기반 비용 분석 | 동적 K·graph/state 전환 |
| 07 | prompt lookup 초안 | P3 | 단독/결합 지원 확인 | QSA 초안 공급·MTP 결합 |
| 08 | NVFP4 draft head | P3 | 지원 확인·변환 microbench | 미지원 draft head 실행 경로 |
| 09 | QSA MTP metadata 갱신 | P2 | 현재 지원 확인·비용 계측 | capture-safe 갱신·rollback |
| 10 | CuTe DSL GDN prefill | P2 | 버전·장치 지원 확인 | 고정 엔진 포팅·SM110 kernel 지원 |
| 11 | Hyperconnection prefill 연산 결합 | P2 | 실험: trace·기존 fusion 경로 확인 | 미구현 fused kernel |
| 12 | 배치 크기별 GEMM tactic | P1 | 실험: microbench·tactic 비교 | 미지원 shape 또는 자동 dispatch |
| 13 | 동시 요청용 MoE tile 선택 | P2 | 실험: 지원 tile·shape 비교 | 미지원 tile/kernel 또는 자동 dispatch |
| 14 | 동시 요청용 PLE CLOCK 용량 | P1 | 실험: 캐시 계측·용량 비교 | 없음 |
| 15 | PLE 파일 행 배치 개선 | P2 | 실험: repack·값 검증·I/O 측정 | 새 파일 형식을 읽지 못하는 로더 |
| 16 | PLE 읽기 방식·worker 조정 | P2 | 실험: 지원 I/O 경로·worker 비교 | 미구현 I/O backend·필수 API 지원 |
| 17 | KV 풀과 동시성의 용량 배분 | P1 | 실험: 풀 크기·preemption 계측 | 없음 |
| 18 | FP8 KV cache | P3 | 지원·scale 확인 후 정밀도 실험 | 미지원 cache group/backend |
| 19 | Side layer 선택적 NVFP4 | P3 | 지원·변환 확인 후 정밀도 실험 | 미지원 layer/shape의 NVFP4 경로 |
| 20 | CPU 배치·스레드·관측 부하 | P1 | 실험: affinity·worker·복원 | 없음 |

## 후보별 실험과 조건부 추후 개발

실험 준비 코드와 실행·분석을 모두 실험 체크리스트에 둔다. 지원 확인이 필요한 후보는 지원 경로만 측정하고, 막힌 경로는 이유와 함께 보류한다. 아래 추후 개발은 조건부 작업이며 구현 공백 확인 없이 착수하지 않는다. 실험 전에는 효과가 확인된 것으로 표시하지 않는다.

### 01. 실제 대화 prefix 안정화 — P1

근거: 합성 이력 재사용은 성공했지만 실제 에이전트 요청의 적중 유지 여부는 미측정이다. APC는 공유 prefix의 prefill을 줄이는 기능이다.[S1][S3]

- [ ] **실험 준비·지원 확인:** 고정 대화 trace 재생 코드와 system/tool schema/이력의 token ID 최초 불일치 위치, 서버 cached/computed tokens 계측을 추가한다. 실험 입력의 의미와 메시지 순서를 유지하며 불필요한 직렬화 변동만 제거한다.
- **추후 개발:** 현재 정의한 범위에는 없음. 실험용 코드 작성은 실험에 포함한다.
- [ ] **실험 실행·분석:** 같은 대화에서 원본/안정화와 cache off/on을 분리 비교한다. C1/C4에서 턴별 TTFT, 재계산 토큰, 끝까지 완료한 턴 수를 측정한다.
- **채택/중단:** 적중률과 TTFT가 함께 개선돼야 한다. 프롬프트 의미·도구 순서가 달라지면 순수 캐시 효과로 주장하지 않는다. 이미 동일한 prefix라면 종료한다.

### 02. 이전 답변의 상태 재사용 — P2

근거: 공개 후속 계획에 재계산 제거가 남아 있다. 공개 trace의 재계산 비율을 우리 값으로 사용하지 않는다. 01은 요청 토큰 안정화, 02는 엔진의 생성 결과 상태 보존이다.[S2]

- [ ] **실험 준비·지원 확인:** 이전 생성 토큰 중 실제 재계산 범위를 계측한다. 현재 KV·QSA/GDN state 재사용과 block 경계 checkpoint 지원을 확인한다. 최신 shared-prefix 기능의 모델 제한·고정 버전 지원도 확인한다.[S3]
- **추후 개발(미지원 확인 시):** 필요한 state/checkpoint 재사용이 미지원인 경우 엔진의 hybrid state 저장·복원 경로를 구현한다. 지원되는 재사용의 설정 비교는 실험으로 유지한다.
- [ ] **실험 실행·분석:** 01 이후 남은 재계산을 대상으로 다중 턴, 공유 prefix 분기, 취소, EOS, eviction, block 경계를 시험한다. TTFT·저장 상태 크기·복원 비용을 비교한다.
- **채택/중단:** 이미 재사용 중이거나 저장 비용이 이득보다 크면 중단한다. 상태 정확성 검증 전 성능 레시피로 채택하지 않는다.

### 03. 긴 prefill과 decode의 스케줄링 — P1

근거: 공개 혼합 부하에서 긴 신규 입력이 기존 응답을 지연시켰다. 일반 vLLM의 chunk 설정을 QSA/Mamba 경로에 그대로 대입하지 않는다.[S2][S4]

- [ ] **실험 준비·지원 확인:** 생성 중 다른 요청이 8K/32K/128K를 보내는 재생 코드와 지원되는 scheduler 옵션의 실험 프로필을 만든다. queue/admission/prefill 시간을 구분한다.
- **추후 개발(미지원 확인 시):** 원하는 스케줄링이 현재 QSA/Mamba 경로에서 미지원일 때만 scheduler 동작을 구현·포팅한다. 기존 옵션 비교와 계측은 실험이다.
- [ ] **실험 실행·분석:** 실제 허용되는 chunk/block 정렬을 확인하고 batched-token budget·prefill 간격을 한 요인씩 비교한다. C2/C4에서 기존 스트림 최대 정지 시간·p95 간격과 신규 요청 TTFT를 함께 측정한다.
- **채택/중단:** 한쪽 지연을 다른 쪽으로 옮긴 경우 tradeoff로 기록한다. 같은 입력·도착 간격에서 전체 완료시간도 함께 보고한다.

### 04. 요청 진입·동시 실행 수 제한 — P1

가설: 너무 많은 요청을 즉시 실행하면 긴 입력과 생성이 경쟁할 수 있다. 03은 엔진 안의 순서, 04는 들어오는 요청의 실행 허용 시점이다.

- [ ] **실험 준비·지원 확인:** 고정 도착률 부하 생성기와 외부 FIFO in-flight 제한 코드를 작성한다. 짧은 요청 우선 정책은 최대 대기 보장과 함께 별도 실험한다. 큐 대기는 클라이언트 지연에 포함한다.
- **추후 개발:** 현재 정의한 범위에는 없음. 실험용 코드 작성은 실험에 포함한다.
- [ ] **실험 실행·분석:** 동일 도착 trace에서 제한1/2/4를 비교하고, 부하를 단계적으로 늘린다. 완료 요청/s, p50/p95 응답시간, queue 시간, timeout·기아 여부를 기록한다.
- **채택/중단:** 대기 시간을 측정에서 빼서 개선으로 보이지 않게 한다. 무부하 C1 속도 개선으로 해석하지 않는다.

### 05. 동시성별 MTP1/2/3/4 비교 — P1

근거: 우리는 off/3/4를 비교했으며 1/2와 동시성별 반복 측정은 남았다. 기본 정책과 thinking-off에서 최적 K가 달랐다.[S1][S2]

- [ ] **실험 준비·지원 확인:** `aligned_profiles.py`와 집계기에 MTP1/2, 초안 위치별 수락률, accepted tokens/target step, draft/verify 시간을 추가한다.
- **추후 개발:** 현재 정의한 범위에는 없음. 실험용 코드 작성은 실험에 포함한다.
- [ ] **실험 실행·분석:** K별 별도 서버로 C1/C2/C4를 비교한다. 코드·한국어 대화·반복 문서를 분리하고 기본/thinking-off 결과를 합산하지 않는다.
- **채택/중단:** 수락률만으로 선정하지 않고 전체 tok/s와 지연으로 고른다. C2·C4도 독립 기동3회 재현한다. 결과는 06의 입력 자료다.

### 06. 비용 기반 동적 MTP 길이 — P2

근거: 고정 K의 최적점이 부하별로 달라질 수 있다. 현재 recipe에 동적 전환이 이미 지원된다고 가정하지 않는다.[S2][S6]

- [ ] **실험 준비·지원 확인:** 05의 draft/verify 비용과 수락률로 정책을 오프라인 비교한다. 현재 runner의 동적 K·graph/state 전환 지원 여부와 기존 upstream 구현을 확인한다. 미지원이면 동적 실행 비교를 보류하고 고정 K 측정을 유지한다.
- **추후 개발(미지원 확인 시):** 동적 전환 미지원이 확인되면 엔진의 K 선택·전환 빈도 제한·graph/state 호환 전환을 구현한다. 본체 검증을 생략하지 않는다.
- [ ] **실험 실행·분석:** 같은 trace에서 최선의 고정 K와 비교한다. 전환 오버헤드·추가 graph 메모리·수락률·tok/s를 기록한다. 시작은 K1–4로 제한한다.
- **채택/중단:** 고정 K 대비 이득이 없거나 state/graph 오류가 발생하면 중단한다. K5의 QSA ring 제약은 별도 지원 작업 없이 우회하지 않는다.

### 07. Prompt lookup 초안 — P3

근거: 공개 계획의 미완료 후보. 긴 복사·반복 구간에서 초안 모델 계산을 덜 쓸 수 있다는 가설이며 한국어 일반 대화의 이득은 미확정이다.[S2]

- [ ] **실험 준비·지원 확인:** 현재 Qwen/QSA runner의 lookup 단독 및 MTP 결합 지원을 따로 확인한다. 지원 경로의 replay·hit rate·CPU 비용 계측 코드를 준비한다.
- **추후 개발(미지원 확인 시):** 미지원인 QSA 초안 공급·거절 복원·sampling 검증 또는 MTP 결합 경로를 구현한다. 단독 지원 여부와 결합 지원 여부를 혼동하지 않는다.
- [ ] **실험 실행·분석:** 코드 수정·문서 재작성·비반복 대화에서 MTP3/lookup/결합을 비교한다. hit rate, 채택 길이, lookup CPU 비용, 전체 속도를 기록한다.
- **채택/중단:** 반복량이 적을 때의 손실까지 포함한다. 호환성 검증 실패 시 성능 시험 전에 보류한다.

### 08. NVFP4 draft head — P3

근거: 현재 draft head FP8은 이미 적용됐다. 추가 FP4는 별도 미검증 후보다.[S1][S2]

- [ ] **실험 준비·지원 확인:** 기존 도구로 초안 출력 계층만 calibration·변환하는 스크립트와 수치 microbench를 준비한다. 현재 draft runner의 NVFP4 head 지원을 확인하고 target head는 유지한다.
- **추후 개발(미지원 확인 시):** runner/kernel가 변환된 draft head를 실행하지 못하는 경우 NVFP4 실행 경로와 FP8 fallback을 구현한다. 변환·calibration 코드 자체는 실험이다.
- [ ] **실험 실행·분석:** 같은 vocabulary/K에서 FP8 대비 head 시간·draft 수락률·검증 횟수·최종 tok/s를 비교한다. 생성/거절 경계의 correctness도 확인한다.
- **채택/중단:** 빠른 draft가 낮은 수락률로 상쇄되면 제외한다. target 검증을 유지해도 부동소수점·배치 변화에 따른 문자열 차이는 별도 기록한다.

### 09. QSA MTP metadata 갱신 — P2

근거: 과거 고정 소스에서 단계 간 metadata 갱신 구현 공백을 확인했다. 최신 R8b 경로에 같은 공백이 남았는지는 먼저 확인해야 한다.[S6]

- [ ] **실험 준비·지원 확인:** 현재 caller의 metadata 갱신 지원, 재생성 횟수, CPU/GPU 비용을 추적하는 실험 코드를 작성한다. 과거 소스의 공백이 현재에도 남아 있는지 확인한다.
- **추후 개발(미지원 확인 시):** 갱신 구현이 없고 비용도 유의하면 persistent buffer·위치/slot/ring metadata의 capture-safe 갱신과 rollback을 구현한다.
- [ ] **실험 실행·분석:** eager/graph replay, K1–4, 긴 입력, ring 경계, 부분 수락, 요청 취소를 검증한 뒤 step 시간·host gap을 비교한다.
- **채택/중단:** 지원 bool만 강제로 켜지 않는다. 이미 갱신을 지원하거나 실제 GPU 임계 경로에 영향이 없으면 종료한다.

### 10. CuTe DSL GDN prefill — P2

근거: 공개 고정 문서는 기존 Triton/FLA와 다른 GDN backend를 후보로 남겼다. 문서의 kernel microbench 수치를 우리 전체 TTFT 개선으로 환산하지 않는다.[S5]

- [ ] **실험 준비·지원 확인:** 현재 이미지의 backend 옵션과 SM110·tensor shape 지원을 확인한다. 지원 버전의 격리 microbench와 기존 기준선을 준비하고 실제 선택 kernel을 로그로 검증한다. 버전이 다른 실험을 단일 kernel 효과로 해석하지 않는다.
- **추후 개발(미지원 확인 시):** 고정 vLLM에 backend가 없으면 포팅을 남기고, SM110 kernel 지원이 없으면 해당 backend/kernel 지원 작업으로 남긴다. 드라이버 미지원은 별도 재현으로 확인된 경우에만 기록한다.
- [ ] **실험 실행·분석:** 2K/8K/32K/128K 새 prefix에서 GDN 구간·전체 prefill·TTFT·workspace를 비교한다. 첫 JIT와 warmed 실행을 분리한다.
- **채택/중단:** 아키텍처 지원 guard를 속이지 않는다. backend 수치 검증·전체 TTFT 개선이 모두 필요하다.

### 11. Hyperconnection prefill 연산 결합 — P2

근거: HC FP8 변환은 이미 적용했지만 prefill의 주변 연산 결합은 별개 후보다.[S1][S2]

- [ ] **실험 준비·지원 확인:** 현재 trace의 중간 tensor 쓰기·읽기와 작은 kernel launch 비중을 측정한다. 기존 compiler/backend에 지원되는 fusion 경로가 있으면 옵션 비교 하네스로 검증한다.
- **추후 개발(미지원 확인 시):** 필요한 fusion이 미구현이고 trace에서 이득 근거가 있으면 새 fused kernel을 구현한다. 기존 정밀도·기준 구현을 유지한다.
- [ ] **실험 실행·분석:** 입력 길이별 tensor 오차·NaN/Inf·workspace와 HC 구간 시간, 전체 TTFT를 비교한다. decode 회귀도 확인한다.
- **채택/중단:** 이론적인 launch 감소보다 실제 end-to-end 개선을 요구한다. 정밀도 변경과 fusion 효과를 한 실험에 섞지 않는다.

### 12. 배치 크기별 GEMM tactic — P1

근거: 현재 C3 tactic256:8은 고정이다. 공개 문서에도 M=1–16의 배치별 선택이 후속 후보로 남아 있다.[S1][S2]

- [ ] **실험 준비·지원 확인:** 실제 side-layer shape·dtype·stride를 추출하는 microbench와 tactic 선택표를 만든다. 지원 커널을 고정 선택하는 실험용 override·설정 노출도 실험 코드에 포함한다.
- **추후 개발(미지원 확인 시):** 필요 shape의 kernel 또는 자동 shape별 dispatch가 미지원이면 해당 실행 경로를 구현한다. 지원 tactic의 microbench·선택표 작성은 실험이다.
- [ ] **실험 실행·분석:** 실제 graph가 사용하는 M별로 측정하고 C1/C2/C4 end-to-end에서 재확인한다. K는 고정하고 compile/autotune 시간은 steady-state와 분리한다.
- **채택/중단:** microbench만 빠르고 전체 요청이 빨라지지 않으면 채택하지 않는다. 기존 tactic 고정 효과를 새 성과로 세지 않는다.

### 13. 동시 요청용 MoE tile 선택 — P2

근거: 공개 단일 시퀀스의 tile 튜닝은 효과가 작았다. 여러 요청이 합쳐진 더 큰 M에서만 재검토할 이유가 있다.[S2]

- [ ] **실험 준비·지원 확인:** routed-expert token 분포를 수집하고 지원 tile별 microbench·고정 선택 실험 코드를 작성한다. 12의 dense GEMM과 별도로 변경한다.
- **추후 개발(미지원 확인 시):** 필요 tile/kernel 또는 자동 shape별 dispatch가 없을 때만 구현을 남긴다. 이미 지원하는 tile의 비교는 실험이다.
- [ ] **실험 실행·분석:** C2/C4의 실측 shape에서 n128/n256 등 지원 후보를 비교한다. MoE 시간, expert별 불균형, workspace, 전체 처리량을 측정한다.
- **채택/중단:** 단일 요청의 무효 실험을 그대로 반복하지 않는다. 큰 M이 드물거나 기존 tile이 이미 최적이면 종료한다.

### 14. 동시 요청용 PLE CLOCK 용량 — P1

근거: 공개 단일 대화는 0.5GiB에서 포화됐지만 서로 다른 대화가 섞이면 working set이 달라질 수 있다.[S2]

- [ ] **실험 준비·지원 확인:** 캐시 hit/miss·eviction·NVMe bytes·GPU가 실제로 기다린 시간을 같은 구간으로 수집하고 0.5/1/2GiB 실험 프로필을 추가한다.
- **추후 개발:** 현재 정의한 범위에는 없음. 실험용 코드 작성은 실험에 포함한다.
- [ ] **실험 실행·분석:** 서로 다른 C4 대화에서 캐시 초기 상태를 맞춰 비교한다. KV8GiB는 고정하고 총 MemAvailable·page cache 압박을 기록한다.
- **채택/중단:** hit rate 증가뿐 아니라 GPU 대기/응답시간 감소가 필요하다. eviction이 없고 성능이 같으면 작은 캐시를 유지한다.

### 15. PLE 파일 행 배치 개선 — P2

근거: 공개 `tools/ple_repack.py`의 one-page-per-row 형식은 고정 문서에서 미측정이다.[S5]

- [ ] **실험 준비·지원 확인:** 기존 repack 도구를 검토해 원본을 보존한 실험 파일을 만들고 row ID→offset mapping, 값/해시, padding·디스크 증가량을 검증한다. 기존 로더의 파일 형식 지원을 확인하고 오프라인 I/O 하네스를 준비한다.
- **추후 개발(미지원 확인 시):** repacked 형식을 읽는 경로가 없으면 offset 해석·읽기 로더를 구현한다. 기존 도구 실행과 오프라인 I/O 비교는 먼저 실험할 수 있다.
- [ ] **실험 실행·분석:** 동일 row 요청 trace에서 기존/repacked 파일의 읽은 bytes, page faults, p95 lookup·전체 step 시간을 비교한다. cold/warm 파일 캐시를 구분한다.
- **채택/중단:** 파일 크기 증가와 page cache 압박을 포함해 판단한다. 전역 cache drop으로 운영 서비스를 교란하지 않고 캐시 조건을 명시한다.

### 16. PLE 읽기 방식·worker 조정 — P2

근거: 현재 CLOCK 경로에는 mmap gather와 RWF_NOWAIT 등 분기가 있다. 공개 PLE early-fetch의 실패와는 다른 I/O 경로 탐색이다.[S5]

- [ ] **실험 준비·지원 확인:** 현재 read 경로·fallback·worker별 처리량 계측과 지원 read/gather 임계값·worker 수 비교 코드를 작성한다. OS/API 지원 확인용 작은 재현도 실험에 포함한다.
- **추후 개발(미지원 확인 시):** 필요한 direct-I/O 등 backend가 없으면 alignment·buffer 수명·fallback을 포함해 구현한다. 필수 API가 Jetson 드라이버에서 막히는지, 엔진에서 단지 사용하지 않는지 구분한다.
- [ ] **실험 실행·분석:** 파일 배치는 고정한 채 miss 규모와 worker 수를 한 요인씩 변경한다. syscall·실제 NVMe I/O·복사·CPU 점유·GPU idle을 함께 측정한다.
- **채택/중단:** host wait가 감소해도 GPU가 원래 기다리지 않았다면 성과로 세지 않는다. 공유 DRAM 경쟁으로 전체 step이 느려지면 폐기한다.

### 17. KV 풀과 동시성의 용량 배분 — P1

가설: 긴 이력이 여러 개 상주할 때 KV 여유가 eviction/preemption·재계산을 줄일 수 있다. 단일 짧은 요청의 decode 가속 가설은 아니다.

- [ ] **실험 준비·지원 확인:** 명시적 KV bytes와 context/slots 조합의 실험 프로필을 만들고 eviction·preemption·recompute·대기 시간을 계측한다. 늘릴 풀의 크기는 프로필별 메모리 추정 후 확정한다.
- **추후 개발:** 현재 정의한 범위에는 없음. 실험용 코드 작성은 실험에 포함한다.
- [ ] **실험 실행·분석:** KV8GiB 기준과 여유가 확인된 다음 용량을 긴 C2/C4 이력에서 비교한다. OOM 가드는 유지하고 PLE 캐시는 고정한다.
- **채택/중단:** 현재 8GiB에서 preemption이 없다면 증설 우선순위를 낮춘다. `gpu-memory-utilization`만 올려 고정 풀을 바꿨다고 하지 않는다. 로그의 context 의존 capacity를 물리 토큰 슬롯 수로 단정하지 않는다.[S1]

### 18. FP8 KV cache — P3

근거: 양자화 KV는 용량 절약 후보지만 QSA/GDN 혼합 구조 전체가 같은 비율로 줄어드는 것은 아니다. 지원과 scale 검증이 필요하다.[S7]

- [ ] **실험 준비·지원 확인:** 고정 backend의 FP8 지원, 적용 cache group, calibration scale 로딩을 확인하는 작은 재현·검증 코드를 작성한다. Mamba state dtype 변경은 분리한다.
- **추후 개발(미지원 확인 시):** 해당 모델의 cache group/backend에 FP8 경로가 없으면 포팅·구현을 남긴다. 정밀도 검증이 필요하다는 이유만으로 개발로 분류하지 않는다.
- [ ] **실험 실행·분석:** 먼저 작은 입력에서 수치·복원 정확성을 검증한다. 이후 같은 토큰 부하의 실제 메모리와 같은 메모리 예산의 최대 부하를 별도 측정한다. 긴 입력의 출력 변화도 보존한다.
- **채택/중단:** HumanEval을 지금 실행하는 대신 정밀도 검증 단계로 보류한다. 성능만으로 기본값에 승격하지 않는다. 고정8GiB 풀에서는 프로세스 메모리가 저절로 절반이 되지 않는다.

### 19. Side layer 선택적 NVFP4 — P3

근거: dense side weights의 전송량을 줄이는 후보지만 원래 checkpoint와 다른 실행 정밀도가 된다. 공개 문서의 추정 이득을 실측값으로 쓰지 않는다.[S5]

- [ ] **실험 준비·지원 확인:** 기존 calibration·변환 도구로 소수 계층부터 검증하는 실험 코드를 작성한다. 민감한 indexer를 분리하고 kernel의 layer/shape 지원을 확인한다. 원본 tensor와 변환 manifest를 보존한다.
- **추후 개발(미지원 확인 시):** 해당 layer/shape에서 NVFP4 실행 경로가 없으면 엔진·kernel 지원을 구현한다. 지원 경로의 calibration·변환·품질 비교는 실험이다.
- [ ] **실험 실행·분석:** 계층별 오차·logit 변화·메모리·decode 시간을 단계적으로 비교하고 효과가 확인된 뒤 품질 검증을 계획한다.
- **채택/중단:** 지금은 성능 우선 백로그의 후순위다. 출력 품질 검증 전 기본 레시피에 넣지 않으며 같은 정밀도 성능 개선으로 보고하지 않는다.

### 20. CPU 배치·스레드·관측 부하 — P1

근거: CPU 최소 클럭 상향은 이미 약1–2% 이득을 측정했다. 여기서는 affinity·worker 경쟁·관측 도구 부하를 별도로 확인한다.[S1][S2]

- [ ] **실험 준비·지원 확인:** CPU topology·cpuset·스레드 수 기록과 affinity/worker 설정·원복 스크립트를 추가한다. 계측 자체의 비용을 확인할 최소 관측 모드도 실험 코드로 둔다.
- **추후 개발:** 현재 정의한 범위에는 없음. 실험용 코드 작성은 실험에 포함한다.
- [ ] **실험 실행·분석:** 클럭은 기존 정책으로 고정하고 affinity, worker 수, 불필요한 GPU 모니터 유무를 각각 A/B/A 비교한다. host gap·context switch·GPU/EMC 클럭·온도·전력과 tok/s를 기록한다.
- **채택/중단:** 단일 요인 반복에서 개선이 재현돼야 한다. 공개 모니터 부하 수치를 우리 환경의 원인으로 단정하지 않는다. 메모리 가드는 끄지 않는다.

## 공통 실험 계약과 판정

1. **지원 확인 → 짧은 탐색 → 반복 검증** 순서다. 미지원 경로는 추후 개발로 남기며, 그 구현을 실험 진행의 필수 선행 작업으로 만들지 않는다. 모든 20개를 전체 조합으로 실행하지 않는다. 후보마다 baseline/candidate의 정확한 변경점과 목표 지표를 실행 전에 고정한다.
2. 일반 생성은 P512/O256·C1/C2/C4와 고정 자연어/코드 trace를 사용한다. 긴 입력은 2K/8K/32K/128K를 별도 프로필로 측정한다. context 밖 입력은 보내지 않는다. 입력·샘플링·출력 상한·도착 간격·cache 상태·thinking 정책을 보존한다.
3. 채택 후보는 각 설정 독립 기동3회로 검증하고 가능한 경우 A/B/A 또는 교차 순서로 drift를 확인한다. 고정 길이는 기동마다 warmup2+측정6을 최소로 사용한다. p95 판정은 시나리오별 충분한 요청 수(최소100개)를 확보하고 표본 수를 표시한다. 부족하면 탐색값으로만 표시한다.
4. **공통 지표:** 첫 생성/첫 본문 TTFT, 요청 완료시간, 고정 길이 tok/s, C별 합산 tok/s, 스트림 최대 정지 시간, GPU step ms, accepted tokens/step, cached/computed tokens, 최소 MemAvailable, OOM/가드/오류, 출력 종료 사유·해시. stream chunk 간격을 정확한 토큰 ITL로 부르지 않는다.
5. **초기 채택 기준(제안):** 목표 처리량 +5% 또는 목표 p95 지연 −10%가 반복에서 재현되고 변동 폭보다 커야 한다. 목표 외 핵심 지표가 5% 이상 악화되면 tradeoff로 분리한다. 작은 이득은 폐기 확정 대신 보류한다. 이는 예상 효과가 아닌 운영상 선별 기준이다.
6. 정밀도·입력 의미를 유지하려는 변경도 배치와 부동소수점 순서로 출력이 달라질 수 있다. state/rollback·tensor 오차·NaN/Inf 검증과 출력 해시를 남긴다. 정밀도 변경 후보18/19는 별도 품질 검증 전 성능만으로 채택하지 않는다. HumanEval·비전 시험은 이 단계에서 시작하지 않는다.
7. 호스트 가용 메모리8GiB 가드, 소유 프로세스 정리, 메모리 반환, CPU 정책 및 기존 Qwen/Comfy 서비스 복원을 유지한다. 통합 메모리에서 CPU offload가 별도 RAM을 만들어 주지 않는다. GPU 실험은 순차 실행하고 관련 없는 부하는 통제한다.
8. 후보마다 `runs/thor-optimization-<date>/<ID>/`에 manifest, baseline/candidate 설정·SHA, raw 요청/응답·서버 로그, 계측, 요약, 실패 이유, 복원 기록을 남긴다. 개별 후보의 향후 경로이며, 11월19일 1차 묶음 실험의 실제 원자료는 `runs/thor-exploration-20261119/`에 있다.

## 권장 진행 순서

- **공통 준비:** 기존 `aligned_bench.py`, `aligned_suite.py`, `aligned_profiles.py`, `aligned_runtime.py`, `aligned_campaign.py`를 재사용한다. 혼합 부하 replay·구간별 계측을 보강하고 현재 환경에서 기준선을 재확인한다. 새 엔진을 먼저 만들지 않는다.
- **첫 실험 묶음:** 01 → 03 → 05. 캐시 손실, 생성 중 멈춤, 초안 비용을 각각 분리한다. 04/20은 같은 trace로 이어서 확인한다.
- **관측에 따른 P1 후속:** PLE miss/eviction이 있으면14, KV preemption이 있으면17, dense GEMM 비중이 크면12를 진행한다.
- **P2 실험:** 02/06/09/10은 지원·병목부터 확인하고, 11/13/15/16은 기존 경로의 계측·microbench·I/O 비교를 먼저 진행한다. 필요한 동작이 미지원이면 해당 구현만 추후 개발로 분리하고 지원되는 다른 실험을 계속한다.
- **P3:** 07/08은 지원 검증을 먼저 수행한다. 18/19는 정밀도 검증 단계에 남긴다. 변경을 결합하기 전 각 변경을 따로 확인하고 결합 효과도 재측정한다.

## 이번 20개에 그대로 넣지 않은 것

- PLE early-fetch 단순 활성화: 공개 C1/C4에서 오히려 악화됐다. 16은 읽기 경로 측정이며 early-fetch 재시도와 다르다.[S2]
- 단일 요청 MoE tile·target FULL graph·screened-head 적용 범위 확대: 공개 기록상 이득이 작거나 이미 대부분 적용된다. 13은 큰 배치라는 조건이 있을 때만 진행한다.[S2]
- CPU 최소 클럭만 상향, MTP3/4 단순 재실행, prefix cache 켜기: 이미 수행했다. 후속 후보는 다른 동시성·실제 trace·별도 병목을 다룬다.[S1]
- PLE 전체 상주, 두 서버로 prefill/decode를 나눠 같은 Thor에서 실행: 현재 메모리와 공유 대역폭에서 우선 진행할 근거가 부족하다.
- SGLang 재도전·전체 엔진 업그레이드: 이번 동일 모델 기준선에서 SGLang은 메모리 가드로 중단됐다. 단순 버전 변경을 단일 최적화 효과로 세지 않는다. 지원되는 버전의 비교는 실험으로 기록하고, 필요한 upstream 포팅은 09/10 등의 추후 개발로 남긴다.

## 근거와 재사용할 자료

- **S1:** [우리 동일 모델 실측](THOR-ALIGNED-BENCHMARK-RESULTS.md), [기존 측정 계약](THOR-ALIGNED-BENCHMARK-PLAN.md).
- **S2:** [NemoClaw-Thor 고정 커밋의 speed plan](https://github.com/pastoriomarco/NemoClaw-Thor/blob/a3b90206d48b566d868dc7d36a2d2cf95d038e5c/serving/docs/FLASH-NEXT-SPEED-PLAN.md). 공개 성공·실패·미실행 기록이며 우리의 실측으로 대체하지 않는다.
- **S3:** [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/). 2026-11-19 조회. hybrid state의 경계·모델 제약을 포함하며 최신 기능의 0.33 지원은 별도 확인한다.
- **S4:** [vLLM Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/). 2026-11-19 조회. 일반 scheduler 지침과 현재 QSA 경로를 구분한다.
- **S5:** [NemoClaw-Thor 고정 커밋의 레시피·upstream 후보](https://github.com/pastoriomarco/NemoClaw-Thor/blob/a3b90206d48b566d868dc7d36a2d2cf95d038e5c/serving/docs/QWEN38-FLASH-NEXT-FP4-LOCAL-THOR.md). 당시 지원 상태이며 최신 upstream 상태를 보장하지 않는다.
- **S6:** [기존 구현 공백·선행연구 조사](INFERENCE-RESEARCH-GAPS.md). 과거 이미지에서의 QSA metadata 공백과 speculative API 조건을 현재 이미지에서 재확인한다.
- **S7:** [vLLM Quantized KV Cache](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/). 2026-11-19 조회. calibration·backend 제약을 포함한다.

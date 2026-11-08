# Round6 — 동일 본체의 off·MTP·DFlash2 비교

2026-11-08 KST. 사용자가 비교 실험 실행을 승인했다. **Qwen 계열을 완료하고 자원을 반환한 뒤 GLM 계열을 시작한다.** GPU는 한 번에 한 모델 서버만 사용한다. 이 문서는 실행 전 계획이며, 후보의 성공이나 속도 향상을 뜻하지 않는다.

## 목적과 판단 기준

같은 양자화 본체·엔진에서 초안 방식만 바꾸어 실제 이득이 있는지 확인한다. Qwen은 기존 IQ3_XXS 본체, GLM은 기존 IQ1_S 본체를 유지한다. DFlash2 초안의 Q4/Q8 변경은 본체 양자화 변경과 구분한다. 기존 Nemo 기록은 참고 기준이며 이번 동일 엔진 비교의 동시 대조군으로 합치지 않는다.

주지표는 기존 P512/O256/C1의 **요청별 e2e tok/s 중앙값을 서버별로 구한 뒤, 세 새 서버의 중앙값**이다. TTFT, wall aggregate, 요청 지연 범위, 실제 출력 수, draft 제안·수락과 서버 메모리를 함께 보고한다. 주지표가 앞서도 모든 지표가 우세하다고 표현하지 않는다. 40 tok/s는 기존 목표이며 통과를 보장하는 기준이 아니다.

속도 결과와 품질 결과는 별도다. 최종 후보는 기존 품질 12문항과 코딩 에이전트 3과제를 동일하게 평가한다. 12문항의 기존 `holdout` 4개도 이미 사용된 회귀 자료이며 새로운 비공개 평가로 주장하지 않는다. 코딩 3/3은 작은 로컬 과제의 결과이고 일반 코딩 능력 순위가 아니다.

## 구조와 보존

- 기존 Round5 하네스, [replay](../thorbench/replay.py), [측정 client](../thorbench/client.py), 코딩 평가기를 재사용한다. Round3–5 결과·fixture·원본 소스·완료 영수증을 수정하지 않는다.
- Round6의 설정·출력·얇은 wrapper는 새로운 Round6 경로에 둔다. 원본과 새 파일 SHA, 실제 launch argv, image ID, 본체·draft revision/파일 SHA, tokenizer/template 식별자를 기록한다. 재개는 같은 fingerprint에만 허용한다.
- Root의 wrapper는 `spec_method: dflash`일 때만 생성된 `--spec-type draft-mtp`를 DFlash 방식으로 바꾼다. 기존 `case.mtp` 필드는 이 wrapper에서 **draft 개수**로 재사용하므로, 결과에는 `spec_method`와 실제 argv를 함께 적어 DFlash를 MTP로 오인하지 않게 한다.
- 방식·draft 체크포인트별로 별도 config를 쓴다. 그 config의 `artifacts.mtp`는 실제로 사용할 draft 파일이다. DFlash도 `case.mtp > 0`이므로 기존 preflight가 target+draft 파일 크기를 함께 검사한다. 파일 크기 검사는 KV·feature buffer·graph까지 포함한 실제 메모리 보장이 아니다.
- Qwen 첫 경로는 기존 `ggml-org/llama.cpp@13ec8f614cfef964fe97bbf872bc436dbc484a1f` 이미지다. GLM에 feature capture 패치나 다른 엔진이 필요하면 별도 고정 image/source를 만든 뒤 **그 엔진에서 off·MTP·DFlash를 모두 다시 측정**한다. 다른 엔진의 R5 수치를 새 DFlash와 묶어 초안 방식만의 개선 배수로 계산하지 않는다.
- 다운로드·빌드·CPU 검증은 측정 준비 단계다. 다운로드, 빌드, 다른 GPU 작업을 성능 측정과 겹치지 않는다. 모델 다운로드와 실행은 root만 수행한다.

## 제한된 후보 행렬

| 계열 | A: 초안 없음 | B: 기존 MTP | C: 첫 DFlash | D: 정밀도 비교 |
|---|---|---|---|---|
| Qwen IQ3_XXS | off | Q8_0 MTP, n1 | 정확한 Flash-Next DFlash2 Q4_K_M, n3 | 같은 DFlash2 Q8_0, n3 |
| GLM IQ1_S | off | Q4_0 MTP, n4 | 정확한 GLM-5.3-Flash용 DFlash2, 사용 가능한 Q4 계열 n3 | 같은 draft의 Q8 계열 n3 |

GLM의 Q4/Q8 GGUF 게시 여부·loader 지원·라이선스는 준비 단계에서 실제 확인한다. 없는 자산을 있다고 가정하거나 27B용 draft를 대체하지 않는다. 대응 draft/feature capture가 성립하지 않으면 해당 조합을 `unavailable`로 남기고 가능한 동일 엔진 대조를 기록한다.

1. 원칙적으로 A→B→C→D 순서로 각 fresh server 1회 선별한다. 모든 설정에서 같은 본체, KV f16, GPU 배치, threads14, ubatch512, CPU 정책, 요청 조건을 유지한다. `fit off`와 실제 load mode도 고정한다. Qwen과 GLM의 load mode가 서로 같다는 가정은 하지 않는다.
2. n3에 초안 길이와 관련된 실행·메모리 제한이 확인되면 같은 draft에서 n2→n1을 별도 case로 최대 두 개만 시도한다. 호환되지 않는 architecture/tokenizer/feature shape 같은 원인은 n만 낮춰 반복하지 않는다. n3가 정상이나 느리면 수락·verify 비용을 보고 **한 개**의 더 짧은 n을 우선 비교한다. Q4/Q8 × n1/2/3 전수 탐색은 하지 않는다.
3. 유효한 첫 선별 뒤 A·B·최선 DFlash X를 각각 **총 3 fresh server**로 확인한다. 첫 screen이 조건을 충족하면 첫 반복으로 센다. 추가 순서는 B→X→A, X→A→B로 배치한다. 첫 실행 순서와 실제 시간순 순서를 원문에 남긴다. DFlash가 없으면 A/B를 균형 교대한다.
4. 처음부터 조건을 바꾼 실패 실행, tokenizer/정책이 다른 실행, 중단된 실행은 확인 반복 수에 포함하지 않는다. 실패를 0 tok/s로 바꾸거나 성공 사례만 남기지 않는다.
5. 최종 A·B·X에만 품질·업무 6문항과 코딩 3과제를 수행한다. 같은 계열 안의 비교를 먼저 해석하고 Qwen/GLM의 처리시간은 모델·출력·도구 경로 차이를 함께 설명한다.

첫 4개와 예외 최대 2개를 선별하고, 최종 3개에 확인 2회를 추가하면 최대 12개 screen 상태다. 품질·업무와 코딩의 별도 서버는 최종 후보당 각각 1회다. **실제 Round6 config는 stage별 `max_runs: 1`로 고정하여 물리 실행을 한 번만 허용한다.** 기존 runner 내부의 일반적인 최대 3회 재시도 기능과 구분한다. 실패 뒤 기존 recovery/정리 절차는 수행하지만 같은 stage의 두 번째 모델 실행은 시도 예산에 막힌다. 재시도는 원인을 진단한 후 별도 출력 경로에서 명시적으로 실행하며 모든 물리 attempt와 시간을 가족별 예산에 합산한다. 실제 시도 수와 미실행 항목을 최종 보고한다.

## 측정 계약

### 고정 길이 screen

P512/O256/C1, context1024, seed20261104, temperature0, ignore EOS, cache_prompt false, fresh connection, warmup2+측정6을 유지한다. warmup·protocol smoke·시작 시간은 측정6의 분모에 포함하지 않고 따로 기록한다. 실제 prompt512/output256와 cache_n을 검증한다. GPU 클록·메모리/온도, 시작/종료·release는 각 서버의 원문과 함께 남긴다.

SSE의 content chunk 간격으로 구한 decode 추정은 토큰별 timestamp가 아니다. e2e는 요청부터 응답 종료까지이며 TTFT를 포함한다. 서버가 제공하지 않는 verify step 수나 단계별 비용을 accepted token 수에서 역산하지 않는다. 수락률만으로 더 빠른 후보를 선택하지 않는다.

### 품질 12 + code/extract/story 6

별도 context4096/C1 서버에서 frozen `replay.replay(cases=QUALITY_CASES)` 후 새 corpus6을 실행한다. 실제 구현은 root가 기존 `runner.execute`/adapter의 lifecycle에 별도 measure callback을 연결한다. 두 결과 JSON과 corpus SHA를 분리한다. 기존 chat32의 sgbench default10/off10을 암묵적으로 추가하지 않는다.

원래 sgbench는 seed를 지정하지 않으며 자체 warmup은 0이다. 새 corpus6은 replay의 **temperature0·seed20261104·thinking false·natural EOS·fresh connection**을 쓴다. 품질12→corpus6의 순서는 모든 후보에서 같고 corpus 전용 추가 warmup은 0으로 기록한다. 이 결과를 과거 sgbench와 같은 프로토콜로 합치지 않는다.

최소 corpus는 영어/한국어를 각 작업에 한 개씩 둔다. 아래 내용을 literal fixture로 고정한 후 hash를 남기며 후보별 prompt를 고치지 않는다.

| ID | 작업·고정 요청 | 출력 상한 | 판정 범위 |
|---|---|---:|---|
| W-C1 | 영어: Python `LRUCache(capacity)`를 `collections.OrderedDict`로 구현. 양의 정수 capacity만 허용하고 bool은 거부. `get(key, default=None)`는 최근 사용을 갱신, `put(key, value)`는 기존 값을 갱신하고 초과 시 가장 오래 사용하지 않은 항목 제거. 클래스 코드만 출력. | 512 | observe; 실제 코드 실행 점수로 세지 않음 |
| W-C2 | 한국어: `merge_intervals(intervals)` 구현. 닫힌 정수 구간을 정렬하고 겹치거나 경계가 같은 구간 병합. 빈 입력 허용, start>end는 ValueError, 원본 입력 수정 금지. 함수와 필요한 import만 출력. | 512 | observe; 코딩3의 테스트 결과와 분리 |
| W-E1 | 영어: `[A] task=alpha owner=Mina status=ready; [B] task=beta owner=Joon status=blocked; [C] task=gamma owner=Ari status=ready; [D] task=delta owner=Sol status=done`에서 ready의 task만 알파벳 순서 JSON 객체로 출력. 키는 ready 하나. | 256 | JSON `{"ready":["alpha","gamma"]}` |
| W-E2 | 한국어: `[A] 09:00 서비스 aurora 버전1 담당 지수; [B] 10:00 서비스 aurora 버전2 담당 도윤; [C] 11:00 서비스 bora 버전7 담당 민수; [D] 08:30 서비스 aurora 버전0 담당 서진`에서 aurora의 최신 기록만 version·owner·source JSON으로 출력. version은 정수. | 256 | JSON `{"version":2,"owner":"도윤","source":"B"}` |
| W-S1 | 영어: 비 오는 밤 정전된 도서관에서 사서와 수리기사가 책 속 편지를 발견하는 완결된 짧은 이야기. 8문장, 제목·설명 없이 본문만. | 512 | observe; 수동으로 완결/요청 준수 관찰 |
| W-S2 | 한국어: 작은 섬의 관측소에서 연구원과 우편배달부가 잘못 배달된 지도를 돌려주는 완결된 짧은 이야기. 8문장, 제목·설명 없이 본문만. | 512 | observe; 수동으로 완결/요청 준수 관찰 |

`observe` 판정은 정상 종료나 thinking-off 준수를 자동 통과시키지 않는다. replay의 이 분기는 length/reasoning도 관찰로 남기므로 새 요약에서 stop/length, reasoning 필드, 본문 부재와 오류를 별도로 집계한다. 자연 출력의 token 수가 다르면 tok/s와 요청 완료시간을 함께 제시한다. 두 extraction의 정답과 4개 비채점 관찰을 합쳐 6/6 정확도라고 보고하지 않는다.

### 코딩 에이전트

별도 fresh context16384/C1 서버에서 기존 stats-bugfix, korean-slug-feature, cart-multifile **동일 3과제와 fixture SHA**를 사용한다. 최대 8 turns, turn당 2048 output, 과제당 reported completion8192·600초, 요청120초, native read/write/run_tests와 기존 CPU sandbox 제한을 유지한다. 출력·대화·도구 결과·재시도·종료 원인·최종 source SHA·public/hidden 결과를 보존한다.

Qwen은 기존 성공한 reasoning-off 정책을, GLM은 기존 성공한 `--reasoning off --reasoning-budget 0` 정책을 **해당 계열의 모든 후보에 동일하게** 적용한다. 정책 실패·본문 부재·truncation·도구 프로토콜 실패·테스트 실패를 구분한다. 16K가 안 들어가면 그 결과를 남기며 한 후보만 context를 낮춰 같은 비교로 간주하지 않는다. OpenCode의 text-only 연결 확인과 이 native-tool 코딩 점수는 별개다.

## 출력 차이와 정확성 해석

고정 본체에서 draft 양자화는 제안·수락과 실행 비용을 바꾸는 변수다. 대상 가중치를 바꾸는 실험으로 해석하지 않는다. 다만 spec 방식에 따라 target의 batch shape·연산 순서·수치 경로가 달라질 수 있으므로 greedy 출력 동일성을 당연시하지 않는다.

- 먼저 같은 off 설정의 반복 간 output digest/길이 변화를 확인한다. 이어 동일 입력의 off↔MTP↔DFlash 전체 본문, stop 상태, reasoning, usage, digest를 대조한다. 가능한 경우 최초로 달라진 위치와 공통 prefix를 기록한다.
- 현재 frozen synthetic client는 전체 본문 대신 512자 sample+SHA, 입력 token 배열 대신 재생성 규칙만 저장한다. 따라서 screen SHA만으로 token 단위 lossless를 입증하지 않는다. 새 chat corpus는 replay가 전체 본문·request fixture를 저장하므로 그 범위에서 직접 비교할 수 있다. tokenizer ID 동일성/전체 token 비교를 추가하면 별도 Round6 증거로 기록한다.
- 출력이 다르다는 사실만으로 의미 오류나 draft 양자화 때문이라고 단정하지 않는다. 반대로 품질12·코딩3 통과만으로 수치적 동일성이나 분포 보존을 입증하지 않는다. 호환성·형식/정책·의미 회귀·출력 동일성을 각각 보고한다.
- 후보 승격은 실제 실행·release, 정확한 target 연결, 코딩과 회귀 결과를 함께 본다. 퇴행이 있으면 속도 최대 후보와 품질 우선 후보를 나누고 관측된 손실을 숨기지 않는다. 세 서버와 고정 소표본으로 일반적인 p95/통계적 우월성을 주장하지 않는다.

## 예산·중단·완료 산출물

계열별 실행 예산은 **첫 모델 시작부터 공통 2시간**이다. 준비/다운로드는 별도이며 stage별로 2시간을 다시 부여하지 않는다. Root의 외부 실행 순서 관리가 remaining time을 확인한다. 새 서버의 예상 시작·측정·정리 시간을 감당할 여유가 없으면 새 실행을 시작하지 않는다. 종료 때 필요한 cleanup/release 검증은 마친다.

예산은 대략 선별35분·확인35분·품질/코딩40분·정리10분으로 배분하되 실제 측정 시간에 따라 조정한다. 시간이 부족하면 n/정밀도 추가 탐색부터 줄이고, 완료하지 못한 확인·평가는 `not_run_budget`으로 남긴다. 3회 확인이 끝나지 않은 후보를 확정 우승으로 쓰지 않는다.

기존 reserve6GiB, live available4GiB, release tolerance3GiB와 디스크 여유 gate를 유지한다. 모델 반환·정책 복원·GPU 상태가 불명확하면 다음 모델을 시작하지 않는다. CPU 정책 변경이나 다른 서비스 종료를 최적화 변수로 추가하지 않는다. Qwen 종료 영수증을 남긴 뒤 GLM을 시작한다.

작업 순서:

1. Root: 정확한 draft revision·라이선스·파일·SHA, binary help·feature capture·자원 여유 확인. 신규 wrapper/driver는 필요한 CPU 검증과 독립 검토 후 사용.
2. Root: Qwen A/B/C/D와 제한된 fallback 선별, 최종 후보 fresh-server 확인, 품질12+corpus6, coding3, 반환 확인.
3. Root: GLM 지원 경로 확정 후 같은 엔진의 대조군부터 동일 절차 수행.
4. Reviewer: 실제 argv·모델/fixture identity, 입력/출력/오류·재시도, latency와 품질 분모, release·정책 복원, 완료/미실행 목록을 원문에서 재집계.
5. Root: Round6 결과·최종 가이드·설정 JSON·선택 이유·코딩 에이전트 연동 명령·실패와 제한을 남긴다. R5 결과를 갱신하는 대신 새 비교표에서 연결한다.

관련 조사: [디코딩 후보](DECODING-METHODS-REVIEW.md), [Round5 결과](ROUND5-RESULTS.md), [기존 최종 가이드](ROUND5-FINAL-GUIDE.md).

## GLM 첫 실행 이후의 제한된 계획 변경

GLM Q4 DFlash n3의 측정6개에서 초안1255개 중1110개가 수락됐다. Qwen과 달리 높은 수락률을 보였으므로 선택적 짧은 n 탐색 대신 **같은 draft 정밀도의 n5 한 개**를 비교한다. Q4/Q8 n3 중 최초 E2E 중앙값이 높은 정밀도를 사용하며, n3/n5 중 높은 후보를 새 서버3회 확인에 올린다. 추가 후보를 시작하기 전에 결정 기록을 남겼다.

n5의 추가 계산비용 때문에 느려질 수도 있다. 수락률로 승자를 결정하지 않으며 실제 E2E와 이후 품질·코딩 결과를 확인한다. n1/2/4/6/7을 추가 탐색하지 않고 원래 GLM 공통2시간 예산과 자원 기준을 유지한다. 이 변경과 최초 선별 실행을 포함한 확인 방식은 적응적 선택의 한계로 결과에 공개한다.

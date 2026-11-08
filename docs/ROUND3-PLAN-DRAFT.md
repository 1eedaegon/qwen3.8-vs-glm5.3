# Round3 공동 최적화 초안 — 2026-11-07

**이 문서는 초기 상세 설계 보조이며 실행의 최종 기준은 [ROUND3-PLAN.md](ROUND3-PLAN.md)다.** 초기의 Triton 우선순위는 대체됐다: 현재 이미지의 CUTLASS 지원 predicate가 true이고 동일 이미지 실패 근거가 없어, 수치 probe를 통과하면 block-only CUTLASS 후보를 우선 검증한다. predicate만으로 GEMM 성공을 주장하지 않는다. 아래 초기 후보·예산 표는 그 결정에 앞선 설계 근거로 보존한다. C4 graph 20은 별도 동시성 후보로 취급한다. 목표는 이번 범위에서 가장 좋은 실측 설정이며 전역 최적이나 품질 무손실을 보장하는 실험은 아니다. 이 문서 담당은 GPU·실제 API 실행을 하지 않았고 새 replay·chatrun 모듈과 모의 테스트만 구현했다.

## PRD

Thor에서 현재 Qwen의 요청 처리 속도를 개선하면서 정해진 한국어·JSON·자료 조회 답안과 작은 코드 검사를 보존한다. 동일 길이 성능, 실제 chat 재생, 작은 정답 gate의 결과를 따로 제공한다.

## architecture

[chatrun.py](../thorbench/chatrun.py)는 기존 runner의 Server·execute·port lock·메모리/release와 MemoryPolicy를 재사용한다. [replay.py](../thorbench/replay.py)는 이미 실행 중인 서버에 고정 corpus만 전달한다. 실제 모델 실행과 CPU 모의 테스트를 분리한다.

## system_design

불변 `ReplayCase` → HTTP streaming → 원문/usage/finish 수집 → 선언된 checker → 요청별 판정·전체 집계 흐름이다. 취소는 상위 수명 관리자에게 전파하며 transport 오류와 모델 오답을 구분한다.

## tech_doc

`async replay(url, model, *, cases=QUALITY_CASES, seed=20261104, timeout=120.0, transport=None, on_result=None)`는 JSON으로 저장 가능한 결과를 반환한다. `on_result(snapshot)`는 각 요청 뒤 현재까지의 원문을 저장할 수 있는 동기 callback이다. `async request_chat(client, endpoint, body, timeout)`는 caller body를 보존하는 공통 수집기로, seed/thinking 정책을 추가하지 않는다. 기본 replay는 `trust_env=False`, 새 HTTP 연결, thinking off, temperature 0, natural EOS다. 전체 text/reasoning·authoritative usage·finish reason·시간·fixture·hash를 보존한다. `ttft_s`는 첫 content, `first_delta_s`는 reasoning을 포함한 첫 delta 기준이다.

## task_list

1. 완료: Round2 근거 검토, 후보·예산·gate 설계, upstream 재사용 경로 확인.
2. 완료: replay·chatrun TDD, 생성 코드 비실행 검사, 모의 오류·취소·release·resume 회귀검사. sgbench까지 통합 90 tests / 세 모듈 coverage 95.06%.
3. 상위 실행 담당: 현재 이미지 kernel 지원 감사, 계획 확정, 실제 baseline/candidate/replay 실행 및 기록.
4. 실행 후: 작은 gate의 한계와 함께 승격·보류 판정, 정확한 재현 인자와 release 기록 보존.

## 고정 baseline과 근거

baseline B는 [Round2 권장 설정](ROUND2-SETTINGS.md)의 Qwen FP8 hybrid, pinned NemoClaw image, MTP4, graph `[1,2,4,5,8]`, KV auto다. 같은 checkpoint·tokenizer·draft-vocab 파일 hash, image ID, PLE·SM110 환경을 고정한다. C1 비교는 context 1024, P512/O256, warmup 2, 측정 6, seed 20261104, temperature 0, ignore_eos, 새 HTTP 연결을 유지한다. 메모리 fraction은 기존 가용 메모리 정책으로 계산해 기록하며 고정 0.85로 바꾸지 않는다.

- B의 3회 e2e 중앙값은 36.67 / 36.33 / 36.48 tok/s, 대표값 36.4831이다. Round2 screen manifest.
- [과거 프로파일](ANALYSIS.md)의 MTP0 FP8 dense 커널은 21.2 ms/토큰, BF16 dense는 20.0 ms/토큰이었다. MTP3의 FP8 비용은 단계당 약 20.5 ms 추정이다. profiler가 켜진 이전 요청의 분해이므로 Round2 graph5의 정확한 현재 비용으로 등치하지 않는다.
- B의 실제 log는 W8A8 default-config 경고를 남긴다. `(N,K)`는 `(16384,2560)`, `(2560,6144)`, `(1280,2560)`, `(2560,640)`, `(13312,2560)`이며 block shape는 모두 `[128,128]`이다. 따라서 커널 설정표는 실제 미최적화 경로에 대응한다.
- MTP5/block48은 단계 비용 증가를 수락 길이 증가가 상쇄하지 못했고, text-only도 높은 중앙값을 보이지 않았다. 기존 MTP 분석. 이번 제한 예산에서 다시 실행하지 않는다.
- C4 P512 aggregate는 graph5 69.4612 tok/s, P2048은 54.2707이었다. 각각 1회 관찰이다. 기존 capture 최대값은 8이다. `4 × (MTP4 + 1) = 20`은 최대 검증 토큰 묶음을 포함하려는 가설이며 실제 scheduler 분할·graph 사용을 확인하기 전에는 병목 원인으로 단정하지 않는다. Full 검토.

## 최대 6개 설정

모든 변경은 B에 대해 한 요인씩 적용한다. 다른 후보의 이점을 합치는 조합 실험은 이번 screen에 포함하지 않는다.

| ID | B에서 바꾸는 한 요인 | 우선 측정·판정 | 실행 조건 |
|---|---|---|---|
| B | 없음 | P512/O256/C1 기준선, C4 비교 기준 | 가장 먼저 실행 |
| F | Triton W8A8 FP8 설정표만 적용 | C1 e2e·client decode 추정·TTFT; 설정 적용 log | 아래 microbench 검사를 통과한 설정표 1개 |
| V | 실제 `VLLM_MTP_DRAFT_VOCAB` 제거/빈 값 | C1 e2e·accepted/drafted·한국어/코드 재생 | full draft head log 확인, 나머지 MTP4 유지 |
| P0 | `VLLM_PLE_MMAP_PREFETCH=0` | C1 및 P2048/O256/C1의 TTFT·e2e | 같은 warm cache 정책; 전역 cache 삭제하지 않음 |
| P2 | `VLLM_PLE_MMAP_PREFETCH_MIN_ROWS=2048` | 짧은 prefill의 syscall 비용과 긴 prefill의 이점 절충 | P0가 짧은 입력에 이득·긴 입력에 손해일 때만 추가 |
| G20 | capture `[1,2,4,5,8,20]` | **P512/O256/C4** aggregate·요청별 e2e·TTFT | 동일 C4 B와 비교, C1 순위에 합치지 않음 |

P2의 전제 신호가 없으면 생략한다. 고정 P512 입력에서 P0와 P2는 둘 다 prefetch를 건너뛸 수 있어, 두 후보를 같은 짧은 shape로만 반복해 별도 발견으로 세지 않는다. P2가 실행돼도 baseline은 계속 B다. prefetch 구현은 gather의 `ids.size`와 threshold를 비교한다. MTP decode의 작은 gather는 기본 512에서도 prefetch를 건너뛰므로 PLE 변경을 decode 커널 개선으로 설명하지 않는다.

V는 wrapper 변수만 빈 값으로 주면 안 된다. launcher의 `${FLASHNEXT_DRAFT_VOCAB:-기본경로}`가 빈 값을 축소 vocab 경로로 되돌린다. 실제 컨테이너 `VLLM_MTP_DRAFT_VOCAB`와 patch 분기를 기준으로 full head 활성화를 확인한다.

### F의 22분 제한 microbench

기존 공식 W8A8 benchmark를 재사용한다. 현재 pinned fp8_utils.py의 API·config key에 맞는지 먼저 확인하고, 무제한 전체-grid 튜닝을 실행하지 않는다.

우선 위 5개 `(N,K)`의 M=1/5/8, 이후 시간이 남으면 M=20/512를 측정한다. M=1은 draft, 5는 단일 스트림 검증, 8은 기존 graph padding, 20은 C4 가설을 위한 표본이며 실제 layer 입력 shape를 기록해 확인한다. config의 `BLOCK_SIZE_N/K`는 block quantization 제약을 유지한다. 기존 upstream correctness 검사와 같은 기준으로 유한성·shape·출력 오차를 검사하고, 각 shape의 기준 커널과 비교해 실패한 설정은 제외한다. 작은 M의 한 결과를 prefill 전체에 보간하지 않도록 prefill용 key에는 baseline 설정을 명시한다. 이 loader는 가까운 M key를 선택하므로 sparse key만 넣으면 긴 prefill도 뜻하지 않은 설정을 쓸 수 있다.

F는 원본 checkpoint나 안전 차단 목록을 바꾸지 않는다. 커널 설정표만 별도 파일 hash와 mount 목록으로 고정하고, `Using configuration from ...` log를 확인한다. 초기 JIT는 warmup으로 분리하고 최종 성능 측정에는 profiler를 끈다. 22분 내 유효 설정표가 준비되지 않으면 F를 미실행으로 남기고 다른 후보를 계속한다. CUTLASS block-FP8는 현재 이미지의 지원 predicate·정확도 감사 이후 상위 계획에서 별도 결정한다. 이 초안의 F와 차단 해제를 동시에 적용해 한 요인 비교로 부르지 않는다.

## 3시간 예산과 순서

Round2 B의 startup은 약 306~310초, ready 이후 smoke·warmup·6요청까지 약 1분이었다. full workload의 startup은 최대 약 427초였다. 기동비를 포함해 다음처럼 제한한다.

| 구간 | 상한 | 내용 |
|---|---:|---|
| 준비 | 18분 | 입력·평가 정답 freeze, source/image/config hash, 회귀테스트·메모리·단일 서버 확인 |
| FP8 microbench | 22분 | F의 유효 설정표 한 개 선별; 미완료면 F 생략 |
| Screen | 50분 | B/F/V/P0 우선, 조건부 P2, B-C4/G20; 각 1회 재시작 |
| 확인 | 48분 | **B와 C1 winner 각각 새 3회 재시작**, 순서 B/W, W/B, B/W; screen 결과와 별도 집계 |
| 실제 chat 재생·품질 | 32분 | 아래 gate는 가능한 기존 기동에서 성능 측정 후 수행; 별도 chat profile 필요 시 두 번 기동 포함 |
| 종료·예비 | 10분 | release 확인, 결과·재현 인자·승격 판단 정리 |

시간이 부족하면 P2 → G20 순으로 생략하고, B/W 3회와 correctness gate 시간을 보존한다. 120분이 되면 새 탐색 후보를 시작하지 않는다. 유효 후보가 B보다 나아 보이지 않으면 억지 winner를 만들지 않고 B 3회 재확인과 품질 gate로 마친다. G20은 예산 내 1회만 끝나면 **C4 탐색 결과**로 남긴다. C4 기본값으로 승격하려면 B-C4/G20 각각 3회가 필요하며 C1 확인 예산을 중복 지출하지 않는다. 마지막 시도는 남은 시간 안에 정상 종료·release가 가능한 경우만 시작한다.

## 성능 세트와 실제 chat 세트를 분리

1. **Round2 연속성:** 기존 `/v1/completions`의 정확한 P512/O256/C1 여섯 입력을 그대로 사용한다. 입력 token ID 배열의 hash까지 새 기록에 저장하고 기존 prompt 생성 경로와 대조한다. C4는 요청 4개씩 6 wave, warmup 2 wave로 유지한다. C1/C4는 salt 묶음이 다르므로 서로 입력별 대응 비교를 만들지 않는다.
2. **코드·대화 재생:** pinned sgbench.sh의 Q&A·Code pool에서 첫 두 prompt씩을 사용한다. C1, 같은 네 입력, seed, chat template, temperature 0, natural EOS를 유지한다. Q&A cap 256 / Code cap 512로 하고 template 포함 실제 prompt·completion usage, 원문, finish reason을 저장한다. baseline/winner 각 2회 재생은 별도 실용 profile이며 숫자 벤치의 3회 확인을 대신하지 않는다.
3. **Upstream 전체 재현:** 원본 sgbench는 Q&A/Code/JSON/Math/LongCode 5분류, C1 cap 256/512/1024/64/2048, 두 반복이며 parallel에서는 모두 cap 512다. 고정 endpoint·서버 기본 thinking template에 의존한다. 원본 전체를 재현하려면 충분한 동일 context로 B/W를 별도 기동하고 그대로 기록한다. 이 3시간의 필수 범위는 2번의 명시된 부분 재생이며 이를 원본 전체 sgbench 수치라고 표시하지 않는다.

Upstream 측정 문서의 46.7 tok/s는 MTP3, default xhigh thinking, 두 번 측정한 token-weighted overall, 다른 memory fraction, **CutlassFp8BlockScaledMMKernel** 경로다. 현재 안전한 Triton 경로의 36.48 고정길이 중앙값과 직접 비교하지 않는다. 실제 chat 재생은 `enable_thinking=false`를 고정하고, default xhigh는 원본 전체 재현을 선택했을 때 별도 profile로 둔다. server default에 맡겨 두 세트의 사고 모드를 섞지 않는다.

## 작은 정답 검사: 공개 8개 + 승격용 4개

아래 입력·정답·채점기는 첫 모델 실행 전에 고정하고 hash를 남긴다. 모델이 낸 테스트를 정답으로 사용하지 않는다. 모든 품질 요청은 chat API, thinking off, natural EOS를 사용하며 코드 cap 512 / 나머지 cap 256으로 한다. tokenized prompt + cap이 서버 context를 넘으면 실행 전에 corpus 설계를 수정하고 새 hash를 만든다. 길이 제한으로 잘린 미완성 응답은 성공으로 세지 않는다.

| ID | 고정 입력의 요지 | 기계적으로 확인할 정답 |
|---|---|---|
| K1 공개 | `확인→백업→수정→검증`을 같은 순서의 한국어 네 줄로만 출력 | 줄별 정확한 네 문자열, 부가 문구 없음 |
| K2 공개 | `사과 3개, 배 2개를 샀고 사과 1개를 먹었다. 남은 수를 사과/배 순으로만 쓰시오.` | 정규화 후 `사과 2개, 배 2개` |
| C1 공개 | `[3,1,3,2,1]`을 순회하며 아직 없는 값만 out에 넣는 Python 코드를 읽고 최종 out 출력 | exact JSON `[3,1,2]`; 모델 코드는 실행하지 않음 |
| C2 공개 | `[-2,-1,0,1,2]`에서 `x % 2 == 0`인 값만 남기는 표현식의 결과 출력 | exact JSON `[-2,0,2]`; 모델 코드는 실행하지 않음 |
| J1 공개 | `민수는 29세, 도시 서울. name/age/city만 있는 JSON 객체로 출력.` | JSON parse, exact keys/types, `{name:민수,age:29,city:서울}` |
| J2 공개 | `[{id:b,score:3},{id:a,score:8},{id:c,score:8}]`를 점수 내림차순·id 오름차순 정렬해 JSON 출력 | 정확한 a,c,b 순서·원본 값·추가 필드 없음 |
| R1 공개 | `[A] 전시 시작 14:00. [B] 출입구 동문. [C] 운영자 서진. 출입구와 근거 ID만 JSON 출력.` | `{answer:동문,source:B}` |
| R2 공개 | 위 세 문서만 제공하고 주차 요금을 질문, 미기재 시 정해진 sentinel 출력 | 정확히 `자료 없음`, 금액을 만들어내지 않음 |
| K3 승격 | `다음 동작만 한 줄에 하나씩 역순 출력: 시작, 측정, 종료.` | 종료/측정/시작의 세 줄 |
| C3 승격 | `normalize_name(text)`의 유일한 본문이 `return text.strip().lower()`인 함수 생성 | 함수명·인자·return AST 일치; optional str annotation/docstring 허용, 기타 코드 거부 |
| J3 승격 | `요청 4건 중 완료 a,c / 대기 b,d`를 두 배열을 가진 JSON으로 변환 | exact keys `done,pending`, 각 a,c / b,d, 추가 문자열 없음 |
| R3 승격 | 버전1 `[A] 문서 소유자 지수`, 버전2 `[B] 문서 소유자 도윤`; 최신 소유자와 근거 ID 요청 | `{answer:도윤,source:B}` |

공개 8개는 screen 후보마다 실행한다. 승격용 4개는 후보 선정 뒤 B/W 확인에만 사용하고, 실패를 보고 prompt·채점 기준을 완화하지 않는다. B/W의 3회 확인에서 전체 12개를 실행해 반복 성공 여부를 기록한다. **생성된 코드는 실행하지 않는다.** C1/C2는 코드 읽기의 정답 비교이고 C3는 선언한 AST 구조만 검사한다. 이는 일반적인 프로그램 기능 정확도·알고리즘 품질 평가가 아니다. 자연어 유창성·장문 추론·실제 저장소 수정 능력도 이 작은 gate의 평가 대상이 아니다.

## 승격 기준과 재현성

- **유효성:** 모든 측정 요청의 status·usage·요청 수가 맞고 JIT는 warmup 전에 완료돼야 한다. 입력 hash·채팅 template·EOS 정책·커널 config hash·actual env·fraction·시작/종료 메모리를 보존한다. request raw text는 hash와 함께 보존하고 reasoning/content를 구분한다. 각 기동의 release 실패가 없고 단일 서버·다운로드 없음 조건을 지킨다.
- **정답 gate:** 공개·승격 12개 모두 B/W 확인의 각 3회에서 통과해야 새 기본값으로 승격한다. baseline 자체가 실패하면 그 사실을 보고하고 범용 품질 승격을 보류한다. 숫자 벤치의 성공이나 hash 일치가 정답 검사를 대신하지 않는다.
- **반복 속도:** 사전 정한 최소 이득은 B 대비 재시작 중앙값 대표값 **3% 이상**이고 3개 짝 각각에서 W가 빨라야 한다. 이는 노이즈를 거르기 위한 운영 기준이며 통계적 유의성을 보장하는 confidence interval은 아니다. 개선 폭이 baseline의 당일 변동 범위 안이면 미확정으로 남긴다. 당일 B와 Round2 B 사이 drift가 크면 원인을 기록하고 역사적 수치 대신 당일 대응 비교를 우선한다.
- **실용 회귀:** 실제 chat의 category별 e2e·TTFT·완료 여부를 각각 보고한다. 같은 category의 반복 중앙값이 5% 넘게 악화되거나 이전에 완결된 답이 지속적으로 잘리면 범용 기본값으로 승격하지 않고 숫자 workload 전용 후보로 제한한다. 작은 세트의 0실패를 완벽한 품질 보장으로 표현하지 않는다.
- **출력 hash:** 같은 설정·입력·seed의 재시작 내/간 재현성 탐지에 쓴다. 다른 설정의 출력 hash가 달라도 곧 품질 저하로 판정하지 않으며, 같아도 정답을 보장하지 않는다. Round2 full의 cross-MTP hash는 0/72 일치했으므로 output equality를 가속 판정의 전제로 추가하지 않는다.
- **40 목표:** 확인 3회 각각 C1 e2e 중앙값이 40 이상일 때만 달성으로 표시한다. microkernel 속도, client decode 추정, C4 aggregate, sgbench 부분 재생 중 40 초과를 대신 사용하지 않는다.
- **되돌리기:** B의 image·weights·launch와 이전 run 원본은 보존한다. 새 후보는 별도 run/config 이름과 선언된 mount/env 차이만으로 표현하며 승격 실패 시 기존 B를 유지한다.

## 재사용할 코드와 구현 경계

| 기존 자산 | 재사용할 부분 | 주의점 |
|---|---|---|
| [thorbench/engines.py](../thorbench/engines.py), [runner.py](../thorbench/runner.py), [refine.py](../thorbench/refine.py) | launch·단일 서버·메모리/release·정확한 길이·고정 seed·wave 측정 | 현재 refine에는 임의 `--select` CLI가 없음. 존재하지 않는 재현 명령을 제안하지 않음 |
| 공식 W8A8 microbench | shape별 후보 설정·correctness·시간 측정 | pinned 이미지 API에 맞추고 탐색 수·시간 제한 |
| flash-next-gdn-ab.py | streaming usage·TTFT·finish reason·원문 저장 방식 | 현재 model name 고정. decode는 SSE 기반 추정; cap된 코드를 완성품 품질로 채점하지 않음 |
| flash-next-ple-io.py | 동일 rows 반환 hash·PLE gather 단위 비교 | cold I/O probe라 e2e 아님. 전역 cache clear를 기본 inference 비교에 섞지 않음 |
| sgbench.sh | 고정 Q&A/Code prompt pool와 upstream 비교 정의 | 원본은 endpoint 고정·전체 raw output 미보존·C1/C4 cap 상이. 명시한 부분 재생과 원본 전체를 구분 |
| long_tps_oai.py | 장문 HTTP replay 아이디어 | temperature 0.6, usage 부재 시 word-count fallback이 있어 정확한 성능·품질 gate에 그대로 쓰지 않음 |

기존 `generate_chat`은 전체 text를 반환하지 않으므로 새 [replay.py](../thorbench/replay.py)와 [test_replay.py](../tests/test_replay.py)에 수집·채점을 분리했다. 기존 모듈과 Round2 manifest/hash는 수정하지 않았다. replay 46개 테스트는 httpx MockTransport와 로컬 AST/JSON 검사만 사용한다. HTTP 오류/HTTP 200 SSE 오류·누락/상한 초과 usage·비정상 NaN metadata·truncated stream·finish=length·뜻하지 않은 reasoning·timeout은 성공으로 세지 않고, `CancelledError`는 상위로 전파한다. 잘못된 fixture는 요청 전에 오류로 중단한다. 집계는 transport errors, incomplete, policy_failures, answer_failures를 구분한다. AST type parameters 등 선언한 함수 계약 밖의 구문은 거부한다.

Upstream 재사용 조사 출처는 fresh NemoClaw provenance, pinned sgbench, [기존 SSE parser](../thorbench/client.py)다. API 정책과 수집 형태는 위 GDN A/B probe를 참고했다. 새 core dependency는 없고 replay 자체는 모델을 실행하지 않는다. 원본 sgbench의 nonstream timing을 재현하는 경로는 별도 wrapper가 맡으며 streaming replay와 동일한 벤치라고 표시하지 않는다.

## 구현된 chat lifecycle CLI

아래는 준비된 로컬 모델·image를 사용하는 실제 CLI다. 이 문서 담당은 명령을 실행하지 않았다. `--repeats 1`은 fresh server 한 번에서 quality 12문항 후 sgbench 5분류 × 2회전이다. `--repeats 3`이면 서버 재시작 3번, 품질 36요청·sgbench 30요청이며 smoke는 별도다.

```bash
python -m thorbench.chatrun \
  --source runs/round2-20261107/qwen-screen/manifest.json \
  --out runs/round3-20261107/chat-baseline \
  --variant baseline --repeats 1 --port 18080
```

context 4096 / C1 / `--reasoning-parser qwen3`를 B와 후보에 동일 적용한다. sgbench는 원본 기본 thinking·EOS·seed 정책을 유지하며 quality의 non-thinking 정책은 그 요청에만 적용된다. 기존 동적 fraction과 메모리 guard를 재사용한다. `replay-progress.json`·`sgbench-progress.json`은 요청마다 원자 저장하고 완료본도 별도로 남긴다. sgbench의 실제 읽은 source hash를 최종 응답 저장 후 manifest와 다시 대조해 기동 중 파일 변경도 무효로 처리한다.

manifest의 `config.chat_replay`와 별도 `chat-identity.json`에 context, repeat 정의, script/source hash, replay.py·sgbench.py·chatrun.py·optimize.py hash를 보존한다. resume 시 하나라도 바뀌면 기존 `runner.prepare`의 fingerprint 검사로 거부한다. 각 attempt는 실패·취소·인터럽트에도 release를 확인하며, 결과 저장이나 cache settle 실패가 release 시도를 건너뛰지 않도록 [23개 lifecycle 테스트](../tests/test_chatrun.py)로 확인했다. 완료된 실패 원문은 보존하고 release 실패 시 다음 서버를 시작하지 않는다.

CLI exit 0은 실행·프로토콜이 완료됐다는 뜻이다. 모델 정답 통과는 `completion.json`과 각 result의 **quality_passed**로 따로 판단한다. 오답이 있어도 수집·release가 정상이라면 execution_complete는 true일 수 있다. 부분 실행·프로토콜 오류는 exit 1, 설정·release 오류는 2, 인터럽트는 130이다.

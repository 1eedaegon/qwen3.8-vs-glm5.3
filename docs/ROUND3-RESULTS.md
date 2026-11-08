# Qwen3.8-Flash-Next × NemoClaw-Thor — Round 3

최종 기록, 2026-11-07. 검증한 C1 권장점은 **FP8 hybrid / CUTLASS / MTP4 / graph5 / CPU 최소 2601 MHz**다. 고정 P512/O256/C1 세 재시작 중앙값 **37.8314 tok/s**, thinking-off 대화 세 재시작 중앙값 **62.6829 tok/s**다. 두 지표의 분모와 작업은 다르며 고정 길이 40 tok/s 목표는 미달이다. [설정 요약](ROUND3-SETTINGS.md), [실행 계획](ROUND3-PLAN.md), 재현 환경·명령, 상세 비교 조사.

| 후보 | 변경 | P512/O256/C1 e2e tok/s | 상태 |
|---|---|---:|---|
| 기준선 | 기존 FP8 hybrid / MTP4 / graph5 / Triton | 36.6078 | 1회 재시작·6요청 유효, release 완료 |
| block FP8 CUTLASS | 해당 커널의 제외만 해제 | 36.5329 | 1회·6요청 유효, release 완료; 기준선 대비 −0.20%, 개선 미확인 |
| Triton + CPU 최소값 고정 | CPU min 972→2601 MHz, 나머지 유지 | 38.0148 | 1회·6요청 유효, 모델 release 완료; 즉시 복원 확인 실패 후 별도 재검증 성공 |
| CUTLASS + CPU 최소값 고정 | CPU min 972→2601 MHz, 나머지 유지 | **37.8314** | 3회·18요청 유효, 모델 release·CPU 자동 복원 완료 |
| full draft vocab | MTP 제안용 축소 vocabulary 해제 | — | 미실행 |
| PLE prefetch off | prefetch 비활성화 | — | 미실행 |
| C4 graph20 | 동시 요청 검증 batch용 capture 추가 | — | 미실행 |

기준선의 6개 출력 hash는 Round 2 동일 설정·입력의 6개와 모두 일치했다. Round 2의 3회 재시작 중앙값 36.4831 대비 약 +0.34%로, 이번 한 회를 새 성능 향상으로 판단하지 않는다. 실제 fraction은 0.848, 기동은 310.86초였다. 원본 측정.

CUTLASS의 TTFT p50은 0.5561초로 기준선 0.5820초보다 작았으나, 같은 P512/O256/C1 e2e 중앙값은 높아지지 않았다. 첫 기동은 488.75초였고 출력 hash는 기준선과 0/6 일치했다. 출력 hash 차이는 정답 여부나 품질 동등성 판정이 아니다. 1회 결과이며 startup의 cold-cache/JIT 차이를 영구 비용 증가로 확정하지 않는다. CUTLASS 원본. 이 선별 결과만으로 커널을 승격하지 않고 아래 chat/sgbench·품질·CPU 조합과 Triton 설정표를 추가 검증했다.

## 실제 대화 프로필 — 초기 선별

context 4096, 동시 요청 1, sgbench의 Q&A/Code/JSON/Math/LongCode 고정 질문 각 2회다. 표의 속도는 **추론을 포함한 completion_tokens 합 / 전체 요청 경과 시간 합**이며 위의 고정 P512/O256 중앙값과 다른 지표다. 자연 EOS, 카테고리별 출력 상한을 사용한다. 각 행은 서버 재시작 1회이며, 2개 라운드는 독립 서버 재시작 2회가 아니다.

| 서버 설정 | 기본 thinking 속도 | thinking 끔 속도 | 별도 고정 품질 12문항 |
|---|---:|---:|---|
| Triton MTP4, 첫 실행 | 34.6039 tok/s | 미실행 | 11/12 |
| CUTLASS MTP4 | 39.1588 tok/s | 59.0621 tok/s | 12/12 |
| Triton MTP4, 동일 off 프로필 대조 | 39.3044 tok/s | 59.0221 tok/s | 11/12 |
| CUTLASS MTP5 / block48 / graph6 | 36.0997 tok/s | 60.9647 tok/s | 12/12 |

첫 Triton 품질 실패는 정렬값 오류가 아니라 JSON에 markdown fence를 붙인 형식 오류였다. grader는 완화하지 않았다. 위 MTP4 세 실행의 기본 thinking에서는 Code/Math/LongCode가 두 라운드 모두 출력 상한에 걸려 최종 답변 없이 추론만 반환했다. MTP5에서는 Code가 본문과 stop을 반환했고 Math/LongCode만 추론 도중 상한에 걸렸다. CUTLASS MTP4의 thinking-off 10요청은 모두 최종 본문이 있고 추론 필드 없이 정상 stop으로 끝났다. 생성된 프로그램의 실행 정확도는 이 속도 벤치에서 검사하지 않는다.

기본 thinking을 먼저, off를 뒤에 측정해 순서·캐시 효과가 남는다. 따라서 59.0621을 커널만의 개선율이나 기존 **3회 모두 40 tok/s** 목표 달성으로 해석하지 않는다. CUTLASS 원본 완료 기록, 첫 Triton 분석.

동일한 최신 프로토콜에서 CUTLASS는 Triton 대비 기본 thinking −0.37%, off +0.068%로, 속도 개선은 확인되지 않았다. Triton off도 10/10에 본문이 있지만 2/10은 length 종료여서 CUTLASS의 10/10 stop과 구분한다. 양쪽 생성 길이가 다르므로 이 비율을 동일 토큰 작업량의 커널 가속률로 취급하지 않는다. Triton 대조 완료 기록. 이 실행의 server.log에는 컨테이너 제거가 이미 진행 중이라는 cleanup traceback이 남았으나, 최종 controller exit 0 및 별도 release 검사는 성공했고 남은 벤치 컨테이너는 없었다.

초기 독립 감사에서 3개 서버 실행·5개 속도 suite·50개 응답의 원문, usage, cap, 요청 body와 경과 시간을 다시 확인했다. 최초 Triton과 재측정 Triton은 기본 thinking의 답변이 같아도 속도가 +13.58% 달랐다. 동적 memory fraction도 최신 Triton 0.847 / CUTLASS 0.843으로 완전히 같지는 않았다. 전체 비교 감사와 카테고리별 표.

MTP5는 기본 thinking에서 MTP4보다 −7.81%, off에서 +3.22%였다. off 출력은 5,842→5,578토큰으로 달라졌다. Code/Math의 본문은 같고 Q&A/JSON/LongCode는 다르다. 고정 품질 12개 답변은 MTP4와 모두 같았으며 12/12 통과했다. 1회 탐색 결과라 off 최고값만으로 권장값을 바꾸지 않는다. 이 조합은 MTP 길이와 필요한 block/graph 설정을 함께 바꾼 프로필이다. MTP5 완료 기록.

### CUTLASS MTP4 대화 — 세 재시작 확인 완료

원래 CPU 정책에서 최초 실행에 두 번의 새 서버를 더했다. 초기 선별 표의 한 회와 아래 세 회 요약은 서로 다른 집계다.

| 프로필 | 서버별 pooled tok/s | 서버 3회 중앙값 | 관측 범위 |
|---|---|---:|---|
| 기본 thinking | 39.1588 / 40.9269 / 44.5238 | 40.9269 | 39.1588–44.5238 |
| thinking off | 59.0621 / 59.9457 / 59.9329 | **59.9329** | 59.0621–59.9457 |

각 추가 서버의 속도 요청 20개와 품질 답변 12개는 최초 서버와 모두 같았고 토큰 수·종료 이유도 일치했다. 고유 12문항을 세 번 평가해 36/36 통과했다. 기본 thinking은 30요청 중 18개가 reasoning-only/length, off는 30/30에 본문과 stop이 있었다. 기본 모드 속도 변동은 넓고 off는 더 좁았으며, 이를 일반 모델 품질이나 synthetic 40 목표 달성으로 바꾸어 해석하지 않는다. 세 서버 모두 release를 확인했지만 종료 시 이미 컨테이너 제거가 진행 중이라는 traceback도 보존했다. 3회 재현성 및 독립 감사.

## CPU 최소 주파수 후보 — 실패 복구와 반복 검증 완료

기존 CPU 최소 972 MHz를 기존 최대 2.601 GHz로만 올리는 후보를 준비했다. 최초 실제 snapshot은 성공했으나, Docker가 이미 사라진 컨테이너에 대해 소문자 `error: no such object`를 반환해 driver의 대소문자 검사에서 종료됐다. apply와 벤치는 실행되지 않았고 7개 policy의 최소값이 모두 972 MHz임을 다시 확인했다. 이 실패는 권한 거절이나 모델 성능 실패가 아니다. 원본 기록을 보존하고 CLI 처리 회귀검사를 추가한 뒤 새 실행 디렉터리에서 재시도했다. 첫 시도.

수정한 v2에서는 snapshot/apply와 모델 벤치가 성공했다. C1 e2e 중앙값 **38.0148 tok/s**, 기준선 대비 **+3.84%**, TTFT p50 0.5600초였다. 출력 hash와 각 요청의 speculative counters는 기준선과 6/6 같았다. 요청 6개 모두 빨라졌지만 1회 재시작이며 동적 memory fraction은 0.848→0.846으로 조금 달랐다. 40 tok/s 목표에는 아직 못 미쳤다. 모델 원본.

v2의 최초 restore는 쓰기 직후 readback이 2601 MHz로 관측되어 `restore_failed`, outer completion도 false로 남았다. 추가 조치 전 별도 호스트 읽기에서는 7개 최소값이 972 MHz였다. 이후 같은 원본 restore 명령을 다시 실행해 exit 0 / phase restored / 모든 원본 값 일치를 확인했다. 최초 실패 기록을 성공으로 덮지 않았다. 늦은 반영 가능성에 대비한 제한 시간 내 재읽기와, 아직 복원 완료하지 않은 소유 intent의 원본값 보상 쓰기를 구현·독립 검토했다. polling 자체는 쓰기를 재시도하지 않는다. 새 helper는 아래 두 실험의 자동 복원까지 통과했다. 실제 원인을 이 기전으로 확정하지 않는다. 최초 완료 기록, 추가 복원 확인, 기전·수정 검토.

### CUTLASS + CPU 고정의 세 재시작 완료

새 helper `68889ff…` / driver `67e2bfc…`로 세 서버를 실행했다. e2e는 **37.8220 / 37.9739 / 37.8314 tok/s**, 중앙값 **37.8314**로 원래 CUTLASS 단회 기준선 대비 **+3.55%**다. 세 실행의 출력 hash와 speculative counters는 기준선과 각각 6/6 일치했고, 모두 valid 및 모델 release를 확인했다. CPU+Triton의 38.0148 단회보다 약 0.48% 낮지만, 이 두 커널의 출력·수락 패턴은 다르므로 같은 출력의 순수 커널 속도 비교가 아니다.

단계 종료 후 outer `ok=true`, `restore.phase=restored`였으며 7개 policy의 min972000/max2601000/governor schedutil을 확인했다. 최초 즉시 readback 실패를 숨기거나 지운 것이 아니라 수정한 경로의 별도 실제 실행이 통과한 것이다. 반복 측정 원본, 정책 복원 완료.

### CUTLASS + CPU 고정 대화 — 세 재시작 완료

같은 helper/driver와 CUTLASS MTP4로 별도 서버 세 번을 실행했다. 원래 CPU 정책의 앞선 세 서버와 비교한 관측값이다.

| 프로필 | 서버별 pooled tok/s | 서버 3회 중앙값 | 원래 CPU 정책 중앙값 대비 |
|---|---|---:|---:|
| 기본 thinking | 44.9564 / 47.8181 / 47.9778 | 47.8181 | +16.84% |
| thinking off | 62.6515 / 62.8166 / 62.6829 | **62.6829** | **+4.59%** |

품질 고유 12문항을 세 번 재생해 **36/36 통과**했다. 품질 답변 36개와 속도 응답 60개 모두 기존 CUTLASS 기준선의 대응 content·reasoning·usage·finish_reason과 같았다. 기본 thinking은 30요청 중 18개가 reasoning-only/length이며, off는 30/30 본문+stop이었다. 속도용 생성 코드의 실행 정확도는 검사하지 않았다.

기본 모드 관측 범위는 44.9564–47.9778, off는 62.6515–62.8166 tok/s다. 기준선과 후보를 시간순 묶음으로 실행했고 동적 memory fraction·캐시·JIT·default→off 순서 영향이 남으므로 순수 CPU 인과 효과나 GPU decode 가속률로 확정하지 않는다. 특히 기본 모드는 원래 정책에서도 변동 폭이 컸다. 각 서버의 startup은 300.97/302.14/301.97초였다. 최종 대화 비교·원문·감사.

마지막 parent는 child exit0 / `ok=true` / restore phase `restored`로 끝났다. 실제 호스트에서 CPU 7개 원본 정책 일치, vm.min_free_kbytes 45390, GPU power control auto, 120W mode1, GPU 정상, port18080 해제와 벤치·helper·keepalive 컨테이너 부재를 확인했다. 기존 `agent-app`은 유지했다. 완료 기록, 최종 호스트 확인.

## Triton 설정 탐색 — 채택 후보 없음

실제 5개 weight 형상 × M=1/5에 기본값과 18개 후보를 비교했다. 독립 수치 검사를 통과한 후보 중 hot graph에서는 8/10 형상에 개선 후보가 있었으나, 사전에 정한 cold 검증 조건인 중앙값 5% 이상 및 5회 중 4회 승리를 함께 만족한 후보는 없었다. 첫 cold 측정의 CPU launch 간격 혼입을 발견해 별도 CUDA graph/external event 방식으로 재측정했지만 최종 통과는 다시 **0/10**이었다. 기준을 낮춰 승자를 만들지 않았고 모델용 overlay 이미지도 만들지 않았다.

수정한 cold 측정은 203개 수치 검사를 통과했다. 이 제한된 microbenchmark 결과가 전체 모델에서 모든 후보의 성능 저하를 입증하는 것은 아니다. 현 사이클에서는 기본 Triton 설정표를 유지한다. 첫 결과, 측정 보완 후 결과.

측정 중 사라진 Nix Python 환경은 같은 store 경로와 버전(Python 3.13.12 / httpx 0.28.1 / tokenizers 0.22.2)으로 복구하고 별도 profile로 고정했다. 다른 Python 버전으로 벤치를 이어가지 않았다. 복구 로그.

기존 여섯 측정 모듈의 SHA256는 `c9a8ec0b5334cb4511c9d00265541060a897b981a840478764955efa747fd9fd`로 유지됐다. 이 hash는 전체 저장소·외부 라이브러리의 동결을 뜻하지 않는다.

CUTLASS 과거 Xid43 기록은 구형 이미지의 조사이며 현재 fast-v3의 동일 오류를 입증하지 않는다. 초기 no-device probe의 격리 assertion은 실패했고 이를 성공으로 집계하지 않는다. CUDA 초기화 false와 정수 지원 predicate의 반환을 별도 증거로 남겼다. 원본.

이후 정상 NVIDIA runtime의 실제 SM110에서 31개 행렬 조건을 검증했다. 5개 실제 weight shape × M=1/4/5/8/20/512와 작은 선행 조건이며, Triton control·CUTLASS 모두 독립 FP32 dequant 계산 후 BF16 반올림한 기준과 비교해 상대 평균 절대 오차 <0.001 및 추가 원소별 검사를 통과했다. 새 driver 오류 0, GPU 정상, probe 종료 후 컨테이너 해제 확인. 이는 제한된 수치 검증이며 전체 모델 속도·품질 검증을 대신하지 않는다. 실행 기록, 31개 원본 결과.

MTP5의 verify batch를 위한 추가 M=6 × 5개 weight shape도 같은 오라클로 10개 비교를 통과했다. 최대 상대 평균 절대 오차는 Triton 1.40363e-7, CUTLASS 5.21213e-8이었다. 새 NVRM/Xid 0, GPU 정상과 기존 메모리·전원 정책 복원을 확인한 뒤 MTP5/block48/graph6 전체 모델 검사를 시작했다. M6 결과.

## 최종 검증과 범위

Round3의 실제 모델 설정은 기준선 포함 5개이며, 모델 재기동 **15회 / 측정 요청 314개**를 완료했다. microbenchmark와 smoke/warmup은 이 요청 수에 포함하지 않는다. 전체 protocol 완료와 품질 통과를 구분하며 Triton의 JSON 형식 실패 두 번, 초기 CPU helper 실패와 후속 복원 기록도 보존했다. 실행 인벤토리, 기계 판독 완료 기록.

최종 전체 테스트는 **555개 통과**, thorbench 패키지 coverage **84.57%**다. CPU helper/driver의 별도 표적 검사는 116개, coverage는 각각 93.47%/89.63%다. 실제 최종 호스트 확인에서 측정 핵심 6개 및 테스트한 추가 소스의 hash 불변도 확인했다. 테스트 근거.

이 권장 설정의 실측은 C1 screen·chat에 한정한다. 새로운 CPU+CUTLASS의 C4·32K나 full vocabulary/PLE off 조합은 미실행이며, 기존 해당 실측은 [Round2 결과](ROUND2-RESULTS.md)를 따른다. 전역 최적이나 일반 모델 품질 100%를 주장하지 않는다.

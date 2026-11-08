# Qwen3.8-Flash-Next Thor 최적화 — Round4 최종 결과

2026-11-07~08 KST. 사용자의 계속 진행 요청으로 [Round3 권장점](ROUND3-SETTINGS.md)에서 탐색을 이어간다. [계획](ROUND4-PLAN.md), 재현 명령, 후보 근거.

2026-11-08 01:01 KST 마지막 모델 실행·CPU 복원을 완료하고 이번 탐색을 닫았다. 기본 고정 길이 설정은 **MTP4**, JSON·긴 코드 중심의 thinking-off 대화에는 **MTP5를 별도 선택지**로 남긴다. [직접 확인하는 최종 가이드](FINAL-GUIDE.md), [설정과 선택 범위](ROUND4-SETTINGS.md).

주 지표는 고정 P512/O256/C1, warmup2 뒤 측정6의 요청 e2e 중앙값이다. 기존 이미지·모델·측정 코드를 유지하고 CPU minimum2601 MHz, 전력120W mode1을 공통으로 사용한다. 각 단계 종료 후 원래 CPU minimum972 MHz 복원을 확인한다. 자연 종료 chat 속도와 고정 길이40 목표는 구분한다.

| 설정 | C1 e2e tok/s | 상태 |
|---|---:|---|
| Round3 CPU+CUTLASS MTP4 | 37.8314 | 이전 세 재시작 중앙값 |
| Round4 CPU+CUTLASS MTP4 | **37.8825** | 세 재시작 중앙값·18요청 유효·release·CPU 복원 완료 |
| CPU+CUTLASS MTP3 | 37.0989 | 단회 6요청 유효·release·CPU 복원 완료 |
| CPU+CUTLASS MTP4 full vocabulary | 27.5424 | 단회 6요청 유효·release·CPU 복원 완료 |
| CPU+CUTLASS MTP5/block48/graph6 | 37.8742 | 세 재시작 중앙값·18요청 유효·release·CPU 복원 완료 |

최초 단회 기준선은37.7284로 이전 중앙값 대비 약−0.27%였다. 이후 두 새 서버를 더해37.7284 / 37.8825 / 37.9107, 최종 중앙값37.8825를 확인했다. 아래 단회 선별의 손익 분해는 최초37.7284 대조에 대응하며, 최종 판단은 이번 라운드의3대3 반복을 사용한다. 정확한 요청별 hash·수락 카운터와 반복별 차이는 원본 비교에 보존한다.

MTP3는 같은 날 MTP4 기준선 대비 약−1.67%였다. TTFT p50은 0.5288→0.5190초였으나 전체 e2e는 개선되지 않았다. 그래프 크기는 유지하고 draft 수만 바꿨으며, 한 번에 수락되는 토큰 수와 단계 비용을 함께 비교한다. 이 고정 길이 결과만으로 자연 종료 대화의 순위를 추정하지 않는다.

MTP3의 draft 단계는 408→471(+15.44%), `1+accepted/drafts`는 3.7721→3.2675였다. Client 시간으로 추정한 단계 비용은 89.500→81.111ms(−9.37%)지만 단계 수 증가를 상쇄하지 못했다. 수락 비율은 69.30→75.58%로 높아졌으므로 비율 하나만으로 속도 개선을 판단하면 안 된다. 저장 출력 digest는 0/6 일치했으며 품질 동등성을 판정하지 않았다. 이 단계 비용은 GPU kernel 계측이 아니다.

Full-vocab 단회는 기준선 대비 약−27.00%로 성능 이점이 없었다. 실제 launch가 빈 `VLLM_MTP_DRAFT_VOCAB=`를 전달했고 소스 조건과 축소 vocabulary 메시지 부재가 원래 full-head 경로와 일치한다. 248,320행 행렬 실행을 직접 계측한 증거와는 구분한다. 경로 확인.

Full-vocab의 수락 비율은69.30→68.67%, `1+accepted/drafts`는3.7721→3.7470으로 개선되지 않았다. Client 단계 비용은89.500→123.301ms(+37.77%)였고6요청 모두 느렸다. 출력 digest·counter가 같았던2개 입력도 느려졌다. 실제 non-env argv와 memory fraction0.846이 같으며, 환경 변수는 draft vocabulary 하나만 달랐다. 그럼에도 이 추정 시간을 GPU kernel latency로 표현하지 않는다.

MTP5의 첫 단회 중앙값은 당일 기준선 대비+0.39%였지만, wall aggregate37.4433은 기준38.6236보다 낮고 최저 요청도35.6181→30.6872 tok/s로 느려졌다. 따라서 두 새 서버를 더해 확인했다. 이 후보는MTP5/block48/graph6 묶음이다.

MTP5 세 재시작의 중앙값은37.8742 / 37.9553 / 37.8677이며, 이를 다시 집계한 중앙값은 **37.8742 tok/s**다. 이번 MTP4 중앙값37.8825와 비교하면−0.022%로 사실상 비슷하고 관측 범위도 겹친다. MTP5 wall aggregate의 재시작 중앙값37.5275는 MTP4의38.7535보다 **3.16% 낮았다**. 입력1·3의 재시작 중앙값은 각각 약21.48%·16.39% 느렸다. 추가 두 서버의 저장 출력 digest와 spec counter는 각 설정의 최초 실행과 각각12/12 일치했으며, MTP4와 MTP5 사이는0/18이었다. 고정 길이 권장은MTP4로 유지한다.

기존 모델 wrapper의 removal-already-in-progress traceback은 세 MTP5 screen 로그에 모두 남아 있고, 최종 controller release 성공과 구분해 보존했다. 완료된 screen은 **8개 서버·48요청**이며 해당 CPU outer는 모두 원본7정책 복원을 확인했다. 두 설정 모두 고정 길이 세 재시작 각각40 tok/s 목표에는 미달했다.

## 자연 종료 대화 — 최종 반복 비교

속도는 context4096/C1의 `sum(completion_tokens)/sum(HTTP elapsed)`이며 고정 길이 e2e 중앙값과 구분한다. 각 서버에서 품질12문항, default10요청, thinking-off10요청을 차례로 측정한다.

| 프로필 | default tok/s | thinking-off tok/s | 품질 |
|---|---:|---:|---|
| Round3 CPU MTP4, 세 재시작 중앙값 | 47.8181 | 62.6829 | 고유12문항×3, 36/36 |
| Round4 CPU MTP3, 단회 | 40.0911 | 56.0835 | 12/12 |
| Round4 CPU MTP4, 새 단회 대조 | 47.4456 | 62.8559 | 12/12 |
| Round4 CPU MTP5/block48/graph6, 세 재시작 중앙값 | **40.3414** | **64.9063** | 고유12문항×3, 36/36 |

MTP5의 default 세 값은39.1132 / 40.3414 / 41.3971, off는63.9459 / 65.0158 / 64.9063이다. Off 중앙값은 이번 MTP4 단회 대조보다 **+3.26%**, 이전 MTP4 세 서버 중앙값보다+3.55%였다. 현재 MTP4 대화 대조는1회이고 후보는3회이므로 동일 크기의 동시 대조군이나 통계적 우위로 표현하지 않는다. Default 중앙값은 새 대조보다−14.97%지만 아래의 답변 완성 차이 때문에 완성 답변 성능 순위로 해석하지 않는다.

MTP3의 품질 답변은 기존 CPU MTP4와 text·reasoning·usage·finish가12/12 동일했다. Default의 Code는 각298토큰에서 최종 본문과stop을 반환했으나 Math·LongCode는4요청 모두 reasoning-only/length였다. Off는10/10 본문+stop이었다. Speed 답변의 전체 해시는 각 모드에서 Math2개만 기준선과 같아, 동일 답변의 순수 커널 가속 비교로 해석하지 않는다.

MTP3 off 두 라운드는55.1673/57.0307 tok/s였으며, pooled56.0835는 과거 MTP4 중앙값 대비−10.53%다. 출력량도5842→5488토큰으로 줄었다. 품질 gate는 통과했지만 단회 속도 승자로 채택하지 않는다. Startup413.76초에는 첫 설정 compile55.38초 등이 포함돼 정상 요청 시간과 분리했다. 모델 release와 CPU 원본7정책 복원을 확인했다. 대화 원문 비교·품질·종료·해시.

MTP5 단회 off는 과거 CPU MTP4 중앙값보다+2.01%였으나 출력량도5842→5578토큰으로 달랐다. Default는6848토큰/175.082초=39.1132, off는5578토큰/87.230초=63.9459였다. 품질12문항은CPU MTP4 및 과거 원래CPU MTP5와 모두 전체canonical hash가 같았다. Speed는 과거 MTP5와20/20 같았지만 CPU MTP4와 default2/10·off4/10만 같았다. CPU 변경과 시각·캐시 차이를 분리할 수 없으므로 순수한 CPU 가속률로 표현하지 않는다.

MTP5 default는6/10 본문+stop,4/10 reasoning-only/length, off는10/10 본문+stop이다. Default Code는 MTP5에서323토큰의 최종 본문+stop을 반환했지만 MTP4에서는512토큰 상한에 추론만 남았다. 따라서 default pooled 속도로 완성 답변의 성능 순위를 매기지 않는다. Generated code의 실행 정확성은 채점하지 않았다. 초기화302.61초, compile19.73초, inference JIT7건을 기록했으며 최종 release·CPU 원본7정책 복원을 확인했다.

새 MTP4 대조는 default7108토큰/149.8138초=47.4456, off5842토큰/92.9427초=62.8559 tok/s였고 품질12/12, release·CPU 원본7정책 복원을 확인했다. 기존 CPU MTP4와 품질12·default10·off10의 전체canonical 응답32개가 모두 같았다. 첫 MTP5 off 관측 이득은 이 대조 대비+1.73%였으며, 마지막 두 서버를 더한 최종 이득은+3.26%다.

첫 MTP5 off와 과거 CPU MTP4 세 서버의 작업별 중앙값 비교에서는 Code−9.44%, Math−9.42%의 퇴행이 있었다. 그러나 Code는 추가 반복에서 빨라져 첫 관측이 그대로 재현되지 않았다. 최종 MTP5 세 서버의 작업별 중앙값과 이번 MTP4 대조를 비교하면 다음과 같다.

| off 작업 | MTP5 중앙값의 새 MTP4 대조 대비 변화 |
|---|---:|
| Q&A | −6.01% |
| Code | +6.42% |
| JSON | +3.68% |
| Math | −6.24% |
| LongCode | +4.11% |

Code의 MTP5 범위는54.5640–64.5715 tok/s로 넓었다. Code·Math는 MTP4와 전체 응답·usage·종료가 같았지만 JSON·LongCode는 출력도 달랐다. MTP5 off의 JSON·LongCode4요청은4900/5578=**87.85%의 생성 토큰**을 차지한다. 전체 pooled 속도는 모든 작업의 동일 가중 평균이 아니다. Default→off 고정 순서·캐시·JIT·시간대 영향을 분리하지 못했으므로 범용 기본값을 평균 하나로 MTP5로 바꾸지 않는다.

추가 두 서버의 전체canonical 응답64개는 최초 MTP5의 대응32개와 모두 같았다. MTP5 품질은고유12문항×3=36/36, off는30/30 본문+stop이었다. Default는18/30 본문+stop,12/30 reasoning-only/length였다. 세 서버 모두 release와 해당 CPU outer 복원을 확인했고 독립 검산을 통과했다. 최종 대화 감사.

새 driver는 이미 구현된 두 후보 이름만 허용목록에 추가했다. 70개 테스트, coverage89.63%, 독립 정적 검토2건을 통과했다. 기존 Round3 driver와 CPU helper·core는 변경하지 않았다. 구현 검토.

## 전체 완료와 남은 범위

이번 라운드는4개 설정, **13개 모델 서버 재시작·208개 측정 요청**으로 마무리했다. Screen48, 품질60, default50, off50이며 품질은 **고유12문항을5서버에서 반복해60/60** 통과했다. Smoke13과 screen warmup16은 측정208에 포함하지 않는다. 이전 실패 기록과 cleanup traceback은 보존했다. 원문 기반 전체 집계.

최종 호스트 검사에서 CPU7정책 원복, 메모리 정책45390, GPU power control auto,120W mode1, GPU 정상, 벤치 컨테이너 부재·18080포트 반환, 기존agent-app 보존 및 측정 소스 불변을 확인했다. 실제 호스트 확인.

새 CUTLASS 설정의32K/C4, 독립 업무 holdout, 생성 코드 실행 정확도, 장시간 지속 운전, GPU/EMC 고정은 이번에 검증하지 않았다. 다음 후보의 준비 조건과 효과 미측정 범위는 후속 가설에 남겼다. 전역 최적을 확정한 결과는 아니다.

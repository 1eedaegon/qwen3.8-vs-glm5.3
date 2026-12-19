# Thor 검증 자동화

2026-11-20 전체93기동을 실행했다.210/246조건 실행이 통과했고36개는 겹침 조건 검증으로 제외됐다. [최종 결과와 최적 후보](THOR-VALIDATION-FINAL.md)를 확인한다. 아래는 하네스 작성 당시의 설계·검증 기록이며, 별도의 [첫 토큰 기준 후속 실험](THOR-GENERATION-RELATIVE-RESULTS.md)도6기동·18/18조건 실행을 통과했다.

## 요구사항(PRD)

선별 후보의 82개 조건을 순차 실행하고 원본 스트림, 조건별 결과, CSV와 PNG/SVG 그래프를 저장한다. 기본 반복은 독립 기동 3회다. 스크립트 작성 단계에서는 실제 GPU 캠페인을 시작하지 않는다. 기본 레시피 승격이나 엔진·드라이버 구현은 범위 밖이다.

## 구조와 실행 계약

- mixed48: batch8192/4096 × 입력8K/32K/128K × 도착1/3초 × 총동시성2/4 × fresh/warm.
- mtp12: MTP3/4 × 동시성1/2/4 × dialogue/code. thinking-off 정책을 고정한다.
- prefix16: dialogue/code × original/stable × cache on/off × 동시성1/4.
- stability6: MTP3/b8192, MTP3/b4096, MTP4/b8192 × short/mixed 지속 부하.
- mixed의 fresh/warm 쌍은 새 서버 하나에서 순서대로 측정한다. fresh는 서버 준비 후 해당 workload의 첫 실행이며, 디스크 컴파일 캐시를 지운 cold kernel 실험이 아니다. 새 서버를 공유해 fresh 결과를 오염시키지 않는다.
- 1라운드31기동(mixed24+mtp2+prefix2+stability3), 3라운드93기동·246조건 반복이다. 서버 시작만 이전 관측 기준 약8.6시간이므로 묶음 선택과 호출별 시간 예산을 지원한다.
- 기존8GiB 메모리 가드, 소유 컨테이너 정리, 메모리 반환, 서비스 중지·복원을 재사용한다. 외부 큐 대기는 이번 하네스의 closed-loop 부하에 포함되지 않는다. 실패·중단 결과는 성공 통계에서 제외한다.

## 시스템 설계

`thorbench.validation`: 순수 조건 생성 → 검증된 trace → workload 실행 → 불변 원본/원자적 상태 저장 → 성공 조건 집계/그래프. CLI는 `plan`, `run`, `report`, `plot-exploration`을 제공한다. 실행 시만 Docker·systemd를 사용한다. plan/report는 GPU를 건드리지 않는다.

재개 시 코드·입력·설정·고정 엔진 근거의 fingerprint를 비교한다. 완료 그룹은 건너뛰고 중단 그룹은 새 서버로 다시 측정한다. 이전 원본을 덮어쓰지 않는다. 정리가 검증되지 않은 실행은 자동 재개하지 않는다. SIGINT/SIGTERM은 정리·복원으로 연결한다.

## 기술 결정과 재사용

기존 `aligned_runtime`, `aligned_profiles`, `aligned_bench`, `exploration_campaign`을 재사용한다. GitHub repository/code 검색 후 기존 프로젝트의 수명주기가 Thor 보호 절차에 더 적합하다고 판단했다. HTTP는 기존 httpx, 그림은 Matplotlib의 비대화형 Agg와 savefig를 사용한다.

입력은 versioned JSON trace다. 기본 제공 자료는 합성이라고 표시한다. original/stable은 명시된 system metadata 문자열만 바꾸고 user/assistant 내용과 순서는 유지한다. 실제 대화 자료를 넣어도 별도의 품질 점수로 해석하지 않는다. 원본 요청에는 사용자 자료가 포함될 수 있어 실행 디렉터리는 사용자 전용 권한으로 만든다.

## 검증 계획과 작업 목록

- [x] 82조건·31기동·3라운드 및 선택 필터 테스트.
- [x] 실패 응답·길이·겹침·cache isolation·metadata 보존 테스트.
- [x] 중단·예산·재개·서비스 복원·fingerprint 불일치 테스트.
- [x] 실제 HTTP SSE를 사용하는 로컬 모의 서버 E2E와 그래프 생성 테스트.
- [x] 새 코드 coverage93.8%, 관련 회귀 포함162개 테스트 통과, 인라인 보안·코드 리뷰.
- [x] 이전 실측으로 예시 그래프 생성, 실행 명령과 제한 정리.

검증 근거는 `runs/thor-validation-harness-20261120/`의 `tests.xml`, `coverage.json`, `preflight.json`, `final-validation.json`에 있다. 실제 고정 이미지의 cache on/off CLI 구성도 소스로 확인했다. 이번 작성에서는82조건 GPU 캠페인을 실행하지 않았다. full-plan과 batch-plan은 실행 계획이며 측정 결과가 아니다.

공식 참고: [Matplotlib savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html), [PyPI Matplotlib](https://pypi.org/project/matplotlib/). 실제 GPU 82조건 결과와 하네스 모의 검증 결과는 구분해서 표시한다.

## 사용법

프로젝트 루트에서 실행한다. Nix 개발 환경에 Matplotlib을 추가했으며 드라이버나 시스템 Python은 변경하지 않는다. `THORBENCH_PYTHON`으로 준비된 Python을 지정하는 것도 가능하다. 아래 `plan`은 모델이나 서비스를 건드리지 않는다.

```sh
nix develop -c ./scripts/validate-thor.sh plan \
  --out runs/validation-full-plan
```

먼저 batch8192/4096의32K·도착1초·C2만 검증하려면 다음 계획을 쓴다. fresh/warm을 포함한4조건, 독립3라운드의6기동이다.

```sh
nix develop -c ./scripts/validate-thor.sh plan \
  --families mixed \
  --groups mix-b8192-p32768-d1-c2,mix-b4096-p32768-d1-c2 \
  --out runs/validation-batch-plan
```

실제 실행은 별도의 `run` 명령이다. 이 명령부터 기존 Qwen·채팅·idle Comfy를 잠시 중지한다. 작업 중인 Comfy나 경쟁 벤치가 있으면 시작하지 않는다. 기존 모델·고정 이미지·overlay·lifecycle 파일이 준비돼 있어야 한다.

```sh
nix develop -c ./scripts/validate-thor.sh run \
  --plan runs/validation-batch-plan/plan.json \
  --out runs/validation-batch \
  --budget-minutes 120
```

전체 계획을 실행하려면 `--plan runs/validation-full-plan/plan.json`과 별도 결과 디렉터리를 사용한다. 전체는 기동 시간만 약8.65시간이고, 부하 실행·정리·복원 시간이 추가된다. 기본120분 예산은 전체 완료 시간의 보장이 아니다. 한 번에 오래 실행하려면 예산을 명시적으로 늘린다.

예산 종료 또는 Ctrl+C 후 같은 계획·결과 경로에 `--resume`을 붙이면 완료된 그룹을 건너뛴다. 중단된 그룹의 과거 원본은 보존하고 새 invocation에서 다시 실행한다. 예산만 바꾸는 것은 허용하지만 코드·모델 설정/index·이미지·overlay·Python/라이브러리·trace·측정 옵션의 fingerprint가 달라지면 재개를 거부한다. 대용량 모델 shard 전체를 매번 재해시하지는 않는다.

```sh
nix develop -c ./scripts/validate-thor.sh run \
  --plan runs/validation-batch-plan/plan.json \
  --out runs/validation-batch \
  --budget-minutes 120 --resume

nix develop -c ./scripts/validate-thor.sh report \
  --out runs/validation-batch
```

종료코드는 완료0, 예산 종료2, 사용자 중단130, 실패/invalid1이다. 예산은 새 작업 admission과 요청을 제한한다. 이미 시작된 서버 적재·정리·복원은 예산을 넘길 수 있다. Ctrl+C/SIGTERM 뒤에는 정리와 원래 모델 적재에 시간이 필요하다. SIGKILL·전원 장애로 cleanup 기록이 남지 않은 경우 자동 재개하지 않으며, 컨테이너·메모리·서비스를 확인한 뒤 새 실행 디렉터리를 사용한다.

`--families mtp`, `prefix`, `stability` 또는 쉼표 조합으로 묶음을 선택할 수 있다. `--groups` 이름은 생성한 `plan.json`의 case.group에 있다. 개별 warm 조건만 골라 fresh 선행 조건을 생략하는 선택은 제공하지 않는다. `--restarts 1`은 하네스 점검용 탐색이며 채택 검증 완료로 해석하지 않는다.

## 입력과 지표

`plan --trace <파일>`은 원본 trace의 스냅샷을 계획에 포함한다. 기본 생성된 `trace-template.json`을 형식 참고로 사용한다.

- `version`:1, `source`:synthetic 또는 captured. 실제 캡처 자료일 때만 captured로 표시한다.
- `traces.dialogue`, `traces.code`: 각각2–20개 대화 스냅샷. 각 스냅샷은 `messages`, `metadata_original`, `metadata_stable`을 가진다.
- messages는 system으로 시작하고 user로 끝나는 일반 텍스트 메시지다. 원시 tool call·이미지·오디오 trace는 직접 지원하지 않는다.
- original은 메시지를 그대로 사용한다. stable은 첫 system 메시지에 정확히 한 번 있는 `metadata_original`만 `metadata_stable`로 치환한다. 의미에 영향을 주지 않는 메타데이터를 지정해야 한다.
- prefix는 고정 이력 재생 후 마지막 실제 생성 답변을 붙여 `followup`을 보낸다. 이 단계와 첫 턴은 replay TTFT 그래프에서 제외하고 원본에는 남긴다. cache block 경계나 상태 동등성을 자동으로 통과 판정하는 품질 시험은 아니다.
- MTP는 같은 자연어/코드 입력, temperature0·thinking-off·출력 상한256으로 비교한다. EOS가 허용되므로 실제 출력 길이·해시·종료 사유를 함께 기록한다. mixed는 짧은 P512/O512 요청1개 또는3개에 긴 P8K/32K/128K/O64 요청1개를 주입하며 고정 길이를 검증한다.
- fresh는 첫 workload1파형, warm/MTP는 워밍업1파형 후 `--samples`(기본3)파형이다. cache salt로 새 요청을 분리하고 실제 cached tokens0을 검증한다. prefix는 동일 세션 salt를 재사용하며 cache-off는 별도 서버 옵션으로 실행한다.
- stability는 기본 조건당300초의 closed-loop 부하다. `--soak-seconds`로 늘릴 수 있다. 5분 결과를 장시간 안정성 인증으로 해석하지 않는다. 지속 부하 처리량에는 파형 사이의 입력 준비 시간도 포함한다. 다른 묶음은 측정 파형 wall time으로 계산하며 워밍업은 제외한다.
- 개별 요청 TTFT는 HTTP·서버 대기를 포함한다. 통제용 `/tokenize` 준비는 일반 파형 시간 밖이다. 외부 요청 도착률·FIFO queue 실험과 동일하지 않다. p95는 해당 집계의 유효 관측100개 이상일 때만 제공하며, chunk gap을 토큰 ITL로 부르지 않는다.

## 산출물

`report/conditions.csv`는 선택된 모든 조건×라운드의 상태와 지표를 포함한다. pending/failed/invalid 성능값은 빈 값이며0으로 채우지 않는다. `report/summary.json`과 `report/README.md`에는 완료 범위·입력 출처·실행 모드가 있다.

PNG와 SVG를 각각 저장한다.

| 그래프 | 내용 |
|---|---|
| mixed-gap | 긴 입력 간섭 시 짧은 스트림 최대 간격 |
| mixed-long-ttft | 새 긴 입력의 첫 응답 지연 |
| mixed-completion | 혼합 요청 전체 완료시간 |
| mtp-throughput | 대화/코드·동시성별 합산 처리량 |
| prefix-ttft | original/stable·cache on/off의 replay TTFT |
| stability-memory | 지속 부하 중 MemAvailable 시간 변화와8GiB 가드 |

비교 그래프의 점은 기동별 통계의 중앙값, 오차 막대는 기동 간 최소–최대 범위이며 신뢰구간이 아니다. 서버를 정리한 뒤 그룹마다 그래프를 갱신하고 종료 시에도 갱신한다. 모의 backend와 합성 입력은 그림 하단에 표시한다. 엔진 오류·메모리 가드·정리 실패가 발생한 그룹은 성공 그래프에 넣지 않는다.

`invocations/` 아래에 시도별 실행 인자, 서버/메모리 로그, metric snapshots, 요청/응답·SSE, 조건별 결과, 종료·복원 근거가 남는다. 요청이 취소되면 취소 기록을 저장하지만 기존 stream parser가 반환하지 않은 중간 SSE까지 복원할 수는 없다. `state.json`은 원자적으로 교체한다. 서비스 복원은 HTTP와 Qwen `2+2 → 4` 응답으로 확인한다.

## 기존 실측 그래프

새82조건을 실행하지 않고 이전 실측만 그릴 수 있다.

```sh
nix develop -c ./scripts/validate-thor.sh plot-exploration \
  --input runs/thor-exploration-20261119/analysis.json \
  --out runs/thor-validation-harness-20261120/prior-figures
```

`exploration-throughput`·`exploration-interference`의 PNG/SVG, CSV, 입력 SHA를 기록한 provenance가 생성된다. 이 그림은11월19일 탐색값이며 새 검증 캠페인 완료를 의미하지 않는다.

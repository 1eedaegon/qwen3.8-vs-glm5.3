# 네 모델 재측정 계획 — 2026-11-10

사용자 요청에 따라 현재 저장된 네 구성을 같은 고정 평가로 새로 측정한다. 기존 결과를 새 측정값으로 재사용하지 않는다. 실행 증거는 `runs/four-models-20261110/`에 저장한다.

| 순서 | 구성 | 실행 도구 |
|---|---|---|
| 1 | Qwen IQ3 + DFlash Q8, n=2 | Round6 stage.py |
| 2 | GLM IQ1 + DFlash Q8, n=5, DIO | Round6 stage.py |
| 3 | DeepSeek IQ1 + DSpark Q8, n=5, CPU MoE 12, expert cache 2048 MiB | DeepSeek optimize.py |
| 4 | Nemotron 3.5 Lightning NVFP4, FP8 KV, draft off | Nemotron campaign.py |

각 구성에서 속도 → Chat18 → coding3 순으로 실행한다. 속도는 P512/O256/C1, context 1024, 서버당 warmup 2회와 측정 6회, 새 서버 3회다. Chat18은 context 4096에서 정확도 12문항·추출 2문항·비채점 4문항, coding3은 context 16384에서 동일한 격리 실행기와 과제 3개를 사용한다. 기존 seed, 온도, 평가기, 이미지 및 모델 revision을 유지한다. Qwen/GLM 속도 설정은 별도 복사본에서 max_runs와 repeats만 3으로 늘린다. 총 20회 서버 실행을 예상한다.

GPU 서버는 한 번에 하나만 실행하고 매번 메모리 반환을 확인한다. 기존 6 GiB 시작 여유와 4 GiB 실행 중 가드를 유지하며 OOM 변화와 정책 복원을 기록한다. 기존 `agent-app` 컨테이너는 그대로 둔다. 모델 다운로드, 삭제, 클록 변경, OpenCode 기본 모델 변경은 하지 않는다.

결과는 생성 속도(서버별 중앙값의 중앙값 및 범위), warm TTFT, 정확도, 추출, 코딩 성공/총시간, 최소 MemAvailable을 함께 보고한다. 서버 시작 시간은 TTFT와 분리한다. 모델별 tokenizer·양자화·런타임이 다르므로 모델 구조만의 인과 비교로 해석하지 않는다. 실행 순서를 고정한 관측 비교이며 CPU/GPU 클록은 고정하지 않는다. 정확도 실패는 그대로 기록하고 다음 모델을 진행한다. 실행 또는 메모리 반환 실패는 원인을 확인한 뒤 진행하며 실패 기록을 지우지 않는다. 긴 실제 OpenCode 프롬프트와 최대 컨텍스트 부하를 검증한 결과로 확대하지 않는다.

## 실행 중 기록한 변경

DeepSeek 첫 속도 시도는 가중치 로딩 중 MemAvailable이 2.04 GiB로 내려가 기존 가드에 의해 종료됐다. 호스트 OOM 증가는 없었고 메모리 반환을 확인했다. 이전 성공 실행과 launch argv·GPU 전원·min_free 정책이 일치했다. 원인을 확정할 수 없어 같은 설정과 가드를 유지한 재시도 1회를 별도 디렉터리 `deepseek-screen-retry1`에서 시작했다. 실패한 최초 시도는 삭제하지 않으며 속도 표본에 포함하지 않는다. 재시도 결정은 실행 전 `deepseek-retry-decision.json`에 기록했다. 이로 인해 예정된 20회 외에 로딩 실패 시도 1회가 추가됐다.

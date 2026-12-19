# Qwen / Inkling 비교 산출물

2026-11-26 Jetson Thor에서 동일 UTF-8 입력과 고정256 출력 토큰으로 실행한 비교의 표·그래프 재생성 코드다. 고정 길이54표본을 확보했다. 각 모델의3회차는 호스트 재부팅 뒤 재개했으며, 안정성 통과를 의미하지 않는다.

```bash
PYTHONPATH=. python docs/analysis-assets/20261126-qwen-inkling/render.py
```

`httpx` 및 `matplotlib`이 필요하다. 입력은 저장소의 `runs/qwen-inkling-compare-20261126/`이다. `campaign.py`, `protocol.json`, `prompts.json`, 기동별 `bootstrap.py`, `launch.json`, `server.log`, `memory.jsonl`, 각 요청 JSON이 실행 근거다. 원자료는 Git 추적 대상이 아니다.

- `requests.csv`: cold/warmup/measurement를 분리한 요청별 지표. 응답 본문과 reasoning 원문은 내보내지 않는다.
- `memory.csv`: 기동별 호스트 가용 메모리. GPU 전용 메모리 사용량으로 해석하지 않는다.
- `summary.json`: 기동별 중앙값을 동일 가중치로 집계한 결과와 메모리 관측.
- `comparison.png`, `comparison.svg`: 지연·SSE 기반 생성 속도 추정·가용 메모리 비교.

모델·토크나이저·양자화·엔진·speculative 설정이 다르다. 성능 구성 비교이며 정확도, 출력의 완결성, 순수 커널 처리량 평가가 아니다. 32K는 서버 설정 상한이며 실제 최대 입력 시험이 아니다. 오차 막대는 세 기동 중앙값의 최솟값~최댓값이며 신뢰구간이 아니다.

`answer-probe.json`은 Inkling 자연 종료 확인의별도1기동 결과다. `protocol.json`·`prompts.json`은 정확한 입력과 조건이며 `resume-metadata.json`에는 재부팅 후 재개 구간을 기록했다. [해석과 제한](../../QWEN-INKLING-COMPARISON.md)을 함께 읽는다.

# Qwen / GLM 요소별 비교 그림

## 목적과 범위

이미 종료한 실험의 원자료로 속도, 첫 토큰 대기, 서버 보고 시간, 코딩 작업량,
답변 품질, 메모리 여유를 나란히 보여준다. 새 모델 실행이나 환경 변경은 하지 않는다.
Qwen IQ3와 GLM IQ1의 비교는 실제 구성 비교이며 모델 구조만의 효과로 해석하지 않는다.
같은 모델의 off / MTP / DFlash 비교도 초안 정밀도와 길이가 함께 달라지는 설정 비교다.

## 구성

- `data/`: 원자료 경로와 SHA256을 포함한 JSON 및 CSV. R6 반복·탐색, R7 반복·탐색을 구분한다.
- `render.py`: Matplotlib로 PNG와 SVG를 만든다. 각 그림에 단위, 표본 수, 비교 범위를 쓴다.
- `test_render.py`: 데이터 선택·집계, 원자료 무결성, 그림 생성과 잘못된 입력의 거부를 확인한다.
- `figures/`: README와 분석 문서에서 바로 볼 수 있는 정적 그림.
- `../../BENCHMARK-COMPARISON.md`: 그림 해석과 다음 실험의 우선순위.

## 집계 규칙

R6 선정 설정은 새 서버 3회의 서버별 통계 중앙값을 대표값으로 사용한다.
범위 표시는 그 세 값의 최소–최대이며 신뢰구간이 아니다. 최초 선별 실행도 포함한다.
클라이언트 TTFT, 서버 prompt/predicted 시간, SSE 추정 decode를 섞지 않는다.
코딩과 답변 평가는 각 설정에서 한 번 실행한 결과이며 반복 오차막대를 붙이지 않는다.
코딩 완료시간은 최종 `coding-agent.json`을 기준으로 한다.
과거 진행 기록과 약 1ms 차이가 있으므로 기존 실험 산출물은 고치지 않는다.
호스트 `MemAvailable`은 가중치 크기나 모델 VRAM 사용량이 아니다.
기존 프로파일의 추정 바이트/커널 시간으로 구한 대역폭을 DRAM 카운터 실측으로 쓰지 않는다.

## 구현·검증 순서

1. 기존 하네스와 결과를 재사용하고 원자료 경로·해시를 고정한다.
2. 집계·입력 검증에 대한 테스트를 먼저 작성하고 실패를 확인한다.
3. Matplotlib 공식 grouped-bar/errorbar 예제를 참고해 작은 렌더러를 작성한다.
4. 원자료 대조, 테스트 및 그림 육안 검사를 수행한다.
5. 별도 검토자가 데이터·비교 범위·남은 연구 공백을 확인한다.
6. README에 그림과 결론을 연결하고 서명 커밋으로 보관한다.

참고: [Matplotlib grouped bars](https://matplotlib.org/stable/gallery/lines_bars_and_markers/barchart.html),
[errorbar](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.errorbar.html).
GitHub의 관련 저장소·예제 검색도 수행했으며 이 저장소에 기존 그림 생성기는 없었다.

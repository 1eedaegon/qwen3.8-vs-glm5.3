# 비교 그림과 재생성

[한국어 해석](../../BENCHMARK-COMPARISON.md) · [측정 범위](../../BENCHMARK-FACTOR-COVERAGE.md) · [남은 구현·연구](../../INFERENCE-RESEARCH-GAPS.md)

기존 R6·R7 결과와 초기 프로파일을 다시 정리한 자료다. 이 디렉터리의 도구는 모델 서버나 GPU 벤치를 실행하지 않는다.

| 그림 | PNG | SVG |
|---|---|---|
| 속도·TTFT·코딩 시간·답변 검사 | [보기](figures/01-overview.png) | [확대·편집](figures/01-overview.svg) |
| 서버 timing·요청 구간·메모리 여유 | [보기](figures/02-phases-memory.png) | [확대·편집](figures/02-phases-memory.svg) |
| 코딩 요청 수·생성 토큰·완료시간 | [보기](figures/03-coding.png) | [확대·편집](figures/03-coding.svg) |
| 같은 n3의 초안 Q4/Q8 | [보기](figures/04-draft-quantization.png) | [확대·편집](figures/04-draft-quantization.svg) |
| R7 Qwen의 SGLang / Nemo off | [보기](figures/05-r7-qwen-stacks.png) | [확대·편집](figures/05-r7-qwen-stacks.svg) |
| 초기 커널 프로파일·바이트 추정 | [보기](figures/06-historical-profile.png) | [확대·편집](figures/06-historical-profile.svg) |
| 초기 KV·스레드·배치·CPU 배치 옵션 | [보기](figures/07-earlier-options.png) | [확대·편집](figures/07-earlier-options.svg) |

## 실행

저장소 최상위에서 Python3.12 환경으로 실행했다. 그림을 만드는 데 NVIDIA 드라이버나 모델 가중치는 필요하지 않다.

```bash
python3 -m venv /tmp/thorbench-figures
/tmp/thorbench-figures/bin/python -m pip install -r docs/analysis-assets/20261109-qwen-glm/requirements.txt
/tmp/thorbench-figures/bin/python docs/analysis-assets/20261109-qwen-glm/render.py
```

기존 그림을 보존하며 확인하려면 마지막 명령에 `--output /tmp/thorbench-figure-preview`를 붙인다.

```bash
/tmp/thorbench-figures/bin/python docs/analysis-assets/20261109-qwen-glm/audit_data.py
/tmp/thorbench-figures/bin/python -m pytest docs/analysis-assets/20261109-qwen-glm -q
```

커버리지까지 확인하려면 pytest 명령 뒤에 `--cov=docs/analysis-assets/20261109-qwen-glm --cov-config=docs/analysis-assets/20261109-qwen-glm/coverage.ini --cov-report=term-missing`를 붙인다. 테스트 파일 자체는 커버리지 분모에서 제외한다.

렌더러는 읽기 전에 [그림 입력 manifest](data/render-inputs.json)의 SHA256을 확인한다. `audit_data.py`는 그보다 앞 단계인 R6·R7 원자료의 해시와 주요 집계를 검증한다. 그림의 입력을 의도적으로 갱신할 때는 원자료 검증을 거쳐 manifest도 함께 갱신해야 한다. 기본 재생성은 대용량 로컬 trace를 요구하지 않는다.

## 데이터의 경계

`comparison.json`과 CSV는 R6 선정6개·초안 Q4/Q8 탐색4개, R7 반복2개·단발 참고2개를 분리한다. 코딩은 R6의6개와 R7의2개 설정이다. 단발 값을 반복값의 범위에 섞지 않는다. R7 단발2개 및 Chat 관찰값은 데이터에 남기되 선정 두 구성의 그래프에 합치지 않았다.

- `screen_profiles.csv`: 서버별 통계의 중앙값·최소·최대, TTFT와 e2e·서버 timing·SSE 추정값을 별도 열로 보관한다.
- `screen_servers.csv`, `screen_requests.csv`: 서버 및 요청 단위 숫자와 원문 참조.
- `coding_profiles.csv`, `coding_tasks.csv`: 최종 완료시간, 요청·토큰·도구 수와 중간 실패·최종 통과를 구분한다.
- `quality_profiles.csv`, `quality_cases.csv`: 정답 검사12개, 정보 추출2개, 채점하지 않은 응답을 구분한다.
- `configurations.csv`, `sources.csv`: 실제 설정과 원자료 경로·SHA256.
- `historical-profile.json`: 초기 trace의 요약값과 근거. 큰 원본 CSV는 로컬 보관 여부를 명시했다. 작은 summary/types/steps 파일은 저장소에 포함한다.
- `factor-coverage.json`: 초기 실험까지 거슬러 본 요소별 성공·실패·미측정 범위. 성능 숫자를 대신하는 점수표가 아니다.

R1의 `state`·`launch` 원문 중 저장소에 포함되지 않은 항목도 있다. 이 자료의 경로·SHA와 재집계값은 `factor-coverage.json`에 보존했지만, 원문 전체를 다시 감사하려면 로컬 보관본이 필요하다. 위 `audit_data.py`가 검증하는381개 원문은 R6·R7 범위다. 초기 그림 재생성은 저장한 집계값으로 가능하며, 이를 초기 원문 전체가 공개됐다는 뜻으로 읽지 않는다.

그림의 색은 Qwen과 GLM의 **측정 구성**을 가리킨다. 본체 양자화가 다르므로 모델 구조만의 순위가 아니다. 반복3회의 선은 관측 범위이고 신뢰구간이 아니다. 코딩·품질은1회 suite이며, 서버 기동·클라이언트 TTFT·GPU 커널·도구 실행을 같은 시간으로 취급하지 않는다.

그래프 생성은 Matplotlib3.11.2의 일반 bar/errorbar API를 사용했다. 함수 사용법은 [공식 예제](https://matplotlib.org/stable/gallery/lines_bars_and_markers/barchart.html)와 [errorbar 문서](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.errorbar.html)를 확인했다. 그림 텍스트는 배포 시 폰트 차이를 줄이기 위해 Matplotlib의 DejaVu Sans를 쓴다.

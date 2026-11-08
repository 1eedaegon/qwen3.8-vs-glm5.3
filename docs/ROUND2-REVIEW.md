# Round 2 실행 전 검토 — 2026-11-07

판정: **Qwen 짧은 입력·단일 스트림의 설정 선별에 적합**. 체크포인트 복구와 FP8 hybrid 준비가 완료된 뒤 실행한다. 범용 모델 품질이나 모든 문맥에서의 최적 설정을 판정하는 시험은 아니다.

## 검토한 설정

| 항목 | 확인 결과 |
|---|---|
| 후보 | 같은 FP8 hybrid와 고정 image digest에서 MTP 0/3/4 및 MTP4+graph5 네 가지 비교 |
| 입력·출력 | 서버 usage 기준 입력 512, 출력 256 토큰; C1, max-model-len 1024 |
| 샘플링 | temperature 0, ignore_eos=True, seed 20261104 고정 |
| 반복 | 동일한 측정 입력 6개를 서로 다른 서버 재시작 3회에서 반복; 후보 실행 순서는 회차별 섞음 |
| warmup | 재시작별 2회; C4에서는 슬롯 4개를 동시에 예열하는 2개 wave. 측정 시간에서 제외 |
| 시간 제한 | startup 1800초, 요청 600초. 기존 정상 startup 약 300–420초에 비해 충분한 여유 |
| 메모리 | resident 추정 77 GiB, 사전 reserve 6 GiB, 실행 중 MemAvailable 4 GiB guard; fraction은 가용량−12 GiB 기준, 최대 0.85 |
| 격리 | 한 서버씩 실행, 종료 후 메모리 회복·20초 안정화 확인, 다운로드 컨테이너 실행 중 측정 차단 |
| 주 지표 | TTFT 포함 요청별 e2e 중앙값. startup 시간은 별도 기록 |
| 목표 인정 | 서로 다른 3회 이상 재시작 각각의 C1 e2e 중앙값이 40 이상이고 모두 유효할 때만 YES |

근거: `thorbench/refine.py`의 `measured_config`, `qwen_cases`, `report_rows`; `runner.py`의 `schedule`, `engine_attempt`, `execute`; `engines.py`의 `generate`, `measure_workload`; `metrics.py`의 `summarize`, `qualify`.

## 검토 중 수정한 문제

`fresh_connections=True`가 vLLM 측정 client에는 전달되지 않아 선언된 정책과 실제 연결 설정이 달랐다. runner에서 engine client로 정책을 전달하고, True일 때 HTTPX의 keep-alive pool을 비활성화하도록 수정했다. 기본 False 동작은 유지했다. 로컬 HTTP/1.1 fixture로 실제 연결 재사용 여부와 runner 전달을 검증한다.

수정 후 관련 테스트 96개 통과, engines/runner/refine 합산 coverage 93.36%. 실제 GPU 벤치를 포함하지 않는 CPU·로컬 프로토콜 검증이다.

## 실행 전 상태와 해석 범위

- 검토 당시 원본 snapshot 다운로드가 진행 중이며 FP8 hybrid 경로는 아직 없었다. 원본 다운로드 완료와 pinned preparation script 성공, `checkpoint_files` 검증 후 측정한다. 준비 중인 상태는 모델 성능 실패가 아니다.
- 가용 메모리에 따라 실제 memory fraction이 달라질 수 있다. `launch.json`의 값과 `memory.jsonl`, tegrastats를 함께 확인하고, 메모리 압박이나 클럭·전력 상태가 달랐던 실행은 직접 우열 비교에서 분리한다.
- 6개의 고정 입력을 3회 반복하므로 18개 독립 입력은 아니다. 입력 일반화보다는 재시작 재현성 확인에 적합하다. 요청 6개로 산출한 p95는 사실상 최댓값이며 안정적인 tail 추정으로 해석하지 않는다.
- vLLM decode는 스트리밍 추정치다. MTP는 토큰을 묶어 전송하므로 SSE chunk gap을 토큰 간 지연으로 부르지 않는다. `/metrics` 조회 시간은 aggregate에 포함되지만 요청별 e2e에는 포함되지 않는다.
- 출력 hash로 동일 입력의 출력 변화 여부를 확인하고, 수락 길이와 step_ms를 함께 읽는다. 온도 0만으로 서로 다른 설정의 출력 동등성을 가정하지 않는다.
- screen 승자와 MTP0의 full 비교는 문맥·동시성 변화에 대한 후속 확인이다. MTP5/block48은 별도 호환성 재시도이며 1회 결과로 안정성이나 최적성을 확정하지 않는다.

이 검토에서는 GPU 작업이나 벤치마크를 실행하지 않았다.

## 첫 실제 결과 검토 — MTP3, 재시작 1회차

검토 대상은 `runs/round2-20261107/qwen-screen/attempts/1794026094536417252-qwen-radixark-vllm-nemoclaw-recipe--p512-o256-c1--r1/`의 저장된 기록이다. 직접 요청하거나 GPU 작업을 추가하지 않았다.

**판정: 프로토콜·산식·설정·메모리 회복 검증 통과.** 이 한 회차만으로 후보의 최종 순위나 40 tok/s 목표 달성을 확정하지 않는다.

| 검토 항목 | 실제 기록 |
|---|---|
| 요청 수와 토큰 | 측정 6개 전부 입력 512 / 출력 256; 출력 합계 1,536; status=ok, valid=true |
| 요청별 e2e tok/s | 38.9299 / 40.2360 / 33.0410 / 30.0344 / 40.9063 / 32.7062 |
| e2e 중앙값 | **35.9854 tok/s**; 각 요청의 `output_tokens / elapsed_s`를 재계산한 중앙값과 일치 |
| aggregate | **35.3402 tok/s** = 1,536 / 43.4632초; 요청별 중앙값과 구분 |
| TTFT | p50 0.5745초, p95 0.5871초; 최저 e2e 30.0344 tok/s |
| startup | 323.6659초; 측정 e2e에서 제외되어 별도 저장 |
| MTP 수락 | 요청별 검증 67–94단계, drafted=3×단계 수; 수락 길이 2.7128–3.8060 |
| 검증 단계 비용 | 클라이언트 decode 구간 / 검증 횟수 기준 83.3657–84.9447 ms; 수락 길이 변화가 속도 차이의 주된 관찰 요인 |
| 출력 hash | 6개 모두 64자리 SHA256 기록, 요청 간 hash는 서로 다름. 잘리지 않은 sample 2개는 재계산 hash도 일치 |
| smoke / warmup | smoke 출력에 `4` 확인. 서버 log의 completion POST 9개 = smoke 1 + warmup 2 + 측정 6; metrics GET 12개 |
| JIT 경고 | 첫 측정용 `/metrics` 조회 이전에만 존재; 측정 시작 이후 JIT 경고 없음 |
| launch | 이전과 같은 고정 image digest `sha256:582de206…00498`, MTP3, context 1024, C1, memory fraction **0.848** |
| 환경 | FP8 hybrid, PLE mmap, SM110 safe kernels, PIECEWISE graph 환경이 계획과 일치. 전후 nvpmodel 120W, GPU power/control=on, min_free_kbytes=2097152 |
| 메모리 | 실행 중 MemAvailable 최저 **11.7057 GiB**, 4 GiB 중단 기준보다 높음. 종료 후 기준 대비 약 0.34 GiB 이내로 회복 |
| 겹침·코드 | concurrent_download=false. manifest의 harness hash와 현재 측정 모듈 hash 일치 |

`checkpoints-ready.json`은 준비된 FP8 hybrid의 shard 206개와 index/config hash를 기록하며 launch의 모델 경로와 일치한다. manifest의 inventory에 표시된 `missing artifact`는 디렉터리를 GGUF 단일 파일 방식으로 조사하는 기존 inventory 결함이다. 실제 모델 누락 판정에는 사용하지 않았다.

종료 log에 `container removal ... already in progress`가 있지만, 최종 result의 release 기록에는 잔여 컨테이너 정리와 메모리 회복 성공이 남아 있고 다음 MTP4 실행이 시작됐다. 이 종료 경쟁 로그로 완료된 측정을 실패나 GPU crash로 분류하지 않는다.

MTP 카운터는 마지막 검증 묶음에서 출력 제한 이후 수락한 토큰도 포함할 수 있으므로 `accepted + steps`를 출력 토큰 수와 동일시하지 않는다. 긴 출력 4개는 sample이 512자로 잘려 hash를 원문으로 재계산할 수 없지만, 전체 출력 hash 자체는 저장됐다. 후속 재시작에서 동일 입력의 hash를 비교할 수 있다.

## MTP3와 MTP4 1회차 출력 비교

두 설정의 대응 요청 6쌍은 **전체 출력 hash 일치 0/6, 저장된 text_sample 일치 0/6**이었다. 두 결과 모두 정확히 입력 512 / 출력 256토큰이며 release까지 완료됐다.

고정 입력 조건은 manifest의 `fixed_seed=True`, seed 20261104, warmups 2, C1, requests_per_slot 6과 실행 코드로 확인했다. 측정 요청은 두 설정 모두 같은 tokenizer와 `20261104-2`부터 `20261104-7`까지의 salt로 생성된다. 서버로 전송하는 seed와 temperature=0도 같다. 원래 요청 token ID 자체는 result에 저장하지 않으므로 이는 설정·코드 경로에 근거한 확인이다. 검토 시점의 측정 모듈 hash도 manifest와 일치했다.

**SSE chunk 경계는 hash에 들어가지 않는다.** `engines.generate`는 각 chunk의 `choices[0].text`를 구분자 없이 합친 전체 문자열을 UTF-8로 인코딩해 SHA256을 계산한다. 같은 문자열을 다른 chunk 개수로 나눠 전달해도 hash는 같다. 실제 두 출력은 아래처럼 저장된 문자열 자체가 달랐다.

| 요청 | 최초 차이 위치¹ | MTP3 일부 | MTP4 일부 |
|---|---:|---|---|
| 1 | 39 | `bandwidth=91197` | `bandwidth=20000` |
| 2 | 50 | `bandwidth=10000` | `bandwidth=73690` |
| 3 | 25 | `observed=49999` | `observed=40000` |
| 4 | 365 | `and their limits/observed values` | `with limit and observed values` |
| 5 | 30 | `cache=50000` | `memory=60000` |
| 6 | 102 | `limit=1 observed=1` | `limit=100000 observed=100000` |

¹ 반환된 text_sample 처음부터 센 0-based 문자 위치. 표의 일부 문구는 차이 위치 앞의 문맥을 포함한다.

출력 차이의 내부 원인은 현재 기록만으로 특정하지 못했다. seed와 온도가 같다는 이유만으로 서로 다른 MTP 검증 길이가 동일 문자열을 생성한다고 가정할 수 없다. 또 두 launch의 memory fraction도 0.848(MTP3), 0.845(MTP4)로 달라, 실행 조건이 모든 항목에서 완전히 동일했던 것은 아니다.

이 hash 비교는 **문자열 동등성 여부**만 확인한다. 서로 다른 문장이 같은 수준의 정답일 수 있고, 같은 문자열이 반복돼도 정답이라는 보장은 없다. 현재 합성 continuation에는 정답·업무 성공 기준·품질 채점이 없으므로, 0/6이라는 결과로 품질 동일성이나 품질 저하를 입증할 수 없다.

MTP3와 MTP4의 e2e 중앙값은 각각 35.9854 / 35.1884 tok/s, aggregate는 35.3402 / 35.3022 tok/s다. MTP4의 요청별 수락 길이는 2.931–4.625, 단계 비용은 95.519–96.379 ms였다. 이 비교는 해당 입력 묶음에서 각 설정이 실제 생성한 출력의 지연 비교로 해석한다. 동일 출력의 순수 가속 효과나 품질을 통제한 우열 비교로 해석하지 않는다.

## 전체 screen 완료 검토 — 4개 설정 × 3회 재시작

`runs/round2-20261107/qwen-screen/state/`의 12개 기록과 대응하는 `attempts/` 12개를 모두 확인했다. 마지막 MTP3 3회차의 release까지 저장된 뒤 통계를 확정했다. **이 고정 입력·C1 screen에서는 MTP4 + graph5가 가장 빠르고, 40 tok/s 목표를 충족한 설정은 없다.**

아래 값은 각 재시작에서 측정한 요청 6개의 e2e 중앙값이다. 최종 중앙값과 CV는 이 재시작별 값 3개로 계산했다. CV는 표본 표준편차 / 평균이며 입력 전체에 대한 불확실성이나 신뢰구간이 아니다.

| 설정 | 1회차 | 2회차 | 3회차 | 3회 중앙값 | CV | 매 회차 ≥40 |
|---|---:|---:|---:|---:|---:|---|
| MTP0 | 17.8061 | 17.6507 | 17.7923 | 17.7923 | 0.485% | NO |
| MTP3 | 35.9854 | 35.5800 | 35.5954 | 35.5954 | 0.643% | NO |
| MTP4 | 35.1884 | 34.9190 | 34.8154 | 34.9190 | 0.551% | NO |
| **MTP4 + graph5** | **36.6743** | **36.3299** | **36.4831** | **36.4831** | **0.473%** | NO |

단위는 tok/s. graph5의 추가 인자는 `-cc.cudagraph_capture_sizes=[1,2,4,5,8]`이다. 이 표에서 승자의 중앙값은 MTP3보다 2.49%, MTP4보다 4.48%, MTP0보다 2.05배 높다. 이는 각 설정이 실제로 생성한 출력에 대한 관찰값이며, 동일 출력이나 업무 품질을 통제한 가속 배율은 아니다. 문맥 길이·동시성이 다른 workload에는 아직 일반화하지 않는다.

### 저장된 원본과 산식 검증

- 12개 전부 `status=ok`, `summary.valid=true`, release 기록 존재. state와 해당 attempt의 `result.json` 내용도 일치한다. 실패·누락 회차를 제외해 만든 순위가 아니다.
- 측정 요청 **72개 전부 512 입력 / 256 출력 토큰**, 회차당 출력 합계 1,536, 전체 출력 합계 18,432토큰이다. 각 회차의 e2e 중앙값을 `256 / elapsed_s`로, aggregate를 `1,536 / wall_s`로 재계산한 값이 저장값과 일치한다.
- 모든 서버 log에서 completion POST는 9회로 smoke 1 + warmup 2 + 측정 6과 일치한다. MTP0의 metrics GET은 회차당 6회, MTP 설정은 12회다. speculative counter가 없는 경우 요청 뒤의 추가 조회를 생략하는 기존 코드와 일치한다. 첫 측정용 metrics 조회 이후 JIT 경고는 없다.
- 12개 smoke 모두 16토큰을 생성하며 저장된 문자열에 `4`가 있다. 이는 가동·응답 경로 확인이며 수학·추론 품질 평가로 해석하지 않는다.
- MTP3/4/4+graph5의 모든 요청에서 drafted token 수는 MTP 길이 × 검증 단계 수와 일치한다. 같은 설정·입력의 speculative counter도 재시작 간 동일하다.
- 동일한 FP8 hybrid 경로와 고정 image digest `sha256:582de206cd5f6cde5d47f6922285c8784c3ba6c154561a1d57a24db786b00498`를 사용했다. 실제 fraction은 MTP0 0.847/0.844/0.845, MTP3 0.848/0.844/0.847, MTP4 0.845/0.846/0.846, graph5 0.846/0.846/0.846이었다.
- 전후 snapshot 모두 120W, GPU power/control=on, min_free_kbytes=2097152이며 `concurrent_download=false`다. 전체 실행 중 MemAvailable 최저는 9.7974 GiB로 4 GiB guard보다 높다. 종료 후 가용량은 각 실행 전 기준에서 −0.340~+0.398 GiB 범위로 회복했다. startup은 260.28~323.67초이며 e2e에서 제외됐다.

현재 `client.py`, `matrix.py`, `metrics.py`, `engines.py`, `runner.py`, `config.py`를 순서대로 연결해 재계산한 SHA256은 manifest와 같은 `c9a8ec0b5334cb4511c9d00265541060a897b981a840478764955efa747fd9fd`다. 저장된 config·suite·selection·cases·prompt hash·harness hash로 재계산한 fingerprint도 `11001f79bb44e52a2ba5a6e2c2b8c24b0a4af46c8ef2dec22638146a732f3988`과 일치한다. 이는 fingerprint 대상 측정 코드와 설정의 freeze 확인이며, 해당 목록 밖의 모든 환경 파일이 불변이었다는 증거는 아니다.

### 출력의 재시작 재현성과 설정 간 차이

**네 설정 각각에서 동일한 요청 위치 6개의 전체 출력 SHA256이 재시작 3회 모두 일치했다.** 각 설정의 재시작 쌍 (1,2), (1,3), (2,3) 각각 6/6, 즉 18/18 쌍별 비교가 일치한다. 전체 72개 hash 형식이 유효하고, 512자 미만으로 잘리지 않은 sample 21개는 원문 SHA256 재계산도 일치한다. 나머지는 전체 문자열이 저장되지 않았으므로 sample만으로 hash를 재검증하지 않았다.

설정 간에는 MTP4와 graph5의 **2번째 요청만** 같아 1/6이 일치하며, 나머지 설정 쌍은 모두 0/6이다. 설정 내부 재현성이 높더라도 설정 간 출력 동등성을 의미하지 않는다. hash는 문자열 동일성만 측정한다. 정답·업무 성공 기준이 없는 합성 continuation이므로 이 결과로 일반 품질의 동일성·개선·저하를 판단하지 않는다.

### 측정 변동과 해석 제한

MTP0 3회차의 요청 5·6은 22.1271 / 24.3346 tok/s로 앞 네 요청의 17.63~17.85보다 빨랐다. 출력 토큰 수와 hash는 이전 반복과 같고, wall 79.9231초는 요청 elapsed 합 79.8492초보다 길어 시간 산식은 정상이다. 이 때문에 aggregate는 19.2185 tok/s로 앞선 두 회차의 17.7954 / 17.6422보다 높지만, 주 지표인 요청별 중앙값 17.7923은 앞선 회차와 일관된다. 해당 끝부분 tegrastats의 GPU 전력도 약 25~26W로 앞선 반복의 약 21W보다 높았다. GPU·EMC 주파수 시계열이 이 로그에 없어 원인을 특정할 수 없다.

측정 중 가벼운 CPU source inspection과 저장된 결과 읽기가 일부 겹쳤을 가능성은 있다. `concurrent_download=false`는 모든 CPU·디스크 활동의 부재를 증명하지 않으며, 이 활동의 성능 영향을 별도로 측정하지 않았다. CPU 검토의 미세한 간섭 가능성과 위 요청 수준 변동을 기록하되, 그것이 특정 속도 변화의 원인이라고 단정하지 않는다. 네 후보의 순위와 좁은 반복 변동은 이 호스트·고정 입력에서의 관찰이며 일반 품질이나 모든 상황의 최고 속도 주장과 구분한다.

### 후속 text-only 운영 스크립트 검토

`runs/round2-20261107/text-only.py`는 완료 screen 승자의 기존 인자를 보존하며 `--language-model-only`를 추가하고 별도 stage에서 1회 재시작 × 6요청을 실행하도록 구성됐다. 동일한 측정 helper, SIGTERM 처리·복원, MemoryPolicy context, 18080 포트 lock과 서버 release 경로를 재사용한다. `finalist()` 자체는 모든 후보의 완료를 요구하지 않으므로 부모 운영자가 12개 state·release와 screen child 종료를 확인한 후 실행한다.

runner는 가용량에서 매번 fraction을 다시 계산하므로 추가 flag 외에 실제 memory fraction이 달라질 수 있다. 두 launch의 fraction을 확인해야 한다. **fraction이 같아도 vision encoder 제거로 남는 예산이 KV cache로 재할당되면 steady RAM 절감은 보장되지 않는다.** 실제 baseline MTP4 1회차 log는 총 예산 103.79 GiB, weights+non-torch 86.87 GiB, peak activation 1.6 GiB, CUDA graph 0.32 GiB, KV 15.31 GiB를 별도로 보고한다. 따라서 weight loading 시간·할당, encoder profiling, 전체 startup, startup peak와 KV 예약을 포함한 steady 상태를 구분한다. 전체 구간의 MemAvailable 최솟값 하나를 steady 사용량으로 부르지 않는다. 한 번의 후속 실행은 탐색 결과이며 3회 재시작 재현성이나 균형 잡힌 동시기 A/B를 대신하지 않는다.

이 전체 검토는 저장된 파일의 CPU 분석과 본 문서 갱신으로만 수행했으며, 측정 코드 수정이나 추가 GPU 작업은 하지 않았다.

## 전체 실행 종료 후 최종 감사 — 2026-11-07

부모 실행 기록의 17:55:58 KST queue 종료·`qwen-full` exit 0 이후 저장된 state와 release를 다시 확인했다. **유효 실행은 32회, 측정 요청은 264개다.** 마지막 MTP0 P2048/O256/C4까지 포함한다. 최종 집계·파일별 해시·독립 재계산 결과는 final-harness-review.json에 보존했다.

| 단계 | 유효 state / 전체 state | 측정 요청 | 실제 시도 디렉터리 |
|---|---:|---:|---:|
| Qwen screen 4설정 × 3재시작 | 12 / 12 | 72 | 12 |
| Qwen GGUF | 3 / 3 | 18 | 3 |
| GLM GGUF | 3 / 3 | 18 | 3 |
| MTP5 추가 탐색 | 1 / 1 | 6 | 1 |
| text-only 추가 탐색 | 1 / 1 | 6 | 1 |
| graph5·MTP0 full 6 workload씩 | 12 / 12 | 144 | 12 |
| FP4-Local baseline·MTP3 | 0 / 2 | 0 | 6 |
| 합계 | **32 / 34** | **264** | **38** |

FP4의 6번은 두 실패 설정의 기동 재시도다. 유효 측정이나 3회 성능 재현성으로 세지 않는다. 표의 실제 시도 수는 이 7개 benchmark stage에 한하며 Edge·Strata 등의 별도 설치/호환성 진단은 포함하지 않는다. 유효 state 32개 모두 release 기록이 있고 `concurrent_download=false`다. 이것이 모든 CPU·디스크 활동의 부재나 간섭 영향이 0임을 증명하지는 않는다. 측정 출력 토큰 합계는 **70,656**으로 최종 종료·호스트 기록과 일치한다. 해당 기록은 관리 컨테이너가 남지 않았고 GPU가 정상이며, MemoryPolicy의 임시 설정이 GPU power/control `auto`, min_free_kbytes `45390`으로 복원됐음을 기록한다. 120W power mode는 유지됐다.

### 하네스 freeze와 개발 검증

7개 stage manifest 모두 현재 `client.py`, `matrix.py`, `metrics.py`, `engines.py`, `runner.py`, `config.py`를 순서대로 연결한 SHA256 `c9a8ec0b5334cb4511c9d00265541060a897b981a840478764955efa747fd9fd`와 일치한다. 각 manifest의 config·suite·selection·cases·prompt hash·harness hash로 다시 계산한 fingerprint도 7개 모두 일치한다. **이 freeze 증거는 열거한 6개 측정 모듈의 범위다.** `runtime.py`, `containers.py`, `refine.py`와 모든 외부 환경·의존성까지 해당 해시로 검증했다고 주장하지 않는다.

code-validation.json의 **218 tests passed, 전체 coverage 82.59%**를 tests.log 원문 마지막 결과와 대조했다. 원문 SHA256은 `a4d2cc41859ec017d189aabf09d7df03f9b471675dd99c29ebe0726c27609c7f`다. 전체 coverage가 80% 기준을 넘었으며, 모든 개별 모듈이 80% 이상이라는 뜻은 아니다. 모의 서버·프로토콜 테스트를 실제 GPU 성능이나 모델 품질의 증거로 사용하지 않는다. 이번 최종 감사에서는 테스트를 다시 실행하거나 core 코드를 수정하지 않았다.

Safetensors stage manifest의 `inventory`에는 directory를 일반 GGUF artifact helper가 처리하지 못해 `missing artifact`로 표시한 항목이 있다. 실제 파일 부재를 확정하는 근거로 해석하지 않는다. 원본·hybrid 준비 검증, FP4 21 shard 검증, 실제 launch·모델 로드 결과가 별도로 존재한다. 이 표시 한계를 숨기기 위해 기존 manifest를 고치지 않았다.

### 최종 판정과 남은 한계

누적 report의 **22개 설정/workload 행**을 state 원본에서 독립 재계산했다. 회차별 e2e, 재시작 중앙값, 유효 개수와 목표 판정이 모두 일치한다. 서로 다른 3회 이상 재시작이 모두 유효하고 각 회차의 유한한 **C1 e2e 중앙값 ≥40**을 요구하는 조건을 통과한 설정은 **0개**다. 최고 단기 후보는 여전히 graph5의 3재시작 중앙값 36.48 tok/s이며, 목표 달성으로 표시하지 않는다.

full의 12개 workload는 각각 1회 재시작으로 실행한 탐색 결과다. 두 설정 모두 32K 입력의 실제 context 33,280을 통과했지만 장문·C4의 3회 재현성이나 품질은 아직 평가하지 않았다. C4의 aggregate 처리량을 단일 요청 e2e 또는 40 tok/s 목표와 혼동하지 않는다. 상세 수치와 비교는 full 검토, 실제 재현 설정은 [설정 문서](ROUND2-SETTINGS.md)에 둔다.

합성 continuation, 고정 출력 길이, prefix caching 활성화와 warmup 조건에서 얻은 결과다. 서로 다른 모델·양자화·tokenizer와 설정별 출력 차이가 있으므로 업무 정답률·품질 동등성이나 모든 요청에서의 최적 설정으로 일반화하지 않는다. 완전한 GPU/EMC 주파수 시계열 및 작업 전체 에너지 비교도 확보하지 않았다. FP8 KV는 소스 검토만 수행했으며 실제 성능·정확도는 미측정이다. KV-auto의 32K 실측이 성공했으므로 이를 FP8 KV로 해결한 용량 실패 사례로 바꾸어 서술하지 않는다.

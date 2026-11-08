# Round6 GLM DFlash2 패치와 실행 전 검토

2026-11-08, Qwen 평가가 진행 중인 시점의 기술 검토 기록이다. **GLM 패치 이미지 빌드와 소스·설정 검토는 완료됐고, 이 문서를 작성한 시점에는 GLM 실제 추론이 아직 시작되지 않았다.** 아래 확인 항목은 실행 계획이며 통과 결과가 아니다. 이 검토에서는 서버·GPU·빌드·다운로드·CPU 테스트를 실행하지 않았다.

사용 명령과 설정 선택은 [Round6 설정 안내](ROUND6-SETTINGS.md)를 따른다. 과거 GLM 준비 기록의 빌드 전 상태와 수동 `mtp:0` 설명은 당시 기록이다. 현재는 **Round6 wrapper, `spec_method:dflash`, 양수 `mtp` 개수, 실제 DFlash 파일을 넣은 `artifacts.mtp`**를 사용한다. 수동 speculative 인수를 `server_args`에 추가하지 않는다.

## 빌드와 feature 위치

| 항목 | 고정 값 / 확인 상태 |
|---|---|
| 원본 소스 | `ggml-org/llama.cpp@13ec8f614cfef964fe97bbf872bc436dbc484a1f` |
| 기반 image | `sha256:68b923110f886bb17d54349c430d94cd029de5525859f0ec751cef3cc5de3412` |
| GLM 비교용 image | `sha256:123c19851215489496d52dcc6bf16d515f8edb85662280bfa66ea2ea41bb8797` |
| 패치 SHA256 | `3729199a5fbbd916d235b64e5404e1d5d0e28a20a6969dbc10500709af0e63a9` |
| 수정 후 GLM 소스 SHA256 | `b09a2aab9521b3940b2d58986fde7af5e450f4b4daca23bb668ecea73012328e` |
| 빌드 | 기존 CUDA13/SM110 캐시에서 `llama-server` 증분 빌드 성공; root가 수행 |

빌드 영수증, 소스 독립 검토, [패치](../runs/round6-20261108-dflash/runtime/glm5-next-dflash-capture.patch), [Dockerfile](../runs/round6-20261108-dflash/runtime/Dockerfile.glm-dflash)에 근거가 있다. 빌드 성공과 architecture110 설정은 실제 DFlash 추론 성공을 대신하지 않는다.

패치는 GLM trunk의 각 층 입력에서 요청된 feature만 `res->t_layer_inp`에 등록한다. 원래 존재하던 `build_hc_mean()`은 `[4096,4,tokens]`의 네 mHC stream을 평균내 `[4096,tokens]`를 만든다. MTP graph는 수정하지 않았으며 해당 feature 요청이 없으면 추가 tensor 연산을 만들지 않는다. [고정 GLM 소스](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfef964fe97bbf872bc436dbc484a1f/src/models/glm5-next.cpp#L361), [같은 엔진의 Qwen input capture](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfef964fe97bbf872bc436dbc484a1f/src/models/qwen4exp.cpp#L497).

원본 draft의 완료된 층 ID는 `[5,14,24,33,42]`이고, GGUF input tap은 `[6,15,25,34,43]`이다. 예를 들어 층6의 입력은 층5의 출력이다. converter의 `+1`과 패치 위치가 일치한다. ik_llama의 출력 callback용 감산을 여기에 복사하지 않는다. [원본 HF config](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2/blob/bf582e4eacc1810f76656d1811693ff6c6737d2a/config.json), [고정 converter](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfef964fe97bbf872bc436dbc484a1f/conversion/qwen.py#L897), [ik_llama 변경](https://github.com/ikawrakow/ik_llama.cpp/pull/2761/files).

기존 동일 IQ1 target의 R5 loader 기록은 hidden4096, mHC4, trunk45층, 전체46층, NextN1층을 보여 준다. 따라서 이번 다섯 tap은 모두 trunk 내부다. 이 패치가 최종 trunk 출력 tap45를 요구하는 다른 drafter까지 지원한다는 뜻은 아니다. 이후 같은 구조를 확인한 Round6 target loader 로그를 저장소에 함께 보관한다.

## GGUF와 메모리 대조

Q4_K_M GGUF에서 실제로 읽은 값은 다음과 같다. **`block_count=5`는 draft transformer 층 수이고, `block_size=8`은 토큰 블록 크기다.** 둘을 모두 “8개 층”으로 해석하면 안 된다.

| 항목 | 값 |
|---|---|
| architecture | `dflash` |
| draft 층 / 토큰 블록 | `block_count:5` / `block_size:8` |
| feature taps / hidden | `[6,15,25,34,43]` / 4096 |
| `fc.weight` GGUF shape | `[20480,4096]`; 다섯 feature의 결합 폭과 일치 |
| selector | rank256, top-k16; predecessor/successor shape `[256,154880]` |
| mask token | 154856 |
| target/draft vocab | 154880개, 어휘 SHA256 `3a6e8d9fb543417d790e49e5333e9b63be4ab35e651e9f4d9e34a9507bd79915` 일치 |

Q4 header 기록, target/Q4 tokenizer 기록을 대조했다. 이 tokenizer 기록은 경로에 표시된 Q4 파일의 감사다. Q8까지 자동으로 확장해서 해석하지 않는다.

두 draft는 `Anbeeld/GLM-5.3-Flash-DFlash2-GGUF@f3569acb7f9cee95e66d24442d75536eb00ab842`에서 내려받았다. Q4는 697,017,248 bytes와 SHA `f4158ffb805b26c4fe439669c2009908a80ea89e1576ecea4d03eaded18f017c`, Q8은 1,254,335,392 bytes와 SHA `0af40871f001e624ea0fb766495405bf0d68232435a63cb00ced97e77a4387aa`가 별도 전체 파일 검증 기록에 있다. Q4 검증, Q8 검증.

작성 시점에는 Q8의 별도 header 결과가 아직 없었다. 실행 담당자는 측정 사이에 기존 `thorbench.analysis.gguf_tensors(path)`로 header를 읽어 Q4와 위 구조·mask를 대조한다. 반환값은 `(tensor 목록, metadata)`이며 tensor 항목은 `(name, dims, ggml_type, nbytes)`다. 기존 parser는 파일 앞부분을 최소8MiB 읽고 header가 더 길 때만 늘린다. 전체 파일 SHA 재계산이나 tensor 값 로딩은 필요하지 않다. SHA는 이전 검증값을 참조했다고 기록한다. [기존 parser](../thorbench/analysis.py).

현재 IQ1 target 세 shard의 파일 크기 합은 **93,087,245,088 bytes**다. 파일 stat와 설정을 기준으로 기존 preflight가 요구하는 하한은 다음과 같다.

| profile | 별도 draft bytes | target + draft + reserve6GiB |
|---|---:|---:|
| `glm-off` | 0 | 92.6943GiB |
| `glm-mtp4` | 4,947,286,976 | 97.3018GiB |
| `glm-dflash-q4-n3` | 697,017,248 | 93.3434GiB |
| `glm-dflash-q8-n3` | 1,254,335,392 | 93.8624GiB |

이는 admission에 쓰는 **파일 크기 기반 하한**이다. 실제 KV cache·feature buffer·CUDA graph·prompt cache의 상한이나 RAM 적합성 측정치가 아니다. `resident_gib` 우회 없이 reserve6GiB, live available4GiB, release tolerance3GiB와 안정 구간20초를 유지한다. GLM target은 `load_mode:dio`다. case의 `load:mmap`은 원래 builder 입력이고 `runner.with_load_mode()`가 최종 argv를 dio로 바꾼다.

## 실제 추론에서 확인할 순서

1. **동일 이미지 대조군.** off/MTP4/Q4 DFlash n3/Q8 DFlash n3 모두 새 image123c198과 같은 IQ1 본체를 사용한다. 준비된 네 config에서 image·target·dio가 일치함을 읽기 전용으로 확인했다. 이전 R5 수치로 새 이미지의 대조군을 대체하지 않는다.
2. **실제 argv와 loader.** `launch.json`에서 off는 speculative 인수 없음, MTP는 `draft-mtp`/n4, DFlash는 `draft-dflash`/n3 및 정확한 draft 경로를 확인한다. `--spec-draft-ngl 999`, f16 KV, FA on, fit off도 기록한다. DFlash loader의 architecture·tap·hidden·block 정보를 위 표와 대조하고, tensor 누락·shape assertion·NaN·CUDA 오류·feature 미지원은 실패 원문으로 남긴다.
3. **짧은 shape와 반복 실행.** 초기 P512/O256/C1에서 smoke, warmup2, 측정6, 정확한 토큰 수와 종료를 확인한다. KDA/MLA/DSA가 섞인 target의 speculative rollback과 다음 요청 cache 처리가 실제로 동작하는지는 반복 요청·새 서버로 확인한다. 단순 Ready 응답만으로 판단하지 않는다.
4. **수락률과 시간 구분.** 측정 요청의 `draft_n`, `draft_n_accepted`를 원문과 함께 보존한다. 비율은 동일 범위의 합으로 계산하며, smoke/warmup을 포함한 전체 서버 로그 합계와 섞지 않는다. 검증 step 수가 없으면 평균 수락 길이를 추정하지 않는다. TTFT·서버 decode·요청 e2e는 별도 지표이고 최종 속도 비교는 계획된 요청 e2e 및 새 서버3회의 결과를 사용한다.
5. **품질과 코딩.** native case는 모든 GLM 방법에 `--jinja --reasoning off --reasoning-budget 0`을 적용한다. Chat18은 context4096에서 quality12+workload6을 구분하고, coding은 context16384에서 기존3과제를 별도로 실행한다. 출력·reasoning·think marker·종료 이유·실제 도구 실행·숨은 테스트를 확인한다. 비어 있는 reasoning 필드나 반환된 도구 호출만으로 과제 성공을 선언하지 않는다.
6. **정리 후 다음 단계.** GPU 상태와 release를 확인하고 다음 서버를 시작한다. 첫 모델 기동부터 계열 전체2시간을 적용한다. 메모리 실패나 architecture 오류를 재현 없이 반복하지 않으며, 미완료·실패 결과를0tps로 대체하지 않는다.

짧은 출력의 hash 일치는 관측된 요청의 결과다. feature 평균의 수치 정확성, 모든 길이에서의 rollback, 모든 sampling 설정의 lossless 동작을 증명하지 않는다. IQ1 본체의 feature 분포와 draft 학습 분포 차이로 수락률이 낮아질 수 있으므로 속도 우위는 측정 결과로 판단한다.

## 서비스 연결 검사: 기존 함수와 종료 영수증

[Round6 설정 안내](ROUND6-SETTINGS.md)의 서비스 명령을 고정 [R5 serve](../runs/round5-20261108-independent/harness/serve.py)와 [R6 wrapper](../runs/round6-20261108-dflash/harness/serve.py)에 대조했다. 기본 `.config.json`과 `.native.json`, config에 지정된 정확한 Nix Python, 새 output 경로, localhost18080, context16384/C1, 명시적 종료가 맞는다. eval config는 서비스에서 거부된다. 서비스는 평가 요청을 자동 실행하지 않으며 `max_hours`도 서비스 수명을 자동 제한하지 않는다.

저장된 Python 소스에는 `native_api_smoke()`라는 함수가 없다. `native-api-smoke.json`은 이전 실행의 **결과 파일명**이다. 기존 [coding evaluator](../runs/round5-20261108-independent/coding-agent/coding_agent/evaluator.py)의 다음 함수를 재사용할 수 있다.

```text
async request(client, url, body, timeout, path) -> (parsed_response, elapsed_seconds)
validate_response(data, cap) -> parsed_response
strict_json(text) -> parsed_JSON
```

`request()`는 HTTP 원문과 요청·상태·오류·elapsed를 `path`에 저장하고 응답 schema를 검증한다. 도구를 실행하지 않는다. 기존 adapter의 `load_coding()`을 호출하면 package만 import하며, 로드된 `round5_coding_agent.evaluator` 모듈의 함수를 사용할 수 있다. 반환된 `benchmark`나 evaluator의 `tool_result()`는 단일 연결 검사에서 호출하지 않는다.

root의 짧은 운영 orchestration은 다음 순서면 된다. 별도 서버 드라이버 구현은 추가하지 않는다.

1. `Popen`으로 검증된 R6 service CLI를 실행한다. stdout/stderr는 읽지 않는 PIPE 대신 파일에 저장한다. 서비스 output 디렉터리 자체는 helper가 만들도록 새 경로를 주고, controller 로그는 그 바깥에 둔다.
2. startup timeout 안에서 자식 프로세스 종료 여부와 `ready.json`을 함께 확인한다. `ready.base_url`에는 이미 `/v1`이 포함되므로 `/v1`을 중복 추가하지 않는다.
3. `httpx.AsyncClient(trust_env=False)`로 `/models` 원문을 저장하고 실제 alias를 확인한다. 이어 frozen `request()`에 `/chat/completions`, timeout120, 기존 GLM smoke의 request를 전달한다. model은 실행한 alias에 맞춘다. 이 body에는 요청별 thinking override가 없으므로 서버 기본 설정을 확인하는 검사다.
4. HTTP·schema 성공, `finish=tool_calls`, 정확히 한 개의 `read_file`, 인자 `{"path":"task.py"}`를 확인한다. reasoning 위반과 content의 think marker는 별도 관측으로 남긴다. 모델이 제안한 도구는 실행하지 않는다. `/models`와 wire 원문, 성공 판정을 따로 보존한다.
5. 성공·오류 모두 `finally`에서 살아 있는 **소유한 wrapper PID**에 SIGTERM을 보낸다. 원래 helper의 stop45초·release600초·안정20초·정책 복구 시간을 허용하고 종료 영수증을 기다린다. 정리 중 wrapper를 먼저 강제 종료하지 않는다.
6. 의도한 SIGTERM의 CLI130과 `completion.json`의 `shutdown_complete:true`, `policy_restored:true`, release 존재, 빈 `cleanup_errors`를 함께 확인한다. 시간 초과나 영수증 누락은 별도 실패로 남기고 다음 모델을 시작하지 않는다.

이 절차는 native API 연결·파서 확인이다. OpenCode 앱 연결, 실제 read/edit/test 루프, coding3과제 통과는 각각 별도의 실행 결과가 필요하다.

## 실제 실행 이후 추가 확인

위 내용은 실행 전 검토를 보존한 것이다. 이후 Qwen 종료 영수증을 확인하고 GLM의 off/MTP4/DFlash Q4 n3/Q8 n3 첫 screen을 실행했다. 네 서버 모두6개 측정 요청을 정상 완료하고 자원을 반환했다. DFlash 로그는 요청한 tap `[6,15,25,34,43]`와 device feature buffer 사용을 확인했다. 이는 현재 짧은 synthetic workload의 실행 성공이며 의미 품질 검증을 대신하지 않는다. 첫 실행 감사.

Q8의 별도 header 기록과 Q4/Q8 전체 어휘 비교도 추가했다. 전체154880개 token 문자열 배열과 구조·mask가 일치했다. 서로 다른 JSON 직렬화 방식으로 계산한 SHA는 값이 다를 수 있으므로, 과거 target/Q4 감사의 SHA와 이번 canonical SHA를 직접 비교하지 않는다. 이번 비교는 실제 배열의 동일성을 확인했다.

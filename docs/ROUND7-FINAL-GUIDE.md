# Round7 실행·코딩 에이전트 연결 가이드

2026-11-09 KST. 이 문서는 같은 Thor에서 Qwen3.8-Flash-Next를 SGLang FP4-Local로 실행하는 방법과 검증 범위를 기록한다. 새 서버3회씩의 target-only 비교는 **SGLang21.94 tok/s, NemoClaw18.51 tok/s**였고, SGLang 전체 설정이18.50% 높았다. NemoClaw MTP4의 별도1회는36.58 tok/s이므로 SGLang이 이 MTP 설정보다 빠른 결과는 아니다. 양자화·메모리 배치·커널·캐시 정책도 달라 엔진만의 가속률로 해석하지 않는다. **SGLang은 로컬 코딩3/3과 선언된 대화 품질12/12를 통과했으나 일반 권장 승격은 보류한다.** 반복 screen의 전체 출력 hash가 일치하지 않았고, 긴 prefill에서 나온 TileLang data-race 경고의 무해함도 입증되지 않았다. [결과와 비교 조건](ROUND7-RESULTS.md), [상세 설정·실패 이력](ROUND7-SETTINGS.md)을 함께 본다.

## 완료된 target-only 속도 비교

| 설정 | 독립 서버 수 / 측정 요청 | 서버별 E2E 중앙값의 중앙값 | 서버별 E2E 중앙값 범위 | 서버별 TTFT p50의 중앙값 |
|---|---:|---:|---:|---:|
| SGLang FP4-Local, MTP off, prefill graph off | 3 / 18 | 21.9384 tok/s | 21.9075–22.0002 | 366.43ms |
| NemoClaw FP8 hybrid, MTP off | 3 / 18 | 18.5127 tok/s | 18.4190–18.5607 | 497.96ms |

입력512·출력256·동시 요청1이며 서버마다 warmup2회 뒤6회를 측정했다. 모든 측정 응답의 authoritative token usage가512→256과 일치하고6개 서버 모두 종료·메모리 반환을 확인했다. TTFT는 각 서버 내 nearest-rank p50을 구한 뒤 세 값의 중앙값을 냈으며, SGLang이26.41% 낮았다. 각 폴더의 저장 `repeat=1`은 단일 stage의 값이다. `r1/r2/r3` 폴더를 각각 독립 기동으로 취급했다.

**고정 seed·temperature0이어도 SGLang의 반복 출력은 같지 않았다.** 같은 요청 슬롯을 세 서버에서 비교했을 때 전체 출력 `text_sha256`가 모두 같은 슬롯은 SGLang0/6, NemoClaw off6/6이었다. SGLang은 각 슬롯마다 세 hash가 모두 달랐다. 입력512·출력256 usage는 양쪽 모두 정확하다. 고정 클라이언트의 hash는 모든 stream text를 합친 UTF-8에 대한 값이며512자 preview의 hash가 아니다. 다만 원문 전체 대신 기록된 hash를 비교한 것이고, 차이의 원인이나 TileLang 경고와의 인과관계는 확인하지 않았다. 이 재현성 한계도 일반 권장 승격을 보류하는 근거다. Round6의 반복 hash 결과와 섞어 해석하지 않는다.

NemoClaw의 동일 config에서 실제 동적 메모리 비율은0.846/0.844/0.846, SGLang은 세 번 모두0.94였다. SGLang의 전체 서버 수명 중 최저 host MemAvailable은6.99GiB, NemoClaw는9.32GiB였으며 이 값은 측정 요청 구간만의 최저치가 아니다. 초기 SGLang prefill graph 활성화1회22.0965 tok/s와 NemoClaw MTP4 단발36.5798 tok/s는 위 반복 통계에 합치지 않았다. [최종 속도 요약·각 원문 SHA](../runs/round7-20261109-radixark/results-summary.json), 독립 원문 재계산 감사.

## 현재 확인 범위

| 항목 | 확인 상태 |
|---|---|
| SGLang FP4-Local 로딩·P512/O256/C1 | native allocator 성공 후 prefill graph를 끈 agent profile의 독립 서버3회 완료 |
| NemoClaw 대조군 | target-only 독립 서버3회 완료, 별도 MTP4 참고1회 완료 |
| SGLang 코딩3, context 상한16K | 실제 읽기·수정·테스트·후속 응답3/3 통과, public12/12·hidden15/15 |
| NemoClaw off 코딩3, context 상한16K | 실제 읽기·수정·테스트·후속 응답3/3 통과, public12/12·hidden15/15 |
| SGLang context 상한4K Chat32 | 품질12/12 통과·속도20/20 HTTP/usage valid; 속도 응답의 정답성은 미채점 |
| 신규 foreground helper | CPU/mock 32개 통과, statement+branch coverage95.92%, 독립 검토 통과 |
| 별도 foreground 서비스·OpenCode 앱 | 이번 Round7에서는 실행하지 않음; 준비된 서비스·앱 설정을 실제 앱 성공으로 표현하지 않음 |

서비스 도우미의 테스트는 실제 실행 인자,16K 문맥·pool, native 파서, 메모리 비율, 중복 옵션 거부와 예외 시 복원을 확인했다. 모델의 응답 품질이나 OpenCode 앱의 도구 실행을 대신한 검사는 아니다. 검증 영수증, 독립 코드·보안 검토.

## 실제 코딩 비교와 SGLang 경고

| 설정 | 과제 통과 | suite 시간 | 모델 요청 | 입력 / 출력 토큰 | 최대 실제 prompt / prompt+completion |
|---|---:|---:|---:|---:|---:|
| SGLang FP4-Local, MTP off | 3/3 | 102.5572초 | 13 | 13921 / 1599 | 1701 / 1935 |
| NemoClaw FP8 hybrid, MTP off | 3/3 | 98.3397초 | 12 | 12439 / 1565 | 1692 / 1926 |

각 설정을 한 번씩 실행했다. **관측한 코딩 suite는 SGLang이4.29% 더 오래 걸렸다.** 요청 수·입출력 토큰·checkpoint 표현·prefix cache 정책이 다르고 양쪽 모두 추론 중 JIT가 관측돼, 같은 작업량에서 엔진만 비교한 속도 차이는 아니다. screen의18.50% 차이를 코딩 과제 완료 속도로 옮겨 말하지 않는다.

시간은 최종 `result.json`의 suite 값인102.55718357797014초와98.33970453799702초다. 기동은 각각200.557850031초와372.846679870초이며 종료·반환과 함께 suite 시간에서 제외된다. progress의 중간 elapsed나 세 과제 시간의 합으로 최종 suite 시간을 대체하지 않았다.

**context16384는 서버의 설정 상한이다.** 실제 가장 큰 요청은 위 표처럼 prompt1701/1692, prompt+completion1935/1926토큰이었다. 이번 성공을 전체16K 문맥 한계나 긴 컨텍스트 스트레스 시험으로 표현하지 않는다. Chat32의 context4096 역시 설정 상한이며 실제 최대 prompt90·prompt+completion2127토큰이었다.

| 로컬 과제 | SGLang / Nemo 모델 요청 | SGLang 시간 | Nemo 시간 | 각 설정 public / hidden 통과 |
|---|---:|---:|---:|---:|
| 통계 함수 버그 수정 | 4 / 4 | 33.1560초 | 22.5609초 | 4 / 5 |
| 한국어 slug 기능 추가 | 4 / 4 | 31.1212초 | 32.2485초 | 4 / 5 |
| 장바구니 다중 파일 수정 | 5 / 4 | 38.2675초 | 43.5165초 | 4 / 5 |

SGLang의 HTTP 원문13개는 native `tool_calls` 종료10개와 최종 `stop`3개, NemoClaw의12개는9개와3개였다. 양쪽 모두 실제 read7·write4·run_tests3회가 실행됐다. 각 호출 ID·함수명·JSON 인자가 실행 영수증과 일치하고 결과가 같은 ID의 다음 tool message로 전달됐다. 각 설정의 최종 소스4개는 마지막 public 테스트의 hash와 같았고 고정 평가기6개 파일의 SHA도 같은 실행 identity와 일치했다. SGLang 코딩 원문, NemoClaw 코딩 원문, 독립 원문 감사·SHA.

SGLang 코딩 실행의 prefill에서 **TileLang `Data race detected` 경고2건**이 기록됐다. 고정 QSA prefill 소스와 경고 위치를 조사했으며, 위 과제 통과가 해당 커널 전체의 정확성이나 경고 무해함을 증명하지는 않는다. 검사를 끄거나 architecture guard를 우회하지 않았다. 이 경고를 포함한 미확정 사항 때문에 SGLang을 일반 배포 권장으로 승격하지 않는다. 경고·고정 이미지 소스 조사.

모델 실행과 성능 탐색은 종료했다. 첫 모델 기동부터 마지막 completion까지 **119분8.6초**였고,02:36:59.825 KST에 끝나 원래2시간 한도를 지켰다. Chat32 시작 전에 검증 전용10분 여유를 선언했지만 실제 사용은0초다. 실패한 기동·수정 간격·cleanup도 이 경과 시간에 포함하며 이후 문서·CPU 검사·출판 작업과 구분한다. 새 tuning·다운로드·앱·별도 foreground는 추가하지 않았다. 종료 후 모든 관리 서버와 코딩 sandbox가 제거됐고 GPU 상태·호스트 정책 복원 검사가 통과했다. 시간 한도 선언, 종료 환경·실제 경과 시간.

## Chat32의 품질과 응답 상태

한 서버에서 품질12 → 기본 speed10 → thinking-off speed10 순서로 실행했다. 모든32요청의 실행과 종료·메모리 반환이 완료됐으며 **품질 점수는12/12**다. 품질12는 public8·holdout4이고 exact4·JSON7·정적 AST1개를 원문에서 재검산했다. 생성된 코드를 실행하는 일반 코딩 평가가 아니며, 코딩3의 도구 실행 결과와도 별개다.

| 묶음 | 실행 valid / 품질 채점 | 본문 있음 | reasoning-only | length 종료 | 출력 토큰 / 요청 시간 합 | aggregate E2E |
|---|---|---:|---:|---:|---:|---:|
| 품질 replay, thinking=false | 12/12 / 12/12 통과 | 12 | 0 | 0 | 189 / 별도 품질 검증 | 성능 비교에 사용하지 않음 |
| 기본 speed | 10/10 / 미채점 | 6 | 4 | 4 | 6696 / 263.5353초 | 25.4084 tok/s |
| thinking-off speed | 10/10 / 미채점 | 10 | 0 | 1 | 6432 / 237.1153초 | 27.1260 tok/s |

**기본 speed는 thinking 옵션을 생략한 요청이며 true를 강제한 요청이 아니다.** 실제 기본 응답10개 모두 reasoning을 포함했고, Math2·LongCode2는 본문 없이 reasoning만 생성한 채 출력 상한에서 끝났다. thinking=false를 명시한 speed는 reasoning이 없고 본문10개를 반환했지만 LongCode의 두 번째 응답은2048토큰 상한에서 끝났다. `valid`는 HTTP·응답 형식·usage가 유효하다는 뜻이므로 length 응답이나 본문이 있는 응답을 완성 답안·정답으로 세지 않는다.

위 tok/s는 전체 completion usage 합을 HTTP 요청 시간 합으로 나눈 값이다. 기본 모드의 reasoning 토큰도 포함하며 답안 본문만의 속도나 서버 내부 decode 속도가 아니다. 같은 서버의 고정 순서·출력 내용과 길이 차이가 있으므로 두 행의 차이를 thinking 옵션만의 인과적 가속률로 해석하지 않는다. speed 요청은 upstream 형식대로 temperature0이며 seed 필드를 보내지 않았다. 품질 replay는 seed20261104와 thinking=false를 명시했다.

실제 최대 prompt / prompt+completion은 품질75/98, 기본90/2127, thinking-off50/2087이다. 이는 context4096 전체를 채운 시험이 아니다. 기동197.2974초와 서버 수명 중 최저 MemAvailable7.12GiB는 요청 속도와 분리했다. Chat 원문·상태·SHA 독립 감사.

최종 디렉터리별 기록은 모델 서버 기동 시도16회(시작 실패5·성공 screen8·coding2·Chat1)이며 모두 release를 확인했다. 측정 요청은105개(screen48·coding 모델 요청25·Chat32)다. screen warmup·서버 smoke·작은 커널 검증·CPU 테스트는 이 수에 포함하지 않았다. 실행 목록·원문 SHA.

새 R7 harness의 최종 CPU/mock 검증은236개 통과, 신규5소스 statement+branch 합산 coverage96.75%다. 서비스 도우미만의32개·95.92%와 구분한다. 이 검증도 별도 foreground 서비스나 OpenCode 앱의 실제 실행을 대신하지 않는다. 최종 CPU 검증.

## 실행할 설정과 이유

| 설정 | 값 | 적용 이유 |
|---|---|---|
| checkpoint | NVIDIA `Qwen3.8-Flash-Next-FP4-Local@b9ce18a6887e18c089fdea8509a33e63429a3300` | 기존 가중치를 유지하고 CSF를 손실 없이 복원 |
| image | `sha256:30011d0eb7c9ce905eca2e71f0bdf6b7580ecc041c48ed1184e9876c58472f5b` | FP4-Local 지원과 초기 CUTLASS scale 중복 할당 지연 패치 포함 |
| PLE | pinned host, packed NVFP4 | Thor의 file backend 지원 검사가 실패하여 지원되는 pinned 경로 사용 |
| speculation | off, `mtp=0` | target-only 설정이며 MTP·DFlash를 사용하지 않음 |
| context / concurrency | 16384 / 1 | 고정 코딩 에이전트 계약 |
| total token pool / Mamba slots | 16384 / 4 | 문맥에 맞춘 명시적 pool 상한 |
| static fraction | 0.94 | 전체 모델 로딩 뒤 KV 예산 검사를 통과한 비율; 물리 RAM 여유 보장값은 아님 |
| allocator | `expandable_segments:False,pinned_max_round_threshold_mb:1024` | expandable allocator의 `cuMemAddressReserve` 실패 후 native 경로에서 실제 screen 성공 |
| prefill / decode CUDA graph | disabled / full | prefill graph의 추가 상주 메모리를 줄이는 agent profile; decode graph는 유지 |
| reasoning / tool parser | `qwen3` / `qwen3_coder` | 실제 OpenAI 형식 reasoning·tool call 응답을 분리해 처리 |
| 사전 여유 / live guard | 6GiB / 4GiB | 기존 물리 메모리 검사를 유지 |

전체 인자는 [coding config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-agent.coding.config.json)와 [단일 case](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-agent.coding.json)에 있다. 포트·모델·동시 요청·메모리 비율을 뒤에서 다시 덮어쓰는 raw Docker 명령 대신 아래 도우미를 사용한다. 도우미는 기존 R5 서비스의 localhost 바인딩, 시작 전 검사, 사용한 컨테이너만 종료하는 절차, 메모리 반환 및 호스트 정책 복원을 재사용한다.

## 서비스 시작과 종료

준비된 모델 store와 위 고정 이미지가 있는 이 호스트에서 실행한다. 새 출력 디렉터리를 만들어 기존 결과를 덮어쓰지 않는다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
R7_BASE=runs/round7-20261109-radixark
R7_PYTHON=/nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python
R7_OUTPUT_ROOT=$(mktemp -d "$PWD/runs/round7-manual.XXXXXX")

PYTHONPATH="$PWD" "$R7_PYTHON" "$R7_BASE/harness/serve.py" \
  --config "$R7_BASE/configs/sglang-fp4local-off-agent.coding.config.json" \
  --cases "$R7_BASE/configs/sglang-fp4local-off-agent.coding.json" \
  --port 18080 --out "$R7_OUTPUT_ROOT/service"
```

`Ready`가 표시되면 다른 터미널에서 다음을 확인한다. `ready.json`과 실제 `/v1/models`의 model ID는 `qwen`이어야 한다. 모델 조회 성공만으로 생성·도구 실행까지 검증했다고 판단하지 않는다.

```bash
curl --fail-with-body --silent --show-error \
  http://127.0.0.1:18080/v1/models
```

사용 후 서비스 터미널에서 **Ctrl+C**로 종료한다. SIGTERM도 같은 정리 경로를 사용한다. CLI 종료 코드130은 의도한 신호 종료에서 가능하며, 최종 판정은 출력 디렉터리의 `completion.json`으로 한다.

```json
{
  "shutdown_complete": true,
  "policy_restored": true,
  "cleanup_errors": []
}
```

같은 파일의 `release`가 있어야 하고 `host-before.json`과 `host-after.json`의 GPU power·`min_free_kbytes` 정책이 복원되어야 한다. 새 서비스에는 benchmark의 `max_hours`를 이용한 자동 종료 기능이 없다. 사용 후 직접 종료하며 다른 모델 서버를 동시에 띄우지 않는다. 포트 lock은 모든 GPU 프로세스를 막는 전역 lock이 아니다.

## 코딩 에이전트 요청값

| 항목 | 값 |
|---|---|
| API base URL | `http://127.0.0.1:18080/v1` |
| model ID | `qwen` |
| local 예시 API key | `local-only` — 외부 인증 토큰이 아님 |
| context / 최대 출력 | 16384 / 2048 |
| temperature | 0 |
| thinking 정책 | 요청 최상위 `chat_template_kwargs: {"enable_thinking": false}` |
| native tool parser | `qwen3_coder` |
| OpenCode provider/model | `thor-local/qwen` |

다음 요청은 도구 호출 응답만 확인한다. 반환된 함수를 자동 실행하지 않으며 코딩3과제의 재현 명령도 아니다. 벤치와 같이 thinking=false를 요청에 명시한다.

```bash
curl --fail-with-body --silent --show-error --max-time 600 \
  http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "model": "qwen",
  "messages": [{"role":"user","content":"Use read_file to inspect task.py. Do not guess its contents."}],
  "tools": [{"type":"function","function":{
    "name":"read_file",
    "description":"Read one file in the isolated task workspace.",
    "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}
  }}],
  "tool_choice": "auto",
  "max_tokens": 2048,
  "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": false},
  "stream": false
}
JSON
```

응답의 `finish_reason=tool_calls`, 함수명, JSON 인자와 `tool_call_id`를 확인한다. 본문에 `<tool_call>` 문자열이 보이는 것과 API의 structured `tool_calls`를 구별한다. 실제 에이전트는 허용한 도구만 실행하고 같은 ID의 tool message로 결과를 돌려줘야 한다. `reasoning_content`, 본문, 종료 이유도 함께 보며 `length` 종료나 reasoning-only 응답을 완성 과제로 세지 않는다.

## OpenCode 1.19.5 설정

[Round7 SGLang용 OpenCode 예시](../runs/round7-20261109-radixark/opencode-coding-project-example/opencode.json)를 별도 작업 폴더에 복사한다. [원래 Round5 예시](../runs/round5-20261108-independent/opencode-coding-project-example/opencode.json)는 보존했으며, 새 파일은 아래 `options`만 추가했다. model과 small_model은 모두 `thor-local/qwen`이고, provider의 `npm: "@ai-sdk/openai-compatible"`, localhost baseURL, 모델의 `temperature: true`, agent의 `temperature: 0`, context/output 한도와 기존 권한을 그대로 유지했다. 공식 문서도 이 SDK를 `/v1/chat/completions`용으로 설명한다. [OpenCode provider 문서](https://docs.opencode.ai/docs/providers/#custom-provider)

```json
{
  "name": "Qwen independent coding example",
  "temperature": true,
  "tool_call": true,
  "limit": {"context": 16384, "output": 2048},
  "options": {
    "chat_template_kwargs": {"enable_thinking": false}
  }
}
```

이 블록은 전체 `opencode.json`이 아니라 **`provider.thor-local.models.qwen`의 값**이다. 별도 `extra_body`나 `extraBody` 키로 한 겹 감싸지 않는다. 고정 OpenCode1.19.5는 model options를 병합하고 provider ID namespace로 전달한다. bundled SDK2.0.41은 그 namespace의 추가 키를 최상위 HTTP JSON에 넣으므로 위 설정은 소스상 `chat_template_kwargs` 전달 경로와 일치한다. [옵션 병합](https://github.com/anomalyco/opencode/blob/810c0eba1a7348036f8bdf61e6632d0c36c6876c/packages/opencode/src/session/llm/request.ts#L90), [namespace 선택](https://github.com/anomalyco/opencode/blob/810c0eba1a7348036f8bdf61e6632d0c36c6876c/packages/opencode/src/provider/transform.ts#L1329), [SDK 버전](https://github.com/anomalyco/opencode/blob/810c0eba1a7348036f8bdf61e6632d0c36c6876c/packages/opencode/package.json#L71), [SDK 요청 생성](https://github.com/vercel/ai/blob/99327b1d7b3d172ed0aae7230ae153f2d32b0ebb/packages/openai-compatible/src/chat/openai-compatible-chat-language-model.ts#L218)

이는 **기본 AI SDK runtime의 소스 확인**이며 이번 SGLang 서버에 OpenCode 앱을 연결해 payload를 캡처한 결과는 아니다. 새 JSON은 파싱과 원본 대비 단일 추가 항목을 확인했다. 소스·JSON 검증 영수증. agent·variant·plugin이 model options를 덮어쓸 수 있으므로 실제 클라이언트 요청에도 해당 값과 temperature0이 들어갔는지 확인한다. 모델의 `temperature: true`는 sampling 기능 선언이고 실제 값0은 agent 설정이다. experimental native LLM runtime이나 다른 앱 버전까지 검증한 것으로 확대하지 않는다.

이 JSON은 `/work`가 준비된 격리 작업공간용이며, permission 설정 자체가 OS sandbox를 만드는 것은 아니다. Native 코딩 벤치는 별도의 CPU 전용·네트워크 없는 컨테이너 sandbox에서 읽기·수정·테스트를 수행한다. 생성 코드의 실행 경계와 작업 폴더 권한은 기존 연동 안내를 따른다. 예시의 허용 경로·명령은 임시 과제용이므로 사용자 프로젝트의 실제 범위에 맞춰 별도 사본에서 정한다. 기존 Round5의 OpenCode 텍스트 smoke를 Round7의 앱 코딩 성공으로 재사용하지 않는다.

## 결과를 확인하는 순서

1. [Round7 결과](ROUND7-RESULTS.md)에서 새 서버 반복 수, checkpoint, MTP on/off, graph 설정과 품질 점수를 먼저 확인한다.
2. 각 stage의 `completion.json`에서 실행 완료, 품질 통과, release를 별도로 본다. 코딩은 실제 read/write/test/feedback와 고정 public/hidden 테스트까지 확인한다.
3. `launch.json`과 `manifest.json`으로 이미지·가중치·실제 인자·source SHA를 확인한다. 서비스 manifest의 `round7_service`는 설정 검증의 식별자이며 벤치 실행 기록이 아니다.
4. 서비스를 종료한 뒤 `completion.json`의 `shutdown_complete`, `policy_restored`, `cleanup_errors`를 확인한다.

고정길이 screen은 품질 미채점이며, 코딩3은 작은 로컬 회귀 과제다. SWE-bench 점수, 장기 상시 운영 안정성, 모든 Qwen 계열의 일반 순위로 해석하지 않는다. 같은 계열이어도 NVIDIA FP4-Local, NemoClaw FP8 hybrid, 기존 IQ3 GGUF는 서로 다른 checkpoint 표현이므로 엔진만의 가속률이나 품질 동등성을 주장하지 않는다.

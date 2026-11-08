# Round5 설정·재현 명령

**모델 벤치·두 모델의 서비스 연결·전체 환경 종료 확인을 완료했다.** 완료는 모든 품질 검사가 통과했다는 뜻이 아니며 실패 기록도 보존했다. Qwen 독립 llama.cpp 설정은 **IQ3 본체 + Q8 draft, MTP1**이다. 고정 길이 측정은 새 서버3회·18요청이 유효하고 반환됐으며, 서버별 e2e 중앙값의 중앙값은 **24.4779 tok/s**, 범위23.4973–24.5191이다. 일반 채팅32요청·코딩3과제·native API 도구 파싱·OpenCode 텍스트 연결·서비스 종료를 실제 검증했다. GLM은 **MTP4+budget0에서 로컬 코딩3/3·native API·OpenCode 텍스트 연결**을 통과했지만 채팅 품질은6/12다. **GLM budget0은 제한된 코딩 실험용이며 일반 채팅 권장 설정이 아니다.**

기존 [Round4 권장 설정](ROUND4-SETTINGS.md)의 Nemo FP8 hybrid/CUTLASS/MTP4/CPU minimum 프로필은 같은 고정 길이에서37.8825 tok/s였다. 이번 독립 후보가 이를 넘었다는 근거는 없으며 기존 추천을 덮어쓰지 않는다. 양자화와 CPU 정책도 달라 순수 런타임 가속 비교가 아니다. [Round5 결과](ROUND5-RESULTS.md), [계획](ROUND5-PLAN.md), 코딩·OpenCode 연동 안내를 함께 본다.

## 선택과 실제 적용 범위

| 항목 | Qwen 검증 설정 | GLM |
|---|---|---|
| 런타임 | llama.cpp `13ec8f614cfef964fe97bbf872bc436dbc484a1f`, CUDA13/SM110 | 같은 런타임, screen8서버 완료; 후속 평가 MTP4 선택 |
| 이미지 | `sha256:68b923110f886bb17d54349c430d94cd029de5525859f0ec751cef3cc5de3412` | 동일 이미지로 screen 실행 |
| 가중치 | `UD-IQ3_XXS` + MTP `Q8_0`, 둘 다 revision `766911a6b7369840a91dbcd95f9f997acaab6cd6` | IQ1 본체 revision `a38483c8cd5df544f53d70fb281afe97369d5ab6`, Q4 draft revision `119034bc3d9d76eb41f91508e6f9fb19fde42672` |
| 계산 설정 | MTP1, f16 KV, GPU layers999, FA on, batch2048/ubatch512, threads14, mmap, lazy off | MTP4, 나머지 계산값 동일. 실제 load-mode는 **dio** |
| CPU | wrapper가 주파수를 바꾸지 않음. 이번 원본은7정책 min972000/max2601000/schedutil | 같은 원본 정책, 주파수 wrapper 없음 |
| 메모리 | reserve6GiB, live available4GiB, release tolerance3GiB 유지 | 동일 보호 기준 |

Qwen 설정 원문은 config, 선별 기록, 최초 측정, 추가2회 완료에 있다. 선별 자료를 포함한3회이며, 처음부터 무작위 균형 대조한 실험은 아니다.

Qwen의 완료 범위는 다음과 같다. 각 실행의 정답·연결·자원 반환은 별개로 확인했다.

| 검증 | 실제 결과와 원문 |
|---|---|
| Core chat 1회 | 32요청 완료·release 성공, 고유 품질12문항 모두 통과. default 속도10요청 중6개는 reasoning-only/length이며, off10개는 모두 content가 있고 length 종료가 없음 |
| 로컬 코딩 1회 | 3/3과제 통과, 모델13호출, 평가기90.3024초; 단계 완료·release 성공 |
| Native API | read_file(task.py) 구조화 도구 호출 확인. 이 단일 연결 검사는 반환된 도구를 실행하지 않으며, 실제 수정·테스트는 위 코딩 평가에서 수행 |
| OpenCode1.19.5 | 04 실행에서 THOR_CONNECTION_OK·stop·컨테이너 정리 통과. 텍스트 연결 검사이며 OpenCode의 코드 편집 성공을 뜻하지 않음 |
| 전경 서비스 종료 | SIGTERM 후 CLI130, shutdown_complete/policy_restored 모두 true, release 성공·cleanup_errors 없음 |

동일한 로컬 코딩3과제를 기존 Nemo FP8/CUTLASS/MTP4의 **원본 CPU 정책**으로도1회 실행했다. 3/3 통과·모델12호출·평가기51.9308초, 완료·release 성공이다. 작은3과제·각1회 결과이며 호출 수와 생성 경로도 달라 일반 코딩 품질이나 순수 커널 속도의 우열로 확대하지 않는다. 이 대조군은 Round4 CPU minimum 고정 조건과도 구분한다.

Qwen 종료 확인은 2026-11-07 18:42:38 UTC에 관리 모델 컨테이너 없음·GPU 정상·VM/GPU 전원/CPU 정책 원복을 확인했다. 이는 GLM 시작 전 시점의 기록이다.

GLM config와 후보 목록의 최초4설정 및 MTP3·4 각각의 추가2회는 최초 완료·반환, 추가 완료·반환했다. 총8서버·48측정 요청이며 screen은 정답을 채점하지 않는다. MTP0/1 단회 e2e 중앙값은11.5668/15.3841 tok/s였다.

| GLM 최종 후보 | 새 서버 수 | e2e 서버 중앙값의 중앙값 / 범위 tok/s | wall aggregate 서버 중앙값 tok/s | 전체 관측 최장 요청초 |
|---|---:|---:|---:|---:|
| MTP3 | 3 | 16.2577 / 16.2561–16.2773 | **16.1670** | **17.3403** |
| MTP4 | 3 | **16.4578** / 16.4549–16.5036 | 16.0317 | 18.8491 |

선택 원문은 사전 선언한 e2e 중앙값에서 **1.23% 높은 MTP4**를 후속 평가에 선택했다. 반면 aggregate는0.84% 낮고 최장 요청도 느리므로 모든 작업의 우월성이나 안정적 tail 우위를 뜻하지 않는다. GLM config의 `load_mode: dio`가 case의 `load: mmap` 표시보다 우선하며 실제 launch도 dio였다.

GLM의 현재 정책 검증 결과는 다음과 같다. 모델의 일반 능력과 이번 template/parser/출력 정책의 적합성을 구분한다.

| GLM 프로필 | 현재 실제 결과 | 해석 |
|---|---|---|
| 원래 chat `--jinja` | 32요청 완료·반환, 품질0/12: 미완료3+reasoning 정책 위반9, API 오류0 | answer_failures0은 본문 정답을 모두 검증했다는 뜻이 아님. Default/off 속도20요청 모두 reasoning-only/length이며 대응10쌍의 content·reasoning·finish가 동일 |
| 원래 coding `--reasoning off` | 완료·반환, 0/3; 세 과제 모두 첫 turn에서 thinking_policy 중단 | Native read_file7개를 제안했지만 실행한 모델 도구는0개. 수정 능력을 시험하기 전에 정책 gate가 중단했으므로 일반 코딩 능력 실패로 해석하지 않음 |
| Budget0 chat | 32요청 완료·반환, 품질6/12: 미완료1+답안 실패5, API 오류0 | reasoning 필드는12개 모두 비었지만 K1 content에 영어 자기 설명과 문자 그대로의 `</think>`가 남음. 완전한 thinking-off나 일반 채팅 성공으로 표시하지 않음 |
| Budget0 coding | 3/3 통과·완료·반환, 모델16호출·도구18실행·평가기160.0544초 | 입력17,794/출력2,347토큰. Slug는 공개 테스트2회 실패를 수정하고8turn 상한까지 사용, stats/cart는각4turn. 단회3과제의 제한된 성공 |

Budget0 chat의 실패는 K1의 추가 설명·추론 종료 표식, C2의 JSON fence+설명, J2/J3의 fence, K3의 length 종료, R3의 실제 잘못된 답·출처 선택으로 나뉜다. 따라서 모두 형식 문제라고 축소하지 않는다. 속도 default/off는각19.4785/19.5018 tok/s이며 각10요청 모두 본문이 있고 reasoning 필드는 비었지만 **4stop/6length**였다. 이20개는 내용 정답을 채점하지 않아 완성 답변 속도로 순위를 매기지 않는다. 전체 chat 결과.

GLM budget0 서비스도 native API 검사에서 올바른 `read_file(task.py)` 호출1개를4.2944초에 반환했다. 이 요청에서는 reasoning 필드와 본문 추론 태그가 없었으며 반환 도구는 실행하지 않았다. OpenCode GLM01은 `THOR_CONNECTION_OK`·stop·입력132/출력6/reasoning0 및8개 검사를 통과했다. 도구 실행이나 OpenCode 코드 편집 검사가 아닌 텍스트 연결 검사다. 서비스 종료는 SIGTERM/CLI130·shutdown_complete/policy_restored true·release 성공·cleanup_errors 없음이다. 단일 요청의 성공이 위 채팅 실패를 해소하지 않으며 전체 호스트 종료 확인은 별도다.

## 목적별 case와 문맥 길이

| 목적 | 실제 계약 | Qwen case 파일 |
|---|---|---|
| Screen | P512/O256/C1, context1024, seed20261104, warmup2+측정6, 고정 출력 | repeat-cases |
| Core chat | context4096/C1, 품질12 + default10 + thinking-off10 | native-cases |
| Coding | 별도 새 context16384/C1 서버, 로컬 저장소3과제만 | coding-service-cases |
| Serve | context16384/C1, 전경에서 사용자 요청 대기 | 같은 coding/service case |

llama chat은 `--jinja`와 `reasoning_parser: template-native`를, 코딩·서빙 case는 `tool_call_parser: template-native`도 명시한다. 이 선언과 별도로 Qwen과 GLM budget0은 위 native API 및 코딩 실행으로 제한된 도구 경로를 확인했다. vLLM의 `--tool-call-parser` 이름을 llama에 전달하지 않는다.

원래 코딩·서빙 case는 **`--jinja --reasoning off`**를 추가하고 기존 chat 비교용 case는 보존한다. GLM의 별도 budget0 chat은 아래처럼 off도 추가한 후속 프로필이다. 코딩 요청도 `chat_template_kwargs.enable_thinking=false`를 보낸다. pinned llama 소스와 저장 help는 off 옵션을 지원하지만, **GLM GGUF 템플릿은 이 변수를 사용하지 않으므로 off 접수만으로 추론이 꺼졌다고 단정하지 않는다.** Qwen/GLM 각각의 reasoning/content/tool_calls와 종료 이유를 실제 응답에서 확인한다. thinking 정책 근거.

## Qwen 재현 명령

한 번에 하나만 실행하고, 각 `--out`은 존재하지 않는 새 폴더를 지정한다. 다음 변수는 이후 명령에서 공통으로 쓴다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
bench_python=/nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python
round5_dir=runs/round5-20261108-independent
qwen_config="$round5_dir/proposals/qwen-llama.config.json"
```

고정 길이3회 재현:

```bash
PYTHONPATH=. "$bench_python" "$round5_dir/harness/stage.py" \
  --config "$qwen_config" --cases "$round5_dir/qwen-llama-mtp1-repeat-cases.json" \
  --mode screen --repeats 3 --port 18080 --out "$round5_dir/my-qwen-screen-01"
```

일반 채팅1회 재현. 기본 thinking과 off 요청을 같은32요청 프로토콜로 구분한다.

```bash
PYTHONPATH=. "$bench_python" "$round5_dir/harness/stage.py" \
  --config "$qwen_config" --cases "$round5_dir/qwen-llama-mtp1-native-cases.json" \
  --mode chat --repeats 1 --port 18080 --out "$round5_dir/my-qwen-chat-01"
```

코딩3과제 평가. 아래 sandbox image는 root의 CPU 격리10검사를 통과한 이미지다. 모델 서버 이미지와 역할이 다르며, 생성 코드는 GPU 없는 runc/network-none/non-root/읽기 전용 root 컨테이너에서 실행한다.

```bash
PYTHONPATH=. "$bench_python" "$round5_dir/harness/stage.py" \
  --config "$qwen_config" --cases "$round5_dir/qwen-llama-mtp1-coding-service-cases.json" \
  --mode coding --repeats 1 --port 18080 --out "$round5_dir/my-qwen-coding-01" \
  --coding-sandbox-image sha256:df9f8524fe22ebab73129d3f29314933cdbd25595dacadb5b61eb58ad2e4a6a3
```

실제 도구 호출로 읽기→수정→테스트→후속 응답을 평가한다. 최대8turn, turn당2048 출력·과제당8192 completion token·600초를 적용하며, core chat32요청과 합산해 같은 벤치로 표시하지 않는다. 평가기·판정 조건, 실제 CPU sandbox 검증. 이 로컬3과제는 SWE-bench 점수가 아니다.

OpenCode 등에 연결할 전경 서비스:

```bash
PYTHONPATH=. "$bench_python" "$round5_dir/harness/serve.py" \
  --config "$qwen_config" --cases "$round5_dir/qwen-llama-mtp1-coding-service-cases.json" \
  --port 18080 --out "$round5_dir/my-qwen-service-01"
```

`Ready`가 표시되면 같은 호스트의 클라이언트 base URL은 **`http://127.0.0.1:18080/v1`**, model ID는 **`qwen`**이다. 설치된 OpenCode1.19.5용 설정은 연동 안내를 따른다. 실제 통과한 04 설정은 steps2·temperature capability true·agent temperature0의 deny-all 텍스트 연결 검사다. 이전 실패 기록도 남겼으며 일반 프로젝트 편집 권한이나 코딩 동작까지 검증한 것으로 해석하지 않는다. helper는 벤치나 도구 요청을 자동 전송하지 않는다.

서비스는 Ctrl+C/SIGTERM까지 유지하며 benchmark의 max_hours/max_runs로 자동 종료되지 않는다. 종료 신호의 CLI130과 `shutdown_complete=true`는 함께 나타날 수 있으며 Qwen 실제 SIGTERM 검사에서도 확인했다. GPU를 독점해 사용하고 다른 thorbench 서버를 동시에 시작하지 않는다. 포트 lock은 모든 GPU 프로세스를 막는 전역 lock이 아니다. serve 검증46tests/96.83%, 독립 정적 리뷰와 위 실제 실행 기록을 함께 보며 장기 상시 운영 안정성까지 검증한 것으로 확대하지 않는다.

## GLM budget0 재현 — 제한된 코딩 실험용

MTP4의 원래 native case와 원래 coding/service case는 실패 기록과 함께 보존했다. 아래는 실제 후속 평가한 **budget0** 프로필이다. Chat은6/12, 코딩은 로컬3/3이며 범용 채팅 권장이나 장기 서비스 보증이 아니다. 다른 모델 서버와 동시에 실행하지 않는다. 위 공통 `bench_python`, `round5_dir` 변수를 사용하고 각 명령은 개별 실행한다.

```bash
# Budget0 진단 재현: core chat4096/C1, 기존 품질6/12
PYTHONPATH=. "$bench_python" "$round5_dir/harness/stage.py" \
  --config "$round5_dir/proposals/glm-llama.config.json" \
  --cases "$round5_dir/glm-selected-budget0-native-cases.json" \
  --mode chat --repeats 1 --port 18080 --out "$round5_dir/my-glm-budget0-chat-01"
```

```bash
# Budget0 로컬 코딩3과제 재현: 별도 coding16384/C1
PYTHONPATH=. "$bench_python" "$round5_dir/harness/stage.py" \
  --config "$round5_dir/proposals/glm-llama.config.json" \
  --cases "$round5_dir/glm-selected-budget0-coding-service-cases.json" \
  --mode coding --repeats 1 --port 18080 --out "$round5_dir/my-glm-budget0-coding-01" \
  --coding-sandbox-image sha256:df9f8524fe22ebab73129d3f29314933cdbd25595dacadb5b61eb58ad2e4a6a3
```

```bash
# 단기 연결·종료를 검증한 budget0 서비스; 일반 채팅 권장 프로필은 아님
PYTHONPATH=. "$bench_python" "$round5_dir/harness/serve.py" \
  --config "$round5_dir/proposals/glm-llama.config.json" \
  --cases "$round5_dir/glm-selected-budget0-coding-service-cases.json" \
  --port 18080 --out "$round5_dir/my-glm-budget0-service-01"
```

후속 budget0 native case는 원래 chat에 `--reasoning off --reasoning-budget 0`을 추가한다. Budget0 coding/service case는 이미 off인 원래 coding에 **`--reasoning-budget 0`만** 추가한다. 각기 별도 새 출력 폴더에서 측정하고 원래 실패·응답을 보존했다. 현재 품질6/12와 본문 내 추론 흔적을 확인했으므로 **일반 채팅 추천으로 승격하지 않는다.** 코딩3/3과 서비스 연결은 검증한 작은 과제·단기 요청 범위로만 해석하며 최종 환경 확인은 별도로 기록한다.

GLM alias는 `glm`, base URL은 `http://127.0.0.1:18080/v1`로 맞춘다. native case는 `--jinja`와 template-native 선언, 원래 coding/service case는 추가 `--reasoning off`를 사용한다. **요청의 `chat_template_kwargs: {"enable_thinking": false}`는 요청한 정책이며 효과가 보장된 모드가 아니다.** 저장된 GLM template는 이 변수를 참조하지 않고 `<think>` prefix를 넣는다. 실제 응답의 reasoning/content/tool_calls와 finish를 따로 확인하고, reasoning-only/length를 완성 답변이나 도구 성공으로 세지 않는다. `tool_call: true` 같은 클라이언트 기능 선언도 native 도구 파싱 성공의 대체 증거가 아니다. 정책 변경은 위 별도 case처럼 명시하며 template·parser·출력 예산을 조용히 바꾸지 않는다.

## 성공·실패 결과를 읽는 순서

| 파일 | 확인할 내용 |
|---|---|
| Stage `completion.json` | `execution_complete`, `all_released`, `quality_passed`, `coding_quality_passed`를 별도로 확인. CLI0만으로 정답을 판단하지 않음 |
| `manifest.json`, `attempts/*/launch.json` | 실제 image/weight pin, argv, parser, context, 동적 fraction. 요청한 설정보다 실제 launch를 우선 |
| `attempts/*/result.json` | status, summary.valid, release/release_error. 자동 재시도의 각 physical attempt도 확인 |
| `replay.json`, `sgbench*.json` | 원문 content/reasoning/usage/finish와 시간 분모. reasoning-only length를 완성 답변으로 세지 않음 |
| `coding-agent.json`, `coding-agent/<task-id>/result.json` | 실행 완료와3과제 정답을 분리. turn/tool 원문·최종 테스트·context exhaustion·timeout을 함께 확인 |
| Serve `ready.json`, `completion.json` | 실제 endpoint/model, `shutdown_complete`, release, `policy_restored`, cleanup_errors. startup 실패도 종료 확인 필요 |
| `server.log`, `host-before.json`, `host-after.json` | 기동/파서/메모리 오류 및 정책 반환. 단일 cleanup 경고로 최종 성공·실패를 단정하지 않음 |

고정 길이 주지표는 TTFT를 포함한 요청별 e2e tok/s의 중앙값이다. Chat의 pooled 속도·llama 내부 decode 속도와 분모가 다르다. 실패·지원 거부·미실행은 속도0이 아니며, profile이나16K admission 실패 시 자동으로 context/양자화/파서를 낮추지 않는다. NVIDIA FP4-Local 조합의 로더 실패와 선택하지 않은 제안은 [결과 문서](ROUND5-RESULTS.md)에 별도로 보존한다. [최종 사용 가이드](ROUND5-FINAL-GUIDE.md)는 기존 Nemo 속도 권고, 독립 Qwen 권고와 제한된 GLM 코딩 실험을 구분한다.

최종 환경 확인은 2026-11-07 19:50:03 UTC에13개 check 모두 true였다. 벤치 컨테이너는 없고 기존 `agent-app`만 남았으며 GPU 정상, VM45390/GPU power auto/CPU7정책972000–2601000 schedutil 원복, swap0·디스크 여유약51.44GiB 및 고정 코드 불변을 확인했다. 계열 실행 순서는 Qwen 종료 후 GLM 시작과 양쪽 완료를 기록한다. GLM 계열 종료의4044.68초는7200초 예산 이내다. 이 최종 상태는 과거 실패·중단 attempt의 누락된 개별 반환 기록을 소급 대체하지 않는다.

최종 집계는 측정 서버20개·모델 요청218개를 기록한다. 별도 native API·OpenCode·warmup·기동 smoke·GPU probe는 이 분모에 포함하지 않았으며 NVIDIA 로더 실패·중단3개 physical attempt도 별도 보존했다.

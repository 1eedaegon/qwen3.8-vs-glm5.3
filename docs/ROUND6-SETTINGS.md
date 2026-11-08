# Round6 설정·재현·코딩 에이전트 연결

2026-11-08 완료된 설정 안내다. Qwen의 선택은 **DFlash2 Q8_0/n2**, GLM의 제한된 코딩 후보는 **DFlash2 Q8_0/n5**다. 각 계열의 off·MTP·선택 DFlash는 screen3회, Chat18과 코딩3을 각각 새 서버1회 완료했다. Qwen은 제한된 품질·코딩 검사를 통과했으며, GLM은 코딩3/3이지만 일반 응답 품질에 오류가 남았다. [최종 가이드](ROUND6-FINAL-GUIDE.md), [결과](ROUND6-RESULTS.md), [계획과 변경 이유](ROUND6-PLAN.md)를 함께 본다.

아래 명령은 재현·연결 안내다. 양 모델의 native 코딩3과 GLM foreground API smoke는 완료했다. Qwen의 추가 foreground smoke는 예산 부족으로 기동 전 중단했고, Round6 OpenCode 앱 연결은 실행하지 않았다.

## 고정한 본체·엔진·draft

| 대상 | 본체 | 실행 image |
|---|---|---|
| Qwen3.8-Flash-Next | Unsloth UD-IQ3_XXS, revision `766911a6b7369840a91dbcd95f9f997acaab6cd6` | `sha256:68b923110f886bb17d54349c430d94cd029de5525859f0ec751cef3cc5de3412` |
| GLM-5.3-Flash | Unsloth UD-IQ1_S, revision `a38483c8cd5df544f53d70fb281afe97369d5ab6` | `sha256:123c19851215489496d52dcc6bf16d515f8edb85662280bfa66ea2ea41bb8797` |

Qwen image의 소스는 `ggml-org/llama.cpp@13ec8f614cfef964fe97bbf872bc436dbc484a1f`, CUDA architecture110이다. GLM image는 같은 기반 image에 GLM trunk feature capture 패치를 적용해 빌드했다. **GLM의 off·MTP·DFlash 대조군 모두 새 image를 사용한다.** 원래 R5 image의 성능을 새 image의 동시 대조군으로 대신하지 않는다.

GLM 빌드 식별자:

- 원본 `src/models/glm5-next.cpp` SHA256: `b7f0ed37be4b054f9db04a8e4c21c8b8d4e0e728051abe2b3029fb10f95040fd`
- 패치 SHA256: `3729199a5fbbd916d235b64e5404e1d5d0e28a20a6969dbc10500709af0e63a9`
- 패치 후 소스 SHA256: `b09a2aab9521b3940b2d58986fde7af5e450f4b4daca23bb668ecea73012328e`

빌드 완료 기록, 소스·패치 provenance, [패치 파일](../runs/round6-20261108-dflash/runtime/glm5-next-dflash-capture.patch)을 함께 본다. 소스 준비 기록의 `not-built` 상태는 당시 스냅샷이며 이후 빌드 완료를 덮어쓰지 않았다. 빌드 성공은 실제 모델·DFlash 수치 검증 성공과 별개다.

| DFlash 파일 | 게시 repository / revision | bytes | SHA256 |
|---|---|---:|---|
| Qwen Q4_K_M | `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF@4f5a39be8f0a9e9a573ac9824251830a8f4096d9` | 362,124,704 | `2f174e593998c77df0eb7ca13961915a26f25f7944d784a1838e1856e857ff0d` |
| Qwen Q8_0 | 같은 repository/revision | 652,101,024 | `541f4d6ee230747a34d4a2c6890e6e08cc8b19c461226dc1829701a544e46e8a` |
| GLM Q4_K_M | `Anbeeld/GLM-5.3-Flash-DFlash2-GGUF@f3569acb7f9cee95e66d24442d75536eb00ab842` | 697,017,248 | `f4158ffb805b26c4fe439669c2009908a80ea89e1576ecea4d03eaded18f017c` |
| GLM Q8_0 | 같은 repository/revision | 1,254,335,392 | `0af40871f001e624ea0fb766495405bf0d68232435a63cb00ced97e77a4387aa` |

원본 다운로드·대조 기록: Qwen Q4, Qwen Q8, GLM Q4, GLM Q8. Qwen은 Flash-Next용 draft이며 Qwen27B용과 교환하지 않는다. GLM GGUF는 Anbeeld 배포물이고 원본 Inco draft의 이용 조건도 함께 확인해야 한다. 관련 출처·라이선스 설명은 [디코딩 조사](DECODING-METHODS-REVIEW.md)에 있다.

MTP 대조는 별도 파일이다. Qwen은 위 본체와 같은 revision의 `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`, SHA256 `58a47d6a216307e9b97172d5bfdc3436a8994b632f5e436b9bb6edf8951da8d1`을 쓴다. GLM은 revision `119034bc3d9d76eb41f91508e6f9fb19fde42672`의 `mtp-GLM-5.3-Flash-Q4_0.gguf`, SHA256 `05aad8174f8dbc86510eb416f51d990adc971ff302a0f920e2437ecf01aacb02`를 쓴다. DFlash와 MTP를 동시에 켜지 않는다.

어휘 감사는 기록된 target/draft의 Qwen vocab248320·GLM vocab154880 및 어휘 SHA 일치를 확인했다. 이는 feature shape, hybrid rollback, 출력 동일성이나 실제 RAM 적합성을 모두 검증했다는 뜻은 아니다.

## 실제 설정 파일 선택

아래 이름을 명령의 `R6_PROFILE`에 사용한다. 각 profile의 `.config.json`은 기본 설정, `.eval.config.json`은 `round6_evaluation: true`를 추가한 Chat18 설정이다. `.screen.json`과 `.native.json`은 각각 한 case를 담는다.

| profile | 기본 config | 의미 |
|---|---|---|
| `qwen-off` | [config](../runs/round6-20261108-dflash/configs/qwen-off.config.json) | IQ3, 초안 없음 |
| `qwen-mtp1` | [config](../runs/round6-20261108-dflash/configs/qwen-mtp1.config.json) | 같은 IQ3, MTP n1 |
| `qwen-dflash-q8-n2` | [config](../runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.config.json) | 같은 IQ3, Q8 DFlash n2; screen·Chat18·코딩3 완료 |
| `glm-off` | [config](../runs/round6-20261108-dflash/configs/glm-off.config.json) | IQ1, 새 GLM image, 초안 없음; screen·Chat18·코딩 완료 |
| `glm-mtp4` | [config](../runs/round6-20261108-dflash/configs/glm-mtp4.config.json) | 같은 IQ1/image, MTP n4; screen·Chat18·코딩 완료 |
| `glm-dflash-q4-n3` | [config](../runs/round6-20261108-dflash/configs/glm-dflash-q4-n3.config.json) | 같은 IQ1/image, Q4 DFlash n3; 최초 screen 완료 |
| `glm-dflash-q8-n3` | [config](../runs/round6-20261108-dflash/configs/glm-dflash-q8-n3.config.json) | 같은 IQ1/image, Q8 DFlash n3; 최초 screen 완료 |
| `glm-dflash-q8-n5` | [config](../runs/round6-20261108-dflash/configs/glm-dflash-q8-n5.config.json) | 같은 IQ1/image, Q8 DFlash n5; screen·Chat18·코딩·서비스 완료 |

첫 Qwen 선별의 [Q4 n3](../runs/round6-20261108-dflash/configs/qwen-dflash-q4-n3.config.json)와 [Q8 n3](../runs/round6-20261108-dflash/configs/qwen-dflash-q8-n3.config.json)도 보존한다. n2 추가 이유와 범위는 별도 결정 기록에 있다.

`spec_method`는 `none`/`mtp`/`dflash`이고, **기존 이름 `case.mtp`는 이 wrapper에서 draft 개수**다. 예를 들어 Qwen DFlash n2는 `spec_method: dflash`, `mtp: 2`다. config의 `artifacts.mtp` 슬롯에도 실제 DFlash 경로를 넣어 원래 preflight가 target와 draft를 모두 계산하게 한다. `round6_speculation.draft_path`와 `draft_sha256`도 같은 파일을 가리킨다. wrapper가 생성된 spec-type 한 값을 `draft-dflash`로 바꾸므로, spec 관련 인수를 `server_args`에 중복 추가하지 않는다. 과거 GLM 준비 문서의 수동 `mtp:0` 예시 대신 **현재 Round6 wrapper와 config**를 사용한다.

Qwen은 mmap, GLM은 model config의 `load_mode: dio`가 적용된다. GLM case에 남은 `load: mmap` 한 필드만 보고 실제 load mode를 판단하지 말고 `launch.json`을 확인한다. 공통 KV f16, FA on, GPU layers999, fit off, threads14, ubatch512, batch2048, C1, 원래 CPU 정책을 유지한다.

현재 Qwen Q8 n2 파일 SHA256:

| 파일 | SHA256 |
|---|---|
| [기본 config](../runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.config.json) | `f83188bc8ae6329b3314bc50d72277f603f072208b0e707d9394124c2fb0367f` |
| [Chat18 config](../runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.eval.config.json) | `c7cbf8066c9f8dfd4095ecfba36f2520acf3fbee36793d368e5186fc15e08cda` |
| [screen case](../runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.screen.json) | `96c9a339fefb491826bccba6a884623bfb9be24a538fb016a1e94161441d8102` |
| [native case](../runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.native.json) | `c8b0c861acdb55d2d5243860f1fd802df8d2d4e93bc2a59c7d2dc2bd6420233e` |

실행 manifest는 config/case SHA, wrapper SHA, draft identity와 corpus/source identity를 추가 보존한다. stage/evaluator 검증, 독립 검토, service 검증은 CPU/mock·소스 검토 증거다. 실제 모델 성능이나 앱 연결 성공으로 세지 않는다.

## 실행 준비와 공통 규칙

이 호스트의 고정 Nix Python과 저장소 root를 사용한다. 다른 호스트에서는 같은 Nix 환경·모델 store·image를 먼저 준비하고 절대 경로를 별도 config 사본에 맞춘다. 원본 config나 기존 결과를 재현 편의를 위해 덮어쓰지 않는다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
R6_PYTHON=/nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python
R6_BASE=runs/round6-20261108-dflash
R6_PROFILE=qwen-dflash-q8-n2
R6_OUTPUT_ROOT=$(mktemp -d "$PWD/runs/round6-manual.XXXXXX")
```

각 명령은 앞선 서버의 종료·release를 확인한 뒤 하나씩 실행한다. 계열별 공통 실행 예산은 첫 모델 시작부터2시간이며 별도 실행 순서 관리가 감시한다. config의 stage별 `max_hours:2`가 모델 계열 전체의 누적 제한을 대신하지 않는다. `max_runs:1`이므로 한 stage에는 물리 시도 한 번만 허용한다. 세 새 서버 확인은 **`--repeats 1`을 새 out에 세 번**, 계획된 후보 교대 순서로 수행한다. `--repeats 3`만 지정해 세 서버가 모두 실행될 것으로 가정하지 않는다.

reserve6GiB·live available4GiB·release tolerance3GiB·안정 구간20초를 유지한다. 다운로더·빌드·CPU 테스트를 timed 측정과 겹치지 않고, 모델 서버는 하나만 올린다. Qwen 종료·정리 영수증 이후 GLM으로 전환한다.

## 고정 길이 screen

```bash
PYTHONPATH="$PWD" "$R6_PYTHON" "$R6_BASE/harness/stage.py" \
  --config "$R6_BASE/configs/$R6_PROFILE.config.json" \
  --cases "$R6_BASE/configs/$R6_PROFILE.screen.json" \
  --mode screen --repeats 1 --port 18080 \
  --out "$R6_OUTPUT_ROOT/$R6_PROFILE-screen-r1"
```

context1024, P512/O256/C1, seed20261104, temperature0, ignore EOS, warmup2+측정6이다. 실제 prompt/output token 수와 cache_n을 확인한다. CLI0, 완료 상태와 release를 함께 확인하며 synthetic screen 자체에는 의미 품질 점수가 없다.

## Chat18: 품질12 + 업무6

```bash
PYTHONPATH="$PWD" "$R6_PYTHON" "$R6_BASE/harness/stage.py" \
  --config "$R6_BASE/configs/$R6_PROFILE.eval.config.json" \
  --cases "$R6_BASE/configs/$R6_PROFILE.native.json" \
  --mode chat --repeats 1 --port 18080 \
  --out "$R6_OUTPUT_ROOT/$R6_PROFILE-chat18-r1"
```

별도 fresh context4096/C1 서버다. 기존 quality12 다음에 code/extract/story 각2문항을 실행하며 `replay.json`과 `workload6.json`을 분리 저장한다. 자연 EOS·seed20261104·temperature0·thinking false·fresh connection을 사용한다. code/story4개는 관찰만 하고 생성 코드를 실행하지 않는다. extraction2의 정답과 종료·본문·reasoning 정책을 따로 보고하므로 관찰4개를 정답 통과로 세지 않는다. 기존 R5 chat32와 요청 수·정책이 다르다.

## Native 코딩 에이전트 3과제

```bash
PYTHONPATH="$PWD" "$R6_PYTHON" "$R6_BASE/harness/stage.py" \
  --config "$R6_BASE/configs/$R6_PROFILE.config.json" \
  --cases "$R6_BASE/configs/$R6_PROFILE.native.json" \
  --mode coding --repeats 1 --port 18080 \
  --coding-sandbox-image sha256:df9f8524fe22ebab73129d3f29314933cdbd25595dacadb5b61eb58ad2e4a6a3 \
  --out "$R6_OUTPUT_ROOT/$R6_PROFILE-coding-r1"
```

**기본 config**를 쓴다. `round6_evaluation:true`인 eval config는 coding에서 거부된다. 이 명령은 별도 fresh context16384/C1 서버에서 기존 read_file/write_file/run_tests 루프와 stats/한국어 slug/cart 다중 파일3과제를 실행한다. fixture·public/hidden tests·source hash와 예산은 고정 평가기를 그대로 따른다. 생성 Python은 기존 CPU-only/no-network sandbox에서만 실행한다. 실행 완료와 과제 통과는 다른 필드다. Qwen·GLM의 세 방식은 모두3/3을 통과했으며 [결과](ROUND6-RESULTS.md)에 원문 감사 링크가 있다.

Native profile의 서버 정책은 Qwen `--jinja --reasoning off`, GLM `--jinja --reasoning off --reasoning-budget 0`이다. **현재 native case를 쓰는 Chat18·coding·service에 모두 적용되며 screen에는 추가하지 않는다.** GLM budget0는 이전 작은 코딩 과제에서 사용한 정책을 유지하는 선택이다. 일반 품질 보존, 내부 추론 부재, 본문 think marker 부재나 이번 코딩 통과를 보증하지 않는다. R5에서도 GLM budget0의 코딩 통과와 제한된 chat 품질이 함께 관측됐다. 이전 정책·한계를 참고하고 실제 응답을 다시 확인한다.

## 코딩 앱용 foreground 서비스

아래 서비스도 **기본 config + native case**를 사용한다. `serve.py`는 `round6_evaluation`이 없거나 false인 경우만 허용하며 Chat18이나 코딩 평가를 자동 실행하지 않는다.

```bash
PYTHONPATH="$PWD" "$R6_PYTHON" "$R6_BASE/harness/serve.py" \
  --config "$R6_BASE/configs/$R6_PROFILE.config.json" \
  --cases "$R6_BASE/configs/$R6_PROFILE.native.json" \
  --out "$R6_OUTPUT_ROOT/$R6_PROFILE-service" --port 18080
```

이 터미널을 유지하고 `Ready: http://127.0.0.1:18080/v1 model=qwen`을 확인한 뒤 다른 터미널의 클라이언트를 연결한다. GLM profile에서는 model이 `glm`이다. 서비스는 context16384/C1을 사용하며, port 또는 다른 관리 서버가 이미 점유돼 있으면 기존 서버를 가져오지 않고 거부한다.

| 클라이언트 설정 | 값 |
|---|---|
| OpenAI 호환 base URL | `http://127.0.0.1:18080/v1` |
| 실제 model ID | Qwen 서버 `qwen`, GLM 서버 `glm` |
| OpenCode provider/model | `thor-local/qwen` 또는 `thor-local/glm` |
| 로컬 예시 API key | `local-only` — 실제 외부 서비스 토큰이 아닌 더미 값 |
| 선언 context/output | 16384 / 2048 |
| 기본 temperature | 0; OpenCode 모델 capability `temperature:true`도 필요 |
| native tools | 실제 API `tool_calls`를 지원하는 클라이언트·파서 사용 |

OpenCode1.19.5의 [기존 provider·코딩 프로젝트 예시](../runs/round5-20261108-independent/opencode-coding-project-example/opencode.json)와 연동 방법·격리 조건을 재사용할 수 있다. model/small_model을 현재 서버 alias에 맞추고, 해당 예시의 격리된 작업 디렉터리·읽기/수정/고정 테스트 권한 범위를 유지한다. OpenCode `steps8`은 native 평가기의8turn·토큰·시간 계약과 같은 측정 단위가 아니다.

R5에서 확인한 OpenCode text-only 연결은 R6 DFlash 앱 실행 결과가 아니다. **Round6 OpenCode 앱과 앱 자체 read/edit/test 흐름은 아직 미실행**이다. 서버 기동, `/v1/models`, native tool 응답, 실제 파일 수정·테스트는 각각 다른 확인 단계다. 앱이 출력한 JSON 모양의 본문을 실제 `tool_calls`로 대신 처리하지 않는다.

사용을 끝내면 서비스 터미널에서 Ctrl+C로 종료한다. 의도한 SIGINT/SIGTERM은 exit130일 수 있으며 `completion.json`의 `shutdown_complete:true`, `policy_restored:true`, release와 빈 `cleanup_errors`를 함께 확인한다. benchmark의 `max_hours`는 이 foreground 서비스의 수명을 자동 제한하지 않는다. 정리·반환이 확인되기 전 다음 모델이나 벤치를 시작하지 않는다.

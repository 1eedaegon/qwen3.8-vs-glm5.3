# Thor에서 사용할 설정 고르기

2026-11-08 기준. 이번 비교에서는 **NemoClaw 없이 쓰는 Qwen 설정으로 IQ3_XXS + DFlash2 Q8 초안2**를 선택했다. 고정 길이 중앙값은24.98 tok/s였고, 답변 검사12/12·정보 추출2/2·코딩3/3을 통과했다. 같은 본체의 MTP1보다3.6% 높았지만 반복 범위가 겹쳤고 이야기 생성에서는 더 느린 사례도 있었다. 측정한 후보 중 선택한 값이지 모든 작업의 최적값은 아니다.

## 용도별 선택

| 용도 | 설정 | 근거와 제한 |
|---|---|---|
| NemoClaw 없이 일반 작업·코딩 | `qwen-dflash-q8-n2` | 24.98 tok/s, 제한된 답변·코딩 검사 통과. 이번 로컬 코딩3과제82.17초 |
| 기존 Qwen MTP 유지 | `qwen-mtp1` | 24.12 tok/s, 같은 답변·코딩 검사 통과. DFlash와의 차이가 작아 유효한 대안 |
| GLM으로 코딩 실험 | `glm-dflash-q8-n5` | 17.15 tok/s, 코딩3/3·106.99초. 일반 답변6/12, 추출1/2이므로 일반 대화 기본값으로는 권하지 않음 |
| 기존 측정 중 절대 속도 우선 | Nemo FP8 hybrid / CUTLASS / MTP4 / CPU 최소2601MHz | Round4에서37.88 tok/s. 엔진·본체 양자화·CPU 정책이 다른 과거 결과이며 이번 동일 조건 대조군은 아님 |

GLM 코딩에서 DFlash는 MTP의160.44초보다 짧았지만, 출력 토큰1437 대2347과 요청12 대16으로 실행 경로도 달랐다. 특히 한국어 slug 과제에서 MTP는 두 번 수정한 뒤 공개 테스트를 통과했고 DFlash는 첫 시도에 통과했다. 전체시간 차이를 순수 디코더 가속률로 보면 안 된다.

Nemo 설정은 [Round4 가이드](FINAL-GUIDE.md)에 있다. 이번 독립 경로는 기존 Nemo 속도를 넘지 못했고, 고정 길이40 tok/s 목표도 달성하지 못했다. [상세 결과](ROUND6-RESULTS.md)와 [기계 판독용 집계](../runs/round6-20261108-dflash/results-summary.json)를 함께 남겼다.

## 설정의 의미

두 모델 모두 KV f16, Flash Attention on, GPU layers999, fit off, threads14, ubatch512, batch2048을 사용했다. CPU 정책은 원래 schedutil972–2601MHz를 유지했다. Qwen 본체는 UD-IQ3_XXS/mmap, GLM은 UD-IQ1_S/dio다. 이 값은 이 장비에서 검사한 설정이며 다른 GPU나 더 큰 동시 요청 수에 그대로 최적이라고 가정하지 않는다.

| 선택 profile | 본체·초안 | 실행 image |
|---|---|---|
| Qwen | IQ3_XXS + Flash-Next용 DFlash2 Q8_0, n2 | `sha256:68b923110f886bb17d54349c430d94cd029de5525859f0ec751cef3cc5de3412` |
| GLM | IQ1_S + GLM-5.3-Flash용 DFlash2 Q8_0, n5 | `sha256:123c19851215489496d52dcc6bf16d515f8edb85662280bfa66ea2ea41bb8797` |

GLM에는 draft가 참조하는 다섯 층의 특징을 전달하는 작은 패치를 적용했다. GLM의 off·MTP·DFlash를 모두 이 이미지로 측정했다. [패치와 실행 확인](ROUND6-GLM-PATCH.md), [모델 revision·SHA·전체 설정](ROUND6-SETTINGS.md)에 세부 근거가 있다.

기존 case 필드의 `mtp`는 Round6 wrapper에서 **초안 개수**로 사용한다. DFlash를 MTP로 오인하지 않도록 `spec_method`, `round6_speculation`, 실제 `launch.json`을 함께 본다. DFlash와 MTP를 동시에 켜지 않는다.

## 실행과 확인

이 호스트에서는 다음처럼 선택한 profile을 띄운다. 기존 결과를 덮어쓰지 않도록 새 출력 경로를 사용한다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
R6_BASE=runs/round6-20261108-dflash
R6_PYTHON=/nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python
R6_PROFILE=qwen-dflash-q8-n2
R6_OUTPUT_ROOT=$(mktemp -d "$PWD/runs/round6-manual.XXXXXX")

PYTHONPATH="$PWD" "$R6_PYTHON" "$R6_BASE/harness/serve.py" \
  --config "$R6_BASE/configs/$R6_PROFILE.config.json" \
  --cases "$R6_BASE/configs/$R6_PROFILE.native.json" \
  --port 18080 --out "$R6_OUTPUT_ROOT/service"
```

GLM은 `R6_PROFILE=glm-dflash-q8-n5`로 바꾼다. 이 명령은 이미 준비된 모델 store와 고정 이미지를 전제로 한다. 다른 호스트에서는 [설정 안내](ROUND6-SETTINGS.md)에 따라 별도 config 사본의 경로와 실행 환경을 맞춘다. 서비스는 context16384/C1이다. `Ready`가 나오면 다른 터미널에서 모델 이름을 확인할 수 있다.

```bash
curl -fsS http://127.0.0.1:18080/v1/models
```

끝낼 때는 서비스 터미널에서 Ctrl+C를 누른다. 의도한 종료 코드130은 가능하며, `completion.json`의 `shutdown_complete:true`, `policy_restored:true`, 빈 `cleanup_errors`와 release를 확인한다. 다른 서버를 동시에 띄우지 않는다. foreground 서비스에는 자동2시간 종료 기능이 없으므로 사용 후 직접 종료해야 한다.

이번에 실제 확인한 범위는 양 모델의16K native 코딩 벤치와 GLM foreground 서비스의 모델 조회·native tool 응답이다. Qwen의 별도 foreground smoke는 공통 실행 예산 부족으로 기동 전에 생략했다. 서비스 wrapper의 CPU/mock 테스트는 통과했지만 이를 실제 Qwen 서비스 실행으로 세지 않는다.

## 코딩 에이전트 연결

| 항목 | 값 |
|---|---|
| OpenAI 호환 base URL | `http://127.0.0.1:18080/v1` |
| model | Qwen 서버는 `qwen`, GLM 서버는 `glm` |
| 예시 API key | `local-only` — 외부 인증 토큰이 아닌 로컬 예시 값 |
| context / output | 16384 / 2048 |
| temperature | 0 |
| OpenCode provider/model | `thor-local/qwen` 또는 `thor-local/glm` |

[OpenCode 설정 예시](../runs/round5-20261108-independent/opencode-coding-project-example/opencode.json)의 base URL과 model을 현재 서버에 맞춘다. 기존 연동 안내의 격리된 작업 폴더와 읽기·수정·테스트 권한 범위를 따른다. 실제 API `tool_calls`를 처리해야 하며, 본문에 나온 `<tool_call>` 문자열을 실행 명령으로 간주하지 않는다.

Round6에서는 자체 native 평가기로 실제 파일 수정과 테스트까지 실행했다. OpenCode 앱 자체는 이번에 다시 실행하지 않았다. R5에서 확인한 text-only 연결과 앱의 전체 코딩 성공을 혼동하지 않는다. 코딩3 벤치의 직접 재실행 명령은 [설정 안내의 코딩 절](ROUND6-SETTINGS.md#native-코딩-에이전트-3과제)에 있다.

## 결과를 다시 검토할 때

고정 길이 속도는 입력512·출력256·동시 요청1, 설정별 새 서버3회의 중앙값이다. Chat18은 답변12개와 업무6개이며, 업무 중 코드·이야기4개는 자동 정답 점수를 주지 않았다. 코딩은 작은 로컬3과제이고 각 설정당1회다. SWE-bench나 일반 코딩 능력 순위가 아니다.

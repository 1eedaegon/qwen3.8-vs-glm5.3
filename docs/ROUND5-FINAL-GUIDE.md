# Round5 사용 가이드 — 독립 런타임·코딩·OpenCode

**Round5 실행과 최종 환경 복원 확인을 완료했다.** 두 모델의 코딩·서비스·OpenCode 텍스트 연결까지 실제 확인했으며, GLM 채팅 실패와 이전 로더 실패도 그대로 보존했다. 실행 완료와 모든 품질 통과는 다르다. 기존 [Round4 최종 가이드](FINAL-GUIDE.md)의 속도 권고는 유지한다.

현재 선택 기준은 다음과 같다.

| 필요한 것 | 사용할 설정 | 확인된 근거와 범위 |
|---|---|---|
| 이 환경에서 측정한 고정 길이 C1 속도 우선 | 기존 **Qwen FP8 hybrid + NemoClaw/CUTLASS/MTP4 + CPU minimum2601MHz** | Round4 새 서버3회 e2e 중앙값 **37.8825 tok/s**. 이번 독립 경로가 이를 넘지 못했다. [설정](ROUND4-SETTINGS.md) |
| NemoClaw에 의존하지 않는 검증 경로 | **Qwen llama.cpp IQ3 + Q8 draft/MTP1**, 원본 CPU 정책 | 새 서버3회 e2e 중앙값 **24.4779 tok/s**, 범위23.4973–24.5191. 품질12/12·로컬 코딩3/3·OpenCode 텍스트 연결 확인. [설정](ROUND5-SETTINGS.md) |
| GLM 독립 경로 | IQ1 본체/Q4 draft/MTP4+budget0, **제한된 코딩 실험용** | 로컬 코딩3/3·native API·OpenCode 텍스트 연결 확인. Chat 품질6/12·본문 내 추론 흔적으로 일반 채팅 추천 제외 |

위 속도는 P512/O256/C1에서 **출력 토큰 수/HTTP 요청시간(TTFT 포함)**의 요청별 중앙값을 서버마다 구한 뒤, 세 서버의 중앙값을 다시 구한 수치다. 양자화·가중치·CPU 정책이 달라 순수 런타임 가속 비교가 아니다. **고정 길이40 tok/s 목표는 미달**이며 자연 대화의 다른 분모와 섞지 않는다.

독립 Qwen은 MTP1·3·4를 선별한 뒤 MTP1을 두 번 더 확인했다. MTP1이 모든 입력에서 빠르지는 않았고, MTP 간 출력 hash도 달랐다. NVIDIA vLLM 이미지와 기존 FP4-Local checkpoint는 로더 호환 문제로 측정0이었다. 실패를 속도0 또는 공식 paired checkpoint 전체의 실패로 일반화하지 않는다. 세부 원문은 [Round5 결과](ROUND5-RESULTS.md)에 있다.

## 코딩에 사용할 때의 실제 차이

동일한 로컬 Python 저장소3과제에서 native 도구로 읽기→수정→공개 테스트→후속 응답→최종 숨김 테스트를 수행했다. 아래 세 경로는 원본 CPU 정책, context16384/C1, 같은 과제·예산을 사용했다.

| 설정 | 정답 | 모델 호출 | 서버 기동초 | 준비 후 평가기 경과초 |
|---|---:|---:|---:|---:|
| 독립 Qwen llama.cpp IQ3/MTP1 | 3/3 | 13 | 46.5628 | 90.3024 |
| 기존 Qwen Nemo FP8/CUTLASS/MTP4 대조 | 3/3 | 12 | 430.6505 | **51.9308** |
| 독립 GLM llama.cpp IQ1/MTP4+budget0 | 3/3 | 16 | **22.8587** | 160.0544 |

Qwen IQ3 원문, Nemo 원문, GLM 원문. 각각 **한 번**의 관측이며 기동에는 당시 파일·컴파일 캐시 조건이 반영된다. 서버 기동 시간과 평가기 시간은 별도 구간이며 전체 작업의 벽시계 시간과 같지 않다. Qwen 두 경로에서는 Nemo의 준비 후 수행이 빠르고 IQ3의 기동이 짧았다. 상시 운영과 자주 재시작하는 사용의 손익분기점까지 측정한 것은 아니다.

생성 코드·응답·호출 수가 다르고 GLM은 모델·양자화도 다르므로 품질 동등성이나 동일 출력의 가속률을 주장하지 않는다. **3과제 통과는 SWE-bench 점수나 일반 코딩 능력 보증이 아니다.** GLM slug 과제는 공개 테스트2회 실패를 수정해 통과했고8turn 상한까지 사용했다. 이번 Nemo 코딩 대조는 CPU minimum을 올린 Round4 속도 설정과도 다르다.

Qwen core chat은 별도 context4096에서 품질12문항과 속도20요청을 완료했다. Default 속도10요청 중6개는 reasoning-only/length로 끝났고, thinking-off10개는 모두 본문과 자연 종료를 반환했다. 이 속도 문항의 내용 정답성은 채점하지 않았으며, 코딩3과제와 구분한다.

## Qwen을 바로 연결하기

아래 명령은 검증한 config/case를 재사용하고 새 출력 폴더만 지정한다. **한 번에 서버 하나만 실행**한다. core chat은4K, coding/service는 별도16K다. 이미지·가중치 pin과 screen/chat 재현 명령은 [ROUND5-SETTINGS](ROUND5-SETTINGS.md)에 있다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
bench_python=/nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python
round5_dir=runs/round5-20261108-independent
PYTHONPATH=. "$bench_python" "$round5_dir/harness/serve.py" \
  --config "$round5_dir/proposals/qwen-llama.config.json" \
  --cases "$round5_dir/qwen-llama-mtp1-coding-service-cases.json" \
  --port 18080 --out "$round5_dir/my-qwen-service-02"
```

`Ready` 후 같은 호스트에서 **base URL `http://127.0.0.1:18080/v1`**, **model ID `qwen`**으로 연결한다. 이 case는 `--jinja --reasoning off`와 template-native 파싱을 사용한다. Qwen의 실제 native API 검사는 요청별 thinking override 없이 `read_file(task.py)` 구조화 호출을 반환했다. 이 연결 검사에서 도구 자체는 실행하지 않았다.

서비스는 Ctrl+C/SIGTERM까지 유지된다. 종료 후 `completion.json`의 `shutdown_complete`, `policy_restored`, `release`, `cleanup_errors`를 확인한다. 실제 SIGTERM 검사는 CLI130이면서 정상 반환·원복을 확인했다. 짧은 검사이므로 장기 서비스 안정성을 보증하지 않는다.

위 서비스를 종료한 다음 로컬 코딩3과제를 다시 평가하려면 별도 새 서버를 사용한다.

```bash
PYTHONPATH=. "$bench_python" "$round5_dir/harness/stage.py" \
  --config "$round5_dir/proposals/qwen-llama.config.json" \
  --cases "$round5_dir/qwen-llama-mtp1-coding-service-cases.json" \
  --mode coding --repeats 1 --port 18080 \
  --out "$round5_dir/my-qwen-coding-02" \
  --coding-sandbox-image sha256:df9f8524fe22ebab73129d3f29314933cdbd25595dacadb5b61eb58ad2e4a6a3
```

생성 코드는 모델 서버와 분리한 CPU/runc/network-none/non-root 컨테이너에서 테스트한다. `execution_complete`와 `coding_quality_passed`를 따로 읽고 과제별 turn/tool/final-tests 원문을 확인한다. CLI0만으로 정답을 판정하지 않는다. 평가 계약.

## OpenCode에서 실제 확인한 설정

설치된 버전은 **OpenCode1.19.5**다. V1의 `provider/npm/options` schema를 사용하며 최신 V2 예시와 혼용하지 않는다. 실제 성공한 04 config, 정확한 Docker·앱 argv, 실제 실행·정리 영수증을 보존했다. 기존 실행 폴더·CID·컨테이너 이름을 재사용하지 않는다.

연결 검사에서 필요한 구분은 다음과 같다.

- 모델 항목의 **`temperature: true`는 sampling 기능 선언**, agent의 **`temperature: 0`은 실제 요청값**이다. 이 버전은 기능 선언이 없으면 agent의0도 생략한다. 이 수정만 적용한03은 여전히 빈 응답이었다.
- 단일 연결용 custom agent에 `steps:1`을 주면 첫 요청에도 종료용 assistant 문구가 붙었다. 이를 피하도록 **2 이상을 설정하되 실제 검증값은 `steps:2`**다. 더 큰 값의 행동까지 검증하지 않았다.
- 기존 Nix ripgrep와 의존성을 읽기 전용으로 제공하고 전용 PATH를 사용했다. 도구 권한은 deny-all, HOME/설정/작업공간은 별도 격리했다. Docker host network는 loopback 연결을 위한 공유이며 외부 통신 차단 장치가 아니다.

04는 **`THOR_CONNECTION_OK`**, stop·출력5토큰·reasoning0, exit0와 컨테이너 정리를 모두 확인했다. 검증 원문. 앞선 bubblewrap UID map 실패와02/03 빈 응답은 그대로 남겼다. 소스의 요청 구성 변화는 확인했지만 이전 빈 응답의 원인을 하나로 확정하지 않는다.

**OpenCode 텍스트 연결은 성공했고 OpenCode 자체의 read/edit/test 코딩 흐름은 미실행이다.** 별도 코딩 harness의3/3과 합쳐 OpenCode 코딩 성공으로 표시하지 않는다. 일반 프로젝트 권한 예시와 향후 도구·코딩 벤치 범위는 연동 안내를 따른다.

## GLM과 최종 종료 상태

GLM 최초4설정과 MTP3·4의 추가2회씩, **총8서버·48요청을 완료·반환**했다. MTP0/1 단회 e2e 중앙값은11.5668/15.3841 tok/s다. MTP3·4 각각3서버의 중앙값은 **16.2577/16.4578 tok/s**로, 선언한 주지표에서1.23% 높은 **MTP4를 후속 평가에 선택**했다. 반면 wall aggregate 중앙값은3의16.1670보다4의16.0317이0.84% 낮고 최장 요청도17.340초 대18.849초로 느렸다. 선택 원문. 모든 작업의 우위를 뜻하지 않으며 실제 load-mode는 dio다.

원래 `--jinja` chat은32요청을 완료·반환했다. 품질12문항은 API 오류0이지만 **미완료3+reasoning 정책 위반9로0/12 통과**다. Default/off 속도20요청도 전부 reasoning-only/length이며 대응 출력이 같았다. answer_failures0은 본문 정답을 모두 검증했다는 뜻이 아니며, 이 결과를 GLM의 일반 능력 실패로 확대하지 않는다.

| GLM 후속 검사 | 현재 상태와 한계 |
|---|---|
| 원래 off coding3과제 | 0/3, 각 첫 turn의 thinking_policy로 중단·반환 완료. Native read_file7개가 제안됐지만 실행 도구0개이므로 실제 수정 능력을 평가한 실패가 아님 |
| Budget0 chat | 32요청 완료·반환, 품질6/12. K1 설명·`</think>`, C2/J2/J3의 fence, K3 length, R3 잘못된 답·출처. 모두 형식 문제로 축소하지 않음 |
| Budget0 coding3과제 | 3/3 통과·반환,16모델 호출·18도구 실행, 입력17,794/출력2,347토큰. 위 시간 표와 같이 단회·작은 과제 범위로만 인정 |
| Budget0 서비스·OpenCode | Native 도구 파싱·OpenCode 텍스트 연결 통과, SIGTERM/130 후 release·정책 원복 성공 |

MTP4 원래 chat case와 원래 coding/service case는 보존했다. 후속 budget0 chat은 원래 chat에 off+budget0을, budget0 coding/service은 원래 off coding에 budget0만 추가한 프로필이다. [설정 문서](ROUND5-SETTINGS.md)에 실제 평가한 budget0 chat/coding 재현 명령이 있다. 단기 연결·종료를 검증한 제한적 서비스 재현은 아래 case를 사용한다.

```bash
# GLM의 제한된 실험용 서비스; 일반 채팅 권장 프로필이 아님
PYTHONPATH=. "$bench_python" "$round5_dir/harness/serve.py" \
  --config "$round5_dir/proposals/glm-llama.config.json" \
  --cases "$round5_dir/glm-selected-budget0-coding-service-cases.json" \
  --port 18080 --out "$round5_dir/my-glm-budget0-service-01"
```

GLM model ID는 `glm`이다. 서버의 `--reasoning off`와 요청의 `chat_template_kwargs.enable_thinking=false`는 **의도한 정책**으로 기록한다. GLM template는 해당 변수를 참조하지 않고 `<think>` prefix를 넣는다. Budget0의 빈 reasoning 필드만으로 thinking이 완전히 꺼졌다고 판단하지 않으며 실제 본문도 확인한다. SG default/off 속도는19.4785/19.5018 tok/s지만 각각10개 본문 중6개가 length 종료이고 내용은 미채점이다. **일반적인 독립 사용 권장은 Qwen으로 유지하고 GLM budget0은 검증한 작은 코딩 과제 범위의 실험용으로 둔다.**

GLM에서도 별도로 실제 검증했다. Native API는 `read_file(task.py)` 호출1개를4.2944초에 반환했으며 이 단일 요청의 reasoning/추론 태그는 비었고 도구는 실행하지 않았다. OpenCode GLM01은 **`THOR_CONNECTION_OK`·stop·입력132/출력6/reasoning0**,8개 check와 컨테이너 정리를 통과했다. 정확한 GLM config·Docker argv, 실제 실행·정리 기록. 이 텍스트 연결 성공이 chat6/12 한계나 OpenCode 코드 편집 미검증을 없애지는 않는다.

계열 실행 순서는 Qwen 종료 후 GLM을 실행하고 GLM 종료까지 완료했음을 기록한다. GLM 단계4044.68초는7200초 예산 이내였다.

최종 벤치 집계는 **20서버·218측정 요청**이며 core174·coding44요청으로 나뉜다. 품질 미통과 실행도 포함하고, warmup·기동 smoke·native API·OpenCode·GPU probe는 제외했다. NVIDIA 모델 로더 실패·중단3개 physical attempt와 중단 건의 개별 반환 영수증 누락은 별도 기록이다.

최종 환경 원문의 2026-11-07 19:50:03 UTC 확인에서13개 check가 모두 true였다. 벤치 컨테이너 없음·기존 `agent-app` 보존·GPU 정상, VM45390/GPU power auto/CPU7정책 원복, swap0·약51.44GiB 디스크 여유와 고정 코드 불변을 확인했다. 과거 실패·중단의 개별 증거 한계는 [전체 결과](ROUND5-RESULTS.md)에 남겼으며 최종 정상 상태로 소급 덮어쓰지 않는다.

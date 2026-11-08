# Round5 결과 — 독립 런타임·코딩 에이전트

**Round5의 예정 벤치·서비스 점검·최종 환경 반환을 완료했다.** Qwen llama.cpp MTP1은 세 재시작 중앙값 **24.4779 tok/s**, 대화 품질12/12, SG 기본29.2075·thinking-off33.3545 tok/s, 로컬 코딩3/3을 확인했다. GLM은 사전 지정한 요청 e2e 중앙값 기준 **MTP4 16.4578 tok/s**를 선택했지만 MTP3의 aggregate·최저 속도가 더 좋았다. GLM의 원래 thinking-off 계약 실패는 보존했고, 별도 budget0 설정은 대화6/12·코딩3/3이었다. 이 설정을 일반 대화 품질의 해결책으로 확정하지 않는다. 같은 로컬3과제의 준비 후 경과는 Qwen IQ3 90.30초·Nemo 대조51.93초·GLM160.05초이며, 시작 비용·호출 수·출력은 달랐다. NVIDIA 이미지와 기존 FP4-Local 조합은 로더 실패·측정0이다. 어느 이번 GGUF screen도40 tok/s 목표를 충족하지 못했다. [계획](ROUND5-PLAN.md), [원문 재집계](../runs/round5-20261108-independent/results-summary.json), 최종 실행 집계.

## 비교 기준과 지표

| 구분 | 기존 결과 | 이번 사용 범위 |
|---|---:|---|
| Round4 Qwen NemoClaw FP8 hybrid + CPU minimum/CUTLASS/MTP4 | P512/O256/C1 **37.8825 tok/s**, 새 서버3회 중앙값 | 과거 속도 기준. 이번 독립 런타임 후보의 승자로 포함하지 않음 |
| Round2 Qwen llama.cpp IQ3 + Q8 draft/MTP3 | 같은 shape **23.3549 tok/s**, 새 서버3회 중앙값 | 같은 image·체크포인트를 재사용하는 직접적인 과거 대조 |
| Round2 GLM llama.cpp IQ1 + Q4 draft/MTP3 | 같은 shape **16.2590 tok/s**, 새 서버3회 중앙값 | GLM 차례의 과거 대조. 이번 GLM 결과가 아님 |

[Round4 결과](ROUND4-RESULTS.md), [Round2 GGUF 설정·근거](ROUND2-SETTINGS.md), 실제 재사용 pin과 변경점. Round4는 CPU 최소 주파수를 올린 실험이고 이번 wrapper는 CPU 주파수를 변경하지 않는다. 양자화·가중치·런타임·입력 생성 방식이 다르면 같은 길이만으로 동일 계산이나 품질을 주장하지 않는다.

Screen은 고정 seed20261104, temperature0, 입력512/출력256, C1, context1024, warmup2+측정6, 새 HTTP 연결이다. 주지표는 `output_tokens/HTTP_elapsed`의 요청별 중앙값이며 TTFT를 포함한다. `sum(output_tokens)/wall_s`, 요청시간을 합친 pooled 속도, llama 내부 decode 시간으로 계산한 속도는 별도 분모다. 과거 llama decode의255/256 정의 차이는 기존 감사를 따른다. 서로 다른 분모의 수치를40 tok/s 목표나 같은 순위로 섞지 않는다.

## 준비·probe·실패 기록

| 활동 | 실제 결과 | 해석 |
|---|---|---|
| NVIDIA 공식 image pull | 성공, 약784.16초 | 이미지 준비 성공이며 모델 성공이 아님 |
| 기본 Thor CUDA probe | kernel_ok=true, SM11.0·torch2.13/CUDA13·vLLM385dce 확인 | 작은 기본 연산만 검증. quantized 모델 전체 경로는 미검증 |
| probe 직후 release | 원래120초/3GiB 기준 실패 | 실패 원문 유지. 후속 같은 기준 재확인에서 통과 |
| FP4-Local 원본 nested 경로 | 첫 시도 `Cannot find any model weights`; 자동 재시도 중단 | 실패1회+중단1회, 측정0 |
| 동일 가중치 flat view | 21shard 탐색 후 `nvfp4_csf_exceptions` 미지원 파라미터로 실패 | 실패1회, 측정0. 이 checkpoint/image 조합의 로더 호환 실패 |

이미지는 `ghcr.io/nvidia-ai-iot/vllm@sha256:512bf772c7ef221df1a66ab9c95546d77daeba6ba61723692852e6eb0cae7526`, 실제 로컬 ID는 `sha256:df9f8524fe22ebab73129d3f29314933cdbd25595dacadb5b61eb58ad2e4a6a3`다. Pull 완료, 기본 probe와 원래 release 실패, 후속 readback 성공. 후속 검사는 원래 실패를 성공으로 덮어쓰지 않으며 반환 지연 원인을 확정하지 않는다.

실제 시도한 가중치는 `nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6887e18c089fdea8509a33e63429a3300`다.31파일의 SHA 재검증을 보존했다. 공식 recipe의 `local-inference-lab` 최신 QAD 또는 image에 묶인 `ada4da32…` checkpoint를 실행한 결과가 아니다. 따라서 이번 실패를 공식 paired checkpoint의 실패로 일반화하지 않는다. 재검증, image MTP alias.

Flat view는 tensor375,487개의 이름을 보존하고 index의 `tensors/<basename>`만 `<basename>`으로 바꿨다.21가중치는 원본과 같은 inode의 hardlink이며 재양자화·가중치 수정이 아니다. 이 탐색 수정은 통과했지만 이어서 `w2_weight_scale.nvfp4_csf_exceptions`가 없는 로더 오류가 발생했다. PLE packing이 맞는다는 준비 관측만으로 CSF를 포함한 전체 quantization 호환을 보장할 수 없었다. Flat view 독립 검토, 실패 로그, 실패 결과·release.

반환 증거의 범위를 구분한다. 원본 경로의 첫 실패와 flat 실패에는 각각 실제 release 수치가 있다. 원본 경로의 **두 번째 중단 attempt는 `release=null`, `finished_at=null`**이다. 해당 stage의 `all_released=true`는 이전 failed state를 기반으로 하므로 이 중단 attempt의 개별 반환 영수증을 대신하지 않는다. Root는 flat 실행 전에 managed container 부재·메모리/전력 정책 복원을 확인했지만 그 현장 조회의 원문은 별도 저장하지 않았다. 다음 flat 시도의 `host-before.json`과100+6GiB 사전 gate 통과는 후속 상태 관측이며, 누락된 원래 release를 소급 작성하지 않는다. 중단 attempt, Stage completion, 후속 host-before.

## Qwen 독립 llama.cpp 선별

현재 image는 기존 `sha256:68b923110f886bb17d54349c430d94cd029de5525859f0ec751cef3cc5de3412`, 본체는 `UD-IQ3_XXS`, draft는 `Q8_0`이며 둘 다 revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`이다. mmap, GPU layers999, f16 KV, FA on, batch2048/ubatch512, threads14, lazy off를 유지한다. 실제 manifest, 첫 실제 launch.

| 최초 선별 후보 | 새 서버·요청 | e2e 중앙값 | wall aggregate | 최저 요청 e2e | TTFT p50초 |
|---|---:|---:|---:|---:|---:|
| MTP3 | 1·6 | 23.9084 | 23.7804 | 20.6347 | 2.0577 |
| MTP1 | 1·6 | **24.4779** | **24.7422** | **23.1366** | 2.0513 |
| MTP4 | 1·6 | 23.9778 | 22.8879 | 18.4339 | 2.0459 |

세 후보 모두6/6 입력512·출력256, 합계 입력9216/출력4608토큰이며 원문 timing의 `cache_n=0`도18/18 확인했다. 각 result에 release 수치가 있고 stage는 exit0·execution_complete/all_released=true다. 실제 시작 시각 순서는 **MTP3→MTP1→MTP4**다. 입력 case 목록3/4/1과 다르며, 반복·순서 균형을 갖춘 실험으로 표현하지 않는다. MTP3, MTP1, MTP4, 완료 기록.

MTP1은 같은 날MTP3보다 e2e 중앙값+2.38%, wall aggregate+4.04%지만, 대응 입력에서 더 빠른 것은 **2/6개**다. 입력4·5가 약20.39%·12.06% 빨라진 반면 나머지는1.44–3.75% 느렸다. MTP4와 비교하면 중앙값+2.09%, aggregate+8.10%, 더 빠른 입력은4/6개였다. 가장 느린 요청의 지연은 MTP3의12.406초·MTP4의13.887초에서 MTP1의11.065초로 줄었다. 모든 입력에 같은 이득이 생긴 결과가 아니다. 현재24.4779는40 목표에 미달하며, 같은 선별 자료로 후보를 고른 선택 편향을 후속 반복에서 따로 확인한다.

MTP1과MTP3/4의 저장 출력 SHA는 각각0/6 일치했고 MTP3와MTP4는1/6만 같았다. 품질 동등성 또는 동일 출력의 순수 커널 가속을 주장하지 않는다. 이번MTP3는 Round2 세 서버 각각의 출력 SHA와 draft/accepted 수가6/6씩, 총18/18 대응 일치했다. 같은 고정 client·seed·model/tokenizer pin을 재사용하지만 원문 요청 token ID 배열은 저장하지 않았으므로 독립적인 입력 payload 재해시를 했다고 쓰지 않는다. 출력도 전체 본문 대신 저장 SHA와 샘플을 대조했다.

측정6요청의 llama `draft_n`/`draft_n_accepted` 합계는 MTP1 **815/711(87.24%)**, MTP3 **1448/1044(72.10%)**, MTP4 **1692/1103(65.19%)**다. 여기서 `draft_n`은 제안 토큰 수이며 vLLM의 draft 단계 수와 다르다. 이를 분모로 GPU 단계 지연이나 `1+accepted/steps`를 추정하지 않는다. 수락 비율 하나만으로 최적 후보를 결정하지 않는다.

MTP1의 추가 두 새 서버도6요청씩 완료·반환했다. 세 실제 launch의 argv와 환경은 완전히 같으며, 두 stage의 측정 모듈 SHA·seed·입력 생성 설정도 같다. Manifest의 `prompt_sha256`은 둘 다 null이므로 실제 요청 본문의 hash 일치를 확인한 것은 아니다. 추가12요청의 출력 SHA와 draft/accepted 수는 최초 대응 요청과12/12 일치했다. 첫 추가 실행은 최초보다 중앙값이 **4.006% 낮고6개 요청 모두 느렸지만**, 저장 출력과 수락 토큰 수는 같았다. 출력 경로 변화 없이도 이 정도 실행 변동이 관측됐다. 추가 manifest, 추가1 결과, 추가2 결과, 추가 stage 완료·반환.

| MTP1 실행 | e2e 중앙값 | wall aggregate | 최저 요청 e2e | 최대 요청 지연초 |
|---|---:|---:|---:|---:|
| 최초 선별 | 24.4779 | 24.7422 | 23.1366 | 11.0647 |
| 추가1 | 23.4973 | 23.7355 | 21.7938 | 11.7464 |
| 추가2 | 24.5191 | 24.6964 | 22.9545 | 11.1525 |
| 재시작 중앙값 | **24.4779** | **24.6964** | — | — |

재시작별 e2e 범위 폭은 중앙값의4.17%다.18개 요청을 한데 모은 e2e 중앙값24.1002와, 요청시간 합을 분모로 한 pooled24.3832는 위 재시작 중앙값과 다른 지표다. 요청 분위수는 아래처럼 분리했다. `nearest rank = 정렬값[ceil(q×n)-1]`을 사용하므로18요청의 p5와 p95는 각각 최저·최고와 같다. 작은 표본에서 안정적인 운영 tail을 추정한 수치가 아니다.

| 비교 집단 | 요청 수 | e2e 최저=p5 | e2e p50(nearest rank) | e2e p95=최고 | 지연 p95=최대초 | TTFT p50/p95초 |
|---|---:|---:|---:|---:|---:|---:|
| 이번 MTP1 세 서버 | 18 | 21.7938 | 24.0872 | 26.6322 | 11.7464 | 2.0543 / 2.3796 |
| 이번 MTP3 한 서버 | 6 | 20.6347 | 23.4756 | 27.1465 | 12.4063 | 2.0577 / 2.2138 |
| 과거 Round2 MTP3 세 서버 | 18 | 18.9018 | 22.8649 | 26.8274 | 13.5437 | 2.0838 / 2.3807 |

과거 MTP3 세 서버의 e2e 중앙값은23.3549(범위22.2324–23.8499)다. 이번 MTP1은 이 과거 중앙값보다4.81%, 이번 MTP3 단회보다2.38% 높다. 그러나 과거와 현재를 합쳐 동일 조건의 MTP3 네 반복으로 취급하지 않으며, 새로 동시 비교한3대3 실험이나 유의성 검정 결과도 아니다. 각 입력의 MTP1 세 회 중앙값을 기준으로 현재 MTP3보다 빠른 입력은 여전히 **4·5번 두 개뿐**이다.

| 대응 입력 | MTP1 세 회 중앙값 tok/s | 이번 MTP3 단회 대비 | 과거 MTP3 세 회 입력별 중앙값 대비 |
|---|---:|---:|---:|
| 1 | 22.9545 | −2.22% | +0.95% |
| 2 | 26.1280 | −3.75% | +0.25% |
| 3 | 26.3140 | −3.04% | −1.44% |
| 4 | 24.8426 | +20.39% | +25.20% |
| 5 | 24.0667 | +11.85% | +15.68% |
| 6 | 23.9668 | −1.54% | −0.02% |

이번 corpus에서 MTP1은 관측 최저 속도·최대 지연이 더 좋고 wall aggregate 재시작 중앙값도 현재 MTP3보다3.85% 높아, 대화·코딩 후속 평가에 사용했다. **MTP1을 모든 입력에서 더 빠른 안정적 기본값으로 확정하지 않는다.** 세 단회 중 최고값을 먼저 선택한 편향, 시간순 실행, 현재 MTP3 한 반복과 서로 다른 합성 출력이라는 한계가 남는다. 선택한 MTP1의 대화 품질12/12·로컬 코딩3/3은 이후 완료했지만, 이를 GGUF MTP 후보 간 품질 동등성으로 확대하지 않는다. 세 MTP1 실행 모두40 tok/s 목표에는 미달했다.

저장된 다섯 tegrastats 로그에는 서버 전체 생애주기에서 CPU972–2601MHz가 관측되고 GPU 온도 범위도 서로 다르다. 정확한 요청 epoch와 GPU 주파수 필드가 없고 로딩·대기·종료 표본이 섞여 있으므로 측정 구간의 동일 클럭·온도를 증명하지 못한다. 이를 원인으로 속도 차이를 설명하거나 에너지/토큰으로 환산하지 않는다. 로그별 범위·표본 수·SHA는 [재집계 JSON](../runs/round5-20261108-independent/results-summary.json)의 `mtp1_confirmation.telemetry`에 저장했다.

## 품질·실제 코딩 에이전트

| 평가 | 실행 계약 | 현재 상태 |
|---|---|---|
| Chat 품질·업무 속도 | 별도 context4096/C1 서버, 품질12+default10+thinking-off10 | Qwen12/12. GLM 원래0/12(미완료3·정책9), budget0은6/12(미완료1·답안 계약5) |
| Local 코딩 에이전트 | 별도 context16384/C1 서버, 고정3과제·네이티브 read/write/test 호출 | Qwen3/3·13호출, Nemo3/3·12호출. GLM 원래0/3은 정책 중단, budget0은3/3·16호출 |
| CPU sandbox·정답 fixture 통합 검증 | 격리1+초기 실패3+정답 공개/최종6 | Root 실제10/10 통과 |

Qwen chat은 IQ3/Q8 draft/MTP1, 원래 CPU 정책과 native Jinja template를 사용했다. 한국어·코드 정적 계약·JSON·자료 검색의 고유12문항 모두 정답 판정, `stop` 종료, reasoning 빈값이었다. 입력720/출력184토큰이며 J2는 fence 없는 raw JSON 정렬 결과였다. 정적 코드 문항 통과는 생성 코드를 실행하는 코딩 에이전트 점수가 아니다. 12문항 원문·판정, 실제 launch, 완료·반환.

| Qwen SG 정책 | 요청 | completion토큰 / 요청시간 합초 | aggregate tok/s | stop / length | 답변 본문 / reasoning-only |
|---|---:|---:|---:|---:|---:|
| upstream 기본 | 10 | 7172 / 245.5531 | **29.2075** | 4 / 6 | 4 / 6 |
| 명시적 thinking-off | 10 | 6060 / 181.6849 | **33.3545** | 10 / 0 | 10 / 0 |

SG는 같은5범주·출력 cap256/512/1024/64/2048을 각2회 요청했다. 기본 payload는 원본4필드만 사용하고 thinking·seed를 덧씌우지 않았다. Off는 `chat_template_kwargs.enable_thinking=false`만 추가했다. 기본의 Code·Math·LongCode 각2회는 토큰 상한에 도달한 reasoning-only 응답이므로6개 최종 답변을 완성했다고 세지 않는다. Off는10개 모두 본문이 있고 자연 종료했지만 SG 내용의 정답성이나 생성 코드 실행은 채점하지 않았다. Completion 토큰에는 reasoning도 포함되며, 서로 다른 응답 길이·정책의29.21→33.35를 동일 작업의 가속률로 해석하지 않는다. 이 합산 지표는 screen의24.48 또는 다른 공개 환경의46.7과 직접 같은 점수가 아니다. 기본10개 원문, Off10개 원문.

동일 서버 내1·2회차 aggregate는 기본27.4484/31.2076, off32.9634/33.7549 tok/s다. 각 정책의5범주는 두 회차에서 content·reasoning·completion 수·finish가 모두 같았다. 다만 default Q&A의 cached prompt 수는0→42, off Math는0→27로 바뀌어 전체 usage 객체까지 같은 것은 각각4/5범주다. Default 나머지9요청에는42개 cached prompt token이 보고됐다. 따라서 두 회차를 독립 서버 반복이나 완전 cache-miss 측정으로 표현하지 않으며, 동일 출력에서의 속도 변화 원인을 prefix cache 하나로 단정하지 않는다. Replay12개와 SG20개의 별도 원문 파일은 state의 embedded32개와 일치했다. SG20개의 HTTP response JSON·usage·finish도 별도 추출 값과 같았다.

GLM 원래 설정의 chat32요청도 실행·반환을 완료했다. **공식 계약 통과는0/12이며, 길이 제한 미완료3개(K1/R1/R2)와 thinking-off 정책 위반9개로 구분한다.** HTTP/프로토콜 오류는0개다. 이0/12를12개 내용 오답이나 모델이 답을 만들지 못한 결과로 해석하지 않는다. Stage는 `execution_complete=true`, `quality_passed=false`다. 품질 replay 원문, 완료·반환.

별도 보조 진단으로 `stop` 종료9개의 본문만 동결된 기존 정답 검사에 넣었을 때6개(K2/C1/C2/J1/K3/C3)가 통과했다. J2/J3/R3은 JSON을 markdown fence로 감싸 엄격 JSON 형식 검사에 실패했다. 이3개의 fence 안 payload는 정답과 일치했지만, 이는 형식·내용을 구분한 진단일 뿐 공식 점수나 허용 답안을 바꾸지 않는다. C3의 Python fence는 기존 AST 검사에서 원래 허용한다. 공식 `answer_failures=0`은 정책 검사가 먼저 실패한 결과이며, 본문 형식 오류가 전혀 없다는 뜻이 아니다. 원문·fixture·공식0/12는 보존하고, 미완료3개의 빈 본문에는 내용 판정을 붙이지 않았다. 보조 근거는 [재집계 JSON](../runs/round5-20261108-independent/results-summary.json)의 `glm_original_replay_auxiliary`에 있다.

| GLM 원래 설정의 SG 요청 정책 | 요청 | completion토큰 / 요청시간 합초 | aggregate tok/s | stop / length | 답변 본문 / reasoning-only |
|---|---:|---:|---:|---:|---:|
| upstream 기본 | 10 | 7808 / 458.3098 | 17.0365 | 0 / 10 | 0 / 10 |
| `enable_thinking=false` 요청 | 10 | 7808 / 458.3937 | 17.0334 | 0 / 10 | 0 / 10 |

두 정책의 대응10응답은 content·reasoning·prompt/completion/total 수·finish가 모두 같았다. 전체 usage는 Math1회차의 cached prompt9→25 차이 때문에9/10만 같았다. 각 정책 안의 두 회차도5범주 모두 content·reasoning이 같았으며, aggregate는 기본17.0156/17.0574, 요청 off17.0194/17.0474 tok/s였다. **이번 출력에서는 off 요청이 reasoning을 억제하지 못했고, 이17 tok/s는 완성된 답변 처리량이 아니다.** 전부 출력 cap까지 reasoning을 내보내고 종료했다. 기본 SG 원문, 요청 off 원문.

GLM의 별도 budget0 chat32요청도 완료·반환했다. 실제 원래 chat launch는 `--jinja`였고, 후속은 **`--reasoning off`와 `--reasoning-budget 0` 두 플래그를 추가**했다. 따라서 아래 차이를 budget0 하나만의 독립 효과로 귀속하지 않는다. 같은 고정 fixture의 공식 통과는 **6/12**, 미완료1개(K3)·답안 계약 실패5개·reasoning 필드 정책 실패0개·프로토콜 오류0개다. 입력839/출력580토큰, stop11/length1이며12개 모두 본문이 있었다. 후속 실제 launch, 품질 원문, 완료·반환.

실패의 내용도 구분한다. K1은 정답4줄에 영어 자기 설명과 literal `</think>` 및 반복 답변을 덧붙여 exact 계약에 실패했다. C2는 올바른 JSON 배열을 fence·설명과 함께 냈고, J2/J3은 올바른 JSON을 fence로 감싸 엄격 raw JSON 계약에 실패했다. R3은 실제로 `지수/A`를 내어 기대 `도윤/B`와 답·출처가 달랐다. K3은 긴 영어 자기 설명 중 출력256 상한에 걸려 완료 답변으로 채점하지 않았다. **빈 reasoning 필드는 본문에 자기 설명이 없다는 증거가 아니다.** 공식6/12를 유지하며 fence를 벗겨 통과시키거나 정책·답안 조건을 완화하지 않았다.

| GLM budget0 서버의 SG 요청 정책 | 요청 | completion토큰 / 요청시간 합초 | aggregate tok/s | stop / length | 본문 / reasoning-only |
|---|---:|---:|---:|---:|---:|
| upstream 기본 | 10 | 7528 / 386.4784 | 19.4785 | 4 / 6 | 10 / 0 |
| 요청 thinking-off | 10 | 7528 / 386.0162 | 19.5018 | 4 / 6 | 10 / 0 |

두 정책의 대응10응답은 content·reasoning·전체 usage·finish가10/10 같았고, 각 정책의 두 회차도5/5범주가 같았다. 두 회차 aggregate는 기본19.4606/19.4964, 요청 off19.5178/19.4858 tok/s다. SG20개 모두 reasoning 필드는 비었지만 Code·JSON·LongCode의 두 회차씩 **12개는 length 종료**다. Q&A·Math만 각 정책에서 자연 종료했다. 본문20개를 완성·정답20개로 세지 않으며 SG 의미 정답성·생성 코드 실행은 채점하지 않았다. 모든 SG 요청은 cached prompt9를 보고했다. 원래 설정의 reasoning-only 출력과 내용·토큰 수가 달라 약17→19.5를 동일 작업의 가속률로 해석하지 않는다. 기본 원문, 요청 off 원문.

코딩 평가는 통계 버그 수정, 한국어 slug 기능 추가, cart/pricing 다중 파일 수정의 **로컬3과제 회귀 검사**다. SWE-bench 점수가 아니다. 실제 tool_calls만 허용하며 성공적인 read/write/public-test, 최종 파일과 같은 public pass 및 이후 종료, final hidden pass를 모두 요구한다. 단순 JSON 모양의 답변을 도구 호출로 복구하지 않는다.8turn·회당 최대2048/누적8192 completion token·과제600초, 자연EOS·temp0·seed20261104·thinking-off를 고정한다. 실행 완료와 정답 여부, context/토큰 한계·API 오류를 분리한다.

Qwen의 코딩 stage는 context16384/C1의 별도 서버에서 `--jinja --reasoning off`와 요청의 `enable_thinking=false`를 함께 사용했다. 세 과제 모두 실행 완료·정답 통과이며,13개 원문 응답에 native `tool_calls` 종료10개와 최종 `stop`3개가 있었다. 실제7회 read_file·4회 write_file·3회 run_tests가 원문 tool call ID/인자와 일대일로 일치했다. 공개 테스트 결과를 다음 모델 요청의 tool message로 전달한 뒤 최종 assistant가 종료했고, 그 사이 소스가 바뀌지 않았다. 실제 coding launch, 모든 과제·턴·테스트 원문, 완료·반환.

| 로컬 코딩 과제 | 모델 호출 / 도구 호출 | prompt / completion토큰 | 과제 경과초 | 공개 / 최종 숨김 검사 |
|---|---:|---:|---:|---:|
| 통계 버그 수정 | 4 / 4 | 3621 / 387 | 24.7944 | 4/4 · 5/5 |
| 한국어 slug 기능 | 4 / 4 | 4095 / 647 | 27.8535 | 4/4 · 5/5 |
| cart/pricing 다중 파일 | 5 / 6 | 6616 / 946 | 37.6443 | 4/4 · 5/5 |
| 합계 | **13 / 14** | **14,332 / 1,980** | 전체 suite **90.3024** | **12/12 · 15/15** |

90.3024초는 모델 로딩을 제외한 API·도구·CPU sandbox 실행 경과시간이며 토큰 생성 속도가 아니다. 서버 준비46.5628초는 별도다. Prompt 합계는 매 turn 재전송한 대화 이력을 포함하고, usage의 cached prompt 합계12,043도 보존했다. 실제 한 turn 최대 prompt1952/completion431, 과제 최대5turn·completion946으로 한계에 도달한 요청은 없다. 모든 과제가 수정 후 첫 공개 테스트에서 통과했으므로 실패 테스트를 보고 재수정하는 능력까지 관측한 것은 아니다.

실제 공개3회·최종3회는 CPU sandbox6개에서 실행됐고, 각 컨테이너의 제한된 argv·exit0·정확 테스트 수·자동 삭제 후 부재 확인이 저장됐다. 마지막 공개 테스트 시점의 소스 SHA, 최종 과제 SHA 및 저장 파일 SHA는 네 파일 모두 같았다. Fixture·평가기6모듈 pin도 동결본과 일치했다. 이 결과는 한 서버·고유3과제·최종 숨김15검사의 범위이며, 일반 저장소 작업이나 적대적인 테스트 조작에 대한 검증으로 확대하지 않는다.

같은 고정 과제·평가기·sandbox·thinking-off·예산으로 **Nemo FP8 hybrid/MTP4/CUTLASS의 별도 코딩 대조**도 실행했다. Context16K/C1, 원래 CPU 정책, 실제 GPU memory fraction0.845, graph `[1,2,4,5,8]`, native `qwen3_coder` parser를 사용했다. 세 과제 모두 통과·반환했고 native 도구14개(read7/write4/test3), 공개12/12·최종 숨김15/15 및 CPU sandbox6개 정리를 원문으로 확인했다. API 종료는 tool_calls9/stop3이다. 실제 launch, 코딩 원문, 완료·반환.

| 같은 로컬3과제·각1서버 | 과제 통과 | 모델 호출 | prompt / completion토큰 | 서버 시작초 | 준비 후 suite초 | 시작+suite 합초 |
|---|---:|---:|---:|---:|---:|---:|
| 독립 llama.cpp IQ3/MTP1 | 3/3 | 13 | 14,332 / 1,980 | 46.5628 | 90.3024 | 136.8652 |
| Nemo FP8 hybrid/MTP4 대조 | 3/3 | 12 | 12,245 / 1,505 | 430.6505 | 51.9308 | 482.5813 |
| GLM llama.cpp IQ1/MTP4·budget0 | 3/3 | 16 | 17,794 / 2,347 | 22.8587 | 160.0544 | 182.9130 |

Nemo의 준비 후 suite 경과는42.49% 짧았고 과제별 시간도12.8643/15.7722/23.2833초로 줄었다. 하지만 cart의 두 파일 쓰기를 같은 turn에 묶어 모델 호출이1회 적었고 completion도475토큰 적다. 최종 소스4파일의 SHA와 마지막 답변3개는 모두 IQ3와 달랐다. 가중치·양자화·MTP·런타임도 달라 이 비율을 동일 계산의 순수 커널 가속으로 볼 수 없다. 두 구현이 이 검사에 모두 합격했다는 관측이며 일반 코딩 품질의 동률 또는 우열은 아니다.

서버를 이미 준비해 둔 조건에서는 이번 Nemo 과제 경과가 짧았고, 한 번 시작해 이3과제만 수행하는 조건에서는 IQ3의 준비 비용이 훨씬 작았다. `startup_s + suite elapsed`는 이를 보여주기 위한 명시적 합이며 smoke·종료·release 등 다른 수명주기 비용을 제외한다. 전체 cold-start 응답 시간이나 반복 서비스의 손익분기점을 실측했다고 표현하지 않는다. 두 대조 모두 서버1회라 재시작 변동은 아직 검증하지 않았다.

GLM의 원래 코딩 설정도 별도16K 서버에서 끝났지만 **공식0/3은 코드 수정 능력 실패가 아니라 세 과제 모두 첫 turn의 thinking 정책 위반**이다. 서버의 `--reasoning off`와 요청의 `enable_thinking=false`를 함께 썼음에도 reasoning이 관측됐다. Native read_file 호출을2/2/3개 제안했지만, 평가기가 실행 전에 중단해 실제 도구0·파일 수정0·공개 테스트0이었다.3회 모델 호출, 입력1328/출력139토큰, suite18.9608초이며 이를 성공적인 과제 처리 속도로 비교하지 않는다. 실제 launch, 코딩 원문, 완료·반환.

네 소스 파일과 공개 테스트는 초기 fixture 그대로였음을 원문·SHA로 확인했다. 이후 숨김15검사를 실행한3suite가 모두 비통과한 것은 **수정되지 않은 초기 코드의 결과**다. 개별15검사가 전부 실패한 것도 아니며, 모델이 제출한 수정 코드의 점수가 아니다. CPU sandbox3개의 정상 검사 실행과 삭제 후 부재, 모델 release는 모두 확인했다. 원래 결과를 보존한 채 같은 fixture·판정의 별도 reasoning-budget0 후속 계획을 완료했다. 후속 성공은 원래 정책 실패를 덮어쓰지 않는다.

GLM budget0 코딩은 원래 coding launch의 `--reasoning off`에 `--reasoning-budget 0`을 더한 별도16K 서버다. 세 과제 모두 공식 통과·반환했고,16개 API 응답에서 native tool_calls 종료13개·stop3개를 확인했다. 실제 도구18개는 read7/write6/run_tests5이며 ID·인자·저장 결과와 일치했다. Reasoning 필드는16개 모두 비었고 본문 literal think marker도 없었다. 진행 설명·최종 보고는 그대로 보존하며, 이 관측만으로 내부 추론 자체의 부재를 주장하지 않는다. 실제 launch, 전체 코딩 원문, 완료·반환.

| GLM budget0 과제 | 모델 호출 / 도구 호출 | prompt / completion토큰 | 과제 경과초 | 공개 검사 이력 / 최종 숨김 |
|---|---:|---:|---:|---|
| 통계 버그 수정 | 4 / 4 | 2770 / 387 | 34.4185 | 1회 통과 / 5/5 |
| 한국어 slug 기능 | 8 / 8 | 10,929 / 1125 | 72.8333 | 2회 실패 후3회차 통과 / 5/5 |
| cart/pricing 다중 파일 | 4 / 6 | 4095 / 835 | 52.7941 | 1회 통과 / 5/5 |
| 합계 | **16 / 18** | **17,794 / 2347** | suite **160.0544** | 최종 공개 **12/12** · 숨김 **15/15** |

Slug의 첫 두 공개 검사는 한국어 문자열을 빈 문자열로 바꾸는 오류를 각각 보고했다. 두 실패 결과가 다음 모델 요청의 tool feedback에 들어갔고, 세 번째 파일 수정 후 한국어 검사를 포함해4/4 통과했다. 모델은 마지막 허용 **turn8**에서 종료했다. 실패 두 번과 사용 예산을 보존했으며 turn 상한·테스트·정답 계약을 바꾸지 않았다. 공개5회·숨김3회의 CPU sandbox8개 모두 정확 테스트 수·삭제 후 부재가 확인됐다. 최종 소스4파일은 마지막 성공 public 시점·final 판정·저장 파일 SHA가 같고 public_tests는 초기 fixture 그대로다.

이번 GLM의160.05초는 Qwen IQ3보다77.24% 길고 Nemo보다208.21% 길었지만, 과제 복구 과정·모델 호출 수·출력 길이·최종 코드가 다르다. 최종4파일 SHA는 두 Qwen 대조와 각각0/4 일치했다. 세 모델의 고유3과제가 모두 이 회귀 검사를 통과했다는 결과이며 일반 코딩 품질 순위가 아니다. GLM의 보고 prompt 최대2256·completion 최대476, 과제 completion 최대1125로 토큰 한계에는 도달하지 않았다. 서버 시작22.8587초와 suite 합182.9130초도 smoke·종료·release를 제외한 경계로 해석한다. 원래 GLM의 정책 중단18.96초를 이 성공 과제의 처리시간과 비교하지 않는다.

생성 코드는 CPU-only/runc/no-network/non-root/read-only Docker에서만 실행한다. Root의 smoke02는10개 컨테이너 검증을 약3.754초에 완료했고 Python3.12.3·UID/GID65534·정확 테스트 수·반환을 확인했다. 첫 smoke01의 Docker optional-key inspection 실패는 컨테이너 시작 전 실패로 보존했다. 이는 모델의3/3 정답 결과가 아니다. 실제 smoke, 평가기 검증62tests/95.27%, 독립 검토, 사용·연동 안내.

## Qwen 서비스·OpenCode 연결 점검

별도의 Qwen16K 서비스에서 `/v1/models`, native tool 응답 파싱, 일반 텍스트 응답을 확인했다. Native 응답은 정확히 `read_file({"path":"task.py"})` 한 개였으며 반환된 도구를 실제 실행하지 않았다. 일반 텍스트 API는 `THOR_CONNECTION_OK`를 반환했다. 이 점검을 위 코딩3과제의 추가 성공으로 세지 않는다. Native API 원문, 텍스트 API 원문.

| OpenCode 실제 시도 | 결과 | 보존할 한계·실패 |
|---|---|---|
| 01 bwrap | 실패 | uid map 설정 권한 거부로 client 시작 전 종료 |
| 02 격리 Docker | 실패 | 프로세스 exit0지만 최종 본문 없음. 자동 ripgrep archive 다운로드도 관측 |
| 03 기존 rg 사용·temp0 | 실패 | 자동 다운로드 없음, 최종 본문은 여전히 없음 |
| 04 steps2 | **텍스트 연결 통과** | `THOR_CONNECTION_OK`·stop·출력5토큰, tool event 없음 |

04의 실제 client 경과는4.8439초이며 검증8항목 모두 통과했다. 도구 권한을 금지한 text-only 점검이므로 **OpenCode가 파일을 고치고 테스트하는 작업까지 성공한 결과는 아니다.** 이전02/03의 빈 응답과02의 archive는 실패 원문으로 남긴다. 02 검증, 03 검증, 04 검증, 실제 결과 독립 검토.

서비스는 root의 SIGTERM으로 종료해 returncode130을 기록했다. 함께 저장된 `shutdown_complete=true`, `policy_restored=true`, release 수치, 빈 cleanup_errors로 의도한 종료·반환을 확인했다. 이 서비스1회와 client 점검은 최종 benchmark 서버20회·API218회에 포함하지 않는다. 서비스 종료 영수증.

GLM도 budget0의 별도16K 서비스에서 `/v1/models`와 native `read_file({"path":"task.py"})` 한 개의 응답을 확인했다. 이 반환 도구는 실행하지 않았으며 요청당 thinking override도 넣지 않았다. 원문 입력175/출력13토큰·4.2944초다. 별도의 격리 OpenCode text-only 점검은 `THOR_CONNECTION_OK`·stop·출력6토큰을 반환했고 실제 client 경과8.4651초, 검증8항목 모두 통과했다. Tool event·작업 파일·자동 helper 다운로드는 없었다. **두 모델의 OpenCode 확인 범위는 텍스트 연결이며, OpenCode 자체의 코드 수정·테스트 성공은 아니다.** GLM native 원문, OpenCode 검증, 실행·정리 영수증.

GLM 서비스도 의도한 SIGTERM의 returncode130과 `shutdown_complete=true`, `policy_restored=true`, release 및 빈 cleanup_errors를 남겼다. 이 두 번째 서비스와 점검 호출은 benchmark 합계에서 제외한다. GLM 서비스 종료.

## GLM의 이번 선별과 과거 대조

GLM IQ1_S + Q4_0 draft의 MTP0/1/3/4를 각각 새 서버1회·warmup2·측정6으로 실행했다. 고정 seed20261104, P512/O256/C1, context1024, f16 KV, FA on, threads14, ubatch512, direct I/O와 원래 CPU 정책을 유지했다.24개 모두 입력512·출력256·`cache_n=0`이며4서버 모두 완료·반환했다. 실제 실행 순서는 **0→3→4→1**로 순서를 균형 배치한 비교가 아니다. 실제 manifest, stage 완료.

| GLM 단회 후보 | e2e 중앙값 | wall aggregate | 최저 요청 e2e | 최대 요청 지연초 | TTFT p50초 |
|---|---:|---:|---:|---:|---:|
| MTP0 | 11.5668 | 11.5599 | 11.3658 | 22.5237 | 4.3589 |
| MTP3 | 16.2773 | **16.1145** | 14.7633 | 17.3403 | 4.3803 |
| MTP4 | **16.4578** | 16.0131 | 13.5816 | 18.8491 | 4.3524 |
| MTP1 | 15.3841 | 15.2815 | **14.9567** | **17.1161** | 4.3175 |

MTP3/4/1 모두 MTP0보다 대응6입력 전부 빨랐다. 하지만 MTP4는 MTP3보다 중앙값이1.11% 높으면서 wall aggregate는0.63% 낮고 최대 지연은8.70% 길었다. MTP4가 더 빠른 입력은3·4·6, 느린 입력은1·2·5이며, 입력2의17.3403→18.8491초가 느린 쪽 차이를 크게 만든다. MTP1의 관측 최저 속도·최대 지연은 가장 좋지만 MTP3 대비 중앙값−5.49%·aggregate−5.17%이고 더 빠른 입력은2번 하나뿐이다. 어느 후보도 모든 지표를 동시에 앞서지 않는다.

단회 최고 중앙값만으로 선택을 확정하지 않고 MTP3와MTP4를 각각 새 서버2회 더 실행했다. 추가 순서는4→3→4→3이며,4서버·24요청 모두 완료·반환했다. 같은 후보 내 세 launch는 완전히 같고, 추가12요청씩의 출력 SHA·draft/accepted 수는 최초 대응 요청과 각각12/12 일치했다. 후속 manifest, 추가 stage 완료·반환.

| GLM 후보·새 서버3회 | 실행별 e2e 중앙값 | 재시작 중앙값 | e2e 범위 | wall aggregate 재시작 중앙값 | 전체18요청 최저 e2e / 최대 지연초 |
|---|---|---:|---|---:|---:|
| MTP3 | 16.2773 / 16.2561 / 16.2577 | 16.2577 | 16.2561–16.2773 | **16.1670** | **14.7633 / 17.3403** |
| MTP4 | 16.4578 / 16.4549 / 16.5036 | **16.4578** | 16.4549–16.5036 | 16.0317 | 13.5816 / 18.8491 |

**MTP4를 사전 지정한 요청 e2e 중앙값 기준의 후속 후보로 선택했다.** 세 재시작 중앙값은 MTP3보다1.23% 높았고 관측 범위도 겹치지 않았다. 반면 wall aggregate는0.84% 낮았고, 입력별 세 회 중앙값에서 더 빠른 것은3·4·6번뿐이었다. 입력1·2·5는 각각1.55%·7.88%·0.66% 느렸다. MTP3는 전체18요청의 최저 속도와 최대 지연도 더 좋다. 표의 최저·최대는 이 작은 고정 표본의 관측값이며 일반 서비스의 tail 추정이나 통계적 우월성 검정을 대신하지 않는다. 실제 선택 기록.

전체18요청 시간 합을 분모로 하는 pooled 속도는 MTP3 16.1534, MTP4 16.0428 tok/s로 주지표와 다른 순위다. 시간순 실험·세 재시작·고정6입력의 범위에서 요청 중앙값을 택한 결정이며, MTP4가 모든 작업에 더 빠르거나 더 정확하다는 주장은 아니다.40 tok/s 목표에도 미달했다. 선택한 MTP4의 원래 chat stage는 완료됐고, 품질·코딩의 정책 위반과 budget0 후속 결과는 속도 선별과 구분한다.

측정된 draft 제안/수락 토큰 합계는 MTP1 793/735(92.69%), MTP3 1329/1084(81.57%), MTP4 1512/1150(76.06%)다. 높은 수락 비율이 가장 높은 처리량을 보장하지 않았으며, 이 토큰 수를 검증 단계 수로 바꾸어 커널 지연을 추정하지 않는다. MTP3/4의 저장 출력 SHA는2/6 일치했고, MTP1/3 및 각 MTP후보/MTP0는1/6만 같았다. 이 합성 출력의 의미 품질은 채점 대상이 아니다. 이번 MTP3와 과거 Round2 세 서버의 저장 출력·draft/accepted는 각각6/6씩 일치했다. 실제 입력 token ID·전체 출력은 저장되지 않아 생성 설정과 저장 digest 범위에서 대조했다.

**Round2에는 GLM MTP3만 있고 MTP0 실측 대조는 없다.** MTP0/3 비교는 그보다 이전 `oneshot/glm-1-options`에 각각3재시작·회당3요청으로 저장돼 있다. 모두 P512/O256/C1, 동일 IQ1_S 본체·llama image이며 MTP3는 Q4_0 draft를 사용했다. 실제 launch는 direct I/O였다. 아래는 과거 참고값이며 이번 GLM 결과나 새 품질 점수가 아니다.

| 과거 자료 | 재시작·요청 | e2e 재시작 중앙값(범위) | wall aggregate 재시작 중앙값 | TTFT p50 재시작 중앙값초 |
|---|---:|---:|---:|---:|
| 초기 oneshot MTP0 | 3·9 | 11.7466(11.6879–11.8030) | 11.7504 | 4.2764 |
| 초기 oneshot MTP3 | 3·9 | 16.4375(16.0154–16.5655) | 16.2260 | 4.3333 |
| Round2 MTP3 | 3·18 | 16.2590(16.2126–16.3172) | 16.1519 | 4.3648 |

초기 동일 campaign의 MTP3 e2e 중앙값은 MTP0보다39.93% 높았고 TTFT는 조금 길었다. 당시 내부 decode 파생값14.6527→22.7119는 TTFT 포함 e2e11.7466→16.4375와 다른 지표다. 초기 manifest는 `fixed_seed`·`fresh_connections`를 지정하지 않았고 측정 모듈 SHA도 달라, 고정 seed·새 연결·회당6요청으로 다시 잰 Round2와 묶어 동일 입력 반복으로 취급하지 않는다. 이 prior는 GLM의 MTP 대조를 우선 확인할 근거이며 새 결과의 우승이나 품질을 예측하는 증거는 아니다. 초기 manifest, Round2 manifest, [원문별 SHA·재집계](../runs/round5-20261108-independent/results-summary.json).

## 집계·한계·종료 조건

완료·반환된11개 stage의 **실제 benchmark 서버20회·측정 모델 호출218회**, 입력 **90,533**·출력 **72,991**토큰을 원본 state/result에서 재집계했다. 이 중 core16서버·174요청은 screen78·품질36·SG 기본30·SG off30이며, 코딩4서버의44회 API 호출을 별도로 더했다. 합성78요청은 finish를 저장하지 않았고, 나머지140응답은 stop63/length42/tool_calls35다. 서로 다른 속도 분모를 하나의 처리량으로 합산하지 않는다. Root 별도 최종 집계, [상태·manifest·completion SHA와 요청별 분류](../runs/round5-20261108-independent/results-summary.json).

| 완료 집단 | 서버 | 측정 호출 | prompt / completion토큰 |
|---|---:|---:|---:|
| Qwen·GLM 합성 screen | 13 | 78 | 39,936 / 19,968 |
| Qwen chat | 1 | 32 | 1828 / 13,416 |
| GLM 원래 chat | 1 | 32 | 1535 / 18,000 |
| GLM budget0 chat | 1 | 32 | 1535 / 15,636 |
| 코딩4서버 합계 | 4 | 44 | 45,699 / 5971 |
| 전체 | **20** | **218** | **90,533 / 72,991** |

품질은 **고유12문항을 세 번 판정**한36건 중18통과·18실패다. 실패는 미완료4·정책9·답안 계약5이며 내용 오답18개라는 뜻이 아니다. 코딩은 **고유3과제의 네 번 판정**12건 중9통과·원래 GLM의 정책 중단3건이다. 이 합산은 중복 fixture의 실행 목록이며 새로운 고유36문항·12저장소 점수가 아니다. 정책 계약 실패도 정상 실행·반환된 관측으로 보존한다.

Model smoke20회·screen warmup26회는 위218회에서 제외한다. NVIDIA 조합의 실패 state2개·물리적 시도3개(실패2·중단1), CUDA probe1회, 초기 sandbox 검증10회, 실제 코딩 CPU sandbox23회, 별도 서비스2회·native/OpenCode 연결 점검도 분리했다. 중단 NVIDIA attempt의 누락 release 영수증은 후속 최종 환경 성공으로 소급 보완하지 않는다.

두 FP4 실패 stage와 두 llama screen stage manifest의 측정6모듈 SHA는 모두 기존 `c9a8ec0b5334cb4511c9d00265541060a897b981a840478764955efa747fd9fd`다. 새 wrapper는51 CPU tests/92.78%, 코딩 평가기는62 tests/95.27% 및 정적 독립 검토를 통과했다. Wrapper의 초기 RED 테스트에서 mock되지 않은 recovery 경로가 호출된 사실은 별도 incident에 보존한다. 이후 guarded 테스트와 모델 미시작 사실을 구분하며, 전체 과거 테스트가 외부 부작용 없이 실행됐다고 주장하지 않는다.

Qwen 종료 후 GLM을 시작한 순서를 Qwen 계열 완료와 GLM 계열 완료로 확인했다. Root의 **최종 환경13개 검사 모두 통과**: GPU 정상, 관리 모델·평가용 컨테이너 부재, agent-app 유지, CPU7정책 원래 min972000/max2601000/schedutil, VM45390·GPU power auto, swap 없음, 동결 core·wrapper·coding source 및 서비스 종료를 확인했다. 이 문서는 저장된 최종 현장 확인을 읽어 검증했으며 reviewer가 별도 호스트/GPU 동작을 실행한 것은 아니다.

독립 reviewer는 Qwen screen·반복·chat·coding, Nemo 대조, GLM3대3·원래 및 budget0 chat/coding의 원문 수치·출력·정책 구분·테스트·반환을 각각 승인했다. 검토 범위는 [재집계 JSON](../runs/round5-20261108-independent/results-summary.json)의 `independent_review`에 보존한다. 최종 선택은 이 고정 입력·세 재시작 또는 한 chat/coding 서버의 범위다. 실패를 속도0으로 환산하거나 작은 회귀검사를 일반 품질 및 전역 최적으로 확대하지 않는다.

최종 문서 독립 검토: `research_audit APPROVE`. 원문20서버·218호출·토큰 합계, 고유 fixture와 반복 판정 구분, GLM 정책/형식/내용 실패, 최종13개 환경 검사와 과거 release 누락 구분을 확인했다. 문서 로컬 링크88개 및 재집계의 원문 SHA254항목 검증에 오류가 없었다. 모델/API/컨테이너 재실행 없이 저장 자료를 검토했다.

# Round7: RadixArk의 SGLang 스택을 Thor에서 실행한 결과

2026-11-09 KST 완료. **고정 길이 screen의 새 서버3회 대조를 완료했다.** SGLang FP4-Local/MTP off의 e2e 중앙값은21.94tok/s, NemoClaw FP8 hybrid/MTP off는18.51tok/s로 이 구성 비교에서18.50% 높았다. 서버별 TTFT p50의 중앙값은366.43ms 대497.96ms로26.41% 짧았다. 반면 로컬 코딩3과제는 모두 통과했지만 SGLang102.56초, Nemo off98.34초였다. SGLang Chat32도 완료했고 정답 채점 대상12문항은 모두 통과했다. 반복 출력 불일치와 미해결 QSA prefill 정적 검사 경고 때문에 SGLang은 연구용 구성으로 남긴다.

SGLang FP4-Local과 Nemo FP8 hybrid는 checkpoint·양자화뿐 아니라 cache 정책, backend, PLE 경로가 달라 **구성 전체를 비교**한다.18.50%를 순수 엔진 교체 효과로 쓰지 않는다. 별도 Nemo MTP4 단발 screen은36.58tok/s로 두 off 구성보다 높았다. [추가 결정과 반복 계획](ROUND7-PLAN.md)

| 구성 | 새 서버 수 | e2e 중앙값 | 서버별 중앙값 범위 | TTFT p50 중앙값 | 호스트 최저 MemAvailable |
|---|---:|---:|---:|---:|---:|
| SGLang FP4-Local, MTP off, prefill graph disabled | 3 | 21.94tok/s | 21.91–22.00tok/s | 366.43ms | 6.99GiB |
| NemoClaw FP8 hybrid, MTP off | 3 | 18.51tok/s | 18.42–18.56tok/s | 497.96ms | 9.32GiB |
| NemoClaw FP8 hybrid, MTP4 참고 | 1 | 36.58tok/s | 반복 범위 없음 | 558.91ms | 11.78GiB |

각 screen은 warmup2 이후6개 요청, 각 입력512·출력256tokens를 완료했고 release를 확인했다.3회 구성은 서버별 요청 e2e 중앙값3개의 중앙값을 썼으며, TTFT도 서버별 p50의 중앙값이다. 범위는 새 서버3회의 최솟값–최댓값으로 신뢰구간이 아니다. 서버가 보고한 순수 prefill/decode 속도는 모두 null이다. 이 표는 첫 토큰 대기까지 포함한 e2e 속도다. 실험 조건과 재현 명령은 [Round7 설정](ROUND7-SETTINGS.md)에 있다.

| 반복 원문 | e2e, tok/s | TTFT p50, ms | 최소 MemAvailable, GiB |
|---|---:|---:|---:|
| SGLang r1 | 22.0002 | 357.84 | 6.99 |
| SGLang r2 | 21.9384 | 367.58 | 7.00 |
| SGLang r3 | 21.9075 | 366.43 | 7.03 |
| Nemo off r1 | 18.5607 | 498.78 | 9.32 |
| Nemo off r2 | 18.4190 | 497.96 | 9.71 |
| Nemo off r3 | 18.5127 | 496.28 | 9.79 |

각 out은 `--repeats 1`로 실행했으므로 stage 내부 key 끝은 모두`r1`이다. 위 표의 r1/r2/r3은 서로 다른 out과 새 서버를 뜻한다.

Nemo off는 세 번 모두 config·case SHA가 같지만, 고정 wrapper가 시작 당시 가용 메모리로 계산한 실제 `--gpu-memory-utilization`은0.846/0.844/0.846이었다. 같은 정책을 반복한 것이며 모든 실행 인자가 동일했던 것은 아니다. KV budget의 작은 차이가 성능에 영향을 주지 않았다고 단정할 수 없다. SGLang은 세 실제 launch 모두 fraction0.94였다.

원본별 SHA·계산값은 [독립 감사 JSON 집계](../runs/round7-20261109-radixark/results-summary.json), 현재 사용할 수 있는 범위는 [설정 선택 가이드](ROUND7-FINAL-GUIDE.md)에 정리했다.

**출력 재현성은 속도와 다른 결과였다.** temperature0·seed20261104를 고정한 같은6개 입력에서 세 서버의 출력 SHA가 모두 같은 슬롯은 SGLang0/6, Nemo off6/6이었다. SGLang의 모든 두 실행 쌍이 서로 다르다는 뜻은 아니며, 세 번 모두 같은 출력을 재현한 슬롯이 없었다는 뜻이다. 고정 길이 요청의 완료·token 수·시간 계측은 유효하지만 동일 출력을 계산한 비교로 해석하지 않는다. 이 관측과 코딩 중 TileLang 경고 사이의 인과관계는 확인하지 않았다. 일반 운영 권장을 보류하는 별도 이유다.

screen은 생성 본문의 앞512자와 **전체 streamed text의 SHA256**을 보존했다. 해시 비교는 preview 비교가 아니지만, 전체 screen 본문이 저장된 것은 아니어서 모든 차이의 내용을 사후에 복원할 수는 없다. Chat·coding은 HTTP 응답 원문을 보존했다.

## 무엇을 비교하려 했나

[RadixArk](https://www.radixark.com/)의 추론 스택인 [SGLang의 Qwen3.8-Flash-Next 경로](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next)를 실제 Thor에서 실행하고, 기존 NemoClaw/vLLM 경로와 비교하려 했다. 이전 실험에서 RadixArk가 배포한 가중치를 vLLM으로 실행한 기록은 SGLang 측정으로 세지 않는다.

SGLang에는 보유 중인 NVIDIA FP4-Local을 사용했다. 기본 이미지에 없는 NVFP4 PLE와 CSF scale 로더를 공개 PR에서 가져온 파생 이미지다. **stock SGLang 벤치로 표시하지 않는다.** NemoClaw는 다른 양자화인 RadixArk FP8 hybrid를 사용한다. SGLang off와 Nemo off의 반복 대조로 초안 사용 여부는 맞추되, 순수 엔진 교체 효과를 분리한 실험은 아니다. Nemo MTP4는 별도의 실용 속도 참고값이다.

SGLang은 radix cache off·pinned PLE, Nemo는 prefix cache on·mmap PLE이며 backend 구성도 다르다. 이 비교를 stock RadixAttention cache의 가속 효과로 해석하지 않는다. [정확한 설정과 차이](ROUND7-SETTINGS.md)

이번 SGLang은 packed FP4-Local 지원 패치의 **target-only·MTP0 경로**다. SGLang MTP/EAGLE, prefix cache의 성능은 측정하지 않았다. 따라서 이 값이 SGLang 전체 설정의 최대 속도라거나 RadixAttention의 가치를 나타낸다고 결론 내리지 않는다.

공통 screen 계약은 P512/O256/C1, context1024, temperature0, seed20261104, ignore EOS, warmup2+측정6이다. CPU는 원래 `schedutil`, 972–2601MHz 정책을 유지했다. 모델 전체 실행 예산은 **00:37:51–02:37:51 KST의 2시간**으로 잡았다. 초기 패치 준비·CPU 테스트·작은 GPU 수치 검증은 이 구간 앞에 수행했고, 실패 후 추가 allocation 패치의 검증·재시도는 같은2시간 안에 포함한다. 예산 기록

성능 탐색은02:10 이전에 종료했다. 이후 Nemo context16384의 실제 준비 시간이 예상보다 길어, 예정된 coding·Chat32 검증과 release만 마치도록 Chat 시작 전에 최대600초의 추가 한도를 선언했다. 원래 예산 파일은 보존했고 검증 한도는02:47:51 KST였다. 새 tuning·benchmark·download·foreground/App 실행은 제외했다. **실제로는 마지막 stage 완료 영수증이02:36:59.825 KST여서 원래2시간 안에 끝났고 추가600초는 사용하지 않았다.** 검증 예산 변경, 실제 종료 기록

SGLang agent r1의 startup 중에는01:40:21 KST까지 CPU/mock 검증이 일부 겹쳤다. 서버 준비는01:41:24 이후이며 warmup·측정 요청과는 겹치지 않았다. 표의 startup은 관측값으로 남기되 통제된 cold loading 속도 비교로 쓰지 않는다. 겹침 범위 기록

## 실제 모델 실행

| 시도 | 변경 | KST 시작–종료 | 관측 결과 | 추론 지표 |
|---|---|---|---|---|
| SGLang `off` | MTP off, pinned PLE, loader 2 threads, `--language-model-only` | 00:37:55–00:38:24 | 해당 모델 architecture에 CLI 옵션 미지원 | 미측정 |
| SGLang `off-mm` | 위 옵션만 제거 | 00:39:11–00:40:24 | 로딩 중 MemAvailable 4GiB 제한으로 중단 | 미측정 |
| SGLang `off-sequential` | 같은 모델·backend, loader를 sequential로 변경 | 00:41:10–00:42:23 | 로딩 중 같은 메모리 제한으로 중단 | 미측정 |
| NemoClaw FP8 hybrid/MTP4 | CUTLASS 경로, 원래 CPU 정책, 새 서버 대조 | 00:45:45–00:51:59 | screen 완료·release 확인 | e2e36.58tok/s, TTFT558.91ms |
| SGLang `off-deferred` | sequential 설정, CUTLASS 초기 scale allocation 지연 | 01:00:45–01:03:54 | 21shards 로딩·CSF 복원 후 KV cache 예산 검사에서 중단 | 미측정 |
| SGLang `off-capacity` | 같은 image·모델, static fraction0.94 명시 | 01:09:51–01:14:11 | KV 초기화 뒤 prefill CUDA graph의 allocation 오류 | 미측정 |
| SGLang `off-native-allocator` | `expandable_segments:False`, 나머지 capacity 설정 유지 | 01:16:49–01:23:00 | screen 완료·release 확인 | e2e22.10tok/s, TTFT335.37ms |
| NemoClaw FP8 hybrid/MTP off r1 | 앞선 Nemo 구성에서 MTP off | 01:27:20–01:35:32 | screen 완료·release 확인 | e2e18.56tok/s, TTFT498.78ms |
| SGLang `off-agent` r1 | native allocator, prefill graph disabled·decode full | 01:38:09–01:43:18 | screen 완료·release 확인 | e2e22.00tok/s, TTFT357.84ms |

첫 실패는 `Qwen4ExpForConditionalGeneration`이 이 이미지의 `--language-model-only` 지원 목록에 없어서 발생했다. 따라서 이후 두 시도에는 그 옵션을 넣지 않았다. 두 메모리 실패의 마지막 관측 MemAvailable은 각각 **3.30GiB, 3.23GiB**다. 이는 샘플링된 호스트 가용 메모리이며, 정확한 GPU allocation peak나 전체 모델의 정상 상주량이 아니다.

두 로더 모두 실패했으므로 “멀티스레드 로더가 유일한 원인”이라고 결론 내릴 수 없다. pinned PLE, 원본·변환 tensor의 수명, 로딩 임시 버퍼, 모델 초기화 allocation 등을 분리할 추가 계측이 필요하다. 서버 로그의 shard 진행률도 tensor별 메모리 원인을 증명하지 않는다.

소스 추가 조사에서 CUTLASS 초기화가 후처리 때 다시 만드는 swizzled scale을 미리 할당하는 경로를 확인했다. 두 allocation 조건만 변경하여 CUTLASS에서 해당 선할당을 늦췄다. tensor 크기로 계산한 회피량은7,549,747,200bytes, 약7.03GiB이며 실제 모델 peak 감소량과 동일하다고 단정하지 않는다. 원래 scale 로딩·후처리·dtype·checkpoint·backend는 유지했다. CPU6개와 실제 SM110의 작은 NVFP4 MoE 수치 검증을 통과한 뒤 같은2시간 예산·4GiB live guard로 한 번 더 실행했다. [추가 실험 결정](ROUND7-PLAN.md), 추가 패치 근거, 독립 검토

네 번째 시도는21개 shard를 모두 읽고73,728개 CSF scale 복원을 마쳤다. 서버는 weight 로딩136.18초, 로딩 종료 시 `avail mem=8.87 GB`, `mem usage=101.99 GB`를 기록했다. 이 값은 서버 로그의 단위·정의이며 호스트 전체 상주량과 동일하게 취급하지 않는다. 호스트에서 관측한 최저 MemAvailable은8.72GiB로 live guard 위였다. 이후 SGLang 자체 KV cache 계산이 `mem-fraction-static=0.846`에서는 남는 예산이 없다고 판단했다. 로그는0.923 초과를 요구하지만, 이는 검사식의 하한이며 실제 KV pool·graph·품질을 검증한 추천값이 아니다. 로딩의 진전과 추론 서버 준비 성공을 구별한다.

다섯 번째는0.94로 KV 초기화와 FlashInfer autotune까지 진행했다. 이후 prefill CUDA graph warmup에서 `in_proj_ba`의 `F.linear` 호출이 `cuMemAddressReserve`의 `CUDA_ERROR_OUT_OF_MEMORY`로 실패했다. 샘플링한 호스트 최저 MemAvailable은5.98GiB로4GiB guard 위였다. 이 로그만으로 물리 RAM이 완전히 소진됐다거나 모델이 영구적으로 실행 불가능하다고 판단하지 않는다. CUDA의 allocation 실패와 호스트 가용 메모리는 다른 관측값이며, 실제 실패한 단계와 API를 보존한다.

**앞선 다섯 실패는0tok/s가 아니라 미측정**으로 남긴다. 각 시도 뒤 컨테이너 종료와 메모리 release를 확인했다. `off-mm`와 `off-sequential`의 서버 로그에는 종료 과정의 `docker stop` timeout도 남아 있지만, 최종 state와 completion은 release 완료를 기록했다. 네·다섯 번째 state의 `server exited 0`도 준비 성공을 뜻하지 않는다. child 예외 후 종료한 것이며 wrapper completion은 `execution_complete:false`, `returncode:1`이다.

여섯 번째는 allocator 설정 한 항목을 `expandable_segments:True→False`로 바꿨다. 같은 image·weight·fraction0.94·graph 설정으로 준비와 HTTP screen을 완료했다. 이 결과는 해당 실행에서 allocator 선택이 호환성에 영향을 줬다는 증거지만, 이전 오류가 물리 RAM 완전 소진이었다는 증거는 아니다. 관련 API와 버전 근거는 allocator 검토에 남겼다. PyTorch의 [CUDA 메모리 관리 문서](https://docs.pytorch.org/docs/2.14/notes/cuda.html)와 NVIDIA의 [virtual address 관리 API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html)를 기준으로 해석했다.

이 성공 profile의 호스트 최소 여유는4.3766GiB였다. 서버 로그는 prefill graph2.10GiB·decode graph0.02GiB를 기록했지만, 이를 그대로 제거 후 절약량으로 가정하지 않는다. `off-agent`는 prefill graph만 끄고 decode graph를 유지했으며 세 screen의 최저 여유는6.99–7.03GiB였다. 이 최소치 차이를 graph 메모리의 정확한 인과 효과로 정하지 않는다. 해당 profile3회와 Nemo off3회 대조, 양쪽 코딩3과제, SGLang Chat32까지 완료했다.

원본 근거:

- `off`: state, server.log, completion.
- `off-mm`: state, memory.jsonl, server.log, completion.
- `off-sequential`: state, memory.jsonl, server.log, completion.
- NemoClaw: state·요청별 기록, completion, 실제 launch 인수.
- `off-deferred`: state, completion, server.log, memory.jsonl, 실제 launch 인수.
- `off-capacity`: state, completion, server.log, memory.jsonl, 실제0.94 launch.
- `off-native-allocator`: state·요청별 결과, completion, [config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-native-allocator.config.json).
- Nemo off r1: state·요청별 결과, completion, [공유 config](../runs/round7-20261109-radixark/configs/nemoclaw-fp8hybrid-mtp4.config.json). MTP off는 별도 case의 `mtp: 0`으로 지정했다.
- SGLang agent r1: state·요청별 결과, completion, [config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-agent.config.json).

NemoClaw MTP4는1,536tokens/41.1369초의 집계 처리량37.34tok/s를 기록했으며, 요청별 e2e 중앙값36.58tok/s와 분모가 다르다. TTFT p95는569.99ms, latency p95는7.397초였다. screen의 텍스트는 의미 품질 채점 대상이 아니며 Chat·코딩 검사는 수행하지 않았다. 종료 로그에는 이미 진행 중인 컨테이너 제거와의 경합 메시지가 있으나 최종 completion과 state는 정상 release를 확인했다.

MTP4의6개 요청에서는 실제 speculative counter도 수집했다. proposal408회, draft tokens1,632개, accepted tokens1,131개로 **draft token 수락률69.30%, proposal당 평균2.77개 수락**이었다. 종료 경계 때문에 이 counter의 합계가 최종 출력1,536tokens와 일치해야 하는 것은 아니다. 이는 MTP가 실제로 동작한 근거이며, 순수 decode 가속률이나 메모리 효과를 분리한 값은 아니다. Nemo off에는 speculative config와 counter가 없다. MTP4 요청별 counter 원문

## 코딩 에이전트 결과와 남은 품질 검증

SGLang은 고정 R5 native 평가기로 통계 함수 버그 수정, 한국어 slug 추가, 장바구니 여러 파일 수정의 **3과제 모두 통과**했다. 각 과제에서 실제 `read_file`·`write_file`·`run_tests`를 수행하고 격리된 CPU sandbox의 최종 테스트를 통과했다. 작은 로컬 과제이며 공개 SWE-bench 점수나 OpenCode 앱 자체 실행 결과는 아니다.

| 구성 | 과제 통과 | 과제 전체 시간 | 모델 요청 | 생성 tokens | 상태 |
|---|---:|---:|---:|---:|---|
| SGLang FP4-Local off-agent | 3/3 | 102.56초 | 13 | 1,599 | 완료·release 확인 |
| NemoClaw FP8 hybrid off | 3/3 | 98.34초 | 12 | 1,565 | 완료·release 확인 |

SGLang의 task별 시간은 stats33.16초, slug31.12초, cart38.27초다. prompt tokens 합계는13,921개였다. 전체102.56초에는 파일 도구·테스트와 실제 요청 중 발생한 JIT compile 시간이 들어가며, 서버 준비200.56초는 제외한다. 긴 첫 요청에서 새 kernel을 컴파일한 비용을 임의로 빼서 steady-state decode 시간으로 환산하지 않는다. context/token pool16384·C1에서 관측한 최저 MemAvailable은6.23GiB였다. state·과제별 원문, completion

두 구성 모두 원문 감사에서 실제 도구14회(read7/write4/test3), 공개 테스트12/12·숨김 테스트15/15, 최종 수정 파일4개의 SHA를 확인했다. 종료 이유는 SGLang13응답에서 `tool_calls`10개·`stop`3개, Nemo12응답에서 `tool_calls`9개·`stop`3개다. 본문의 도구 호출 흉내를 성공으로 센 것이 아니다. 코딩 원문 감사

Nemo off는 stats22.56초, slug32.25초, cart43.52초였고 prompt tokens12,439개를 사용했다. 서버 준비372.85초는 과제 시간에서 제외했다. 두 구성 모두 한 번의3과제 평가이며, **SGLang은 고정 길이 e2e가18.50% 높아도 이번 코딩 완료시간은4.29% 길었다.** 요청 수·생성 토큰·prefill과 요청 중 JIT가 달라 어느 한 요인의 효과로 분리할 수 없다. 코딩 시간을 출력 tokens로만 나눠 순수 decode 속도로 부르지 않는다. Nemo off 과제별 state, completion

context16384는 설정한 수용 한도다. 실제 한 요청의 최대 prompt/total tokens는 SGLang1,701/1,935, Nemo1,692/1,926이었다. 이3과제 통과를16K 문맥을 가득 채운 대화·메모리·품질 검증으로 확대하지 않는다.

이 실행의 TileLang 정적 검사는 `Logits`에 대한 다중 thread 쓰기 경고를2건 기록했다. 로그는 QSA relative-prefill kernel과 강하게 일치하며, 같은 고정 image에서 읽은 `mqa.py`의 SHA도 pinned upstream과 일치했다. 공식 문서가 checker의 false positive 가능성을 설명해도 **본 경고가 무해하다는 근거는 아직 없다.** HTTP 응답과 코딩3/3은 생성된 kernel 전체의 수치 정확성을 보장하지 않는다. checker를 끄거나 원본 경고를 지우지 않았으며 일반 운영 권장은 보류한다. 원문·출처·미확인 범위 감사

Nemo MTP4의 과거 코딩51.93초는 Round5 결과다. 이번 Nemo off98.34초와 같은 실험의 대조군으로 취급하지 않는다. 일반 Chat 품질과 실제 foreground/OpenCode 연결도 각자의 완료 기록으로 따로 판정한다.

SGLang의 별도 context4096 Chat32는32요청과 release를 완료했다. **정답 채점은 고정12문항에만 적용하며12/12**였다(public8·holdout4; exact4·JSON7·정적 AST1). 오류·미완료·정책 실패는0이고 모두 본문이 있는 `stop` 응답이었다. 이번 Round7에서 Nemo off의 같은 일반 답변12문항은 새로 측정하지 않았으며, 양쪽 양자화의 품질 동등성을 증명한 결과가 아니다. 품질12 원문, Chat32 완료

| 같은 Chat 서버의 업무 응답 관찰 | HTTP 유효 | 본문 있음 / reasoning-only | stop / length | completion tokens | 요청시간 합 | aggregate tok/s |
|---|---:|---:|---:|---:|---:|---:|
| thinking 옵션 생략, upstream 기본 | 10/10 | 6 / 4 | 6 / 4 | 6,696 | 263.54초 | 25.41 |
| 명시적 thinking-off | 10/10 | 10 / 0 | 9 / 1 | 6,432 | 237.12초 | 27.13 |

기본은 thinking을 강제로 켠 요청이 아니라 옵션을 생략한 payload다. Math·LongCode 각2회가 reasoning-only 상태에서 출력 한도에 도달했다. 명시적 off는10개 모두 본문이 있지만 LongCode 두 번째가 한도에서 종료돼10개 완성 답변이라고 세지 않는다. 이20개는 의미 정답을 채점하지 않았고, reasoning을 포함할 수 있는 completion tokens를 HTTP 요청시간 합으로 나눈 관찰값이다. 순서도 한 서버에서 기본10→off10으로 고정돼 있어25.41→27.13을 동일 작업의 인과적 가속률이나 순수 decode 속도로 해석하지 않는다. 두 정책의 요청 payload에는 seed를 추가하지 않았다. 기본10 원문, off10 원문, 독립 Chat 감사

Chat 전체에서 실제 최대 prompt/total은90/2,127tokens였다. context4096을 가득 채운 입력의 stress test는 아니다. 별도 foreground 서비스와 OpenCode 앱 자체는 이번 실행에서 돌리지 않았다.

## Unified memory에서 확인한 제약

이 Thor의 OS가 보고한 전체 RAM은 약122.82GiB다. CPU와 GPU가 물리 DRAM을 공유해도 CPU pinned memory가 별도의 무료 공간이 되지는 않는다. `pinned` PLE로 옮긴 tensor 역시 같은 물리 메모리를 점유한다. 호스트 상태

| 항목 | 크기 | 해석 |
|---|---:|---|
| 원래 RadixArk checkpoint 206 shards | 125.91GiB | 파일 크기부터 이 호스트의 전체 RAM보다 큼 |
| NVIDIA FP4-Local 21 shards | 95.17GiB | 디스크의 serialized 크기; 정상 상주량과 다름 |
| CSF scale 복원 추가 추정 | 3.34GiB | header·layout 기준 추정; 다른 변환과 runtime 제외 |
| FP4 PLE codes + block scales | 약26.82GiB | packed codes 약23.84GiB + scales 약2.98GiB; 위 checkpoint 내부 구성 |
| config의 `resident_gib` | 106GiB | 95.17+3.34+임시 여유7.49의 사전 추정, 실측 peak 아님 |

PLE 26.82GiB를 checkpoint 95.17GiB에 다시 더하면 중복 계산이다. 반대로 95.17GiB 파일이 RAM보다 작다는 사실만으로 로딩 성공을 보장할 수도 없다. 최소한 CSF 복원, 다른 dtype 변환, context·pool·CUDA graph, 로더의 순간 중복을 더 확인해야 한다. 파일 크기 조사, 패치와 CSF 추정 근거

원래 SGLang `file` PLE backend는 장치의 pageable host memory 접근이 host page tables를 통과하는지 확인한다. 실제 Thor에서 해당 capability가 **false**였고 원래 guard가 거부했다. guard를 우회하지 않고 `pinned`를 사용했다. 물리 UMA라는 사실과 이 CUDA capability는 같은 조건이 아니다. 장치 probe

## 단계별로 통과한 검증

| 범위 | 실제 결과 | 확인할 수 있는 것 |
|---|---|---|
| 최종 Round7 하네스 | 236 passed, 합산 coverage96.75% | 신규5개 source의 문장277/283·분기80/86; GPU 종료 후 CPU/mock 검증 |
| 패치 CPU 테스트 | 55 passed, 25 skipped | 선택한 loader·scale·변환 테스트; CSF 모듈 statement coverage97.62% |
| 작은 GPU 테스트 | 6 passed, 1 skipped | PLE3 + CUTLASS3; 모델 전체 실행과 별개 |
| 별도 SM110 MXFP8 수치 probe | 3개 shape 통과 | 실제 production 경로의 작은 GEMM 수치 비교 |
| Round7 실행 wrapper | 114 passed, coverage98.23% | CPU/mock 인수·guard·launcher 동작 |
| 추가 allocation 패치 CPU 테스트 | 6 passed | 실제 create/postprocess/reload 계약; 변경 구간 statement·branch100% |
| 추가 패치 SM110 NVFP4 MoE | 목표 I640 1개 + 추가 I1024 1개 통과 | 작은 합성 입력의 실제 CUTLASS 수치 검증; 원래6개 GPU 테스트와 별도 |
| 추가 capacity wrapper | 새40개+기존114개, 총154 passed | 새 wrapper statement coverage98.36%; 실제 모델 검증과 별도 |
| native 평가 wrapper | 새50개+기존154개, 총204 passed | 새 wrapper statement coverage96.88%; Chat·coding 실행은 별도 |
| foreground 서비스 helper | 32 passed | statement·branch 합산 coverage95.92%; 실제 서비스·앱 실행은 별도 |

상위 CUTLASS 테스트의 MXFP8 한 건은 테스트 자체의 SM100/103 목록 때문에 skip됐다. 이를 Thor에서 MXFP8를 실행했다는 증거로 세지 않았다. 대신 production CUTLASS backend가 SM110을 허용하는 경로를 그대로 사용하여 실제 GPU에서 별도 검증했다. architecture guard를 수정하거나 장치 정보를 속이지 않았다.

별도 probe는 실제 FP8 layer 생성·weight loading·후처리·forward를 거쳐 BF16 입력과 역양자화한 FP32 weight의 곱에 비교했다. `[M,N,K]`가 `[1,512,512]`, `[5,384,768]`, `[64,512,512]`인 세 경우 cosine은 **0.999617–0.999643**, 최대 절대오차는 **0.01852–0.02639**였다. 이는 작은 합성 입력의 커널 검증이며 checkpoint 전체의 정합성, 출력 품질 또는 tok/s를 증명하지 않는다.

검증 집계, CUTLASS 원본 로그, SM110 probe 코드, 수치 결과, wrapper 검증.

추가 패치는 실제 upstream loader·postprocess·CUTLASS forward를 역양자화한 Torch 기준값에 비교했다. 목표 shape는 expert2, hidden2560, intermediate640, token4, top-k2다. 처음 실행한 작은 테스트는 Python 함수 기본 인수가 남아 실제 intermediate1024였으므로 추가 사례로만 보존했고, 기본 인수를 명시적으로640으로 설정해 목표 shape를 다시 검증했다. production architecture guard는 바꾸지 않았다. 목표 I640 실행·결과, 추가 I1024 기록, CPU6 결과, 범위별 coverage

다섯 번째 시도에는 기존 wrapper를 수정하지 않고 capacity 전용 wrapper를 추가했다. 고정 SGLang image·screen·MTP off에만 fraction 명시를 허용하며 원래 reserve·live guard·cache 한도를 확인한다. 새 wrapper 검증, 독립 검토

native 평가와 foreground 서비스에도 고정 R5 lifecycle을 재사용했다. 준비한 config나 CPU/mock 테스트 통과를 모델 품질·실제 파일 수정·앱 연결의 성공으로 세지 않는다. 평가 wrapper 검증, 서비스 검증, 독립 source 검토

하네스의114→154→204 및 서비스32 검증은 최종236개에 포함된 단계별 기록이다. 중복 합산하지 않는다. 최종 검증 영수증

## 이 결과로 남는 가설

현재 확인한 것은 **작은 SM110 커널, 전체 가중치 로딩, 추론용 cache 확보, CUDA graph·allocator 초기화가 각각 별개의 조건**이라는 점이다. 초기 scale 선할당 지연, KV budget 조정, allocator 변경을 거쳐 실제 HTTP 추론에 도달했다. 새 서버3회의 반복 속도와 코딩 완료시간의 순위가 달랐다는 점도 확인했다.21.94tok/s라는 속도만으로 코딩 에이전트용 설정을 선택하지 않는다.

측정한 조건에서는 두 target-only 구성의 차이보다 Nemo MTP4를 쓴 값의 차이가 더 컸다.69.30%의 draft 수락률은 다음 실험에서 본체 한 번의 처리속도와 검증 한 번당 받아들이는 토큰 수를 함께 볼 이유가 된다. 다만 MTP4는 단발 참고값이고 SGLang의 speculative 경로는 실행하지 않아, 어느 엔진의 초안 방식이 더 좋은지는 이 결과로 판단할 수 없다.

SGLang의 로컬 코딩3과제와 고정 답변12문항은 통과했지만 반복 출력 차이와 위 정적 검사 경고의 수치적 의미는 아직 확정하지 않았다. 초기 지연은 디스크 부족보다 서버 준비 전의 CLI·로딩 메모리·KV cache 예산·CUDA allocation 제약 때문이었다. screen 완료, 제한된 과제 통과, 일반 kernel 정확성은 별도로 확인한다. Round6의 검사는 [이전 결과](ROUND6-RESULTS.md)로 남기며 Round7의 성공으로 옮겨 적지 않는다.

## 실행 종료와 보관 범위

모델 서버 기동16회 중 준비 실패5회, 성공한 screen8회·coding2회·Chat1회다. 측정 요청105개는 screen48+coding25+Chat32이며 warmup·smoke·작은 kernel probe·CPU 테스트는 제외했다. 모든 stage의 release를 확인했다. 독립 실행 목록 감사

첫 모델 실행부터 마지막 stage 완료 영수증까지7,148.60초, 즉1시간59분8.60초였다. 원래7,200초 한도보다51.40초 짧아 사전 선언한 검증 여유600초는 미사용이다. 이후 CPU 최종 검증과 문서·저장소 정리는 모델 실행 시간에 포함하지 않는다.

환경 점검은 CPU·GPU·메모리 정책 일치, GPU 정상, 모든 관리 모델·coding·임시 조사 컨테이너 제거를 확인했다. 원래 `agent-app`만 남았다. 종료 시 디스크 여유는51.11GB(47.60GiB)였다. 최종 환경·시간·release 기록

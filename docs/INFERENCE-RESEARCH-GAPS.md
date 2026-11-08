# 추론 스택의 남은 구현·검증·연구 과제

조사일: **2026-11-09 KST**. Round6·Round7의 코드·설정·원문 감사 기록과 이날 조회한 공식 문서·고정 소스·논문을 대조했다. 이 작업에서는 모델 서버, GPU 시험, 벤치마크를 실행하지 않았다. `latest` 문서는 조사 시점의 공개 기능 설명이며, 이미 측정한 고정 이미지에 그 기능이 포함됐다는 뜻은 아니다. 실제 연결 전에 upstream commit과 현재 image의 차이를 확인하고 새 실행물을 별도로 고정해야 한다. 이번 조사는 관련 최신 기능을 확인한 범위이며, 모든 선행연구를 망라한 신규성 심사는 아니다.

**당장 할 일의 상당 부분은 기존 알고리즘의 연결과 검증이다.** MTP, DFlash2, 동적 초안 길이, confidence 기반 검증 예산, prefix 캐시는 이미 있다. 여기서 새 연구로 발전시킬 여지는 **Thor의 공유 DRAM 안에서 초안·KV·PLE·코딩 도구가 경쟁하는 비용을 함께 다루는 정책**이다. 이것도 최초 발명으로 주장할 단계는 아니다. 기존 adaptive 정책보다 실제 과제 완료시간과 에너지가 나아지는지를 먼저 보여야 한다.

그보다 앞선 비교의 빈틈도 있다. **Qwen IQ3와 GLM IQ1의 품질 차이에서 모델 계열·본체 양자화·template·출력 정책의 영향을 아직 분리하지 못했다.** GLM의 품질 원인 확인과 SGLang의 출력 재현성·커널 경고 조사를 함께 최우선으로 둔다. 지금의 자료는 각 구성의 관측값이지, Qwen과 GLM 계열 자체의 능력 순위가 아니다.

## 판정 기준

| 구분 | 이 문서에서의 의미 |
|---|---|
| 구현·실행됨 | 이 저장소의 고정 구성에서 실제 실행 기록이 있음. 모든 모델·길이·정밀도 지원을 뜻하지 않음 |
| 이 저장소에서 미연동 | 외부 구현은 있으나 실험 wrapper·평가기·모델 조합에 연결하지 않음 |
| 해당 경로 미지원 | 측정한 장비·이미지·옵션에서 명시적인 guard 또는 실패 근거가 있음. Thor 전체의 영구 미지원이라는 뜻은 아님 |
| 기능은 있으나 미측정 | 코드·옵션·설정은 존재하나 목표 조건의 성능·품질 또는 분리 실험이 없음 |
| 원인 미해결 | 현상을 실제 관측했으나 원인과 수정의 유효성을 입증하지 못함 |
| 새 연구 가설 | 이 저장소에서 아직 시험하지 않은 질문. 관련 선행연구와 차이를 검증해야 함 |

여러 구분이 동시에 적용될 수 있다. 예를 들어 SGLang의 일반 MTP는 구현되어 있지만 이번 FP4-Local의 MTP 경로는 미측정이다. 이를 “SGLang에는 MTP가 없다”로 요약하면 안 된다.

## 현재 상태 감사

| 항목 | 현재 판정 | 로컬 근거와 남은 범위 |
|---|---|---|
| NemoClaw Qwen MTP | **구현·실행됨** | Round7 MTP4는 36.58 tok/s, 실제 draft 1,632개 중 1,131개 수락. off와 양자화·엔진은 같지만 MTP4는 이번 round에서 서버 1회뿐이다. [결과](ROUND7-RESULTS.md) |
| Nemo QSA fused multi-step MTP | **고정 이미지의 해당 경로 미구현** | Round4 실제 로그는 draft 단계 사이 metadata를 재생성하는 fallback을 기록한다. 같은 이미지의 QSA builder는 in-place metadata update를 구현하지 않았다. 일반 graph 지원이나 MTP 자체 미지원과는 다르다. 기존 소스·로그 감사 |
| llama.cpp Qwen·GLM DFlash2 | **구현·실행됨** | Round6에서 두 계열의 off/MTP/DFlash를 실행했다. GLM feature capture 패치도 이미 적용했다. [결과](ROUND6-RESULTS.md), [패치](ROUND6-GLM-PATCH.md) |
| Qwen 대 GLM 품질 원인 | **대조 미완료·원인 미해결** | Qwen 본체는 UD-IQ3_XXS, GLM은 UD-IQ1_S다. GLM off/MTP/DFlash의 quality12는4/6/6 통과지만 코딩은 모두3/3이다. 더 높은 GLM 본체 정밀도에서 runtime·template·정책을 고정한 품질 대조가 없다. [본체 설정](ROUND6-SETTINGS.md), [품질·코딩의 분리 결과](ROUND6-RESULTS.md) |
| SGLang FP4-Local MTP | **기능은 있으나 해당 경로 미측정** | 최종 구성은 `mtp: 0`. 패치에 MTP 파일이 포함됐어도 MTP의 W4A16 NVFP4 경로를 실제 검증한 것은 아니다. 소스 검토, 패치 출처 |
| SGLang EAGLE·DFlash2 | **이번 모델·정밀도 조합 미연동** | Round7은 target-only였다. EAGLE라는 내부 실행 경로와 별도 EAGLE3 drafter를 구분해야 한다. 대응 draft의 feature·tokenizer·quantization·SM110 kernel·state rollback까지 확인해야 한다. [고정 설정](ROUND7-SETTINGS.md) |
| 동적 초안 길이·confidence 조정 | **공개 구현 존재, 로컬 정책 비교 미연동** | Round6 wrapper는 방법과 `--spec-draft-n-max`를 선택한다. 상한 n을 정한 것과 매 step 초안이 반드시 n개인 것은 다르다. 수락률·step 비용을 읽어 다음 n을 선택하는 controller는 이 wrapper에 없다. [wrapper](../runs/round6-20261108-dflash/harness/stage.py), [명령 생성](../thorbench/matrix.py) |
| prefix·session cache | **일부 활성화, 효과 미분리** | Nemo prefix cache는 on, SGLang radix cache는 off였다. 따라서 Round7의 +18.50%는 캐시 효과나 엔진 단독 효과가 아니다. cache hit/miss, prefix 길이, 도구 턴별 재사용을 조작한 비교는 없다. [최종 구성 비교](ROUND7-FINAL-GUIDE.md) |
| prefill/decode scheduling | **기본 기능 사용, 정책 효과 미측정** | chunked prefill·graph 설정은 있다. 다만 Round7 screen은 C1/P512/O256이며, 긴 prefill과 다른 요청의 decode가 경쟁하는 부하 실험이 아니다. [설정](ROUND7-SETTINGS.md) |
| PLE·통합 메모리 배치 | **두 경로 실행, 특정 file 경로 미지원** | Nemo mmap PLE와 SGLang pinned PLE를 실행했다. 당시 SGLang file backend는 host-page-table 조건을 충족하지 못했고 guard를 유지했다. 장비 probe 결과, probe 명령 |
| SGLang 결정성·QSA 경고 | **원인 미해결** | 동일 screen 입력 6개에서 서버 3회 전체 출력 해시 일치는 SGLang 0/6, Nemo off 6/6. 코딩 prefill의 TileLang data-race 경고 2건도 무해함 미확정이다. 두 현상의 인과는 입증되지 않았다. 출력 감사, 경고 조사 |
| 코딩 에이전트 평가 | **작은 로컬 과제 실행, 공개 평가 미연동** | 양쪽 모두 실제 read/write/test 3과제 통과. SGLang 102.56초, Nemo off 98.34초이며 요청·토큰 수가 달랐다. 공개 점수나 일반 코딩 순위가 아니다. 코딩 원문 감사 |
| 긴 문맥 | **한도 설정만으로 검증 불충분** | 코딩 context 16,384이지만 최대 실제 prompt/total은 SG 1,701/1,935, Nemo 1,692/1,926. Chat context 4,096의 최대 실제 prompt/total은 90/2,127. 16K 입력 스트레스 통과 기록이 아니다. 코딩 감사, Chat 감사 |
| 에너지 | **전력 수집 기능 존재, 에너지 비교 미완성** | tegrastats 수집과 GPU 전력 p90 집계가 있다. 요청 구간의 시간 적분, 보드 전체 전력, idle 기준, J/token·J/성공 과제의 검증된 집계는 별도 구현·검증이 필요하다. [수집기](../thorbench/runtime.py), [현재 집계](../thorbench/analysis.py) |
| 코딩 앱 연결 | **native 도구 평가 실행, 앱 자체 미실행** | Round7 foreground helper는 CPU/mock 검증을 마쳤지만 그 helper와 OpenCode 앱을 실제 실행한 기록은 없다. 모델 API 코딩 성공과 앱의 read/edit/test 성공은 다른 단계다. [연동 안내](ROUND7-SETTINGS.md) |

## 이미 존재하는 알고리즘과 이 환경의 차이

### Qwen과 GLM의 품질 차이부터 분리해야 한다

Round6에서 draft Q4/Q8의 속도 차이가 작았다는 관측은 **GLM 본체 IQ1의 품질 저하가 작다**는 근거가 아니다. 초안의 정밀도와 본체의 정밀도는 다른 변수다. GLM은 speculation을 끈 경우에도 품질 오류가 남았으므로 DFlash만 원인으로 지목할 수 없다. 동시에 Qwen과 GLM의 본체 양자화가 다르므로 낮은 GLM 점수를 모델 계열의 고유 한계로 결론내릴 수도 없다. [Round6 실제 조건과 결과](ROUND6-RESULTS.md)

template와 policy도 독립적인 후보 원인이다. 보존된 GLM GGUF template는 `enable_thinking`을 참조하지 않고 추론 prefix를 넣는다. Round5에서 `--reasoning off` 접수만으로 의도한 출력 정책이 성립하지 않았고, 후속 budget0에도 본문 marker·정답·길이 문제가 남았다. 이것은 구체적인 호환성 근거지만 모든 실패를 template 하나로 설명하는 증거는 아니다. 고정 소스·template 감사, [실제 정책 대조](ROUND5-RESULTS.md)

후속 품질 대조는 먼저 **같은 GLM 본체 원본 revision에서 얻은 더 높은 target 정밀도**를 확보할 수 있는지 확인하고, tokenizer·template 해시·runtime/image·parser·출력 예산·sampling·문항을 고정해 IQ1과 비교한다. 초안은 우선 off로 두어 변수를 줄인다. 별도의 실험에서는 target 정밀도를 고정하고 template, parser, reasoning 정책, 출력 상한을 하나씩 바꾼다. API 형식 성공, 내용 정답, 정책 위반, truncation을 따로 집계하며 코드3/3으로 일반 답변 실패를 상쇄하지 않는다. 더 높은 정밀도가 현재 메모리에 들어가지 않아 배치·offload·장비를 바꿔야 한다면 이를 별도 품질 실험으로 기록하고 같은 조건의 속도 비교로 사용하지 않는다. 이 대조는 아직 실행하지 않았다.

### 초안 길이·confidence·검증 예산

SGLang 공식 문서에는 수락 길이의 EMA와 batch 구간에 따라 초안 단계를 바꾸는 adaptive mode가 있다. 조사 시점에는 **EAGLE/EAGLE3, topk=1**이 조건이며, 후보 단계별 graph·backend state를 보관한다. 따라서 적응형 정책 자체가 새 아이디어인 것은 아니고, Thor에서는 단계 수를 늘릴 때 상주 메모리도 측정해야 한다. [SGLang adaptive 문서](https://docs.sglang.io/docs/advanced_features/adaptive_speculative_decoding)

vLLM은 두 기능을 구분한다. `num_speculative_tokens_per_batch_size`는 batch 구간별 n을 지정하며, 문서상 EAGLE/EAGLE3/DFlash에서 시험됐다. 별도의 **adaptive verification**은 confidence와 측정한 step 비용으로 요청별 검증 예산을 배분한다. 후자는 full CUDA graph와 device가 정하는 query 길이를 지원하는 attention backend가 필요하다. 이 조건을 현재 Nemo 이미지·QSA 경로가 만족하는지는 확인되지 않았다. 두 문서는 2026-11-07 갱신 표시를 확인했다. [dynamic](https://docs.vllm.ai/en/latest/features/speculative_decoding/dynamic_speculative_decoding/), [adaptive verification](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/)

고정 llama.cpp 소스에도 일부 draft 방식의 `p_min` 조기 종료가 있다. 그러므로 “현재 엔진에는 confidence gate가 전혀 없다”는 주장도 피한다. 이번 DFlash/MTP가 그 옵션을 어떻게 사용하는지, 기본값이 무엇인지, 실제로 얼마나 일찍 멈추는지는 방식별 추가 확인 대상이다. R6의 `draft_n`·`draft_n_accepted` 총합은 관측 수락비를 계산하는 근거지만 단계별 후보와 draft/verify 비용을 분리한 계측은 아니다. **본체의 검증을 생략하는 confidence-only acceptance와, 초안을 덜 만들어 비용을 줄이는 confidence gate는 다른 변경**이다. [측정 이미지의 기반 소스](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfef964fe97bbf872bc436dbc484a1f/common/speculative.cpp), [R6 결과](ROUND6-RESULTS.md)

관련 연구도 비용을 이미 다룬다. 2026-06-01의 **CaDDTree**는 수락 길이 최대화 대신 초안·검증 시간을 고려한 token throughput으로 tree 예산을 고른다. 2026-10-05의 **D-Loop**는 같은 diffusion drafter를 두 번 사용해 suffix를 다시 예측한다. 공개 실험 대상은 Qwen3-4B/8B이므로 Flash-Next·GLM5.3·Thor의 즉시 사용 가능 옵션으로 옮겨 적지 않는다. [CaDDTree](https://arxiv.org/abs/2606.01813), [D-Loop](https://arxiv.org/abs/2610.06011)

최신 문서의 **LiLiCorr**도 DFlash 후보를 학습한 correlator로 재평가하는 기존 기능이다. 맞는 학습 체크포인트가 필요하고, adaptive verification 결합은 종단 검증이 남아 있다고 문서가 명시한다. 새 이름을 더 붙이기 전에 정확한 target·runner·kernel 조합의 지원부터 확인해야 한다. [공식 LiLiCorr 문서](https://docs.vllm.ai/en/latest/features/speculative_decoding/lilicorr/)

### Nemo QSA의 fused MTP는 설정 탐색만으로 채워지지 않는다

Round4의 성공한 MTP3/4/5 서버 로그는 QSA state backend가 fused multi-step draft decode를 지원하지 않아 단계 사이 attention metadata를 다시 만든다고 기록했다. 같은 고정 이미지에서 추출한 `QSAMetadataBuilder`는 `supports_draft_decode_metadata_update`와 `update_draft_decode_metadata`를 override하지 않으며, 상위 API의 기본 지원 값은 false이고 update 함수는 미구현이다. `UNIFORM_BATCH` CUDA graph 지원과 여러 초안 단계를 묶는 지원은 서로 다른 계약이다. 실제 baseline 로그, QSA builder, 상위 API

이것은 **측정한 이미지의 구현 공백**이지 fused speculation이라는 알고리즘이 세상에 없다는 뜻은 아니다. 당시 `speculator.py` caller 전체 소스는 확보하지 못했으므로 모든 dispatch 조건을 확인했다고 주장하지 않는다. 먼저 정확한 caller와 metadata 재생성의 CPU/GPU 시간·호출 수를 확보해야 한다. 비용이 작다면 구현해도 전체 개선은 작을 수 있다. 이후 persistent buffer의 capture/replay-safe 갱신, 위치·slot mapping·압축 metadata, 수락/거절 rollback, ring 경계와 긴 입력을 검증하는 별도 패치가 필요하다. 지원 bool 강제 변경, graph 크기 변경, `parallel_drafting` 옵션만으로 대체하지 않는다. 예상 가속률은 아직 없다. Round4 상세 근거와 미측정 범위

### SGLang FP4-Local에 초안을 붙이는 작업

SGLang 일반 MTP/EAGLE/DFlash 구현과 Qwen MTP 모델 소스는 존재한다. Flash-Next용 DFlash2 작성자 카드도 SGLang 실행 사례를 제시하지만 **공식 FP8 본체·GB300** 조건이다. 이번 packed FP4-Local·SM110과 같지 않다. 별도 EAGLE3 체크포인트의 호환성을 MTP 구현의 존재로 대신할 수도 없다. [SGLang 방식 설명](https://docs.sglang.io/docs/advanced_features/speculative_decoding), [고정 Qwen MTP 소스](https://github.com/sgl-project/sglang/blob/797af7170f34dd4cb9e397e0038c52371ef5e050/python/sglang/srt/models/qwen4_exp_mtp.py), [고정 Flash-Next DFlash2 카드](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/blob/a22a1744e85c17364dcc54a6a420af7135d4c7f6/README.md)

따라서 남은 일은 우선 **포팅·수치 검증·메모리 검증**이다. MTP에 필요한 W4A16 경로를 확인하고 작은 연산 검증을 거친 뒤, 동일 FP4-Local 본체의 off/on을 비교한다. hybrid recurrent state의 rollback, 종료 경계, tokenizer/feature shape, drafter 양자화도 확인해야 한다. 기존 전체 모델 성공이나 NVFP4 MoE 시험만으로 MTP 경로까지 통과했다고 보지 않는다. 이 문서에서 새 실행을 승인하거나 지원 guard 우회를 제안하지 않는다.

### 에이전트 캐시와 prefill/decode 간섭

vLLM prefix cache는 공유 prefix의 prefill 재계산을 줄인다. SGLang은 session-aware radix cache도 제공하지만 조사 시점에는 `UnifiedRadixCache` 구현에 한정되며, 요청마다 완전한 prompt를 보내고 session 참조를 끝내야 한다. **이 이름의 Unified는 Thor의 물리 통합 메모리라는 뜻이 아니다.** hybrid Mamba 캐시는 상태와 block 경계도 고려하므로 일반 attention의 KV 재사용 성공을 그대로 적용하지 않는다. [vLLM APC](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/), [SGLang session cache](https://docs.sglang.io/docs/advanced_features/session_radix_cache)

에이전트의 반복 system prompt·도구 schema·이전 파일 내용은 캐시 기회다. 그러나 도구 결과가 앞부분을 바꾸거나 compaction이 prefix를 깨면 기대와 달라질 수 있다. 현재 저장소에는 이 효과를 고정 trace로 나눠 검증한 결과가 없다. **같은 본체·엔진에서 cache off/on을 비교하는 것**이 먼저다. R7의 서로 다른 양자화 두 구성을 비교해서 cache 효과를 역산하면 안 된다.

chunked prefill과 prefill/decode 분리도 기존 연구다. **Sarathi-Serve**는 prefill 분할로 decode 간섭을 줄이고, **DistServe**는 별도 GPU에 두 단계를 배치한다. 한 대의 Thor에서는 두 서버를 띄우는 것만으로 후자의 자원 분리가 생기지 않는다. 먼저 한 서버에서 짧은 도구 응답과 긴 파일 입력이 섞인 C1/C2 부하를 관찰하고, 메모리 여유가 검증된 범위에서 chunk·batch 정책을 비교한다. [Sarathi-Serve](https://arxiv.org/abs/2403.02310), [DistServe](https://arxiv.org/abs/2401.09670)

### 통합 메모리·file PLE·계층 캐시

NVIDIA 문서상 Tegra의 host/device/managed allocation은 같은 SoC DRAM을 사용한다. 따라서 “CPU로 보냈으니 메모리가 공짜로 늘었다”는 해석은 성립하지 않는다. **물리 UMA, CUDA managed memory, 일반 mmap 파일, pinned allocation은 별개**이며 주소 접근·캐시 일관성·상주량을 구분해야 한다. [CUDA for Tegra](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html)

SGLang HiCache의 GPU L1·host L2·storage L3는 이미 구현된 계층 캐시다. Thor에서 host tier를 추가하면 같은 DRAM에 복사본을 더 둘 수도 있다. 즉, dGPU 환경의 메모리 확장 수치를 그대로 기대할 수 없다. 캐시 적중률뿐 아니라 중복 상주 bytes·fault·I/O·복사·stall을 봐야 한다. [HiCache 설계](https://docs.sglang.io/docs/advanced_features/hicache_design)

Round7의 packed PLE 약26.82GiB는 이미 체크포인트 약95.17GiB 안에 포함된다. CSF scale 확장 약3.34GiB와 runtime을 별도로 고려해야 하며 PLE를 이중 합산하지 않는다. file backend 실패는 당시 장비 probe와 구현 조건의 결과다. guard를 끄는 대신, 다른 지원 API를 쓰는 명시적인 staged lookup이 필요한지를 조사할 수 있다. 이는 아직 구현·성능·정확성 모두 미확정이다. 크기 조사, [Round7 메모리 해석](ROUND7-RESULTS.md)

### 정확성과 측정의 빈틈

SGLang은 `--enable-deterministic-inference`와 지원 backend를 공식 문서에 제공한다. 하지만 이 일반 기능이 이번 QSA·FP4Local 경로의 출력 변동을 해결한다는 근거는 없다. 해시 불일치는 곧 정답 오류라는 뜻은 아니며, 반대로 소수 정답 통과도 data-race 경고의 무해함을 증명하지 않는다. 다음 감사는 **첫 상이한 token/logit, sparse index 선택, kernel reference 오차, seed·batch·graph 조건**을 분리해야 한다. [공식 결정성 문서](https://docs.sglang.io/docs/advanced_features/deterministic_inference), 현재 경고 조사

Round7 screen은 전체 생성문 hash와 512자 preview를 보존해 전체 의미 차이를 사후 재구성할 수 없다. 다음 정확성 실험은 전체 token ID·본문을 남겨야 한다. Chat32에서도 정답 채점은12개이며 뒤20개는 성능·응답 관찰이다. 이를 공개 모델 품질 검증으로 확대하지 않는다. Chat 원문 감사

공개 코딩 평가기는 새로 만들기보다 EvalPlus와 SWE-bench를 연결할 수 있다. 다만 함수 정답과 실제 저장소 patch 해결은 서로 다른 과제다. 이전 미실행 이유는 범위를 작은 3과제로 제한한 결정이며, 공개 벤치가 실제 디스크 부족으로 실패했다는 기록은 없다. 종료 시 여유47.60GiB는 SWE-bench의 공식 공간 안내보다 작지만 EvalPlus까지 불가능하다는 근거는 아니다. [EvalPlus](https://github.com/evalplus/evalplus), [SWE-bench 평가 방식](https://www.swebench.com/SWE-bench/guides/evaluation/), [자원과 이전 미실행 범위](PUBLIC-BENCHMARK-RESOURCES.md)

전력 p90에 전체 시간을 곱한 값은 요청 에너지가 아니다. rail의 순간 전력을 측정 구간에 맞춰 적분하고, GPU rail·보드 전체·외부 전력계를 구분해야 한다. idle 포함 총에너지와 idle 차감값을 함께 기록하며 sampling 간격·누락·도구 실행 시간을 남긴다. [NVIDIA tegrastats 정의](https://docs.nvidia.com/jetson/archives/r38.2/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)

## 다음 검증의 우선순위

아래는 **미실행 제안**이다. 성공 기준의 수치는 다음 계획에서 사전 확정할 연구 기준이며, 이미 달성한 결과나 사용자가 지정한 목표가 아니다. 새 정책은 항상 기존의 잘 조정한 정적 설정과 비교한다. 실패·timeout·메모리 중단을 조용히 제외하지 않는다.

| 순서 | 구체적인 다음 검증 | 측정 지표 | 제안 성공 기준·중단 기준 |
|---|---|---|---|
| **1. GLM 품질·SGLang 정확성 원인 분리** | GLM IQ1/더 높은 target 정밀도를 runtime·template·정책 고정으로 비교하고, 정책만 바꾸는 대조를 분리. SG는 반복 출력과 QSA reference 수치 검사 | 내용 정답·형식·정책·truncation 각각, 전체 token ID, 첫 divergence, logit/index 오차, 경고 | GLM 원인 변수별 효과를 분리하고 넓힌 정답 평가로 확인. SG 지원 결정성 profile의 반복 일치와 사전 kernel 오차 기준 통과. 미해결 경고·품질 오류는 일반 권장 보류 |
| **2. 빠진 speculation 경로 연결** | SG 동일 FP4-Local의 off→MTP 최소 길이→대응 DFlash2 순. 별도로 Nemo QSA metadata 재생성 비용을 계측한 뒤 fused 경로 구현 여부 결정 | draft/verify·metadata 시간, accepted tokens, e2e·TTFT·TPOT, peak memory, 공개 정답 점수 | 커널·state 정확성 선행. 재시작·동일 조건의 대조에서 e2e 중앙값 5% 이상 개선을 탐색 목표로 삼되 품질·메모리 조건 동시 충족. 지원 guard 실패 또는 live 여유4GiB 미만이면 중단 |
| **3. 정적 n 대 adaptive 정책** | 이미 성공한 엔진의 정적 n을 기준으로 upstream batch/EMA/confidence 정책부터 연결. 코드·추출·서술 및 C1/C2 trace에서 비교 | 기대 수락 tokens/실제 draft+verify 시간, 선택 n, 정책 overhead, graph bytes, p95 latency, J/성공 과제 | held-out trace에서 최선의 정적 기준보다 완료시간 또는 에너지 5% 이상 개선, p95 악화는 사전 한도 안. 조건마다 승자가 다르면 범위를 그대로 보고 |
| **4. 캐시와 도구 턴의 관계** | 같은 엔진·본체로 prefix off/on, 변경 없는 prefix/파일 수정/compaction trace 비교. 이후 chunk 크기를 분리해 비교 | prefix hit tokens, 실제 prefill tokens, 턴별 TTFT, decode stall, cache bytes·eviction, 전체 과제시간 | 같은 도구 결과·정답 조건에서 재사용 가능한 턴의 prefill 감소와 과제시간 개선을 함께 확인. 전체 시간을 줄이지 못하면 “캐시가 빨라졌다”와 구분 |
| **5. 공개 평가·긴 입력·에너지 확대** | EvalPlus 고정 전체 split, native agent 별도 평가. 실제 입력2K→4K→8K→16K는 앞 단계 메모리 통과 후 확대. 에너지는 모든 후보에 같은 경계 적용 | pass@1/해결률, total/prompt/output tokens, TTFT·TPOT p50/p95, 오류·OOM, J/token·J/통과 과제 | 전체 시도·실패 분모와 원문 공개. 정답률 차이의 불확실성도 보고. 한도 설정만으로 긴 입력 통과라 하지 않으며 ARM64 환경 실패는 모델 오답과 분리 |

성능 비교는 같은 checkpoint·tokenizer·출력 정책·캐시 상태·CPU/GPU 정책을 먼저 맞춘다. 다른 양자화를 쓰면 별도의 **구성 전체 비교**로 표기한다. 최소 새 서버3회는 재시작 변동 범위를 보는 탐색 단계이며 자동으로 통계적 유의성을 보장하지 않는다. 최종 효과를 주장할 때는 사전에 정한 workload와 반복 수, 서버 단위 변동을 반영한 불확실성을 보고한다. profiler를 켠 요청과 실제 성능 계측 요청도 구분한다.

## 새 아이디어로 발전시킬 수 있는 질문

**가설 A — 통합 메모리 비용까지 반영한 speculation 정책.** 같은 수락률이라도 PLE lookup·KV 길이·graph 상주량에 따라 최적 n이 달라지는가? 위 우선순위3의 upstream adaptive를 먼저 기준으로 삼고, 현재 여유 메모리·요청 길이·검증 시간 신호를 하나씩 추가한다. 얻은 이득이 단순한 n 재탐색으로도 재현되면 새 알고리즘 효과라고 주장하지 않는다. CaDDTree와 vLLM cost model이 이미 존재하므로 차이는 “비용을 본다”가 아니라 **UMA 자원 경쟁을 추가로 설명하는지**에 있다.

**가설 B — 코딩 도구 대기와 prefix 재사용의 공동 제어.** 모델이 도구 결과를 기다리는 동안 어떤 cache·PLE 작업을 미리 해두는 것이 다음 턴을 줄이는가? 기존 APC/session cache를 기준으로 하고, 예측 실패가 cache pollution·I/O·CPU 경쟁으로 손해를 내는 경우도 측정한다. 단순 prefix 캐싱의 재발명이 아닌지 관련 선행연구를 더 조사해야 한다. 잘못된 파일 버전의 결과를 재사용하는 동작은 허용하지 않는다.

**가설 C — 작은 hot set을 쓰는 PLE 경로.** 전체 pinned table 대신 관측한 lookup locality에 맞춘 명시적 staging이 같은 물리 DRAM에서 더 낮은 peak와 충분한 decode 속도를 양립시킬 수 있는가? 이는 현재 file guard를 우회하는 제안이 아니다. 먼저 주소 API·동기화·수치 동등성 검증이 필요하고, 이득이 없으면 기존 pinned/mmap 경로가 적절하다는 결과다.

세 가설 모두 아직 구현·실험·신규성 검증을 마치지 않았다. 현 단계에서 가장 확실한 성과는 새 알고리즘의 이름을 붙이는 것이 아니라 **지원되는 기존 경로를 정확히 연결하고, 정답을 유지한 채 실제 에이전트 작업의 시간·메모리·에너지를 함께 줄였는지 보여주는 것**이다.

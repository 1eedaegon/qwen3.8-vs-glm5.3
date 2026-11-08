# MTP 이후 디코딩 후보 검토

조사일: 2026-11-08. 이 문서는 공개 논문·작성자 코드·모델 카드와 현재 고정 런타임 소스를 비교한 조사 결과다. 아래 새 후보는 **설치·가중치 다운로드·GPU 실행을 하지 않았으며**, 기존 Round5 실측 순위를 바꾸지 않는다.

**MTP와 atdev의 DFlash2를 모두 구식이라고 볼 근거는 없다.** MTP는 현재 모델에 포함된 초안 헤드를 이용하는 방식이고, DFlash2는 2026-08-18 공개된 병렬 블록 초안 방식이다. atdev는 여기에 재학습 drafter, tree verification, 양자화와 커널 최적화를 결합했다. 더 최근 연구도 있지만, 발표일·수락률만으로 Thor에서 더 빠르다고 판단할 수 없다. [DFlash2 원저자 설명](https://inco.ai/blog/dflash2/), [atdev 구현](https://github.com/atdev-company/atdev-serve/blob/05825bd2470c932611fee514df2769f182ca10e4/docs/HOW_IT_WORKS.md).

현재 가장 구체적인 추가 후보는 **동일 Qwen3.8-Flash-Next 본체에 정확히 대응하는 DFlash2 drafter를 붙이는 것**이다. GLM에도 대응하는 DFlash2와 DSpark 체크포인트가 있으며, 둘 다 현재 Thor 구성에서 성공 여부를 별도로 확인해야 한다.

## 현재 이미지에서 이미 확인되는 기능

[runtime/Dockerfile](../runtime/Dockerfile)은 `ik_llama.cpp`가 아닌 **ggml-org/llama.cpp**의 `13ec8f614cfef964fe97bbf872bc436dbc484a1f`를 받아 CUDA architecture110으로 빌드한다. [Round5 설정](ROUND5-SETTINGS.md)의 고정 이미지 `sha256:68b923110f886bb17d54349c430d94cd029de5525859f0ec751cef3cc5de3412`와 연결되는 소스다.

- 해당 커밋의 [common/speculative.cpp](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfef964fe97bbf872bc436dbc484a1f/common/speculative.cpp#L984)에 DFlash2 candidate selector와 `draft-dflash` 구현이 있다.
- [qwen4exp.cpp](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfef964fe97bbf872bc436dbc484a1f/src/models/qwen4exp.cpp#L331)는 hyper-connection stream 평균을 계산하고, 요청된 층에서 `t_layer_inp`에 저장한다. 필요한 target feature capture가 **소스에 존재**한다.
- 같은 커밋의 [glm5-next.cpp](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfef964fe97bbf872bc436dbc484a1f/src/models/glm5-next.cpp)에는 이 `t_layer_inp`/DFlash 캡처 경로가 확인되지 않았다. 공통 DFlash2 코드의 존재만으로 GLM 연결을 보장하지 않는다.

이는 소스 확인이며, 해당 draft를 실제 로드하거나 출력 일치·메모리·성능을 검증한 결과는 아니다. Qwen은 현재 고정 이미지의 실행 가능성 확인부터 시작할 수 있다. GLM은 target feature capture가 있는 별도 엔진/패치 경로를 먼저 검토한다.

## 우선 검토할 다섯 계열

| 계열 | 바꾸는 부분 | 현재 목표와의 연결 | 판단 |
|---|---|---|---|
| 정확한 target용 DFlash2 | 여러 초안을 한 번에 생성하고 convolution·candidate selector로 블록 내부 일관성 개선 | Qwen Flash-Next와 GLM5.3 공식 Inco drafter 존재 | **우선 실행 후보**. Qwen 현재 이미지 소스 경로부터 확인 |
| DSpark와 학습형 AR drafter | DSpark는 병렬 backbone에 Markov·confidence head 추가. EAGLE3는 다층 feature로 순차 초안 생성 | GLM용 RedHatAI DSpark preview 존재. EAGLE3 논문 자체는 2025년 | GLM 후속 후보. 수락 길이와 실제 tok/s를 분리 |
| DDTree·CaDDTree·Weaver | 초안 하나의 경로 대신 여러 후보 tree를 검증하거나 검증 비용에 맞춰 tree 크기 결정 | GDN용 연구 구현 존재. Flash-Next QSA/PLE·GLM KDA/MLA/mHC 대응은 별도 문제 | 엔진 개발 후보. 기존 DFlash2 성공 후 검토 |
| DFlare·D-Loop | DFlare는 층별 target feature 결합, D-Loop는 동일 drafter를 두 번 사용해 suffix 수정 | 공개 실험 대상은 Qwen3-4B/8B 등. 두 현재 target의 대응 체크포인트는 확인하지 못함 | 연구 추적. 현재 즉시 교체할 옵션으로 취급하지 않음 |
| Dynamic·adaptive·overlap speculation | 부하/수락률에 따라 draft 길이 조절, CPU/GPU 스케줄링 중첩 | vLLM·SGLang에 기능 존재. hybrid 모델·runner·backend 조합 확인 필요 | C1·다중 사용자 각각 측정. MTP에도 적용 가능성을 검토 |

### 정확한 Qwen Flash-Next DFlash2

작성자 원본은 `incoai/Qwen3.8-Flash-Next-DFlash2`, revision `a22a1744e85c17364dcc54a6a420af7135d4c7f6`이다. 2026-10-19 생성된 약0.6B BF16 drafter이며 Apache-2.0이다. 공개 평가는 **GB300 한 장**, 공식 FP8 target, SGLang, block4(초안3), temperature1·xhigh·출력상한4096이다. HumanEval C1에서 MTP296.9→DFlash2 363.8 output tok/s를 보고하지만, 이 수치를 Thor 예상속도로 사용하지 않는다. [고정 모델 카드](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/blob/a22a1744e85c17364dcc54a6a420af7135d4c7f6/README.md).

공식 GGUF revision은 `4f5a39be8f0a9e9a573ac9824251830a8f4096d9`이며 Q4_K_M 362MB, Q8_0 652MB, BF16 1.22GB가 게시되어 있다. 이는 **파일 크기**이며 실행 중 추가 메모리 전체가 아니다. KV·feature buffer·graph 메모리를 따로 측정해야 한다. [GGUF 카드](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF/blob/4f5a39be8f0a9e9a573ac9824251830a8f4096d9/README.md).

GGUF 카드의 10/20 시점 설명은 당시 upstream llama.cpp가 네 hyper-connection stream 평균을 캡처하지 않아 실행할 수 없다고 한다. 위의 11/04 고정 소스에는 그 평균 캡처가 있다. **이전 문구만 보고 현재 이미지도 미지원이라고 단정하지 않는다.** 반대로 소스가 추가된 사실을 실행 성공으로 간주하지도 않는다.

`z-lab/Qwen3.8-27B-DFlash2`는 원저자 카드가 밝힌 `incoai/Qwen3.8-27B-DFlash2`의 mirror다. 이것은 **27B용**이며 Flash-Next용과 다른 체크포인트다. atdev는 이 27B 계열에서 추가 재학습한 drafter를 쓴다. 같은 DFlash2 이름만 보고 모델 간 drafter를 교환하지 않는다. [z-lab 카드](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2).

### GLM DFlash2·DSpark와 ik_llama 구현

`incoai/GLM-5.3-Flash-DFlash2` revision `bf582e4eacc1810f76656d1811693ff6c6737d2a`는 정확히 GLM-5.3-Flash용이다. 카드에는 SGLang 연동이 있으며 **최종 벤치 수치는 재측정 중으로 비어 있다**. 게시 라이선스는 CC BY-NC-ND4.0이고 연구·평가용으로 안내한다. [고정 카드](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2/blob/bf582e4eacc1810f76656d1811693ff6c6737d2a/README.md). SGLang의 mHC contraction/capture 추가 [PR36708](https://github.com/sgl-project/sglang/pull/36708)은 2026-08-27 merge되었다. 이 정보는 SM110용 attention/kernel 지원을 별도로 증명하지 않는다.

`RedHatAI/GLM-5.3-Flash-speculator.dspark-preview` revision `1972f1f0ebb5c1219e0a1f3344d642c857f5dfb4`는 MIT, 5층 backbone, 최대8초안, Markov/confidence head를 제공한다. vLLM 개발 빌드와 Speculators plugin, TP4에서 확인되었으며 stable vLLM 전체 호환을 주장하지 않는다. 보고된 HumanEval 수락 길이4.74·전체가중3.77은 처리량이 아니다. Thor 속도 결과는 없다. [고정 카드](https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark-preview/blob/1972f1f0ebb5c1219e0a1f3344d642c857f5dfb4/README.md).

ik_llama.cpp [PR2761](https://github.com/ikawrakow/ik_llama.cpp/pull/2761)은 두 target의 DFlash2 feature capture를 추가했고 2026-10-27 `e9d7dc1b4db5aad496deec9f4af8e9d5504157a3`로 merge되었다. 두 GPU·CPU-MoE·초안3·단회 테스트에서 code/extract는 빨라지고 story는 두 모델 모두 느려졌다. 이것은 실제 workload 분리가 필요한 직접적인 근거다. 현재 이미지는 다른 저장소에서 빌드되므로 이 merge가 포함되었다는 주장은 하지 않는다. 새 ik 엔진을 쓰면 같은 엔진의 MTP/off도 함께 측정해야 한다.

### 더 최근 연구의 적용 범위

- **EAGLE3**는 2025-03-03 공개되었으므로 DFlash2보다 새 방법은 아니다. 다층 feature 결합과 training-time test를 쓰며 학습·서빙 도구가 널리 구현된 비교 후보다. SGLang에서 MTP를 `EAGLE` 실행 경로로 쓰는 경우가 있어, CLI의 EAGLE 문자열만으로 별도 EAGLE3 drafter를 사용했다고 판단하지 않는다. [논문](https://arxiv.org/abs/2503.01840), [SGLang 방식 구분](https://docs.sglang.io/docs/advanced_features/speculative_decoding).
- **DDTree**(2026-04)는 블록별 확률에서 best-first tree를 만든다. **CaDDTree**(2026-06)는 수락 길이 대신 초안·검증 비용을 반영한 throughput으로 tree 예산을 조절한다. 후자의 공개 대상은 Qwen3-4B/8B다. [DDTree](https://arxiv.org/abs/2604.12989), [CaDDTree](https://arxiv.org/abs/2606.01813).
- **Weaver**(2026-07)는 DFlash 후보에 작은 AR adapter를 붙이고 GDN tree 검증을 구현한다. 공개 가중치는 Qwen3.6-27B+DFlash+Mirai SGLang fork용이며 B200 결과다. 현재 두 모델에 바로 붙는 checkpoint 근거는 없다. [논문](https://arxiv.org/abs/2607.06763), [작성자 checkpoint](https://huggingface.co/trymirai/weaver).
- **DFlare**(2026-06)는 초안 층마다 target 층을 다르게 결합한다. 공개 실험·가중치는 Qwen3-4B/8B·GPT-OSS20B에 집중한다. **D-Loop**(2026-10-05)는 두 번째 pass에서 선택된 prefix로 suffix를 다시 예측한다. 논문 대상은 Qwen3-4B/8B이며 더 최근 논문이라는 이유로 Flash-Next/GLM5.3에 사용 가능한 것은 아니다. [DFlare](https://arxiv.org/abs/2606.02091), [AngelSpec](https://github.com/Tencent/AngelSpec), [D-Loop](https://arxiv.org/abs/2610.06011).

vLLM의 dynamic speculation은 batch 구간별 draft 길이를 지정한다. 문서상 EAGLE/EAGLE3/DFlash에서 테스트했으며 다른 방법은 별도 확인이 필요하고 DP>1에는 제한이 있다. SGLang의 overlap scheduler는 draft tree 폭 제약 등이 있다. 두 기능은 새 drafter 이름이 아니라 **같은 drafter의 실행 비용을 줄이는 기능**이다. 현재 엔진 고정 버전과 hybrid state rollback 정확성부터 확인한다. [vLLM dynamic](https://docs.vllm.ai/en/latest/features/speculative_decoding/dynamic_speculative_decoding/), [SGLang overlap](https://docs.sglang.io/docs/advanced_features/speculative_decoding).

### Thor에 대한 공식 지원 근거가 있는 별도 경로

NVIDIA TensorRT Edge-LLM의 [지원표](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/main/docs/source/user_guide/getting_started/support-matrix.md)는 Thor/aarch64/SM110과 JetPack별 스택을 명시한다. [모델표](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/main/docs/source/user_guide/getting_started/supported-models.md)는 Qwen3.8-27B와 대응 DFlash2를 지원 목록에 둔다. 다만 모든 모델·플랫폼·정밀도 조합이 검증된 것은 아니며, Flash-Next/GLM5.3은 해당 목록에서 확인되지 않았다. 이 엔진은 **DFlash2+DDTree를 미지원으로 명시**한다.

따라서 사용자에게 허용된 같은 Qwen 계열 확장으로 27B를 별도 비교할 때는 검토할 가치가 있다. 같은 Flash-Next 모델을 유지하는 직접 대체 설정이나 atdev A100 커널의 Thor 포팅 완료로 표현하면 안 된다.

## 다음 실험안 — 아직 실행하지 않음

1. **Qwen 현재 이미지·현재 IQ3 본체 유지:** 기존 MTP1 및 off를 대조군으로 두고, 공식 Flash-Next DFlash2 Q4_K_M부터 연결 확인한다. 소스상 후보 옵션은 `--spec-type draft-dflash`, 정확한 `--model-draft`, `--spec-draft-n-max 3`이다. 실제 argv는 현재 wrapper와 바이너리 help를 확인해 만든다. 초기에는 MTP와 DFlash를 동시에 켜지 않는다.
2. **정확성·메모리 확인:** tokenizer/target layer metadata, feature shape, completion/stop 상태, KV·feature buffer 실제 사용량을 저장한다. greedy 비교는 출력/길이/digest를 보존하고 dtype/연산순서 차이를 구분한다. 실패 시 단계와 로그를 기록하며 속도0으로 집계하지 않는다.
3. **같은 측정 정의:** P512/O256/C1과 warmup2+측정6, 새 서버3회를 유지한다. e2e 중앙값·TTFT·decode 추정·수락 길이·step time을 함께 기록한다. Q4 draft가 통과하면 Q8 draft를 비교한다. 초안 길이 확대는 현재 구현의 검증 한계와 메모리를 확인한 뒤 한다.
4. **코딩에이전트와 문장 생성 분리:** 기존 native tools/local3+hidden tests를 그대로 실행하고 code/extract/story, 한국어 및 장문을 추가한다. coding 성공률·완주시간·재시도와 채팅 품질을 함께 본다. 수락률이나 코드 토큰 생성만으로 실제 에이전트 개선을 선언하지 않는다.
5. **GLM 후속:** Qwen이 끝난 뒤 mHC capture가 있는 엔진에서 GLM 동일 IQ1 본체+MTP/off/DFlash2를 비교한다. ik로 변경하면 ik 안에서 대조군을 새로 만든다. DSpark preview는 대응 loader·정밀도·SM110 커널·메모리 검증 이후 별도 후보로 둔다.

현재의 실측 선택과 통합 방법은 [Round5 최종 가이드](ROUND5-FINAL-GUIDE.md)를 따른다. 새 후보의 우승·실행 성공·메모리 적합성은 이 조사에서 확인하지 않았다.

## 후속 실제 비교

위 조사는 작성 시점의 기록이다. 이후 같은 Thor에서 Qwen·GLM의 off/MTP/DFlash2를 실제 비교했고, 결과와 설정은 [Round6 결과](ROUND6-RESULTS.md)와 [최종 가이드](ROUND6-FINAL-GUIDE.md)에 별도로 남겼다. 외부 atdev 수치와 이번 로컬 수치를 같은 조건의 속도 배수로 계산하지 않는다.

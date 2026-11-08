# Thor 벤치마크 추천 — 2026-11-07

이 문서는 첫 분석 시점의 기록입니다. **후속 고정 입력 실측에서 최고 후보 graph5는 3회 중앙값 36.48 tok/s였으며, 안정적 40 tok/s에는 미달했습니다.** 아래의 41.4는 과거 입력 구성이 다른 결과입니다. 이후 수정·실행한 내용은
[두 번째 사이클 결과](ROUND2-RESULTS.md)와 새 실측 표를 참조하세요.
Qwen의 CUTLASS·CPU·대화 프로필 후속 검증은 [Round3 설정](ROUND3-SETTINGS.md)과 [결과](ROUND3-RESULTS.md)에 있습니다. 아래 초기 수치는 새 프로필의 측정값이 아닙니다.
MTP3/4/5·full vocabulary 후속 비교와 현재 벤치 우선순위는 [Round4 설정·목록](ROUND4-SETTINGS.md) 및 [결과](ROUND4-RESULTS.md)를 참조하세요.

현재 목표인 **Thor 한 대에서 단일 요청 e2e 40 tok/s**에는 Qwen3.8-Flash-Next의 **RadixArk FP8 hybrid + NemoClaw vLLM + MTP4 + CUDA graphs [1,2,4,5,8]**가 가장 유망하다. 저장된 측정 중 최고 후보이며, 안정적 40 tok/s나 품질까지 포함한 최적 모델로 확정된 것은 아니다.

이번 작업은 기존 문서·원본 결과·하네스·현재 환경 분석과 upstream 확인이다. 새로운 GPU 벤치, 모델 다운로드, 시스템 설정 변경은 수행하지 않았다. 아래 표의 측정값과 다음 실험 제안을 구분한다.

## 1. 현재 증거로 고를 설정

조건: 입력 512 / 출력 256 / 동시 요청 1. e2e는 TTFT를 포함한 요청별 출력 토큰/경과 시간이다.

| 우선순위 | 모델·런타임·설정 | e2e tok/s | decode tok/s | 추천 역할 |
|---|---|---:|---:|---|
| 1 | Qwen FP8 hybrid / NemoClaw / MTP4 / graph [1,2,4,5,8] | **41.4** | **45.7*** | 최고 실측 후보, 최우선 재검증 |
| 2 | Qwen FP8 hybrid / NemoClaw / MTP3 | **38.6** | **42.2*** | 기준 레시피, 별도 캠페인·회귀는 38.8 → 38.8 |
| 3 | Qwen FP8 hybrid / NemoClaw / MTP4 / 기본 graph | 40.2 | 44.2* | graph 조정 효과 대조 |
| 대조 | Qwen FP8 hybrid / NemoClaw / MTP0 | 17.9 | 18.5* | 같은 체크포인트의 MTP 효과·품질 대조 |
| GGUF 기준 | Qwen UD-IQ3_XXS / llama.cpp / MTP3 | 23.5 | 약 28.6 | 기존 런타임 기준, e2e 회귀 26.3 |
| GLM 기준 | GLM UD-IQ1_S / llama.cpp / MTP3 | 16.5 | 약 22.7 | GLM 최고 실측 기준, e2e 회귀 15.9 |
| 품질 대조 | GLM UD-IQ2_XXS / llama.cpp / MTP3 | 16.2 | — | IQ1 대비 품질 이득 확인용 |
| 변환 대조 | Qwen RadixArk 원본 NVFP4 / NemoClaw / MTP3 | 27.4 | — | dense FP8 변환 효과 확인용 |

\* vLLM decode는 스트리밍 시각과 서버 usage를 이용한 클라이언트 추정값이다. llama.cpp의 서버 내부 timing과 정의가 다르므로, 엔진 간 주 순위는 e2e로 판단한다. 모든 행은 같은 workload이지만 서로 다른 체크포인트·수집 시점의 비교이며 순수한 엔진 성능 비교는 아니다.

NemoClaw 위 4개 행은 같은 `-steps` 실험의 요청 9개 중앙값이다. GGUF·원본 행은 캠페인 집계이며 독립 회귀값과 섞지 않았다. 근거: steps 원본 요약, 캠페인, [분석 6.1·9절](ANALYSIS.md).

**40 tok/s 판정은 아직 미달이다.** 최고 후보의 재시작별 중앙값은 **35.07 / 43.65 / 41.40**, 40 이상 요청은 **5/9**다. README의 기준인 “3회 각각 중앙값 ≥40”을 통과하지 못한다. 같은 세 실행의 aggregate는 37.10 / 40.44 / 37.25로, 41.4와 다른 통계다. 여기에는 `/metrics` 조회 시간도 포함되므로 엔진 간 aggregate 비교 전에 계측 비용을 통일해야 한다.

현재 `campaign.py`는 main 또는 단일 회귀의 집계값 중 하나가 40 이상이면 YES로 표시한다. `report.md`의 YES를 안정적 달성 증거로 쓰면 안 된다. 회귀 `0.0`은 미실행이다. MTP4 두 후보에는 별도 회귀가 없다.

## 2. 현재 환경과 실행 준비 상태

| 항목 | 이번 확인 결과 | 권장 |
|---|---|---|
| 하드웨어 | NVIDIA Thor, aarch64, CPU 14코어 | 동일 장비에서 후보를 순차 측정 |
| 시스템 | L4T 38.2.2, 드라이버 580.00, CUDA 13.0 표시 | 기존 성공 환경 고정 |
| RAM | 물리 약 122.8 GiB, 확인 시 가용 약 117 GiB, swap 0 | 모델·KV·런타임·page cache를 함께 계산 |
| 전원 | nvpmodel 120W, mode 1 | 120W를 비교 기준으로 유지 |
| 디스크 | 확인 시 여유 약 248 GiB | 모델·변환 임시 파일·20 GiB 여유를 단계별 계산 |
| NemoClaw 이미지 | `sm110-fast-v3`, image ID `582de206cd5f…` 존재 | 태그 대신 실측 image ID 고정 |
| NemoClaw 모델 | 실측 original/hybrid snapshot 디렉터리가 현재 없음 | 같은 revision 다운로드와 hybrid 재생성 필요 |
| 기존 GGUF | Qwen IQ3·GLM IQ1 분할 파일 및 MTP 파일 존재 | 실행 전 크기·SHA256 재검증; 존재만으로 무결성 확인은 아님 |
| 클럭 고정 상태 | `jetson_clocks --show`는 root 요구로 확인 못 함 | 최대 클럭 고정으로 가정하지 말고 측정 중 CPU/GPU/EMC 기록 |

NemoClaw 실측 이미지 전체 ID: `sha256:582de206cd5f6cde5d47f6922285c8784c3ba6c154561a1d57a24db786b00498`.
저장된 엔진 probe: PyTorch `2.13.0+cu130`, vLLM `0.1.dev20073+g8e685d198`, FlashInfer `0.6.17`, capability `[11,0]`. probe 기록

120W와 MAXN은 별도 실험 축이다. NVIDIA는 MAXN이 모든 workload의 최대 성능을 보장하지 않는다고 설명한다. 클럭/전원 변경은 주요 후보 검증 뒤에 비교할 가치가 있다. [NVIDIA Thor 전력 문서](https://docs.nvidia.com/jetson/archives/r38.2/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonThor.html)

## 3. 추천하는 벤치 목록

P=input tokens, O=output tokens, C=concurrency. 모든 조합을 곱하는 대규모 sweep 대신 아래 순서로 후보를 줄인다.

| 순서 | 벤치 | 설정·규모 제안 | 얻을 결론 |
|---|---|---|---|
| P0 | 기존 결과 재현 | P512/O256/C1, 위 hybrid 4종 + Qwen IQ3 MTP3 + GLM IQ1 MTP3 | 최고 후보와 기준선 확인 |
| P0 | 실제 업무 프롬프트 | 한국어 QA·요약, 코드, JSON 추출, 문서 QA 각 5개: 총 20개 × 3재시작 × 6설정 | 내용에 따른 MTP 수락률·정답률·지연 차이 |
| P1 | 최종 후보 확인 | 상위 2개, 튜닝에 쓰지 않은 60개 × 3재시작 | 과적합 확인, 회차별 재현성, 경험적 tail latency |
| P1 | 긴 입력·긴 출력 | P2048/O512/C1, P8192/O256/C1, P32768/O256/C1; P512/O1024/C1 추가 | prefill 지연과 긴 생성에서의 MTP 이득 |
| P1 | 동시성 | P512/O256와 P2048/O256에서 C1/2/4, MTP0와 선정 MTP 비교 | 요청별 지연과 전체 처리량의 균형 |
| P1 | 캐시·지속 운전 | cache miss와 shared-prefix hit 분리; 최종 후보 30–60분 지속 요청 | 캐시 이득, 열·메모리·오류 변화 |
| P1 | 코드 품질 | EvalPlus의 HumanEval+ 전체, 필요 시 MBPP+ 추가 | IQ/FP8 변환 후 코드 실행 성공률 |
| P1 | 지시 준수 | IFEval 공식 세트 + 별도 한국어·JSON 검증 세트 | 형식·제약 준수와 실사용 성공률 |
| P2 | 긴 문맥 정확도 | RULER 8K/16K/32K; 먼저 고정 부분집합, 최종 판단은 전체 태스크 | KV·attention 설정의 검색/집계 정확도 |
| P2 | 병목 최적화 | FP8 Triton shape 튜닝, MTP head 정밀도, draft vocab 해제 각 1변수 | 아직 검증하지 않은 개선 여지 |

EvalPlus는 강화된 실행 테스트를 제공하며, IFEval은 지시 준수, RULER는 길이별 문맥 활용을 점검하는 보완 평가다. 선택은 이 프로젝트의 양자화·MTP·문맥 리스크에 맞춘 추천이다. [EvalPlus](https://github.com/evalplus/evalplus), [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval), [RULER](https://github.com/NVIDIA/RULER)

공개 benchmark의 임의 부분집합 점수는 공식 전체 점수와 구분한다. 한국어로 번역한 IFEval도 별도 평가로 표시한다. 코드 실행 평가는 격리된 실행 환경을 사용한다. 모델/엔진의 생성 예산과 thinking 설정은 고정하고 실제 출력 토큰·중단 사유를 기록한다.

품질 시험은 실제 chat template과 정상 EOS 종료를 사용한다. 고정 길이 속도 시험은 temperature=0, 고정 seed, ignore_eos=true로 기존 결과와 연결한다. 품질 프롬프트에 하네스의 숫자 레코드·기술 설명 wrapper를 붙이거나 강제로 256토큰까지 생성하지 않는다.

실제 업무 세트의 20개·60개는 권장 규모이며 아직 준비·실행되지 않았다. 서로 다른 모델의 업무 비교에는 같은 원문을 넣고 토큰화 차이를 기록한다. 처리량 비교는 정확히 같은 P/O 길이를 별도로 맞춘다. 두 모델의 tok/s만으로 같은 작업 완료 속도를 단정하지 않는다.

## 4. 공통 측정 설정과 판정

- 서버 독립 재시작 최소 3회. 각 재시작에서 **동일한 고정 프롬프트 묶음**을 사용하고 순서를 교차 배치한다. 기존 `seed + repeat`는 프롬프트도 바꾸므로 재시작 효과와 입력 효과가 섞였다.
- 최소 warmup 2회. C2/C4는 해당 동시성으로 warmup하고 첫 실행 비용은 별도 기록한다. OS page cache와 prefix cache 상태도 구분한다.
- 주지표: 요청별 e2e tok/s, TTFT p50/p95, latency p50/p95, 성공·실패·재시도율. C>1에는 aggregate tok/s와 사용자별 지연을 함께 보고한다.
- 진단지표: MTP drafts, accepted tokens, 위치별 수락률, accept_len, step_ms. C1에서만 요청별 counter 차이를 귀속시킨다. step_ms도 클라이언트 구간 기반 추정치이므로 GPU 커널 시간과 구분한다.
- 스트림 chunk 수는 토큰 수가 아니다. authoritative usage와 완료 여부를 검증한다. MTP burst의 chunk gap을 진짜 token별 ITL로 부르지 않는다.
- 현재 요청 3개로 계산한 p95는 최댓값이다. 최종 단계의 p95도 표본 수와 함께 제시하고, 반복한 동일 프롬프트를 모두 독립 표본으로 취급하지 않는다. 후보 간 차이는 프롬프트별 paired 비교와 재시작별 결과를 함께 본다.
- 기존 합격선은 **3회 각각 유효한 C1 e2e 중앙값 ≥40**. 실사용 배포 판단에는 품질 점수, 지연 분포, 실패율을 별도로 붙인다. 긴 입력에서도 무조건 40을 합격선으로 쓰면 prefill 병목을 잘못 해석하게 된다.
- 전체 프롬프트·출력 또는 해시, 모델 revision/양자화 변환법, tokenizer/chat template, image ID, 하네스 해시, 실제 launch, 샘플링·thinking 설정을 남긴다. vLLM의 현재 512자 text_sample만으로 출력 동등성을 검증할 수 없다.
- 비교 측정은 다운로드·변환·프로파일러와 겹치지 않는다. 모델 서버는 하나씩 띄우고 메모리 반환 확인 뒤 다음 실험을 시작한다.
- GPU 메모리는 UMA 특성에 맞춰 MemFree·MemAvailable·page cache·온도·클럭을 기록한다. 시작 reserve 6 GiB, 실행 중 available 4 GiB guard와 반환 tolerance 3 GiB 등 기존 보호 장치를 유지한다.

별도 부하 도구를 쓴다면 vLLM bench serve가 TTFT/TPOT/e2e percentile과 SLO 기반 goodput을 제공한다. 고정된 로컬 빌드에서 지원되는 CLI를 확인한 뒤 사용한다. 최신 문서의 옵션을 옛 이미지에 그대로 적용하지 않는다. [vLLM bench serve 문서](https://docs.vllm.ai/en/latest/cli/bench/serve/)

## 5. 최고 후보의 정확한 설정

아래는 **기존 측정을 재현하는 주요 설정**이다. 독립 실행 명령이 아니며, 전체 환경변수·graph splitting_ops는 원본 launch.json을 기준으로 한다.

| 항목 | 값 |
|---|---|
| 레시피 | NemoClaw-Thor commit `dd07dcc2f5650916e18e2c706144c6fd1f8bf13c` |
| 모델 | `RadixArk/Qwen3.8-Flash-Next-NVFP4`, base revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594`의 `-fp8hybrid` 파생본 |
| MTP | `--speculative-config '{"method":"mtp","num_speculative_tokens":4}'` |
| CUDA graph | `-cc.cudagraph_mode=PIECEWISE`, `-cc.cudagraph_capture_sizes=[1,2,4,5,8]`, 기존 splitting_ops 유지 |
| 동시성 | `--max-num-seqs 1` |
| 문맥 | P512/O256에는 `--max-model-len 1024` |
| KV | `--kv-cache-dtype auto`, `--mamba-ssm-cache-dtype bfloat16` |
| prefill | `--enable-chunked-prefill --max-num-batched-tokens 8192` |
| MoE | `--moe-backend flashinfer_cutlass`, `--no-enable-flashinfer-autotune` |
| FP8 | `VLLM_FP8_HYBRID=1`, `VLLM_USE_DEEP_GEMM=0` |
| PLE | `VLLM_PLE_MMAP=1`, workers=14, prewarm=0, madv_random=1, fast_rows=0, prefetch=1, prefetch_min_rows=512 |
| GDN | `VLLM_GDN_DECODE_KERNEL=cuda` |
| draft vocab | `/opt/llm/draft_vocab_code_47149.npy` 유지하여 재현한 뒤, 한국어·일반문장에서는 해제 대조 |
| prefix cache | 기존 측정은 ON + 서로 다른 prefix. 실무에서는 miss/hit를 각각 측정 |
| 메모리 | 실측 0.85. 재실행은 `min(0.85, (effective_available − 12 GiB) / total)`을 기본 상한으로 하고 기존 메모리 gate 적용 |

SM110에서 제외한 커널도 유지한다:

```text
VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel,CutlassInt8ScaledMMLinearKernel,CutlassFp8BlockScaledMMKernel
```

이는 [engines.py](../thorbench/engines.py)의 전체 레시피 중 일부다. MTP 수·graph 크기만 일반 vLLM 이미지에 복사해서 같은 성능을 기대하면 안 된다. 공식 vLLM Qwen recipe의 기본 예시는 대형 다중 GPU 설정이므로 Thor의 실제 성공 레시피와 구분한다. [공식 Qwen recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next), [NemoClaw 작성자 recipe](https://github.com/pastoriomarco/NemoClaw-Thor/blob/main/serving/docs/QWEN38-FLASH-NEXT-FAST-THOR.md)

입력 길이를 확장할 때 현재 하네스의 per-sequence context는 `P+O+256`이다. 따라서 P2048/O512는 2816, P8192/O256은 8704, P32768/O256은 33280이다. vLLM은 이 값을 `max-model-len`에, llama.cpp는 이 값 × C를 `ctx-size`에 전달한다. 실제 chat template 평가에서는 템플릿 토큰까지 포함해 여유를 다시 계산한다.

## 6. llama.cpp와 GLM 설정

llama.cpp는 commit `13ec8f614cfef964fe97bbf872bc436dbc484a1f`, SM110 빌드를 기준으로 한다.

| 항목 | Qwen IQ3 | GLM IQ1_S |
|---|---|---|
| GPU 배치 | gpu-layers=999, fit=off, expert GPU | 동일 |
| attention/KV | FA on, K/V f16 | 동일 |
| batch/CPU | batch=2048, ubatch=512, threads=14 | 동일 |
| 로드 | 기존 mmap 기준 | **load-mode=dio**, 완전 GPU 상주 구성 |
| C1 MTP | draft-mtp, draft-n-max=3, draft-ngl=999 | 동일 |
| draft | Q8_0 MTP GGUF | Q4_0 MTP GGUF |

실제 옵션은 [matrix.py](../thorbench/matrix.py), DirectIO 적용은 [runner.py](../thorbench/runner.py)를 따른다. Thor의 CPU와 GPU는 물리 메모리를 공유한다. CPU offload가 추가 RAM을 제공하지는 않으며, 디스크 paging으로 상주량을 줄이는 경우에도 지연 비용을 별도 측정해야 한다. 이번 40 tok/s 목표에서는 기존 실측이 느린 CPU MoE offload의 우선순위가 낮다.

**C4에서는 MTP off도 반드시 비교한다.** 기존 full 벤치의 P512/O256/C4 aggregate 중앙값은 Qwen baseline 35.06 → MTP3 32.72, GLM 18.46 → 17.71이다. C1 최고 설정을 C4에 그대로 적용하면 처리량이 떨어질 수 있다. 근거: Qwen baseline, Qwen MTP, GLM baseline, GLM MTP.

GLM IQ1_S → IQ2_XXS는 속도 개선보다 품질 확인에 가치가 있다. dense 가중치가 비슷해 expert 비트만 바꿔도 decode의 주요 읽기 비용이 거의 줄지 않았다. REAP50은 pruning으로 모델 자체가 바뀐 별도 후보로 취급한다.

## 7. 재탐색 우선순위가 낮은 항목

| 항목 | 판단 근거 |
|---|---|
| CPU expert / first8 / MoE cache | 기존 결과에서 느리고 추가 물리 RAM을 제공하지 않음. 이번 조건에서 유용한 메모리·속도 이득 미확인 |
| 짧은 입력 KV q4/q8, threads8 | 기준선 산포 안이거나 효과 없음. KV는 긴 문맥에서만 다시 비교 |
| ubatch128, flash-off | 기존 조건에서 TTFT 또는 decode 악화 |
| MTP2 graph3 재탐색 | graph 조정 효과 약 0.9%, 우승 후보와 차이 큼 |
| MTP5 그대로 재실행 | 현재 빌드에서 QSA 초기화 assert가 3회 반복됨 |
| Qwen 변환 NVFP4 GGUF + 기존 draft MTP3 | 수락률 붕괴로 decode 16 → 10 tok/s |
| GLM 원본 NVFP4 완전 상주 | 물리 메모리 한도 초과 |
| 미완성 Edge-LLM/Strata 설치를 곧바로 전체 벤치 | 설치·빌드 실패를 먼저 해결해야 성능 비교 가능 |

개선 연구를 한다면 **FP8 dense Triton 커널**이 먼저다. 기존 측정에서 21.2 ms/토큰, 대역폭 효율 약 58%이고 기본 kernel config 경고가 있다. BF16 dense도 약 20.0 ms다. 개선 예상치는 가설이며 재측정 전 성능으로 인용하지 않는다. 시간 순위는 비프로파일링 실행, 원인 분석은 nsys를 사용한다. 기존 ncu 시간은 Thor 클럭 저하로 왜곡됐다. [원인 분석](ANALYSIS.md)

## 8. 다음 실행 전에 정리할 하네스 항목

1. campaign의 YES 판정을 기존 `metrics.qualify`와 일치시키고 미실행 회귀를 N/A로 표시.
2. 엔진 캠페인에도 full workload 선택을 연결. 현재 `engine_stage`는 screen만 호출한다.
3. 여러 업무 프롬프트, 고정 프롬프트 재사용, 정상 chat/EOS 품질 평가 경로 추가. `prompt_file` 하나만으로 위 업무 평가가 구현되지는 않는다.
4. C2/O1024 workload, 동시성별 warmup, 전체 출력/해시 저장 추가.
5. fingerprint에 엔진·runner 코드와 명시적 cases를 포함. 새 실험은 새 output 디렉터리를 사용.
6. 실패 후 성공한 retry도 안정성 통계에 포함하고 aggregate의 계측 구간을 엔진 간 통일.

이 문서는 위 보완을 구현한 것이 아니다. 현재 CLI에 없는 `campaign --suite full` 같은 명령을 제시하지 않는다. 전체 campaign 재시작은 다운로드·변환·삭제 작업까지 포함하므로 선정한 후보만 실행하는 명령과 같지 않다.

기존 문서의 충돌은 최신 원본 로그를 우선해 해석했다. README/ONESHOT-PLAN의 “vLLM PLE·NVFP4 불가”는 성공한 NemoClaw 경로에 더 이상 적용되지 않는다. `EXPERIMENTS.md` 중간의 실행 중/대기 표는 과거 계획이며 최신 종료 상태는 `ANALYSIS.md` 9절이다. 과거 문서는 이번에 덮어쓰지 않았다.

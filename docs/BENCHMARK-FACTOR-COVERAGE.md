# 어떤 요인을 실제로 비교했는가

2026-11-09, 보존된 R1~R5 설정·실행 명령·결과·프로파일 코드의 읽기 전용 재검토다. R6/R7은 후속 상태를 설명하는 데만 사용했다. **양자화, KV 정밀도, 스레드, 로딩 방식, MoE 배치, 동시성·입력 길이는 실제 비교했다. 반면 전력·GPU/EMC 주파수, prefix cache 정책, 모델의 실제 DRAM 트래픽, UM page fault와 단계별 에너지는 최적점을 판단할 만큼 분리 측정하지 않았다.**

따라서 현재 결과는 **시험한 설정과 작업 안에서의 선택**이다. 모든 요인을 탐색한 전역 최적점이 아니다. 새 GPU 실행·서버 기동·테스트·원본 수정은 하지 않았다. 각 요인의 모델별 근거, 교란 요인, 다음 실험은 [factor-coverage.json](analysis-assets/20261109-qwen-glm/data/factor-coverage.json)에 기록했다. R1의 91개 case×workload 그룹은 해당 stage의 `state`와 실제 `launch.json`을 다시 읽어 집계했다. 이는 전체 라운드의 모든 시도 수가 아니며, 실패 후 재시도 이력 전체를 세는 자료도 아니다.

| 상태 | 의미 |
|---|---|
| 조사 | 문서·소스·설정 확인. 성능 실측 아님 |
| 지원 | 구현 또는 설정 경로가 있음. 성공 실행을 보장하지 않음 |
| 기동 실패 | 모델/런타임 경로를 시도했으나 유효 성능 표본을 얻지 못함 |
| 단발 | 해당 비교의 새 서버 한 번에서 성공한 관측 |
| 반복 | 새 서버 여러 번의 성공 관측. 통계적 우위 확정은 아님 |
| 프로파일 측정 | 실제 커널/작은 연산 계측. 전체 서비스 성능과 범위가 다름 |
| 미실행 | 검토 범위에 해당 대조 실험·계측이 없음 |

한 요인에 여러 상태가 붙을 수 있다. 예를 들어 GGUF의 KV q8 비교는 성공했지만 Nemo FP8 KV는 소스 조사에 그쳤다. 이를 모두 “KV 실험 완료”로 묶으면 안 된다.

## 설정 요인별 범위

표의 R1은 `runs/oneshot`과 `runs/campaign`을 뜻한다. 대부분의 초기 screen은 서버당 warmup 2회 뒤 측정 3요청이며 재시작 3회다. R2부터 사용하는 고정 입력 6요청 프로토콜과 합산하지 않는다.

| 요인 | Qwen에서 확인한 범위 | GLM에서 확인한 범위 | 정량 비교의 한계와 다음 실험 |
|---|---|---|---|
| 본체 양자화 | **반복**: IQ3·Q2·IQ4, Q4 baseline/MTP3, NVFP4 GGUF. Nemo original/FP8 hybrid도 반복 | **반복**: IQ1_S·IQ1_M·IQ2_XXS. REAP50 NVFP4 엔진 경로는 **기동 실패** | 정밀도뿐 아니라 dense/expert 구성·포맷·PLE·런타임도 달라진다. 같은 원본·런타임에서 품질과 속도를 함께 대조해야 한다. [R1 설정](../thorbench/matrix.py), [R2 실패](ROUND2-RESULTS.md) |
| 초안 양자화 | R1~R5 MTP Q8은 고정. R6 DFlash Q4/Q8 n3은 **단발** | R1~R5 MTP Q4는 고정. R6 DFlash Q4/Q8 n3은 **단발** | Q4/Q8 동등성 검증은 아직 아니다. 본체·방식·n을 고정한 반복 대조가 필요하다. [R5](ROUND5-RESULTS.md), [R6](ROUND6-RESULTS.md) |
| MTP 방식·길이 | **반복/단발**: off와 여러 n, R4 n4/n5 반복, R5 GGUF n1 반복; R6 DFlash 확장 | **반복/단발**: R1 off/n3, R5 n0/1/3/4 선별과 n3/n4 반복 확인, R6 DFlash | Qwen R4 n5에는 block/graph 변경이 동반됐다. GLM R5 최초 순서는0→3→4→1이다. 선택에 쓰지 않은 작업에서 n별 정답·수락률·완료시간을 반복해야 한다. [R4](ROUND4-RESULTS.md), [R5](ROUND5-RESULTS.md) |
| KV dtype | **반복**: GGUF f16/q8_0/q4_0, IQ3와 NVFP4의 짧은 screen. Nemo FP8은 **조사** | **반복**: GGUF f16/q8_0/q4_0. REAP50 kv-fp8은 **기동 실패** | 짧은 context의 작은 차이로 장문 최적값을 정할 수 없다. 긴 입력과 검색 정확도 검증이 필요하다. FP8 조사 |
| CPU 스레드 | **반복**: llama 14↔8. NVFP4는 긴 입력/C4에도 반복 | **반복**: llama 14↔8. HTTP threads4는 별도 연결 진단 | compute threads, HTTP threads, PLE workers는 다른 변수다. 같은 경로에서 하나씩 바꾸어야 한다. [명령 생성](../thorbench/matrix.py), 연결 진단 |
| CPU 최소 주파수 | **단발/반복**: R3 972→2601 MHz, CUTLASS screen/chat 반복; R4 유지 | **미실행**: GLM의 같은 대조 없음 | 시간순 실행·동적 fraction·JIT/cache가 남는다. 교차 순서와 활성 주파수 계측이 필요하다. Qwen 이득을 GLM에 옮길 수 없다. [R3](ROUND3-RESULTS.md) |
| 전력·GPU/EMC 주파수 | 120W mode1 환경과 전원 관리 정책 **사용**. 전력/clock sweep은 **미실행** | 동일하게 **미실행** | runtime power 관리와 clock 고정은 다르다. 유휴 sysfs 값만으로 활성 clock을 알 수 없다. [R2 한계](ROUND2-REVIEW.md), [R4 계획](ROUND4-PLAN.md) |
| mmap/none/dio | **반복**: IQ3 mmap↔none. nsys도 있으나 mmap 프로파일은 서버 관측과 불일치 | **반복**: 실제 GPU 기준선 dio↔none. 초기 all-GPU mmap은 보호 종료 | 실제 launch를 읽어야 한다. cold load와 정상상태, fault/I/O를 분리해야 한다. [로드 변환 코드](../thorbench/runner.py), 프로파일 |
| backend·커널 | llama FA on/off **반복**; R3 Triton/CUTLASS **단발 대조**와 후속 조합 반복. R7 SGLang 성공 | llama FA on/off **반복**. REAP50 vLLM/SGLang·Strata는 **실패** | 엔진 비교는 checkpoint·PLE·메모리 정책을 포함한 묶음이다. 동일 가중치·정확도 조건의 한 커널 대조가 필요하다. [R2](ROUND2-RESULTS.md), [R3](ROUND3-RESULTS.md), [R7](ROUND7-RESULTS.md) |
| CUDA graph | R2 MTP4 기본 graph↔graph5 **반복**. R7 prefill graph full 1회↔disabled 3회 | graph 사용은 확인하나 독립 on/off 대조 **미실행** | R7의 1대3 관측으로 graph만의 효과를 확정할 수 없다. 같은 메모리·출력에서 동수 반복해야 한다. [R2](ROUND2-RESULTS.md), [R7](ROUND7-RESULTS.md) |
| chunked prefill·ubatch | llama ubatch512↔128 **반복**. Nemo chunked prefill/8192는 고정 사용 | llama ubatch512↔128 **반복**. 별도 chunked scheduler 대조 없음 | llama ubatch와 vLLM chunked scheduling은 같은 개념이 아니다. 긴 입력에서 chunk on/off·크기를 따로 비교해야 한다. [엔진 기본값](../thorbench/engines.py) |
| batch·동시성 | R1 GGUF와 NVFP4의 C1/C4 **반복**. R2 Nemo MTP0/4는 workload별 **단발** | R1 IQ1 off/MTP3 C1/C4 **반복** | 동기 wave 부하이며 QPS 포화곡선이 아니다. batch2048은 고정. 최신 선택 설정의 C4는 과거 결과로 대신할 수 없다. [workload 정의](../thorbench/matrix.py), [R2](ROUND2-RESULTS.md) |
| 입력 길이·context | R1 512/2K/8K/32K 입력 **반복**, R2 Nemo 32K 입력은 **단발** | R1 IQ1 off/MTP3 32K 입력까지 **반복** | 서버 context16K 설정은 실제16K 입력 실측이 아니다. 최신 후보의 장문 정답·TTFT·decode를 함께 검증해야 한다. R1 Qwen, R1 GLM |
| prefix cache | 설정·cached token **관측**, on/off 독립 대조 **미실행** | 같은 범위 | warmup과 같은 질문 2회는 cache-miss 또는 독립 서버 반복이 아니다. 공유 prefix corpus와 정확한 hit/miss counter가 필요하다. [R5](ROUND5-RESULTS.md) |
| MoE CPU/GPU 배치 | IQ3/NVFP4 GPU·CPU·first8·cache4096MiB **반복**. CPU 프로파일 분리 실패 | first8/cache **반복**. 최초 all-CPU는 **1성공·2실패 state**, 후속 진단 별도 | GLM은 배치와 load mode도 함께 바뀐다. CPU utilization만으로 CPU 대역폭 병목을 확정할 수 없다. [R1 재집계](analysis-assets/20261109-qwen-glm/data/factor-coverage.json), 프로파일 오류 |
| PLE 정책 | IQ3 lazy off/on **반복**. Nemo prefetch-off **미실행**. R7 pinned/allocator 변경은 용량 복구 과정 | Qwen과 같은 PLE 항목 **해당 없음** | mmap/lazy/pinned을 같은 변수로 묶지 않는다. 같은 checkpoint에서 prefill과 file fault를 분리해야 한다. [R4 우선순위](ROUND4-PLAN.md), [R7](ROUND7-RESULTS.md) |
| 초기화·JIT·cold/warm | startup/JIT **관측**, language-model-only **단발** | startup/loader 실패·성공 **관측** | cold/warm cache를 균형 고정한 시작 시간 실험은 아니다. load·compile·graph capture를 분리해야 한다. [R2](ROUND2-RESULTS.md), [R5](ROUND5-RESULTS.md) |

**특히 GLM의 로딩 방식은 선언값과 실제값이 다르다.** 초기 `state.case.load=mmap`인 GPU 기준선·KV·threads·ubatch·MTP 실행은 `with_load_mode()`가 실제 명령을 `dio`로 바꿨다. `no-mmap`은 `none`, CPU/first8/cache는 `mmap`을 유지했다. JSON의 `actual_launch_fields`에 이를 보존했다. GLM의 CPU 배치 비교를 “나머지는 모두 같고 CPU만 변경”이라고 표현하면 틀린다.

초기 R1 manifest에는 `fixed_seed`·`fresh_connections`가 없다. 같은 seed 설정값이 있어도 재시작에 따라 측정 seed가 더해졌다. 일부 campaign 표의 0.0은 미실행 회귀 자리이며 0 tok/s 측정이 아니다. [입력·프로토콜 차이](ROUND2-RESULTS.md), [R1 분석의 회귀 설명](ANALYSIS.md).

## 실제로 분리 계측한 것과 남은 것

| 질문 | 확인된 자료 | 정확한 해석 |
|---|---|---|
| pure prefill/decode를 측정했나? | **부분적으로 했다.** 두 모델 모두 llama-bench `pp1/2/4/8` 각 내부 반복5, `tg64` 내부 반복3의 raw JSONL과 nsys `tg32/pp4`가 있다. Nemo는 설정별 요청1개를 profile했다. | 작은 pp는 verify-size 실험이며 512~32K 실용 prefill 전체를 대표하지 않는다. tg와 HTTP serving도 다르다. 내부 반복·trace 구간 수를 독립 서버 수로 세지 않는다. |
| 서버의 prefill/decode 시간은 있나? | llama `prompt_ms/predicted_ms`와 하네스 파생 속도가 있다. | TTFT는 순수 GPU prefill 시간이 아니다. 하네스 decode는 `n/predicted_ms`, 관측 llama 원문은 `(n−1)/predicted_ms`라 256토큰에서 약0.392% 다르다. stream chunk 기반 추정은 별도 지표다. |
| 모델이 실제 GPU 대역폭을 얼마나 썼나? | 8GiB 읽기 microbenchmark의 **239.5GB/s 보고값**, tensor-header bytes와 nsys 타입별 시간이 있다. | 모델의 DRAM traffic counter를 수집한 값은 없다. `bytes/time`은 유효 대역폭 추정이다. BW의 독립 stdout/실행 환경 receipt는 이번 검토에서 찾지 못했다. |
| PCIe/UM page fault를 측정했나? | CUDA memcpy/API trace, available RAM, mmap 프로파일의 큰 gap | 전용 PCIe·UM fault/migration counter는 없다. H2D/D2H 이름을 물리 PCIe 전송 증거로 쓰거나 gap을 page fault 시간으로 단정할 수 없다. |
| prefill/decode 단계별 energy는 있나? | tegrastats의 VDD_GPU p90, CPU utilization 요약 | phase 경계와 전력 표본을 동기 적분한 joule·J/token은 없다. p90 power는 에너지가 아니며 GPU rail이 board 전체 전력도 아니다. |

근거: [llama profile 명령](../runtime-analysis/profile.sh), [nsys 명령](../runtime-analysis/nsys.sh), [Nemo profiler](../thorbench/profile_vllm.py), [HTTP 지표 계산](../thorbench/client.py), [전력 요약·커널 분해 코드](../thorbench/analysis.py), 내부 timing 감사.

프로파일용 `profile.sh`/`nsys.sh`는 모델 서버 중복은 막지만 checkpoint downloader의 동시 실행을 허용한다. 따라서 해당 프로파일을 CPU·디스크 부하까지 완전히 격리한 실험으로 표현하지 않는다. `ncu` 명령의 수집 metric은 `gpu__time_duration.sum`뿐이며 DRAM/PCIe/fault counter가 아니다. 기존 분석도 계측 교란 때문에 ncu 시간을 일반 serving 시간으로 쓰지 않았다.

### R1 커널 그림을 읽는 법

[historical-profile.json](analysis-assets/20261109-qwen-glm/data/historical-profile.json)에 작은 요약 원문과 source SHA를 옮겼다. 대용량 kernel CSV는 로컬 선택적 근거이며 그림 재생성에는 필요 없다. 이 표는 **R1 llama.cpp의 별도 profiling**이고 최신 R6/R7 요청 속도와 합산하지 않는다.

| nsys의 선택된 decode 구간 | Qwen IQ3 | GLM IQ1 |
|---|---:|---:|
| wall interval, ms | 41.29 | 73.98 |
| device busy union, ms | 39.70 | 71.30 |
| wall−busy 잔차, ms | 1.58 | 2.67 |
| weight kernel duration 합, ms | 35.66 | 61.93 |
| 기타 kernel duration 합, ms | 6.94 | 8.87 |

커널 시간 합에는 겹침이 있어 `weight + other + gap`을 누적 막대로 쌓으면 잘못된다. `busy`에는 구간 내 device activity가 포함되며 `gap`은 CPU 계산시간을 따로 측정한 값이 아니다. 모델별 160개 구간 중 커널 수가 최빈값인 부분의 중앙 구간을 선택한 요약이지, 새 서버160회 평균이 아니다. 따라서 “CPU는 병목이 아니다”, “expert 코드북이 대역폭 저하의 원인이다” 같은 일반 인과 결론은 이 그림만으로 확정하지 않는다.

## 구현·계측에서 아직 닫히지 않은 부분

- **QSA fused MTP metadata 갱신:** 보존한 builder가 `supports_draft_decode_metadata_update`와 갱신 메서드를 구현하지 않고, 상위 기본값은 False/`NotImplementedError`다. `fast_build`도 사용하지 않는다. 옵션 하나를 켜면 해결되는 경로가 아니다. 당시 caller `speculator.py`는 보존하지 못했고 metadata rebuild의 직접 시간도 없다. 소스와 로그 검토.
- **Triton 튜닝:** hot graph에서는 후보가 있었지만 보완된 cold 검증의 승격 조건을 통과한 것은 0/10이었다. 모델용 overlay를 만들거나 전체 모델 가속을 측정한 결과는 아니다. coldgraph 결과.
- **CPU-MoE·mmap 프로파일:** `bench.jsonl`에 nsys 출력이 섞여 6개 파싱 오류가 남았고 커널 CSV 요약을 별도로 복구했다. CPU-MoE는 D2H 경계가 여러 번 생겨 단계 분할이 실패했다. mmap의 추가 gap 원인도 미확정이다. 원래 실패, 복구 요약.
- **지원 실패와 후속 해결:** R2의 Edge/Strata/REAP50/b12x 실패, R5의 NVIDIA FP4-Local CSF loader 실패에는 성능값을 붙이지 않는다. R7의 새 SGLang 패치 성공은 별도 source/image/설정의 후속 결과이며 과거 실패를 성공으로 덮지 않는다. [R2](ROUND2-RESULTS.md), [R5](ROUND5-RESULTS.md), [R7](ROUND7-RESULTS.md).
- **미구현 계측:** 모델 DRAM hardware traffic, PCIe/UM fault, 단계별 에너지 적분은 검토한 collector에 없다. 새 collector를 넣으면 먼저 계측 오버헤드와 범위를 검증해야 한다.

다음 실험은 새 조합을 늘리기보다 **최신 선택 설정에서 아직 비교하지 않은 축 하나를 고르고**, 같은 작업·정답 계약·실제 입력 길이·warmup·메모리 정책을 고정한 새 서버 반복으로 시작하는 편이 낫다. 장문 KV, draft Q4/Q8, prefix cache, 전력·clock 및 phase 계측은 서로 다른 질문이므로 한 실행에서 동시에 바꾸지 않는다.

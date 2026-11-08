# Round7 설정과 재현 기록

2026-11-09 KST. **`sglang-fp4local-off-agent`와 Nemo off의 새 서버3회 screen 대조를 완료했다.** SGLang은 CUTLASS 초기 scale allocation 지연 패치, fraction0.94, `expandable_segments:False`, prefill graph disabled·decode graph full을 사용했다. e2e 중앙값21.94tok/s이며 Nemo off18.51tok/s보다18.50% 높았다. 구성 전체의 비교다. SGLang 로컬 코딩3과제도 통과했지만 반복 출력 불일치와 미해결 QSA prefill 정적 검사 경고 때문에 **연구용 구성**으로 분류한다. [실행 결과와 해석 범위](ROUND7-RESULTS.md)

## 고정한 모델·이미지·패치

| 대상 | 식별자 |
|---|---|
| 모델 | `nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6887e18c089fdea8509a33e63429a3300` |
| SGLang 소스 | `797af7170f34dd4cb9e397e0038c52371ef5e050` |
| 기본 image | `sha256:b0c7a9a6bf516e40eef9cbad9ac83fb392e12bf0138870c9ce7ea2bdca6608bf` |
| 초기 세 시도의 파생 image | `sha256:926f850547287dc42334a4f8803ce5a48a98b1f8d9d8f938b0ad30184a8862ff` |
| allocation 패치 추가 image | `sha256:30011d0eb7c9ce905eca2e71f0bdf6b7580ecc041c48ed1184e9876c58472f5b` |
| 통합 패치 SHA256 | `9136bc1dd50d5db78e967318c1aff74dbb56c1c11432c233e7973d3baa914e4b` |
| 실제 flat index SHA256 | `6f58461833ac2d5de7dbebc8836d36463bade563f824961f01acffe5ebf26ab8` |
| 실행 환경 | NVIDIA Thor SM110, PyTorch2.14.1+cu130, CUDA13.0 |

모델은 기존 flat directory를 그대로 사용했다. 원본31개 파일의 SHA를 다시 대조했고, flat directory의21개 shard는 원본과 같은 inode다. 가중치를 새로 양자화하거나 복제하지 않았다. checkpoint 검증 영수증

기본 이미지에 아래 공개 PR을 이식했다. 가져온 시점에 모두 open/unmerged였으며, 다른 GPU의 외부 실행 사례를 Thor 검증으로 대신하지 않았다.

| 공개 PR | 고정 head | 적용 목적 |
|---|---|---|
| [41624](https://github.com/sgl-project/sglang/pull/41624) | `e12b074f742d3fc30ba90b5930a7e5461cbd54d4` | NVFP4 PLE와 layer별 MXFP8 처리 |
| [46128](https://github.com/sgl-project/sglang/pull/46128) | `4e07fb645877a68fbbf425af67c4ab473114ec2e` | checkpoint prefetch 경로 |
| [46153](https://github.com/sgl-project/sglang/pull/46153) | `46da368e4b62c977b7e062795fa39b1fc671c21a` | CSF 복원, 선택적 변환·MTP shard 처리 |

통합 패치는17개 파일,83,966bytes다. 다섯 문맥 충돌은 기존 QSA helper·stream API·`forward_batch`·`_load_pt_file`을 보존하도록 해소했고, CSF 복원을 MXFP8 scale 이름 변환보다 앞에 뒀다. [패치](../runs/round7-20261109-radixark/runtime/sglang-fp4local.patch), revision·파일별 SHA·충돌 해결 기록, [Dockerfile](../runs/round7-20261109-radixark/runtime/Dockerfile), 빌드 결과가 재현에 필요한 자료다. 전체 upstream clone은 결과물의 필수 링크로 사용하지 않는다.

`patch-provenance.json`의 `prepared_not_executed`와 초기 `not_run`은 준비 당시 상태다. 이후 결과는 validation-summary.json과 각 stage의 completion으로 확인한다.

## SGLang에서 선택한 설정과 이유

| 설정 | 실제 값 | 선택 이유·범위 |
|---|---|---|
| PLE backend | `--ple-offload-embedding --ple-offload-backend pinned` | 실제 장치가 `file` backend의 host-page-table 조건을 충족하지 않음 |
| FP8 GEMM | `flashinfer_cutlass` | SM110 production 지원 경로; 작은 MXFP8 GPU 수치 probe 통과 |
| FP4 GEMM / MoE runner | 모두 `flashinfer_cutlass` | Thor에서 선택한 CUTLASS 경로, 작은 GPU 검증 수행 |
| attention / linear attention / mamba | 모두 `triton` | dense GEMM과 별도로 지정한 attention 경로 |
| Mamba SSM dtype | `bfloat16` | 실제 설정 고정 |
| MTP | off | target 로딩을 먼저 확인; MTP W4A16 경로는 별도 검증 필요 |
| context / 동시 요청 | 1024 / 1 | P512/O256/C1 screen 계약 |
| static memory fraction | off0.845 / off-mm0.844 / sequential·deferred0.846 / capacity 이후0.94 | 앞선 값은 wrapper 계산, capacity 이후 별도 wrapper에 명시 |
| KV / radix cache | auto / disabled | 첫 SGLang screen 설정 고정 |
| total tokens / mamba slots | 2048 / 4 | cache 여유를 작게 잡은 시작 구성 |
| chunked prefill | 512 | 고정 입력 길이에 맞춘 시작 구성 |
| CUDA graph max batch | decode1 / prefill512 | C1 screen 구성 |
| seed / stream interval | 20261104 / 1 | 공통 재현·측정 조건 |
| allocator | 초기5회 `expandable_segments:True`, 성공·agent profile `False`; `pinned_max_round_threshold_mb:1024` 유지 | native allocator 경로로 바꾼 뒤 HTTP screen 성공 |

SGLang에는 `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `CUTE_DSL_ARCH=sm_110a`, `TORCH_CUDA_ARCH_LIST=11.0a`를 적용했다. CUDA architecture를 다른 장치로 속이거나 production guard를 수정하지 않았다. 전체 인수는 실제 sequential launch에 남아 있다.

실행 순서와 각 변경은 다음과 같다.

| profile | config | 이전 시도에서 바꾼 항목 |
|---|---|---|
| `sglang-fp4local-off` | [config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off.config.json) | 초기 설정: `--language-model-only`, loader2 threads |
| `sglang-fp4local-off-mm` | [config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-mm.config.json) | 미지원 `--language-model-only`만 제거 |
| `sglang-fp4local-off-sequential` | [config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-sequential.config.json) | `enable_multithread_load:false`로 변경 |
| `sglang-fp4local-off-deferred` | [config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-deferred.config.json) | sequential 설정에서 초기 CUTLASS scale allocation만 늦춘 image 사용 |
| `sglang-fp4local-off-capacity` | [config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-capacity.config.json) | 같은 image에서 `round7_sglang_static_fraction:0.94`, 별도 capacity wrapper |
| `sglang-fp4local-off-native-allocator` | [config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-native-allocator.config.json) | capacity에서 `expandable_segments:False`만 변경; screen 성공 |
| `sglang-fp4local-off-agent` | [config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-agent.config.json) | 성공 profile에서 prefill graph disabled, decode graph full; 추가 평가 중 |

이 profile들은 같은 [screen case](../runs/round7-20261109-radixark/configs/sglang-fp4local-off.screen.json)를 사용한다. `off` case 이름이 같아도 out directory와 manifest의 config SHA로 실제 시도를 구별한다. `--language-model-only`를 제거한 뒤에는 vision 관련 경로가 자동으로 배제됐다고 가정하지 않는다. screen 완료와 응답 품질·코딩 통과는 별도로 판정한다.

추가 패치는 CUTLASS에서 후처리 시 재생성하는 초기 swizzled scale의 선할당을 늦춘다. `modelopt_quant.py`의 두 allocation 조건만 바꿨고, 원래 scale 로딩·후처리·양자화·backend·architecture guard와 고정 wrapper는 유지했다. tensor storage 계산상 약7.03GiB를 초기 할당에서 피할 수 있으나, 실측 peak 감소나 전체 모델 성공을 보장하는 수치는 아니다.

추가 [패치 파일](../runs/round7-20261109-radixark/runtime/memory-repair/sglang-cutlass-deferred-scales.patch)의 SHA256은 `c16bd583dd80811926e99a75547fba5ea189b11f6a5b37a4039ceacf100e589d`다. 수정 전 파일 SHA는 `f929de144a5819e6ffe30a9eb01c89d87f7b44c5883bb690092f60a4d18bc96b`, 수정 후는 `980390cf028ea22e630916d6b528f92ca9a17ba6f35105f74e650dbebb5a329d`다. provenance, [Dockerfile](../runs/round7-20261109-radixark/runtime/memory-repair/Dockerfile), 빌드 결과, 독립 검토를 함께 보존한다. 새 image는 초기 image 위에 이 패치만 추가한 별도 실행물이다.

원래 image에서 RED1 failed/5 passed, 새 image에서 CPU6 passed를 확인했다. 실제 SM110 GPU에서 expert2·hidden2560·intermediate640·token4·top-k2의 CUTLASS 수치 테스트도 통과했다. 처음 실행한 intermediate1024 사례는 별도 추가 검증이며 목표640의 통과 횟수에 합치지 않는다. 변경 guard 구간의 statement·branch coverage는100%, `create_weights` 함수는 statement87.76%·branch80%다. 전체 `modelopt` 모듈 coverage까지80%라고 주장하지 않는다. CPU 검증, 목표 GPU 검증, coverage 범위

네 번째 실제 실행은 전체21개 shard·CSF 복원을 마쳤고 호스트 최저 MemAvailable8.72GiB를 기록했다. 그러나 SGLang의 KV cache 검사에서 static fraction0.846이 부족하다고 종료했다. 로그의0.923 초과 요구는 검사식상 최소치이며 실제 KV pool·CUDA graph까지 검증한 설정이 아니다. 이 문서는 그 값을 임의로 올린 성공 사례를 제시하지 않는다. 최종 state, release 완료

이 새 실패 조건을 확인하기 위해 SGLang에만 static fraction0.94를 명시하는 별도 wrapper로 다섯 번째 시도를 실행했다. SGLang의 reserve 식은 `pre_model_load_memory × (1 - fraction)`이며 전체 물리 RAM의 일정 비율과 다르다.0.94에서는 그 pre-load 기준값의6%를 budget에 남기지만, 실제 남는 호스트 메모리는 측정해야 한다. live guard4GiB·시작 전 여유6GiB·total tokens2048·mamba slots4를 그대로 유지했다. 검토 중 거론된0.95는 실행하지 않았다. [계획 변경](ROUND7-PLAN.md)

0.94 시도는 KV 초기화 뒤 prefill CUDA graph warmup의 `F.linear`에서 `cuMemAddressReserve` 오류로 종료됐다. 호스트 샘플 최저 MemAvailable5.98GiB이므로 물리 RAM 완전 소진으로 단정하지 않는다. 서버 준비·HTTP 응답은 성공하지 않았으며0.94도 운영 추천값이 아니다. 실제 실패 state, release 완료

다음 시도는 같은 fraction0.94·image에서 `expandable_segments:False`만 바꿔 warmup2와 측정6을 완료했다. 앞선 작은 GPU probe도 allocator 환경변수 없이 기본 native 경로를 사용했다. allocator 선택 근거, 성공 state, completion

성공한 원래 graph 설정은 최저 MemAvailable4.3766GiB였다. `off-agent`는 `--cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full`로 prefill graph만 없앤다. 세 새 서버에서21.91–22.00tok/s, 호스트 최소 여유6.99–7.03GiB를 관측했다. 최소치 차이를 graph 메모리의 정확한 절약량으로 단정하지 않는다. 이 profile3회와 Nemo off3회 비교를 마쳤으며, 처음 성공한 graph 유지22.10tok/s를 이 profile의 결과로 옮겨 적지 않는다.

## 메모리·실행 제한

Thor에서 pinned PLE도 CPU/GPU가 공유하는 물리 DRAM을 사용한다. FP4-Local 파일95.17GiB에 CSF scale 복원 추정3.34GiB가 더해지며, runtime과 로딩 peak는 별도다. packed PLE 약26.82GiB는 checkpoint 안의 일부이므로 다시 더하지 않는다. config의 `resident_gib:106`은 사전 추정이다.

시작 전 여유6GiB, 실행 중 최소 MemAvailable4GiB, release 허용 차이3GiB·안정 구간20초를 유지했다. `max_runs:1`, startup1800초, request600초, release600초다. 모델 서버는 한 번에 하나만 실행하며, CPU 정책 변경·다운로드·빌드를 측정과 겹치지 않는다. 모델 실행의 공통2시간 예산은 **00:37:51–02:37:51 KST**이고, 각 config의 `max_hours:2`만으로 전체 누적 제한을 대신하지 않는다. 초기 검증은 시작 전에 마쳤으며, 실패 후 추가 allocation 패치의 검증과 재시도는 이미 시작한 같은 예산 안에서 수행한다.

성능 탐색 종료 뒤, Nemo context16384의 긴 준비 시간을 반영해 예정된 coding·Chat32와 release에 한해 최대600초를 추가했다. 원래2시간 기록은 보존하고 별도 검증 한도를02:47:51 KST로 선언했으며 새 tuning·benchmark·download·foreground/App 실행은 제외했다. 실제 마지막 stage 완료 영수증은 **02:36:59.825 KST**, 첫 모델 실행부터7,148.60초여서 원래2시간 한도 안에 끝났고 추가600초는 미사용이다. 검증 예산, 실제 실행 시간

Round7은 [고정 R5 stage](../runs/round5-20261108-independent/harness/stage.py)와 기존 core preflight를 감싼 작은 [stage.py](../runs/round7-20261109-radixark/harness/stage.py)·[launcher.py](../runs/round7-20261109-radixark/harness/launcher.py)를 사용한다. SGLang screen 인수를 연결하고 `memlock=-1`을 Docker image 앞에 넣는다. 모델 store는 읽기 전용이다. 원래 preflight·release 확인을 생략하지 않았다.

| wrapper | SHA256 |
|---|---|
| stage.py | `2dd026b062c8c18527c7211edc978af1373253c1203ac99133d79e62a399dee6` |
| launcher.py | `8b774abd0f79e5e448909f4b06e4b49ff796bbcbbde37bcd509d3fe238b4457b` |
| capacity_stage.py | `1412e0c25afb738a4a91954ab48c38f10f57e4adc05f147b8457df3b0e1ec706` |
| eval_capacity_stage.py | `f0ed30274c501c9de0433b97afa6081ff9f7579d5ed8a8d15eda6c4d6b07902f` |
| serve.py | `1c6b6314aa6fa0a1bf18680d70cdd2ec05f8565a8dc3d97f661199c8bd15637e` |

다섯 번째 전용 [capacity_stage.py](../runs/round7-20261109-radixark/harness/capacity_stage.py)는 위 원래 stage·launcher·core를 변경하지 않는다. 고정 image30011d, screen, MTP off만 허용하고 finite fraction0.85–0.95와 기존 메모리·cache 제한을 검사한다. 실제 launch 메타데이터와 argv가 같은 fraction을 기록한다. 새40개와 기존114개를 합한154개 CPU/mock 테스트를 통과했고, 새 source coverage는98.36%다. 검증 영수증, 독립 검토

수치 테스트와 별도로 패치 소스 검토, wrapper 검토를 남겼다. 적용한 upstream index helper 자체에는 경로 이탈 검증이 없으므로 범용 loader의 안전성을 승인한 것은 아니다. 이번 실행은 고정·검증된 checkpoint에 한정하고 core의 `checkpoint_files`·`index_shard_names`·`checkpoint_shard`가 절대 경로·`..`·허용 범위 밖 symlink를 거부한 뒤 읽기 전용으로 연다. SHA는 파일 식별값이며 실행에 대한 암호학적 서명은 아니다.

모든 GPU 작업이 끝난 뒤 최종 하네스236개를 통과했다. 신규5개 source의 문장·분기 합산 coverage는96.75%(문장277/283, 분기80/86)다. 앞선114·154·204 및 서비스32개 검증은 이 최종 집합의 단계별 기록이므로 다시 합치지 않는다. 최종 CPU 검증

## 재현 명령

다음은 이 호스트에 이미 있는 고정 image·Nix Python·model store를 사용하는 명령이다. 다른 호스트는 경로를 별도 config 사본에 맞추고, 원본 결과를 덮어쓰지 않는다. 위 표에서 실패한 profile와 성공한 `off-agent`를 구별해 선택한다. 성공한 profile도 반복 출력 차이와 kernel 경고 때문에 현재는 연구 재현용으로 한정한다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
R7_PYTHON=/nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python
R7_BASE=runs/round7-20261109-radixark
R7_OUTPUT_ROOT=$(mktemp -d "$PWD/runs/round7-manual.XXXXXX")
```

패치 이미지 재빌드는 기록한 기본 image가 로컬에 있을 때 다음과 같다. 빌드와 측정은 겹치지 않는다.

```bash
docker build --pull=false --network none \
  -t thorbench-sglang:797af717-fp4local-r7 \
  -f "$R7_BASE/runtime/Dockerfile" "$R7_BASE/runtime"
```

네 번째 시도의 추가 allocation 패치는 위 이미지가 준비된 뒤 별도로 빌드한다.

```bash
docker build --pull=false --network none \
  -t thorbench/sglang:round7-fp4local-cutlass-deferred \
  "$R7_BASE/runtime/memory-repair"
```

sequential 시도의 screen 재현:

```bash
PYTHONPATH="$PWD" "$R7_PYTHON" "$R7_BASE/harness/stage.py" \
  --config "$R7_BASE/configs/sglang-fp4local-off-sequential.config.json" \
  --cases "$R7_BASE/configs/sglang-fp4local-off.screen.json" \
  --mode screen --repeats 1 --port 18080 \
  --out "$R7_OUTPUT_ROOT/sglang-fp4local-off-sequential-screen-r1"
```

네 번째 시도는 위 명령의 config를 `sglang-fp4local-off-deferred.config.json`, out을 새 `sglang-fp4local-off-deferred-screen-r1`로 바꾼다. case와 나머지 인수는 같다. 실제로 실행한 launch

다섯 번째 이후 시도는 capacity 전용 wrapper를 사용한다. 원래 `stage.py`에 capacity config만 넘기는 방법으로 대신하지 않는다.

```bash
PYTHONPATH="$PWD" "$R7_PYTHON" "$R7_BASE/harness/capacity_stage.py" \
  --config "$R7_BASE/configs/sglang-fp4local-off-capacity.config.json" \
  --cases "$R7_BASE/configs/sglang-fp4local-off.screen.json" \
  --mode screen --repeats 1 --port 18080 \
  --out "$R7_OUTPUT_ROOT/sglang-fp4local-off-capacity-screen-r1"
```

실제 capacity launch는 fraction0.94를 기록한다.

성공한 native allocator profile은 위 명령에서 config/out을 `sglang-fp4local-off-native-allocator`에 맞춘다. 코딩용 여유를 확인 중인 agent profile의 screen 명령은 다음과 같다.

```bash
PYTHONPATH="$PWD" "$R7_PYTHON" "$R7_BASE/harness/capacity_stage.py" \
  --config "$R7_BASE/configs/sglang-fp4local-off-agent.config.json" \
  --cases "$R7_BASE/configs/sglang-fp4local-off.screen.json" \
  --mode screen --repeats 1 --port 18080 \
  --out "$R7_OUTPUT_ROOT/sglang-fp4local-off-agent-screen-r1"
```

추가 반복은 다른 구성과 교대하고 매번 새 out을 사용한다. `max_runs:1`이므로 한 stage에 `--repeats3`만 넘기는 방식으로 새 서버3회를 대신하지 않는다.

앞선 서버 종료와 release를 확인한 뒤에만 다음 서버를 시작한다. output의 `manifest.json`, `state`, `attempts/*/launch.json`, `server.log`, `memory.jsonl`, `completion.json`을 함께 확인한다. 프로세스 종료 코드 하나만으로 추론 완료나 품질 통과를 판정하지 않는다.

## NemoClaw off·MTP4 대조군

[config](../runs/round7-20261109-radixark/configs/nemoclaw-fp8hybrid-mtp4.config.json)와 [case](../runs/round7-20261109-radixark/configs/nemoclaw-fp8hybrid-mtp4.screen.json)는 이전에 실행한 FP8 hybrid/MTP4 경로를 새 서버로 확인한다. image는 `sha256:582de206cd5f6cde5d47f6922285c8784c3ba6c154561a1d57a24db786b00498`, 모델은 `RadixArk/Qwen3.8-Flash-Next-NVFP4@7b719225242aacd3dbd3f9407468c2ee9a9d2594`에서 만든 기존 FP8 hybrid다.

실제 설정은 MoE `flashinfer_cutlass`, MTP4, CUDA graph sizes `[1,2,4,5,8]`, PIECEWISE graph, GDN decode CUDA, QSA deterministic top-k, 코드용 draft vocab47,149, PLE mmap·prefetch다. `VLLM_FP8_HYBRID=1`, `VLLM_USE_DEEP_GEMM=0`이다. `VLLM_DISABLED_KERNELS`는 두 일반 ScaledMM kernel만 제외하며 block-FP8 CUTLASS까지 모두 끈다는 뜻이 아니다. 정확한 환경·분할 연산 목록은 launch.json을 따른다.

```bash
PYTHONPATH="$PWD" "$R7_PYTHON" "$R7_BASE/harness/stage.py" \
  --config "$R7_BASE/configs/nemoclaw-fp8hybrid-mtp4.config.json" \
  --cases "$R7_BASE/configs/nemoclaw-fp8hybrid-mtp4.screen.json" \
  --mode screen --repeats 1 --port 18080 \
  --out "$R7_OUTPUT_ROOT/nemoclaw-fp8hybrid-mtp4-screen-r1"
```

이 대조는 원래 CPU 정책으로 실행한다. 과거 CPU 최저 주파수를2601MHz로 올린 결과와 동일 조건으로 취급하지 않는다. MTP4는 fresh screen 한 번이므로 반복 재시작의 변동 범위나 품질 보존을 확인하기에 부족하다.

Nemo의 prefix cache on·mmap PLE와 SGLang의 radix cache off·pinned PLE는 다르며 backend 선택도 다르다. 양자화만 다른 엔진 대조가 아니라 이 설정 전체를 비교한다. stock RadixAttention cache의 효과를 따로 검증한 결과가 아니다. SGLang agent r1 startup 중 CPU/mock 검증이01:40:21까지 일부 겹쳤지만 서버 ready 이후 warmup·측정과는 겹치지 않았다. startup 수치를 통제된 cold loading 비교로 사용하지 않는다. 실행 겹침 기록

SGLang은 이 패치 image의 packed FP4-Local target-only·MTP0에 범위를 한정했다. SGLang MTP/EAGLE·prefix cache의 성능을 확인하지 않았으며, 여기의 profile을 SGLang에서 가능한 최대 속도라고 부르지 않는다.

이번 실제 screen은6개 측정 요청을 완료하고 서버를 해제했다. e2e 중앙값36.58tok/s, TTFT p50 558.91ms이며 prefill/decode의 서버 지표는 미수집이다. 완료 기록

SGLang off의 대조를 위해 같은 Nemo 구성에서 MTP만 끈 [off case](../runs/round7-20261109-radixark/configs/nemoclaw-fp8hybrid-off.screen.json)도 실행했다. [config](../runs/round7-20261109-radixark/configs/nemoclaw-fp8hybrid-mtp4.config.json)는 공유하며 off case의 `mtp: 0`이 초안을 끈다. 위 Nemo 명령의 `--config`는 그대로 두고 `--cases`를 `nemoclaw-fp8hybrid-off.screen.json`, `--out`을 새 off 실행 경로로 바꾸면 된다. 새 서버3회의 e2e 중앙값은18.51tok/s, 서버별 TTFT p50의 중앙값은497.96ms다. MTP4 단발값은 off/off 비교에 합치지 않는다. [3회 원문과 집계 기준](ROUND7-RESULTS.md)

Nemo off의 config·case SHA는 세 번 같았다. 다만 기존 wrapper가 시작 당시 가용 메모리를 반영해 실제 `--gpu-memory-utilization`을 r1/r2/r3에서0.846/0.844/0.846으로 계산했다. 동일한 정책의 반복이며 모든 launch 인자를 완전히 고정한 반복은 아니다. KV budget이 조금 달라질 수 있고 성능 영향이 없다고 단정하지 않는다. SGLang의 실제 static fraction은 세 번 모두0.94다.

고정 temperature0·seed에서도 같은6개 입력의 출력 SHA가 세 서버 모두 일치한 슬롯은 SGLang0/6, Nemo off6/6이었다. 이 SGLang 설정의 반복 출력 동일성을 확인하지 못했다. 속도 계측 완료·코딩3과제 통과와 별도 관측이며 TileLang 경고가 그 원인이라고 단정하지 않는다. 같은 출력이나 결정적 동작이 필요한 운영 설정으로 권하지 않는다.

screen은 전체 streamed text의 SHA256과 앞512자 preview를 저장했다. 전체 screen 본문은 보존하지 않았으며 해시는 preview의 해시가 아니다. Chat·coding의 응답은 원문을 보관했다.

## 품질·코딩 평가

Round7 SGLang은 `/v1` screen과 native 도구를 통한 실제 파일 수정·테스트3과제를 완료했다. 코딩 전체102.56초·13요청·1,599생성tokens이며, 서버 시작200.56초는 별도다. context16384에서 호스트 최소 여유6.23GiB를 관측했다. 별도 Chat32와 release도 완료했고 정답 채점 대상12문항은12/12였다. 별도 foreground 서비스와 OpenCode 앱은 실행하지 않았다. 코딩 원문, 품질12 원문, Chat32 완료

실제 코딩 요청 중 QSA prefill 관련 TileLang 정적 데이터레이스 경고2건이 발생했다. 과제3/3 통과가 이 경고의 무해함이나 kernel 전체 정확성을 증명하지는 않는다. 현재 설정은 연구용이며 checker를 끄지 않는다. 첫 긴 요청의 JIT compile 비용은 관측된 코딩 시간에 포함한다. 경고 조사와 확인하지 못한 부분

Chat32와 coding3은 별도 [eval_capacity_stage.py](../runs/round7-20261109-radixark/harness/eval_capacity_stage.py)를 사용한다. context와 token pool을 각각4096/16384로 맞추고 fraction0.94, mamba slots4, prefill graph disabled·decode graph full을 유지한다. Chat reasoning parser는 `qwen3`, coding tool parser는 `qwen3_coder`다. screen의2048token pool로 긴 코딩 대화를 평가하지 않는다. [Chat config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-agent.chat.config.json), [coding config](../runs/round7-20261109-radixark/configs/sglang-fp4local-off-agent.coding.config.json)

Chat32는 고정 품질12문항, 기본 thinking 정책10요청, 명시적 thinking-off10요청이다. 뒤20개는5범주를 같은 서버에서 두 번씩 실행하는 관찰이며,32개 전체를 정답 채점했다고 표현하지 않는다. 기본·off 사이 출력 길이와 종료 상태가 다를 수 있어 tok/s 비율을 동일 작업의 가속률로 해석하지 않는다. 품질의 정적 코드 문항도 실제 파일 수정·테스트3과제와 다르다.

실제 기본10은 thinking 옵션을 생략했고 본문6·reasoning-only4·length4였다. 명시적 off10은 본문10·reasoning0이지만 LongCode 한 건이 length 종료했다. 두 정책의 요청에 seed를 추가하지 않았다. 전체 Chat의 최대 prompt/total은90/2,127tokens로 context4096을 가득 채운 검증도 아니다. 정책별 원문과 감사

```bash
PYTHONPATH="$PWD" "$R7_PYTHON" "$R7_BASE/harness/eval_capacity_stage.py" \
  --config "$R7_BASE/configs/sglang-fp4local-off-agent.chat.config.json" \
  --cases "$R7_BASE/configs/sglang-fp4local-off-agent.chat.json" \
  --mode chat --repeats 1 --port 18080 \
  --out "$R7_OUTPUT_ROOT/sglang-fp4local-off-agent-chat-r1"
```

```bash
PYTHONPATH="$PWD" "$R7_PYTHON" "$R7_BASE/harness/eval_capacity_stage.py" \
  --config "$R7_BASE/configs/sglang-fp4local-off-agent.coding.config.json" \
  --cases "$R7_BASE/configs/sglang-fp4local-off-agent.coding.json" \
  --mode coding --repeats 1 --port 18080 \
  --coding-sandbox-image sha256:df9f8524fe22ebab73129d3f29314933cdbd25595dacadb5b61eb58ad2e4a6a3 \
  --out "$R7_OUTPUT_ROOT/sglang-fp4local-off-agent-coding-r1"
```

새 평가 wrapper50개와 기존154개, 총204개 CPU/mock 테스트가 통과했고 새 source coverage는96.88%다. 고정 R5 채점·도구 실행 루프와 core를 바꾸지 않았다. 이 검증은 실제 모델의 Chat32 또는 코딩3 통과 점수가 아니다. 검증 기록, source 검토

Nemo off도 [coding case](../runs/round7-20261109-radixark/configs/nemoclaw-fp8hybrid-off.coding.json)로3과제를 모두 통과했다.98.34초·12요청·1,565생성tokens이며 서버 준비372.85초는 별도다. SGLang의 고정 길이 e2e 우위가 이 과제의 완료시간 우위로 이어지지는 않았다. Nemo off coding state

두 구성의 context 설정은16384지만 실제 요청 최대 prompt/total은 SGLang1,701/1,935tokens, Nemo1,692/1,926tokens였다.16K를 채운 입력의 성능·정확성·메모리 여유를 검증한 것은 아니다. 아래 서비스 예시의 context16384도 설정 한도이며 그 길이의 실제 사용을 보증하는 값은 아니다. 실제 요청 길이 감사

## 코딩 앱용 foreground 서비스

다음 명령은 준비한 서비스 helper의 재현 안내다. helper CPU/mock32개·coverage95.92%를 통과했지만 **이 helper를 띄운 별도 foreground smoke와 OpenCode 앱 실행은 미실행**이다. native API의 코딩·Chat 평가는 각 설정으로 벤치 lifecycle에서 완료했으며, 별도 서비스 helper와 앱 검증은 그 범위에 포함하지 않는다. 서비스 검증

```bash
PYTHONPATH="$PWD" "$R7_PYTHON" "$R7_BASE/harness/serve.py" \
  --config "$R7_BASE/configs/sglang-fp4local-off-agent.coding.config.json" \
  --cases "$R7_BASE/configs/sglang-fp4local-off-agent.coding.json" \
  --port 18080 --out "$R7_OUTPUT_ROOT/sglang-fp4local-off-agent-service"
```

이 터미널에서 준비 완료를 확인한 뒤 클라이언트를 연결한다. 다른 벤치와 동시에 실행하지 않는다. context/pool16384·C1이며, 종료 시 Ctrl+C를 누른 뒤 release 기록을 확인한다.

| 클라이언트 항목 | 값 |
|---|---|
| OpenAI 호환 base URL | `http://127.0.0.1:18080/v1` |
| model | `qwen` |
| context / output | 16384 / 2048 |
| 로컬 예시 API key | `local-only` — 외부 서비스의 실제 키가 아닌 더미 값 |
| OpenCode provider/model | `thor-local/qwen` |
| 도구 응답 | 실제 API `tool_calls`를 사용하는 클라이언트·파서 |

OpenCode의 [Round7 provider 예시](../runs/round7-20261109-radixark/opencode-coding-project-example/opencode.json)와 사용 범위는 일회용 `task.py` 과제와 고정 테스트 명령만 허용한다. 자신의 프로젝트에 적용할 때는 작업 디렉터리와 허용 파일 범위를 맞춘다. `/v1/models`, 일반 응답, 실제 `tool_calls`, 파일 수정·테스트는 각각 별도의 확인 단계다. 이 예시 파일을 준비한 것이 OpenCode 앱 실행 성공을 뜻하지는 않는다.

기존 코딩 연결 방법은 [Round6 설정](ROUND6-SETTINGS.md)과 고정 코딩 평가기·연동 안내에 보존돼 있다. 그 문서의 모델 alias, 실제 `tool_calls`, 격리된 파일 수정·테스트 루프를 참고할 수 있지만 과거 앱 실행을 Round7 OpenCode 성공으로 옮겨 적지 않는다.

## 종료 상태

모델 서버 기동16회(준비 실패5회 포함), 측정105요청(screen48·coding25·Chat32)을 기록했다. warmup·smoke·작은 GPU probe와 CPU 테스트는 별도다. 모든 모델·coding·임시 조사 컨테이너를 정리했고 CPU·GPU·메모리 정책을 확인했다. 원래 `agent-app`만 남았으며 종료 시 디스크 여유는51.11GB(47.60GiB)다. 최종 환경, 독립 실행 목록

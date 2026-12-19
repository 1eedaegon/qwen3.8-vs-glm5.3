# 동일 Qwen FP4-Local 기준 Thor 성능 재측정

2026-11-17. **동일 체크포인트의 세 번 재기동, 128K 이력, CPU 최소 클럭 비교를 완료하고 기존 서비스를 복원했다.** HumanEval 등 정확도 평가와 비전 성능 시험은 이번 단계에서 제외한다. [측정 계약과 예산](THOR-ALIGNED-BENCHMARK-PLAN.md).

## 비교 기준

- 공통 본체: `nvidia/Qwen3.8-Flash-Next-FP4-Local`, revision `b9ce18a6887e18c089fdea8509a33e63429a3300`. 약95.24GiB. 동일 tensor 파일을 링크하며 체크포인트 파일을 다시 양자화하거나 교체하지 않는다.
- 상대 기준: [NemoClaw-Thor의 고정 커밋 문서](https://github.com/pastoriomarco/NemoClaw-Thor/blob/a3b90206d48b566d868dc7d36a2d2cf95d038e5c/serving/docs/QWEN38-FLASH-NEXT-FP4-LOCAL-THOR.md), R8b + C3 + C2. N3는 다른 NVFP4 체크포인트여서 이번 동일 본체 비교에서 제외한다.
- 우리 기존 경로: SGLang FP4-Local target-only, pinned PLE, CUTLASS, prefill graph off / decode graph on. 새로운 vLLM 기준선은 R8b target-only → MTP3 → MTP4 순으로 비교한다.
- 양쪽 `language_model_only=true`. vLLM은 CLI에도 명시하고 SGLang은 config로 visual 모듈 생성·적재를 제외한다. 실제 시작 로그까지 확인해야 실행 성공으로 확정한다.
- 공통 짧은 비교: context16K, slots4. vLLM KV pool8GiB 고정, SGLang max-total-tokens16K. 같은 토큰 조건을 제공하되 엔진별 캐시 구조·할당량은 같다고 주장하지 않는다.
- vLLM의 `--gpu-memory-utilization 0.75`는 전체 프로세스 메모리 상한이 아니다. 이번에는 `--kv-cache-memory-bytes`의 명시적 풀 크기를 사용하며, 실제 호스트 여유는 별도8GiB 가드로 감시한다.
- 기존 SGLang 설정의 radix cache off와 공개 R8b의 prefix cache on을 유지한다. 이는 레시피 전체 비교이며 순수 엔진만의 효과가 아니다. 첫 요청과 반복 요청을 구분하고 서버 cache token을 함께 기록한다.
- R8b는 공개 C2 경로에 따라 Hyperconnection 행렬을 런타임에서 FP8/MXFP8로 변환한다. 실제 로그의194행렬·BF16 1.279GB→0.661GB 전환을 확인했다. MTP 사용 시 초안 계층·head FP8도 적용된다. 따라서 같은 **입력 체크포인트**를 비교하지만 실행 중 모든 행렬의 정밀도까지 같다는 뜻은 아니다. 이번 결과로 품질 동등성을 주장하지 않는다.

공개 R8b는 context256K(262,144 tokens), single 슬롯1 또는 multi 슬롯6/KV29.6GB 설정이다. 여기서는 OOM 이력이 있는 호스트의8GiB 가드를 유지하기 위해 용량을 제한한다. 따라서 **같은 모델·같은 지표의 재측정**이며, 공개 실행 조건을 바이트 단위로 그대로 재현했다는 뜻은 아니다. tool parser는 성능 프롬프트에 쓰이지 않아 추가하지 않는다.

원본 체크포인트의 `visual` tensor499개는 모두15번 shard에 있고 저장된 tensor 데이터는326,652,352바이트(약0.304GiB)다. index와 safetensors header에서 확인한 **저장 크기**이며 실행 시 비전 메모리·workspace·이미지 토큰 비용은 아니다. 과거 SGLang 실행 로그의 `language_model_only=False`도 확인했으나, 이번에는 비전 on/off 성능 대조를 하지 않았으므로 비전 제외 자체의 가속 효과는 정량화하지 않는다.

호스트는 Jetson AGX Thor SM110, 통합 RAM122.824GiB, swap0, Jetson Linux R38.2.2, NVIDIA driver580.00이다. 주요 비교는120W mode1, CPU `schedutil`972–2601MHz의 기존 정책을 유지한다. CPU·GPU 메모리를 독립 용량으로 더하지 않는다. 실행마다 호스트 상태와1초 주기 가용 메모리·tegrastats를 보존한다.

| 공개 보고값 | N3 + C1 + C2 | R8b + C3 + C2 | 해석 |
|---|---:|---:|---|
| sgbench C1 | 58.9 tok/s | 64.5 tok/s | 공개 프롬프트의 전체 요청 처리량 |
| sgbench C2 | 81.0 tok/s | 83.7 tok/s | 2요청 합산 처리량 |
| sgbench C4 | 116.2 tok/s | 125.8 tok/s | 4요청 합산 처리량 |
| decode step | 별도 원문 참조 | 46.2ms | MTP3의 검증 step, 출력 토큰 하나의 지연이 아님 |

## 우리가 유지하거나 추가 적용하는 부분

| 기존 탐색·구현 | 이번 적용 | 우위 판단의 한계 |
|---|---|---|
| 독립 서버3회, 출력 해시·실패 원문 보존 | 주요 설정을 재시작3회 비교 | 재현성을 더 엄격하게 확인하는 절차이며 커널 속도 우위가 아님 |
| live 메모리 가드, 소유 컨테이너 종료, 드라이버 메모리 회수·정책 복원 검사 | 가드8GiB, 반환 실패 시 다음 적재 중단 | 운영 보호 장치이며 공개 최대 처리량과 용량 조건이 다름 |
| MTP 단계·CPU 최소 클럭 탐색 | MTP3 대 MTP4를 같은 R8b에서 한 요인 비교. CPU 클럭은 시간·자원 예산 내 후속 후보 | 과거 FP8 hybrid 결과를 현재 FP4 성능으로 대입하지 않음 |
| IQ3 DFlash 및 긴 prefix 재사용 실험 | 스트리밍·캐시 계측을 재사용 | DFlash는 이번 NVFP4 엔진에 검증되지 않아 속도 개선으로 주장하지 않음 |
| 첫 생성/본문 구분, 출력 잘림·추론 전용 응답 기록 | public sgbench와 별도 latency probe 제공 | 토큰 속도와 답변 완성도를 혼동하지 않기 위한 계측 |

현재 증거만으로 **우리 레시피가 상대보다 빠르다**고 결론 낼 수 없다. 상대의 Thor 커널 최적화를 가져오면서, 우리의 반복 검증·보호 절차를 유지하고 기존 튜닝 가설을 같은 본체에서 다시 확인한다.

## 실행 및 원문

코드: `thorbench/aligned_bench.py`(공개 처리량·스트림), `aligned_suite.py`(고정 길이·이력), `aligned_profiles.py`(고정 엔진·패치), `aligned_runtime.py`(보호·회수), `aligned_campaign.py`(순차 실행·채팅 복원).

R8b 실행은 vLLM0.33의 고정 이미지 `vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e`와 공개 커밋의 패치를 사용한다. 로더는 [vLLM PR64312](https://github.com/vllm-project/vllm/pull/64312)·[PR64869](https://github.com/vllm-project/vllm/pull/64869)의 고정 head를 반영했다. 개별 파일 SHA와 head는 `preparation/overlay-manifest.json`에 남긴다. target MoE의 실제 선택은 `FLASHINFER_CUTEDSL` 로그로 확인하며, draft 쪽 Marlin 경고를 target 전체가 FP4 가속을 사용하지 않는다는 뜻으로 읽지 않는다.

| R8b 핵심 항목 | 이번 실행값 |
|---|---|
| PLE | 디스크 경로·prefetch·0.5GiB CLOCK slot cache |
| Target experts | Thor SM110용 CuTe DSL NVFP4 MoE |
| Side / Hyperconnection | 배포된 MXFP8 + C3 tactic256:8 / C2 런타임 FP8 |
| MTP | off,3,4 비교; draft dense/head FP8·축소 vocabulary·screened head |
| 실행 | target PIECEWISE / draft FULL graphs, async scheduling, autotune off |
| 캐시 | KV·Mamba BF16, prefix cache on, max batched tokens8192 |

```sh
python -m thorbench.aligned_campaign \
  --out runs/thor-aligned-20261117/measurements \
  --variants sglang-off r8b-off r8b-mtp3 r8b-mtp4
```

실행에는 preparation의 검증된 가중치·읽기 전용 패치와 Docker 이미지가 필요하다. 이 명령은 기존 Qwen 채팅을 잠시 멈추고 종료 시 이전 서비스 시작을 요청한다. 상세 런타임 고정값·다운로드·패치 출처는 `runs/thor-aligned-20261117/preparation/`에 보존한다. `runs/`는 로컬 실행 증거이며 Git에 자동 포함되지 않는다.

public sgbench의 원문 SHA·출력 상한·반복2회·동시성은 기록한다. HTTP 타이밍은 Python의 고정밀 측정이므로 shell/curl의 반올림 시간과 미세 차이가 있다. P512/O256은 warmup2+측정6, 합성 토큰 입력이며 자연 대화의 기대 속도로 일반화하지 않는다. stream chunk 간격은 개별 토큰 간격이 아니다. prefix를 반복했다고 캐시 적중으로 간주하지 않으며, 서버의 cache token 보고가 없으면 미상으로 남긴다.

고정 revision의 공식 `chat_template.jinja`는 thinking을 끄지 않았을 때 `reasoning_effort` 기본값을 `xhigh`로 설정한다. 지원값은 `xhigh`, `medium`, `low`다. 기본 정책과 `enable_thinking=false` 결과를 합산하지 않으며, 추론만 생성하다 출력 상한에 걸린 요청을 완료 답변으로 세지 않는다.

## 주요 측정 결과 — 독립 기동 3회 완료

vLLM 세 설정을 각각 세 번 새로 띄워 총 9회 정상 종료했다. 공개 sgbench 요청은 총 540개다. 아래 중앙값은 각 기동에서 계산한 토큰 합/시간 합의 중앙값이며, 범위는 세 기동의 최솟값–최댓값이다. P512/O256은 기동마다 워밍업 2개를 제외한 6개 요청이다.

| 레시피 | P512/O256 중앙값 | 기동별 범위 | 첫 생성 TTFT 중앙값 | 공개 C1 기본 | 공개 C1 thinking-off |
|---|---:|---:|---:|---:|---:|
| r8b-off | 30.15 | 27.60–30.51 | 0.434초 | 31.06 | 31.31 |
| r8b-mtp3 | 60.22 | 59.84–61.01 | 0.445초 | 63.93 | 73.00 |
| r8b-mtp4 | 61.51 | 60.75–65.70 | 0.476초 | 59.11 | 78.44 |

속도 단위는 tok/s다. TTFT는 고정 길이 시험의 값이다. 각 설정에서 고정 입력 6개 모두 세 기동 간 출력 SHA가 일치했다. 서로 다른 설정의 출력 동일성이나 의미 정확도를 검증했다는 뜻은 아니다.

- MTP3의 고정 길이는 off 대비 약 2.00배다. 처음 한 번만 비교한 2.21배를 최종 효과로 사용하지 않는다.
- MTP4의 고정 길이는 MTP3보다 2.1% 높지만 기동별 변동이 커서 뚜렷한 우위로 단정하지 않는다.
- 기본 C1 중앙값은 MTP3가 MTP4보다 8.2% 높다. thinking-off C1은 MTP4가 MTP3보다 7.5% 높다. 출력 정책에 따라 선택이 달라진다.
- 기본 C1의 기동별 범위는 off 31.01–31.06, MTP3 63.60–64.14, MTP4 58.98–59.46이다.

### 공개 수치와 같은 수준인가

| 기본 정책 처리량 | 공개 R8b MTP3 | 우리 R8b MTP3 | 차이 |
|---|---:|---:|---:|
| C1 | 64.5 | 63.93 | −0.9% |
| C2 합산 | 83.7 | 84.48 | +0.9% |
| C4 합산 | 125.8 | 129.69 | +3.1% |

**공개 처리량과 같은 수준을 재현했다.** C1은 세 기동 중앙값, C2·C4는 첫 기동의 두 라운드 결과다. 용량·타이밍 구현 차이와 출력 변동이 있으므로 몇 퍼센트 차이를 상대 대비 우위로 확정하지 않는다.

| 첫 기동, 각 2라운드 | C2 기본 | C2 thinking-off | C4 기본 | C4 thinking-off |
|---|---:|---:|---:|---:|
| r8b-off | 46.70 | 49.17 | 68.86 | 74.42 |
| r8b-mtp3 | 84.48 | 98.46 | 129.69 | 137.68 |
| r8b-mtp4 | 92.34 | 105.22 | 128.38 | 141.04 |

thinking-off 수치를 공개 기본 정책과 직접 비교하지 않는다. MTP4는 C2 기본에서 이득이 있었지만 C4 기본에서는 MTP3와 비슷했다. C2·C4의 기동 간 재현성은 이번에 측정하지 않았다.

기본 C1 구간 안에 완전히 들어오는 pure-decode 200-step 로그 창의 GPU step 중앙값은 MTP3 48.48ms(46.34–49.19), MTP4 53.62ms(51.88–56.43)였다. prefill이 섞인 창과 다른 시험에 걸친 창은 제외했다. 공개 46.2ms와 같은 종류의 검증 step 지표이며 출력 토큰 하나의 지연이 아니다. MTP4는 step 비용이 더 커서 추가 초안 수락의 이득이 이를 상쇄하는지에 따라 결과가 달라진다는 해석이다.

### 첫 생성과 완료 답변은 다르다

첫 C1 streaming probe에서 MTP3는 기본 정책의 첫 생성이 0.354초였지만 256토큰 제한까지 본문이 없었다. thinking-off는 첫 생성·본문 모두 0.278초였다.

공개 기본 C1은 각 설정의 30요청 중 18개가 `stop`+본문으로 끝났고, 12개는 추론 중 상한에 걸렸다. thinking-off는 off 30/30, MTP3·MTP4 각각 24/30이 `stop`+본문이었다. 이는 의미 정확도가 아니라 종료 상태다. 추론 토큰과 `length` 응답도 생성 처리량에는 포함되므로, 빠른 tok/s가 완성된 답변을 보장하지 않는다.

### 메모리·기동·실패

| 레시피 | 기동 준비 중앙값 | 전 구간 최소 MemAvailable | 새 OOM counter | 종료·메모리 반환 |
|---|---:|---:|---:|---|
| r8b-off | 263.7초 | 22.55GiB | 0 | 3/3 확인 |
| r8b-mtp3 | 333.9초 | 20.25GiB | 0 | 3/3 확인 |
| r8b-mtp4 | 335.7초 | 18.44GiB | 0 | 3/3 확인 |

MemAvailable은 모델 가중치 크기가 아니라 로딩·워밍업·측정 중 호스트 여유의 최솟값이다. R8b loader는 off 71.3GiB, MTP3 약73.11GiB, MTP4 약73.12GiB를 보고했다. 종료 후 소유 컨테이너만 정리하고 메모리·GPU 전원 정책 복원을 확인했다. 원래 유휴 ComfyUI는 캐시 해제 후에도 RSS 약5.619GiB를 유지해, 큐와 복원 경로를 확인한 뒤 비교 동안 임시 종료했다.

SGLang은 다음 두 시도를 속도 순위에서 제외했다.

1. ComfyUI 프로세스가 있던 첫 적재: MemAvailable 7.51GiB에서 8GiB 가드 종료. OOM으로 기록하지 않는다. Docker의 소문자 `error: no such object`를 정리 실패로 오인한 계측 버그를 수정하고 회귀 테스트·별도 반환 확인서를 남겼다. 원래 실패 기록은 보존했다.
2. ComfyUI를 끈 공통 조건: visual weight 499개 제외까지 확인했으나 커널 튜닝에서 8GiB 가드 종료. 종료·반환은 정상이며 처리량 미측정이다. SGLang의 weight-load 사용량 보고는 100.17GB였지만 vLLM과 집계 정의가 같다고 단정하지 않는다.

과거 SGLang은 max-total-tokens4096, decode graph 최대 batch1, live 가드4GiB였다. 이번 16K·4슬롯·8GiB 여유 조건의 실패를 모든 SGLang 구성의 실행 불능으로 확대하지 않는다. 가드를 낮춘 추가 시도는 하지 않았다.

주요 측정 원문: `runs/thor-aligned-20261117/measurements-isolated/`. 첫 실패는 `measurements/`, 집계는 `primary-summary.json` 및 읽기 전용 `summarize.py`에 보존한다. 고정 길이 off 두 번째 실행 초입에 3.65초의 CPU 전용 테스트가 겹쳤다는 배경 활동도 preparation 기록에 남겼으며 그 실행을 임의로 제외하지 않았다. 이후 추론 중에는 테스트를 겹치지 않았다. 호스트 CPU 주파수를 고정한 시험이 아니므로 짧은 요청의 변동을 새 최적화 효과로 해석하지 않는다.

## 긴 이력 — 128K까지 완료

고정 길이 중앙값이 가장 높았던 MTP4를 별도로 기동했다. context256K(262144), KV 풀8GiB, slots4 설정이며 요청은 C1로 순차 처리했다. 2K·8K·32K·128K 각각 새 prefix → 동일 prefix 반복 → 이력+새2K를 측정했고, 12요청 모두 출력128토큰·유효 응답을 확인했다. 실제 최대 입력은133,120토큰이며 256K 전체 길이 요청을 시험한 것은 아니다.

| 이력 | 새 prefix 첫 생성 | 동일 prefix 첫 생성 | 이력+새2K 첫 생성 | 재사용된 cache tokens |
|---|---:|---:|---:|---:|
| 2K | 1.515초 | 0.373초 | 1.504초 | 1,696 |
| 8K | 3.878초 | 0.448초 | 1.474초 | 7,632 |
| 32K | 12.302초 | 0.447초 | 1.726초 | 32,224 |
| 128K | 43.224초 | 0.559초 | 1.411초 | 130,592 |

최소 MemAvailable은19.40GiB였고, 보호 종료 없이 메모리 반환까지 확인했다. 128K 세 경우의 스트림 기반 decode 추정치는64.64/70.65/82.87tok/s였다. 이는 합성 입력과 chunk 시각을 사용한 별도 탐색 지표이며 공개 llama-benchy의 동일 입력 재현이나 GPU kernel decode 수치가 아니다. 새 prefix는 KV 미적중을 뜻하며 모델이 새로 로딩된 첫 요청을 뜻하지 않는다. 최초 입력 형태의 JIT 비용도 TTFT에 포함될 수 있다.

### 캐시 용량 표시에서 확인한 반례

동일한8GiB 풀인데 MTP4의 엔진 보고 용량은 context16K에서133,984토큰, context256K에서287,967토큰이었다. **실제 캐시 메모리가 두 배로 늘어난 것이 아니다.** 고정 이미지의 `vllm/v1/core/kv_cache_utils.py`는 캐시 그룹별 요청당 최대 메모리로 동시성을 구하고, `floor(max_concurrency × max_model_len)`으로 토큰 용량을 환산한다. 따라서 짧은 context의 표시값을 길이에 무관한 물리 슬롯 수로 외삽하면 안 된다.

초기에 준비했던 context144K/KV10GiB 대안은 이 관측으로 불필요해져 실행하지 않고 제거했다. source SHA·계산식·실제 로그 값은 `preparation/kv-capacity-evidence.json`에 보존했다. 고정 KV 풀 외에 가중치·Mamba 상태·workspace·그래프·PLE 캐시·호스트 프로세스도 여유 메모리에 영향을 주므로 풀 크기만으로 동시 영상 생성 가능 여부를 판단하지 않는다.

## CPU 최소 클럭 — 작은 효과, 원래 정책 복원

공개 MTP3 기준선에 우리 기존 가설을 적용했다. 한 서버에서 priming → 기본972MHz → 최소2601MHz → 원래972MHz 복원 순의 A/B/A이며, 각 단계는 워밍업2+측정6이다. 입력·seed는 동일하고 단계마다 별도 cache_salt를 사용했다. 모든 요청의 cached tokens=0, 측정 입력6개 모두 세 단계 간 출력 SHA 일치를 확인했다.

| 단계 | P512/O256 E2E | 첫 생성 TTFT 중앙값 |
|---|---:|---:|
| 기본 최소972MHz | 64.82 tok/s | 0.325초 |
| 최소2601MHz | 66.32 tok/s | 0.317초 |
| 원래972MHz 복원 | 65.41 tok/s | 0.336초 |

최소 클럭 상승은 앞 기준선 대비2.3%, 뒤 기준선 대비1.4%, 두 기준선 평균 대비1.8% 높았다. **이 시험에서 큰 가속 효과는 없었다.** 단일 서버의 탐색 결과이며 독립3회 효과 검증이나 전체 CPU 병목 부재의 증명은 아니다. priming 후 PLE 등 내부 캐시 상태가 달라지므로 주 비교의60.22와 이 구간의66.32를 직접 나눠 CPU 효과로 부르지 않는다. CPU7개 정책의 최소·최대·governor·소속 CPU 복원과 모델 메모리 반환을 확인했다.

첫 CPU 사전 검사는 클럭 변경 전 복사 스크립트의 읽기 권한 때문에 멈췄다. 서비스 UMask0077이 만든0600 파일을 cap-drop=ALL 컨테이너의 root가 읽지 못했다. 해당 복사본만0640으로 만들도록 수정하고 회귀 검증했으며 컨테이너 capability를 늘리지 않았다. 첫 실패는 `cpu-followup/`, 실제 A/B/A는 `cpu-followup-v2/`에 분리 보존했다.

## 검증 및 남은 범위

- 관련 코드 테스트212개 통과, 관련 Python 모듈 커버리지92.8%. 모델 정확도 평가 개수가 아니다. 셸 구문 및 변경 diff 검사도 통과했다.
- 우리 쪽에서 적용한 부분은 독립 재기동·메모리 보호·반환 검증·출력/캐시 계측과 MTP4·CPU 정책 가설의 재측정이다. 주요 커널 가속은 공개 R8b/C3/C2를 재사용했으므로 우리만의 커널 우위로 주장하지 않는다.
- 속도상 기본 추론 C1의 후보는 MTP3, thinking-off C1의 후보는 MTP4다. MTP4의 동시성 이득은 첫 기동 결과이며 CPU 최소 클럭 상승은 추가 이득이 작았다.
- HumanEval, Tool Eval, 비전 성능, 의미 품질 동등성, llama-benchy·bench_categories의 원본 전체 실행 및 운영 모델 자동 교체는 하지 않았다. 다음 비전 단계에서는 같은 레시피의 비전 on/off 비용을 별도로 비교해야 한다.
- 2026-11-17 22:17 KST 복원 검증 완료: 원래 CPU 최소972MHz·최대2601MHz·schedutil, 기존 Qwen API·채팅 UI, ComfyUI·RIFE. 실제 채팅 `2+2 → 4` 응답(1.11초), UI와 ComfyUI HTTP200, 빈 생성 큐, 벤치 컨테이너 없음까지 확인했다. 복원 후 MemAvailable은 약49.28GiB였으며 이는 기존 운영 프로필의 유휴 값이다. 상세 증거는 `restoration-verified.json`이다.

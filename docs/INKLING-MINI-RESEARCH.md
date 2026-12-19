# Inkling 2 Mini — Thor 조사와 실행 환경 사전 점검

2026-11-26. 사용자 요청에 따라 기존 Qwen 및 채팅 UI를 중지했다. 실행 중인 벤치마크·연구 작업은 없었고, 이전 공개 이미지 검증은 완료 상태였다. Qwen은 조사 후 자동 복원하지 않는다. ComfyUI와 다른 컨테이너는 유지했다.

## 후속 실행 결과 — 같은 날 레시피 제작

후속 요청으로 [Qwen / Inkling 공개용 레시피](../recipes/README.md)를 만들었다. Inkling 전체 실행 파일 약18.805GiB를 다운로드하고 고정 SHA256을 검증했다. 모델을 실제로 기동해 baseline·DSpark7의 한국어 대화·대화 이력·자동 도구 호출·도구 결과 후속 응답이 통과했다. 마지막 baseline 재기동과8,839토큰 입력의 chunked prefill도 통과했다. 정식 성능 벤치·일반 코딩 정확도·32K 한계까지의 요청 시험은 아니다.

초기 장애는 아래 두 조치로 해결했다. 호스트 드라이버 변경이나 이미지 빌드는 하지 않았다.

1. `NVIDIA_REQUIRE_CUDA=cuda>=13.0`으로 이 이미지의 컨테이너 요구 조건을 지정한 뒤, GPU 연산·JIT·실제 추론을 차례로 확인했다. CUDA 요구 검사를 전부 끈 것은 아니다.
2. 모델 적재 후 Humming이 Thor 메모리 대역폭을0으로 보고하여 나눗셈 오류가 발생했다. 고정 `humming/device.py` 해시를 검사하고, SM110/Thor의 비양수 보고에만 사양값273GB/s를 사용하는 호환성 패치를 넣었다. 이 값은 튜닝 계산용이며 실측 대역폭이 아니다. 다른 하드웨어나 정상 보고값은 그대로 유지한다.

API 기동은 최초 baseline204.12초, DSpark291.20초, 캐시가 있는 최종 baseline147.08초였다. 각각1회 관측이다. 기동 중 최소 호스트 가용 메모리는 각각79.88/78.58/79.69GiB였다. **종료 후 컨테이너·추론 프로세스 제거는 확인했지만, 호스트 가용 메모리가 실험 전 약111GiB까지 완전히 돌아오는 것은 확인하지 못했다.** DSpark 종료45초 후83.49GiB였으며 원인은 미확정이다. 메모리 완전 반환·장기 안정성 통과로 표시하지 않는다.

최종 실행 조건, 검증 범위와 제한은 [Inkling 레시피](../recipes/inkling/README.md), 원자료 요약은 [validation.json](../recipes/inkling/validation.json)에 기록한다. 아래 내용은 후속 구현 전의 초기 조사 기록으로 보존한다.

## 이번 범위와 상태

- Qwen 컨테이너 종료와 메모리 반환 확인: 호스트 `MemAvailable` 약114.8GiB, 전체122.82GiB.
- 수동 종료의 반환값130/143 때문에 systemd가 failed로 표시했으나, Qwen의 종료 후 정리 작업은0으로 성공했다. 로그를 보존한 뒤 failed 표시만 해제했다.
- 모델의 고정 revision·파일 목록·공개 이미지의 ARM64 digest를 확인했다.
- 공개 패치 이미지 다운로드 완료. CPU에서 패키지 버전을 확인했으나, GPU 사전 점검은 NVIDIA 런타임의 요구사항 검사에서 거부됐다. Python 실행·GPU 연산·모델 등록 검사는 수행되지 않았다.
- **모델 가중치 다운로드·LLM 기동·성능 벤치는 아직 수행하지 않았다.**

## 고정 후보

| 항목 | 확인한 값 |
|---|---|
| 모델 | `thinkingmachines/Inkling-2-Mini` |
| revision | `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` |
| 전체 저장소 파일 | 20,191,645,654 bytes, 약18.805GiB |
| 본체 safetensors | 19,526,019,168 bytes |
| DSpark drafter | `mtp.safetensors`, 635,801,416 bytes |
| 접근 제한 | HF API의 `gated=false` |
| 이미지 제공자 | Mjolnir 커뮤니티 프로젝트, vLLM 공식 순정 이미지와 구분 |
| 이미지 | `narandill/mjolnir-vllm@sha256:d29566a9b783a846b79ee01b62b427d0976e9c4235ed2dff1b190125a28d57ca` |
| 플랫폼 | `linux/arm64` |
| manifest의 압축 레이어 합계 | 약10.655GiB; 실제 디스크 증가량과는 다름 |
| 호스트 드라이버 | 580.00 |

모델·토크나이저 설정 등 작은 메타데이터만 고정 revision에서 내려받았다. 큰 safetensors 파일은 받지 않았다. 기존 Qwen 모델과 이미지도 삭제하지 않았다.

## 실제 실행에서 확인한 장애

고정 이미지의 Dockerfile 주석은 CUDA 13.0/Python 3.12 기반이라고 설명하지만, 받은 이미지의 실제 구성은 아래와 달랐다.

| 검사 | 실제 결과 |
|---|---|
| 이미지 CUDA 환경값 | `CUDA_VERSION=13.2.1` |
| `nvcc --version` | CUDA 13.2, V13.2.86 |
| CPU에서 import한 PyTorch | `2.14.0+cu130`, `torch.version.cuda=13.0` |
| 설치된 vLLM 패키지 버전 | `0.34.0rc1.dev1133+g647a76866` — 이미지 태그의 `0.35.0rc0.dev`와 구분 |
| PyTorch 설치 경로 | `/usr/local/lib/python3.14/dist-packages/torch/` |
| 기본 NVIDIA 런타임 실행 | 종료125, `requirements not met: cuda>=13.2… not met: unknown` |
| 추가 공개 태그 `v0.35.0rc0.dev-b12` | Docker Hub manifest 조회 HTTP404; 대체 이미지로 확보하지 못함 |

**현재 확인된 것은 이 이미지가 이 호스트에서 기본 명령으로 기동하지 않는다는 사실이다.** Inkling 자체의 실행 불가능이나 메모리 부족을 입증한 결과가 아니다. NVIDIA의 [minor version compatibility 문서](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)는 CUDA13.x/R580 계열 호환을 설명하지만 기능·PTX 제한이 있으므로, 이것만으로 이 이미지의 JIT 커널까지 호환된다고 단정할 수 없다. 특히 PyTorch가 cu130이어도 이미지의 컴파일러는13.2이다.

호스트 드라이버 변경과 런타임 요구사항 검사 우회는 하지 않았다. 다음 검증은 **CUDA13.0 도구체인·Inkling 지원 vLLM·SM110 패치를 함께 갖춘 이미지 확보**가 먼저다. 기존 Qwen용 구버전 이미지를 그대로 재사용하는 것으로 해결됐다고 볼 수 없다. 그런 공개 이미지를 확보하지 못하면 해당 조합의 별도 빌드/패키지 준비가 필요하며, 아직 수행하지 않았다.

이미지를 받은 뒤 루트 디스크 여유는 약51GiB였다. 모델 전체 파일 약18.8GiB와 추가 빌드 공간은 별도이므로, 현재 여유로 소스 빌드와 모델 다운로드를 동시에 시작하지 않는다. 현재 사용 가능한 메모리와 서비스 상태는 아래 증거 파일에 기록했다.

재현 증거: [실행 결과](analysis-assets/20261126-inkling-preflight/gpu-preflight-result.json), 런타임 오류 원문, [패키지 버전](analysis-assets/20261126-inkling-preflight/cpu-library-versions.json), [CUDA 도구체인](analysis-assets/20261126-inkling-preflight/cuda-toolchain.txt), 종료 상태.

## 연구에서 먼저 분리해야 할 변수

1. **가중치 메모리와 KV 예약량.** upstream 설정은 `gpu-memory-utilization=0.95`, 동시8개, context204800이다. 작은 모델이라고 총 메모리 사용도 작을 것으로 해석하면 안 된다. 첫 조건은 text-only, context32768, 동시1개, batch2048, BF16 KV8GiB로 제안한다. 이 조건은 아직 모델로 검증하지 않았다.
2. **Thor 커널 지원과 모델 품질.** 순정 Inkling 커널의 SM110 누락 PR #69167은 확인 시 미병합이었다. 선택한 커뮤니티 이미지는 conv/mix의 torch fallback 등 Thor 패치를 포함한다. 이 이미지의 결과를 순정 vLLM의 결과로 표시하지 않는다.
3. **가중치 공유와 상태 공유.** 24개 물리 층의 중간12개를3회 실행해48회 층 연산을 수행한다. 고정 `config.json`을 펼치면 전역 attention8개·지역 attention40개이고, KV head8개·head dimension128·지역 window1024이다. 반복별 KV와 convolution 상태가 있으므로 파일 크기만으로 긴 문맥 비용을 판단하지 않는다. 이 구조 개수는 실제 엔진의 KV pool 예약량과 같지 않다.
4. **DSpark와 KV 정밀도.** 먼저 DSpark off/BF16 KV를 확인하고 같은 모델에서 DSpark7을 비교한다. 이후 target FP8/draft BF16은 별도 조건으로 취급한다. upstream의 FP8KV 설정과 기본 BF16 설정을 혼합하지 않는다.
5. **Qwen 패치의 재사용 범위.** 새 모델은 자체 attention 경로와 `inkling` parser를 사용한다. Qwen 전용 패치·MTP 설정을 그대로 적용하지 않는다. Mjolnir 공통 이미지에 포함된 추가 출력 헤드 설정 등도 baseline 기록에 포함해야 한다.

## 후속 검증 시나리오

후속 모델 실험에서는 가중치 준비와 초기 실행을 마친 뒤 기존 지표를 사용한다.

| 순서 | 조건 | 확인 사항 |
|---|---|---|
| 1 | 32K, C1, text-only, BF16 KV, DSpark off | 기동, 한국어 응답, 종료·메모리 반환 |
| 2 | P2048/8192/32768, O128, C1 | TTFT, decode, E2E, peak memory; cold/warm 구분 |
| 3 | 같은 조건의 DSpark7 | 수락률, 속도, 첫 토큰 지연, 추가 메모리 |
| 4 | 파일 읽기·수정·고정 테스트 호출 | parser·도구 연결 검증; 일반 코딩 품질 평가와 구분 |
| 5 | 이후128K·동시성·FP8 KV | KV 증가, 간섭·정지, 품질 회귀를 별도 측정 |
| 6 | 텍스트 baseline 이후 비전 | 이미지 인코더 추가 메모리와 지연 |

각 성능 조건은 독립 기동 반복과 샘플 수를 표시한다. 커뮤니티의50–53 tok/s 또는41.4 tok/s는 서로 다른 설정·측정 절차의 보고값이며 우리 실측값으로 사용하지 않는다. 자동화 하네스와 실제 모델 측정도 구분한다.

## 근거

- [공식 모델 저장소](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- [공식 모델 카드](https://thinkingmachines.ai/model-card/inkling-2-mini/)
- [Thor SM110 커널 수정 PR #69167](https://github.com/vllm-project/vllm/pull/69167)
- [Mjolnir 2026.11.25 릴리스](https://github.com/GoBrrr-ai/mjolnir/releases/tag/release-2026.11.25)
- [고정 릴리스의 BF16 설정](https://github.com/GoBrrr-ai/mjolnir/blob/release-2026.11.25/configs/thinkingmachines/Inkling-2-Mini/NVFP4/config.yaml)
- [고정 릴리스의 FP8 KV 설정](https://github.com/GoBrrr-ai/mjolnir/blob/release-2026.11.25/configs/thinkingmachines/Inkling-2-Mini/NVFP4_FP8KV/config.yaml)

로컬 원자료: `runs/inkling-mini-20261126/`. 작은 메타데이터, 이미지 manifest, upstream 설정·Dockerfile, Qwen 종료 상태를 보관한다.

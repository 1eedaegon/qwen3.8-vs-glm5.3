# Thor 후속 탐색 결과 — 2026-11-19

상태: **1차 탐색 완료, 기존 서비스 복원·응답 확인 완료**. 7개 순차 기동, 약 74분, 모델 요청 448개(워밍업·sanity 포함). [실행 계약](THOR-EXPLORATION-PLAN.md) · [20개 후보](THOR-OPTIMIZATION-BACKLOG.md).

이번에 선별한 것은 **긴 입력 간섭을 줄이는 batch4096**과 **동시성에 따른 MTP3/4 선택**이다. PLE 캐시 증설은 이 부하에서 채택 근거를 얻지 못했다. 설정당 한 번의 기동과 마지막 기준선 재확인이므로 기본 채팅 레시피로 승격하지 않았다. 20개 후보 전체 검증 완료를 뜻하지 않는다.

## 조건과 검증 범위

- 동일 FP4-Local revision `b9ce18a6887e18c089fdea8509a33e63429a3300`, 고정 vLLM0.33 이미지·R8b 패치. 이미지 digest와 정확한 실행 인자는 각 `launch.json`에 있다.
- 텍스트 전용, context262144, slots4, BF16 KV8GiB. 기본 MTP3 / batch8192 / PLE CLOCK0.5GiB. 기존 CPU 정책, R38.2.2·driver580.00·120W 유지.
- 11월17일의 context16K 결과와 조건이 다르다. 속도 차이는 이번 기준선 안에서 비교한다. **256K는 설정 상한이고 실제 혼합 입력은 32K+512다. 256K 요청 4개의 동시 수용 실험이 아니다.**
- 고정 길이: P512/O256, 기동마다 워밍업2+측정6. 동시성: C1/C2/C4, 각각 워밍업1파형+측정3파형. prefix: 18요청/기동. 혼합: 단독/간섭3쌍, 총9요청/기동. sanity1요청/기동.
- 모든 고정 길이·동시성 요청의 서버 보고 토큰 수, 혼합 요청의 실제 생성 구간 겹침, 동시성·새 긴 입력의 cached tokens0을 검증했다. 최소 산술 sanity는 품질 벤치가 아니다. HumanEval·비전·오디오 시험은 포함하지 않았다.
- 실험 코드 관련 테스트111개 통과, 새 모듈 coverage88.44%, 실행 전 리뷰 완료. 기존 lifecycle·HTTP·tokenizer를 재사용했고 엔진·커널·드라이버 구현은 변경하지 않았다.

## 처리량과 첫 응답

단위: 처리량 tok/s, TTFT 초. 고정 길이와 동시성은 입력 fixture와 캐시 워밍 상태가 서로 다르므로 **고정 열과 C1 열을 직접 비교하지 않는다**. C2/C4는 요청별 속도의 평균이 아닌 전체 출력 토큰/파형 wall time이다.

| 설정 | 고정 길이 | 고정 TTFT 중앙값 | C1 | C2 합산 | C4 합산 |
|---|---:|---:|---:|---:|---:|
| MTP3 기준 | 53.03 | 0.478 | 64.78 | 81.19 | 137.91 |
| MTP1 | 41.06 | 0.480 | 48.38 | 68.74 | 107.27 |
| MTP2 | 48.79 | 0.487 | 60.51 | 82.33 | 121.40 |
| MTP4 | 57.03 | 0.486 | 67.10 | 83.43 | 116.92 |
| MTP3 / batch4096 | 52.82 | 0.471 | 63.94 | 78.89 | 136.67 |
| MTP3 / PLE1GiB | 53.42 | 0.476 | 64.42 | 84.02 | 129.05 |
| MTP3 기준 재확인 | 53.14 | 0.493 | 64.09 | 79.32 | 136.93 |

첫 기준선→마지막 기준선의 차이는 고정 처리량 +0.20%, C1 −1.07%, C2 −2.30%, C4 −0.72%였다. 고정 길이 TTFT는 0.478→0.493초였다. 적재부터 준비까지는 기동당 332.3–336.7초이며 TTFT와 별개다.

MTP4는 첫 기준 대비 고정 처리량 +7.5%, C1 +3.6%였지만 C4는 −15.2%였다. MTP1/2는 고정 길이·C1·C4에서 MTP3를 넘지 못했다. C2에는 요청별 편차가 있으므로 작은 차이로 우열을 정하지 않는다. K 변경 시 backend block size도 K1=816, K2/3=832, K4=848로 달라졌다. 이것은 같은 옵션 변경에 따른 엔진 내부 효과다.

수락률만으로 K를 고르면 안 된다. 고정 workload의 워밍업까지 포함한 counter delta에서 MTP1의 draft 수락률은 83.9%로 MTP3의 77.0%보다 높지만 처리량은 낮았다. 평균 수락 길이(`1+accepted/drafts`)는 K1/2/3/4에서 1.84/2.70/3.31/3.90이었다. 이 계측 구간은 측정6요청만의 속도 집계 구간과 다르다.

## 긴 입력이 기존 생성에 주는 간섭

짧은 P512/O512 요청 시작 1초 후 새 P32768/O64 요청을 넣었다. 각 수치는 3쌍의 중앙값이다. 최대 chunk 간격은 정확한 토큰 ITL이나 p95가 아니다.

| 설정 | 단독 최대 간격 | 간섭 시 최대 간격 | 긴 요청 TTFT | 두 요청 전체 완료시간 |
|---|---:|---:|---:|---:|
| MTP3 기준 | 0.055 | 2.480 | 11.193 | 20.235 |
| MTP3 / batch4096 | 0.057 | 1.205 | 12.026 | 18.669 |
| MTP3 기준 재확인 | 0.054 | 2.464 | 11.109 | 20.208 |

batch4096은 첫 기준선 대비 최대 정지 중앙값을 **2.480→1.205초(−51.4%)**로 줄였다. 세 간섭 요청의 최대 간격은 1.209/1.205/1.204초로 마지막 기준선 2.464초보다도 작았다. 대신 긴 요청 TTFT가 **11.193→12.026초(+7.4%)**로 늘었다. 두 요청이 모두 끝나는 시간은 **20.235→18.669초(−7.7%)**였다. 새 긴 요청의 cache 적중으로 얻은 결과가 아니다.

첫 긴 입력에서 새 QSA/GDN shape의 JIT 관련 로그가 있었고 첫 기준선의 첫 간격은 3.218초였다. 첫 사례를 버리지 않고 원본과 중앙값을 보존했다. 완전히 워밍된 shape만의 비교나 독립3기동 검증으로 부르지 않는다. MTP1/2/4·PLE1GiB의 간섭 시 간격 중앙값은 각각 2.668/2.466/2.512/2.454초였다.

## Prefix와 이전 답변 재사용

공개 가능한 고정 한국어/코드 fixture이며 실제 사용자 대화 캡처가 아니다. 요청 앞부분의 무의미한 메타데이터만 바꾸는 경우를 동일 입력 반복과 비교했다. 세션별 cache salt를 분리했고 cache-off 대조군은 없다.

최초 MTP3 기동: 2758토큰 입력의 첫 TTFT 중앙값 1.352초, 동일 입력 반복 0.391초와 cached2496. 앞부분 메타데이터 변경 시 1.349초와 cached0이었다. 실제 생성 답변을 붙인 다음 턴은 약0.45초와 cached2496이었다. 마지막 기준선에서도 첫 입력1.184초, 동일 반복0.361초, 변경 반복1.186초로 같은 방향이었다.

절대 TTFT에는 기동 간 변동이 있었다. 따라서 K별 prefix 속도 순위를 결론으로 내리지 않고 기동 내부의 대조 결과로 판단한다. cached2496은 832토큰 block3개다. 96토큰 상한 답변을 붙인 뒤 cached 값이 그대로라는 사실만으로 **이전 답변 전체 상태 재사용이 미구현이라고 단정할 수 없다**. block 경계를 넘는 별도 재생이 남아 있다.

## PLE·메모리

PLE 0.5→1GiB는 고정 처리량 53.03→53.42, C1 64.78→64.42, C2 81.19→84.02, C4 137.91→129.05였다. 일관된 이득이 없었고 모든 설정에서 기록된 행 캐시 축출은0이었다. 0.5GiB 설정들의 최대 기록 점유는115629/5965231슬롯(약1.94%), 1GiB는106123/11930463(약0.89%)이었다. 이번 부하의 재사용 집합이 작아 용량 압박을 재현하지 못했다. 더 다양한 장기 트래픽에서도 증설이 무효라는 뜻은 아니다.

`prefetch miss`는 finalize 시 staging 작업이 아직 완료되지 않았다는 뜻이고 `cache miss rows`는 CLOCK 행 캐시 부재다. `id sync`는 ID의 D2H CUDA event 대기로, 디스크 읽기 시간과 같지 않다. `ple_disk.py::_finalize_prefetch`, `ple_disk_table.py::stage_async`로 확인했다. 이 시간들을 단순 합산하거나 prefetch miss를 디스크 cache miss로 읽지 않는다.

전체 실험의 최소 MemAvailable은 **19.15GiB**, 설정별 최소값 범위는19.15–22.01GiB였다. 이는 호스트의 가용 메모리 추정치이며 전용 VRAM 할당량이 아니다. OOM·메모리 가드 종료·KV preemption은 없었고 7개 서버 모두 정리와 메모리 반환을 확인했다. 종료 후 KV 사용률0을 실행 중 peak 사용률로 해석하지 않았다.

## 지원 조사 결과

- 고정 이미지의 `cache_salt`, scheduler의 `max_num_active_seqs`·`long_prefill_token_threshold`·adaptive threshold 필드를 확인했다. 필드 존재만으로 현재 모델의 동작·효과가 검증되지는 않는다.
- dynamic draft schedule과 adaptive verification은 별개다. 지원 여부를 하나로 묶지 않는다. `preparation/pinned-support-*.json`에 소스 근거를 보존했다.
- `gdn_prefill_backend=cutedsl` 옵션은 있으나 NVIDIA 모델의 선택 함수는 SM10.x에서만 이 경로를 허용한다. 추출한 원본 함수의 CPU 모의 capability 재현에서 SM100은cutedsl, SM110은triton이었다. 실제 CUDA kernel 호환성을 시험하거나 장치 가드를 우회하지 않았다. 현재 실행 중인 CuTe DSL **MoE**와 별개다. `gdn-dispatch-source.json`, `gdn-resolver-function.json`, `gdn-resolver-probe.json`.
- QSA metadata의 in-place 갱신 대신 eager 재생성을 선택하는 경고를 실제 서버에서 확인했다. 비용의 인과 분리와 구현은 보류했다. 위 GDN 선택 제한과 함께 `deferred-support-findings.json`에 후속 근거를 보존했다. **확정한 Jetson 드라이버 결함은 없다.**
- QSAStateBackend의 일부 FP8 dtype 선언은 optional compressed indexer용이다. 전체 hybrid cache group의 FP8 지원·정밀도는 미검증이다. `kernel-support-*.json`.
- 기존 overlay에 M-bucket별 GEMM tactic 선택, PLE packed-v1 로더·repack 도구, reader/gather worker 수·pread/mmap 경계 옵션, 일부 HC fusion 경로가 있다. 이들 설정·데이터 비교는 실험으로 유지한다. `existing-experiment-paths.json`. overlay38개 SHA도 원래 manifest와 일치했다.

지원 소스 probe와 SHA 재확인은 적재 중 수행했고 해당 서버의 요청 측정 전에 끝냈다. 추후 개발은 별도 보류했으며 이번 결과를 근거로 구현에 착수하지 않았다.

## 남은 실험과 한계

- batch4096을 독립 기동3회 이상과 8K/32K/128K·다른 도착 간격에서 재검증한다. 첫 shape와 워밍된 shape, queue 시간을 분리한다.
- MTP3/4의 C1/C2/C4를 자연어·코드별로 반복한다. 이번 고정 completion과 chat fixture를 공개 sgbench 또는 품질 점수와 혼합하지 않는다.
- 실제 대화 trace의 prefix 안정성, cache off/on, 생성 답변이 cache block 경계를 넘는 경우를 이어서 확인한다.
- 현재 지원되는 admission·I/O worker·GEMM 설정은 추가 실험 후보다. PLE 용량 압박이나 KV 선점이 없었던 이 부하만으로 더 큰 캐시·풀을 우선 적용하지 않는다.
- 표본은 설정당1기동, 동시성별3파형이다. 요청별 편차·출력 해시·종료 사유를 원본에 남겼지만 출력 품질이나 문자열 동등성을 보장하는 시험은 아니다. p95 우위나 전역 최적값을 주장하지 않는다. 백로그의 후보별 전체 체크리스트는 아직 미완료다.

## 원자료와 복원

원자료: `runs/thor-exploration-20261119/measurements/`. 기동별 launch·source manifest, 요청/응답·SSE 원문, metrics, memory/step/PLE 로그와 종료 기록을 보존했다. `analysis.json`은 집계식·원본 요약 SHA·파형별 수치·검증 결과를 포함한다. 지원 조사는 같은 실행 디렉터리의 `preparation/`에 있다.

기존 `thor-qwen.service`, `thor-qwen-chat.service`, `thor-comfyui-local.service`를 복원했다. Qwen18080·채팅18780·Comfy8188의 HTTP200을 확인했고 Qwen 채팅에서 `2+2`에 `4`가 응답했다. 기동 직후의503/timeout은 준비 후 해소됐다. `measurements/restoration-verified.json`에 검증 시각과 응답을 저장했다. 이 복원 확인은 텍스트 채팅·HTTP 범위이며 이미지/영상 생성을 다시 벤치한 결과는 아니다.

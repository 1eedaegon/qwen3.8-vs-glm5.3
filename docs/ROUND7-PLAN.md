# Round7 — RadixArk / SGLang 실제 비교

2026-11-09 KST. 사용자는 연구 서문을 README에 추가하고, RadixArk 스택의 실제 비교 측정을 요청했다. 기존 Round6 결과와 설정은 보존한다.

## PRD

이 Thor에서 SGLang이 실제로 지원하는 같은 Qwen3.8-Flash-Next 계열을 실행하고, 유효한 응답을 얻은 구성만 기존 엔진의 동시 재측정과 비교한다. RadixArk의 추론 스택은 SGLang이며, RadixArk 가중치를 vLLM으로 실행한 과거 결과와 구분한다. 지원 실패는 0 tok/s로 표시하지 않는다. README 연구 서문과 공개 벤치 자원 안내도 작성한다.

## Architecture / System design

기존 pinned SGLang 이미지 `sha256:b0c7a9a6bf516e40eef9cbad9ac83fb392e12bf0138870c9ce7ea2bdca6608bf`를 재사용한다. 이 이미지의 PyTorch는 2.14.1+cu130, SGLang은 797af7170 기반이다. 모델 저장소는 읽기 전용으로 마운트하고 모델 서버는 root가 하나씩 관리한다. 측정 클라이언트와 lifecycle은 기존 thorbench를 재사용한다.

우선 조사한 원본 RadixArk NVFP4는 약125.91GiB다. Thor의 전체 RAM보다 크고 pinned-host offload도 같은 물리 DRAM을 사용한다. SGLang의 file backend에 필요한 host page tables 지원은 실제 CUDA probe에서 false로 확인됐다. 이 guard를 우회하지 않는다. 파일 backend용 추가47.68GiB 저장공간도 현재47.9GiB 여유와20GiB reserve로는 확보할 수 없다.

대안은 보유한 `nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6887e18c089fdea8509a33e63429a3300`이다. 21개 shard가95.17GiB이고 PLE도 NVFP4로 저장돼 있다. 현재 stock SGLang은 NVFP4 PLE와 CSF scale loader가 없어 그대로 실행하지 않는다. 공개 PR41624·46153·46128의 정확한 revision과 의존성을 확인하고 필요한 변경만 별도 파생 이미지로 검증한다. 새 가중치를 만들거나 기존 checkpoint를 수정하지 않는다. 이 경로는 SGLang 기반 공개 패치 구성이며 stock SGLang으로 표시하지 않는다.

## Tech doc / 비교 계약

- 첫 비교는 P512/O256/C1, context1024, temperature0, seed20261104, ignore EOS, 워밍업2회+측정6회다. E2E, TTFT, 실제 usage, 출력 SHA, 메모리, 서버 로그를 남긴다. 스트리밍 chunk 간격을 토큰별 decode 시간으로 단정하지 않는다.
- 실행 가능한 엔진·가중치 조합을 선별한 후 같은 모델/가중치의 off 대조와 MTP를 우선 비교한다. 다른 checkpoint만 실행 가능하면 같은 계열의 구성 전체 비교라고 명시한다. 과거 최고값만으로 가속률을 계산하지 않는다.
- 선별은 최대4개 구성, 성공한 대조와 후보는 총3개 새 서버를 목표로 한다. 실제 모델 첫 기동부터2시간을 기본 예산으로 두며, 소스 준비·CPU 검사 시간은 분리한다. 긴 입력 P2048/O256 및 Chat12/코딩3은 기본 비교가 성립한 뒤 남은 예산에서 별도 수행하고 미실행은 이유를 기록한다.
- GPU probe는 작은 커널 검증이며 모델 성능 측정에 합치지 않는다. 초기파일/backend 실패를 나중의 다른 경로 성공으로 덮지 않는다.
- 원본 reserve6GiB·live available4GiB·release tolerance3GiB·settle20초, 디스크 reserve20GiB를 유지한다. 강제 환경 변경이나 아키텍처 지원 guard 우회, 포괄적 prune, 기존 이미지/가중치 삭제를 하지 않는다.
- 준비 빌드/다운로드/CPU 테스트를 timed 측정과 겹치지 않는다. 원래 CPU/GPU/VM 정책을 기록하고 반환한다. 기존 agent-app을 유지한다.

## 구현·검증

새 wrapper가 필요하면 먼저 실패하는 단위 테스트를 작성한 뒤 구현하고 coverage80% 이상 및 독립 코드/보안 검토를 거친다. 가져오는 upstream patch의 테스트와 출처를 보존한다. 실제 작은 GPU 커널, 로더/샘플 응답, 전체 고정 길이 측정을 구분한다. 각 실험은 새로운 결과 경로를 사용한다.

## Task list

- [x] RadixArk 스택 정의와 기존 실행 기록 확인
- [x] Thor device probe: stock file-backed PLE 미지원 확인
- [x] 기존 가중치 크기·shard/header 확인, 새 다운로드 없음
- [x] FP4-Local upstream patch 준비·정확성/소스 검증
- [x] 실제 서버 기동·동일 길이 비교 및 구체적인 실행 실패 보존
- [x] 품질/코딩 검증과 반복 범위 표시
- [x] README·설정·원인·공개벤치 자원 문서 및 최종 환경 기록

출처: [RadixArk](https://www.radixark.com/), [SGLang 공식 Qwen recipe](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next), [FP4-Local 작성자 실행 보고](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local/discussions/10). 외부 장비의 가속률을 Thor 예상값으로 사용하지 않는다.

## 실행 중 확인과 범위 조정

- 첫 기동은 language-model-only의 아키텍처 허용 목록에서 거절됐다. 해당 옵션만 제거한 두 번째 시도는 다중 shard 로딩 중 4GiB 메모리 guard에 걸렸다. 순차 mmap으로 바꾼 세 번째 시도도 같은 guard에 걸렸다. 각각 독립 결과 경로와 원문을 보존한다.
- SGLang의 성능 응답이 아직 없더라도 기존 Nemo 구성 1회를 새로 측정해 같은 시점의 실행 가능성과 자원 기준을 확보한다. SGLang의 유효한 응답이 없으면 이 값으로 가속률을 만들지 않는다. 추가 반복은 비교가 성립할 때 수행한다.

- 초기4개 구성 이후 소스에서 CUTLASS MoE의 미사용 초기 swizzled scale 약7.03125GiB를 확인했다. 이 버퍼는 로딩 후 다시 계산되므로 초기 할당만 늦추는 별도 패치의 RED/GREEN·수치 동등성 검증을 추가한다. 검증 통과 시 SGLang 추가 기동은1회로 제한하며 기존2시간 상한은 늘리지 않는다. 성공한 경우의 반복은 같은 구성의 재측정으로 구분한다. 이는 원인 검증을 위한 명시적 탐색 범위 확장이며, 절감량이 곧 실행 성공을 보장하지는 않는다.

- 버퍼 지연 패치로21/21 shard와 CSF73728개 복원이 완료됐고 host MemAvailable 최저8.723GiB를 유지했다. 다음 단계에서 기존 memory-fraction0.846의 KV 예산 계산이 거절됐다(로그 최소요구>0.923). 이는 live4GiB guard 실패와 다른 새 원인이다. 기존 wrapper를 보존하고 SGLang 전용 명시적 상한0.94를 지원하는 별도 wrapper를 TDD로 검증한 후1회 추가 시도한다. 소스 확인 결과 이 예산은 전체 RAM이 아니라 로딩 전 GPU 가용 메모리에 적용된다. 직전 관측110.86GiB의6%는 약6.65GiB이나, 실제 호스트 여유를 보장하는 값은 아니다. start reserve6GiB/liveguard4GiB와 토큰·Mamba pool 상한은 그대로다. 새 설정의 실제 안전성·응답 성공은 실행으로 판정하고, 기존2시간 마감은 유지한다.

- 초기 설명의0.95×전체RAM 계산은 SGLang의 실제 예산 공식과 달라 기동 전에 바로잡았다.0.95로 실행한 모델 서버는 없다. 새 후보는0.94이며 실제 host memory와 cache allocation으로 검증한다.

-0.94 구성은 KV·Mamba pool 할당을 통과했으나 prefill CUDA graph warmup의 `cuMemAddressReserve`에서 CUDA OOM으로 종료됐다. 이때 host MemAvailable 최저5.981GiB로 live4GiB guard 실패와 다르다. 남은 전체2시간 예산 안에서 실제 오류 경로를 근거로 allocator/graph 호환성 구성을 최대2회 더 시도한다. 각 시도는 한 설정만 바꾸고 기존 실패를 보존한다. 전체 RAM 소진이나 가속 성공으로 해석하지 않는다.

- SGLang이 MTP off로 준비 상태에 도달하면 Nemo도 같은 MTP off로 새 대조를 추가한다. 원래 Nemo MTP4는 실제 사용 구성의 참고값으로 남긴다. 이 결정은 SGLang의 측정값이 나오기 전에 정했다. off/off는 draft 유무 차이를 없애지만 여전히 checkpoint 양자화가 다르므로 엔진 단독 효과라고 해석하지 않는다. 성공한 off/off 각각 새 서버 총3회를 목표로 하며 품질·코딩 검사를 남은2시간 예산 안에서 별도 수행한다.

- 기본 allocator 구성의 첫 screen은6/6 응답에 성공했다. 그러나 host available 최저4.3766GiB이고 prefill graph가2.10GiB를 사용했다. 코딩 context와 CPU 도구의 여유를 위해 남은 graph 변경 후보를 실행한다: prefill graph만 disabled, decode FULL bs1 유지. 이 설정을 코딩용 후보로 고른 이유는 관측된 메모리 여유이며 속도값 선별이 아니다. 성공하면 해당 profile의 screen3회와 별도 Chat32/coding3을 측정한다. 기존 full-graph1회도 탐색 결과로 보존한다.

- Prefill-disabled 후보의 첫 screen은22.0002 tok/s, TTFT0.3578초, host available 최저6.9877GiB로 완료됐다. 기본 graph 후보와 섞지 않고 이 profile만 새 서버3회를 집계한다. Nemo off도3회 목표이며 순서는 Nemo1→SGLang1→Nemo2→SGLang2→Nemo3→SGLang3이다. 이후 SGLang coding3, Nemo off coding3, SGLang Chat32 순으로 남은 예산을 사용한다. Nemo off 코딩은 R5의 동일 과제/도구/검사 계약을 재사용하고 MTP만0으로 지정했다. 시간이 부족하면 별도 foreground/App smoke와 긴 입력을 먼저 생략하고 실제 완료한 반복 수를 공개한다. 기본2시간 마감은02:37:51 KST다.

- SGLang agent screen1의 기동 중에 짧은 CPU/mock 검사들이01:40:21까지 실행됐다. 준비 완료 로그01:41:24와 후속 워밍업·측정 전 종료됐음을 기록했다. 서버 기동시간은 관측값으로 별도 보관하며 통제된 cold-load 속도 비교로 사용하지 않는다.

## 고정 설정 검증의 예산 보정

02:23 KST에 성능 탐색 종료 기록을 확인하고 검증에만 최대10분의 추가 여유를 선언했다. 원래 모델 실행 마감02:37:51은 `model-budget.json`에 그대로 남기며, 후속 `validation-budget.json`의 최종 검증 마감은02:47:51이다. 실제16K Nemo 초기화가 짧은 context 반복의 예측보다 길어, 이미 정한 coding3와Chat32를 중간에 자르지 않기 위한 보정이다. 새 설정 탐색·추가 벤치·서비스/App 실행은 포함하지 않는다. 실제 초과 여부와 마지막 모델 종료 시각은 최종 기록에서 원래 예산과 따로 비교한다.

## 최종 실행 상태

모델 실행 창은 00:37:51.223–02:36:59.825 KST, 7148.60초(119분 8.6초)였다. 원래 7200초 이내에 종료해 별도 선언한 10분의 검증 여유는 쓰지 않았다. 전체 16회 기동 시도 중 5회는 초기화에 실패했고 11회는 측정을 마쳤다. 측정 요청은 105개(고정 길이 48·코딩 25·Chat 32)이며 워밍업과 연결 확인은 별도다.

선정한 target-only 구성을 새 서버에서 3회씩 비교한 결과는 SGLang 21.9384 대 Nemo 18.5127 tok/s였다. 코딩은 두 구성 모두 3/3을 통과했지만 완료시간은 102.557 대 98.340초였다. SGLang 답변 검사 12/12와 성능 요청 20개는 분리했다. SGLang의 반복 출력 해시 차이와 코딩 prefill의 정적 데이터 경쟁 경고는 원인이 확정되지 않아, 일반 배포 권장으로 격상하지 않았다.

최종 환경·시간 기록, 236개 CPU 테스트·커버리지, [전체 결과](ROUND7-RESULTS.md)를 함께 남겼다. 별도 foreground 서비스·OpenCode 앱 실행·공개 표준 코딩 벤치는 이번 범위에 포함하지 않았다.

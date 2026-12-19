# Qwen / Inkling — 동일 조건 추론 비교

2026-11-26. 사용자가 동일32K·C1·동일 프롬프트/출력 조건의 실제 비교를 요청했다.

## 목적과 범위

기존 공개용 두 레시피의 실행 환경을 사용하되 context32768, max-num-seqs1, batch2048, BF16 KV8GiB, gpu-memory-utilization0.1, text-only, prefix cache off로 맞춘다. Qwen MTP3 대 Inkling DSpark7의 **모델+양자화+엔진+최적화 조합** 비교다. 모델 자체나 서로 다른 speculative 알고리즘의 독립 효과를 분리하지 않는다. 원래 배포 레시피는 변경하지 않는다.

## 설계

- 같은 UTF-8 입력3종: 짧은 한국어 설명, Python 코드 작성, 긴 참조 문서 요약. 입력 파일과 SHA256을 보존한다. 서로 다른 토크나이저 때문에 실제 입력 토큰 수는 각각 보고한다.
- 고정256 생성 토큰, temperature0, seed고정, ignore_eos/min_tokens로 길이 고정. 이는 답변 완성도 검사가 아닌 처리량 시험이다. Qwen은 enable_thinking=false, Inkling은 reasoning_effort=none을 요청하지만 실제 reasoning 출력 유무를 기록한다.
- 첫 요청 지연은 cold-request로 별도 보존. 각 입력1회 워밍업 후3회 측정, 모델당 독립3기동. 실행 순서는 Q/I/I/Q/Q/I로 순서 편향을 완화한다.
- TTFT-generation, TTFT-content, SSE 기반 decode 추정 tok/s, E2E, 실제 토큰 수, reasoning-only 비율, 호스트 MemAvailable 최솟값을 보고한다. SSE chunk는 여러 토큰을 포함할 수 있으므로 decode는 추정치다.
- 측정54요청, 워밍업18요청, 첫 요청6개. 기동별 중앙값3개를 집계하고 범위를 함께 표시한다. 적은 표본의 p95/통계적 유의성을 주장하지 않는다.

## 구현과 검증

기존 `aligned_bench.stream_request`·SSE 파서·메모리 가드·컨테이너 준비 코드를 재사용한다. 새 코드는 실험용 구성 변환, 표본 검증/집계와 실행 조정만 담당한다. 먼저 단위/HTTP 모의 검사를 작성하고, 실제 GPU 결과는 별도 원자료로 보관한다. 오류/길이 불일치/누락된 usage는 성공 통계에서 제외하고 실패 횟수를 표시한다.

ComfyUI의 큐가 비어 있음을 확인한 뒤 일시 중지해 간섭을 줄인다. 마지막에 이전 활성 상태로 복원한다. 기존 Qwen·채팅 서비스는 중지 상태를 유지한다. 각 서버는 이름·이미지·실험 라벨로 소유권을 확인하고 종료하며8GiB 가용 메모리 가드를 유지한다. 종료 후 메모리 차이는 별도로 기록한다. 호스트 드라이버나 클록을 변경하지 않는다.

산출물: 원자료 `runs/qwen-inkling-compare-20261126/`, 비교 Markdown·CSV·PNG/SVG 그래프. 최대32K 요청/장기 안정성/코딩 정확도 평가와 혼동하지 않는다.

## 시작 전 확인에서 변경한 조건

기존 Qwen의 gpu-memory-utilization0.75는 드라이버가 보고한 가용82.14GiB보다 큰92.12GiB를 요구해 적재 전에 거절됐다. 해당 실패는 `preflight-qwen-memory-rejected/`에 보존했다. 측정 시작 전에 두 모델 모두0.6으로 맞췄다. KV는 명시적8GiB를 유지하며 호스트8GiB 가드를 완화하지 않는다. 이 값은 실제 전체 프로세스 메모리의 하드 제한이 아니다.

Qwen0.6 예비 기동13요청 후 종료 시 가용 메모리는30.12GiB였고, 뒤이은 Inkling0.6은CUDA 가용27.77GiB로 시작 검사에 거절됐다. 정식 측정은 두 모델 모두0.1로 변경 후 처음부터 시작한다. 이전 Qwen13요청은 `pilot-qwen-util06/`로 분리해 최종 비교 통계에서 제외한다. 명시적 KV8GiB가 비율 기반 할당을 대체한다는 실제 vLLM 로그를 확인했다. 알려진 nvmap 재사용 풀 현상과 부합하지만, 이 실험만으로 잔류 메모리 전체의 원인을 확정하지 않는다.

## 1회차 관측에 따른 별도 확인

Inkling의 고정256토큰 표본에서 답변 content가 없고 reasoning만 나왔다. 정식54표본 조건은 유지한다. 완료 후 Inkling을 한 번 더 기동하여 같은 입력3종에 max_tokens2048·자연 종료 허용으로 요청하고, 첫 답변 표시 시간과 종료 이유를 별도로 기록한다. 1기동·입력별1회 탐색으로, 기존256토큰 통계에 합치거나 코드 정확도 평가로 사용하지 않는다.

## 재부팅 후 재개

사용자의 계속 진행 요청으로 4개 완료 기동을 보존하고 Qwen r3·Inkling r3부터 재개한다. 중단된 원본 `05-qwen-r3`는 `interrupted-05-qwen-r3`로 보존했다. 재부팅으로 기본값이 된 GPU power/control=auto와 vm.min_free_kbytes=45390을 이전 측정 조건인on·2097152로 복원한다. 120W 모드는 유지됐다. 후속 구간은 kernel journal을 실시간 저장하고 NV_ERR_NO_MEMORY/Xid/panic/OOM-kill 감지 시 현재 실험 컨테이너를 중단한다. buddyinfo/vmstat/meminfo와 boot ID도 보존한다. 3회 중앙값은 서로 다른 부팅 구간을 포함하므로 이를 표시하며, 표본 수 충족을 장기 안정성 통과로 해석하지 않는다.

# Qwen3.8-Flash-Next × NemoClaw-Thor 최적화 — Round 3

## PRD

현재 Thor에서 Qwen3.8-Flash-Next의 더 나은 실측 설정을 찾는다. Round 2의 MTP4 / graph `[1,2,4,5,8]` / FP8 hybrid / Triton dense를 기준으로 삼는다. P512/O256/C1, 고정 입력 6개, warmup 2개, TTFT 포함 요청별 e2e 중앙값의 기준값은 3회 재시작 중앙값 36.4831 tok/s다. 품질 동등성은 아직 입증되지 않았다.

## Architecture

기존 pinned 모델·Docker image와 `thorbench.runner` 측정 경로를 재사용한다. 기존 여섯 측정 모듈과 Round 2 산출물은 보존한다. 새 설정과 재생 검사는 별도 파일과 `runs/round3-20261107`에 기록한다. GPU 서버·튜너는 한 번에 하나만 실행하며, 각 실행 뒤 기존 종료·메모리 회복 검사를 적용한다.

## System design

- 기준선 포함 최대 6개 서버 설정을 선별한다. 실행 단계 예산은 GPU 작업 시작부터 약 3시간, 대규모 모델 추가 다운로드와 유료 API 사용은 없다.
- 첫 기준선은 기존 측정과 동일한 P512/O256/C1이다. 한 번에 한 요인만 바꿔 선별하고, 개선 후보와 기준선은 서로 다른 3회 재시작으로 확인한다.
- 실제 chat/replay와 upstream sgbench는 별도 workload다. upstream의 46.7 tok/s는 5종 문항·xhigh thinking·token-weighted 집계이며 기준선 36.48과 직접 비교하지 않는다.
- GPU 오류, 수치 정확도 실패, 메모리 guard 또는 반복 이득 부재 시 해당 경로를 중단한다. 알려진 동일 실패를 무조건 반복하지 않는다.

## Tech doc

첫 병목 후보는 FP8 dense GEMM이다. upstream은 `CutlassFp8BlockScaledMMKernel`을 선택했으나 현재 하네스는 과거 SM110 Xid43 방지를 위해 이를 제외한다. 같은 image·kernel·shape의 실패인지 소스와 기록을 감사한 뒤 다음 실험을 결정한다. 대안은 설치된 Triton 커널의 제한된 설정 탐색이며, FP32 기준 수치 검증과 비대상 M에 대한 기본 설정 보존이 필요하다.

추가 후보는 full draft vocabulary, PLE prefetch, C4의 verify batch에 맞는 CUDA graph다. 각 후보는 근거·실행 인자·결과·탈락 이유를 기록한다. 수치 커널 변경은 독립 오라클을 통과해야 하며, 서버 설정은 작은 한국어·JSON·계산·코드 구조·검색 재생 검사를 통과해야 권장 후보가 된다. 이 소규모 검사는 일반 모델 품질 벤치마크를 대체하지 않는다.

## Task list

- [x] upstream pinned commit과 기존 환경/측정 설정 대조
- [x] 현재 기준선 재측정: 36.6078 tok/s, 6요청 유효·이전 출력 hash 6/6 일치·release 완료
- [x] CUTLASS 지원/실패 이력 및 Triton 튜너 조사: 실제 수치 검증 완료, Triton 두 측정법에서 최종 채택 후보 0
- [x] 재생 검사를 테스트 먼저 작성하고 구현·독립 리뷰
- [x] 근거 있는 후보 선별 실측: 기준선 포함 실제 5개 설정
- [x] CUTLASS 대화 기준선·CPU+CUTLASS 선정 후보 세 재시작 및 재생 검증
- [x] 재현 명령·결과·미해결 한계를 정리하고 GPU 해제·CPU/메모리/전원 정책 복원 확인

최선은 이 범위에서 검증한 설정을 뜻한다. 탐색하지 않은 모든 조합의 전역 최적이라고 주장하지 않는다.

**21:00 KST 추가 후보:** 실제 활성 요청 중 CPU가 주로 972 MHz에 머무는 tegrastats 근거로 CPU 최소 주파수만 기존 최대값 2.601 GHz로 올리는 후보를 추가한다. GPU/EMC/governor/최대 주파수는 바꾸지 않는다. 이는 아래 과거 후보표에 더해 무제한 실행한다는 뜻이 아니며, 최대 6개 설정·전체 시간 예산 안에서 낮은 우선순위 후보를 대체한다. min 변경 전 백업·변경 intent를 영속화하고 완료·오류 후 원래 값으로 복원한다. 범용 jetson_clocks는 여러 요인을 함께 바꾸므로 이 실험에 쓰지 않는다. 도구 계획, 수정 후 독립 리뷰.

**20:51 KST 시점의 실행 순서(역사 기록):** CUTLASS 첫 고정 길이 e2e는 36.5329로 기준선 36.6078 대비 −0.20%였다. B/C chat·sgbench 측정 뒤, 현재 B의 thinking-off 속도 비교를 진행한다. Triton 설정표 F는 cold-eager와 별도 cold-graph 방법 모두 최종 승자 0개였으므로 overlay 이미지를 만들거나 모델 벤치를 실행하지 않았다. 다음 C5는 thinking-off code 입력의 높은 수락률에서 MTP5가 유리할 수 있다는 가설이며, 기존 Round2의 block48 정렬 지식을 재사용한다. M=6의 실제 5개 weight shape 수치 preflight를 준비하되 B chat 종료 후 별도 GPU 승인에서만 실행하고, 통과한 뒤에만 C5 전체 모델 실행을 검토한다. 시간과 결과에 따라 후속 후보를 생략하며 기준선 포함 실제 서버 설정 최대 6개를 유지한다. F 실제 결과, M6 준비 계획.

## 22:40 KST 실행 종료

약 19:45–22:40 KST의 GPU 실행 예산 안에서 모델 재기동 15회와 측정 요청 314개를 마쳤다. 실제 설정은 Triton MTP4, CUTLASS MTP4, CUTLASS MTP5/block48/graph6, CPU+Triton MTP4, CPU+CUTLASS MTP4의 5개다. CUTLASS 대화의 원래 CPU 정책 및 CPU 고정 후보를 각각 세 재시작으로 비교했으며, CPU+CUTLASS 고정 길이도 세 재시작을 완료했다. CPU+Triton 고정 길이 단회 38.0148은 반복 품질 검증을 마친 권장값과 구분한다.

선정 후보는 고정 길이 중앙값 37.8314 tok/s, thinking-off 대화 중앙값 62.6829 tok/s, 고정 품질 12문항×3회 통과다. 고정 길이 40 tok/s 목표는 미달이다. CPU·메모리·GPU 전원 정책을 복원했고 GPU 정상·벤치 컨테이너 종료를 확인했다. 최종 설정/측정표는 [설정 요약](ROUND3-SETTINGS.md)과 [결과](ROUND3-RESULTS.md)에 정리했다. CUTLASS MTP3, full vocabulary, PLE off, 새 C4 graph는 이 사이클에서 실행하지 않았다.

## 21:44 KST 시점 단계(역사 기록)

CUTLASS MTP4 대화의 최초 1회와 추가 첫 재시작이 완료되어 실제 서버 2회가 유효하며, 전체 세 번째를 진행 중이다. 기준 CPU 최소값 972 MHz에서 반복한다. CPU 단독 고정의 첫 screen은 38.0148 tok/s(+3.84%), 출력·spec counters 6/6 동일이지만 단회 결과다. 다음 추가 설정은 CUTLASS MTP4 + CPU 최소값 고정 한 가지로 제한한다. 해당 후보의 고정 길이 및 대화 반복을 확인하고 새 vocabulary/PLE/C4 graph 후보는 이번 사이클에서 실행하지 않는다. 기준선 포함 실제 설정 수는 현재 4개, 예정 후보 포함 5개로 최대 6개 한도 이내다. 전체 GPU 실행 예산은 최초 시작 19:45 KST부터 약 3시간이며 남은 시간에 따라 미완료 검증은 그대로 표시한다.

## 20:05 KST 시점 후보 재정렬(역사 계획)

현재 pinned 이미지의 실제 SM110 block FP8 GEMM이 31/31 수치 조건을 통과했다. 따라서 Triton 설정표 탐색은 보류하고 CUTLASS를 먼저 측정한다. 첫 전체 모델 기동 로그도 해당 커널 선택을 확인했다. 첫 e2e 결과는 아직 없으며 다음 후보를 미리 정한다.

| 후보 | 비교 기준 | 가설 |
|---|---|---|
| B: Triton MTP4/graph5 | 기존 기준선 | 당일 재현성 확인 |
| C: CUTLASS MTP4/graph5 | B | dense GEMM 경로만 변경 |
| C3: CUTLASS MTP3 | C (MTP4) | 커널 비용 변화 후 draft 길이 재탐색, graph set 유지 |
| C5: CUTLASS MTP5/block48/graph6 | C (MTP4) | 긴 제안의 수락 이득이 단계 비용을 상쇄하는지; 필요한 ring/block 및 graph 크기 변경을 명시 |
| V: CUTLASS MTP4/full vocabulary | C (MTP4) | 제안 head의 코드용 축소 범위 영향 |
| G: CUTLASS MTP4/graph20 | C (MTP4)의 동일 동시성 4 workload | 실제 동시성 검증 batch 포착 효과 |

최대 6개 설정 한도는 유지한다. C5는 M=6 추가 수치 확인 후에만 시도한다. 후보 시간이 부족하면 C5/V/G를 생략해 기준선·승자 반복과 정답 검증 예산을 지킨다. 당시 PLE prefetch 및 Triton 튜너 후보를 보류했으나, 이후 Triton 튜너 자체는 두 방법으로 실행해 채택 후보 0개를 확인했다. 모델용 overlay는 실행하지 않았다. `optimize --suite c4`는 기존 full suite 중 P512/O256/C4와 P2048/O256/C4만 실행하고 별도 suite identity를 남긴다. 3시간은 전체 실행에 대한 운영 예산이며, 개별 CLI의 restart 사이 예산 검사만으로 강제되는 제한이 아니므로 진행자가 시작·남은 시간을 확인한다.

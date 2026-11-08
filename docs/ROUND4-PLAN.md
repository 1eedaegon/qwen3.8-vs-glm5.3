# Qwen3.8-Flash-Next Thor 최적화 — Round4

2026-11-07 23:03 KST. 사용자의 계속 진행 요청에 따른 후속 실험이다.

## PRD

직전 검증점인 CPU 최소2601 MHz + CUTLASS + MTP4 + graph `[1,2,4,5,8]`에서 더 나은 단일 요청 설정을 찾는다. 주 지표는 고정 P512/O256/C1 요청 e2e 중앙값이며 Round3 세 재시작 중앙값은 37.8314 tok/s다. thinking-off 대화 pooled 속도 62.6829 tok/s는 별도 보조 workload로 유지한다. 합격 목표인 고정 길이 세 재시작 각각 40 tok/s는 변경하지 않는다.

## Architecture

고정 이미지·모델·기존 여섯 측정 모듈·optimize/chatrun/replay/sgbench와 검증된 CPU helper68889ff를 재사용한다. Round3 driver를 새 경로에 복사해 이미 구현된 cutlass-mtp3와 cutlass-full-vocab만 허용목록에 추가한다. 기존 실행·소스·실패 기록은 수정하지 않는다. 모든 GPU 작업은 root가 한 번에 하나만 수행하고 단계마다 release와 CPU 복원을 확인한다.

## System design

- 예산: 기준선 포함 최대4개 설정, 첫 GPU 실행부터 약2시간, 유료 API·추가 대형 모델 다운로드 없음.
- 최초 현재 기준선 단회 재측정 → CPU+CUTLASS MTP3 단회 → full vocabulary 단회 → CPU+CUTLASS MTP5/block48/graph6 순서로 최대4개 설정을 선별한다. MTP5는 필수 block/graph를 함께 바꾸는 묶음으로 표시한다.
- 기존 graph에 MTP3 verify M4가 포함되고 실제 이미지의 M4 수치 검증이 이미 통과했다. MTP 수 외 옵션은 유지한다.
- Full vocabulary는 기존 47,149행 draft projection의 제한 해제이며 비용 증가와 수락률을 함께 측정한다. 속도 향상을 미리 가정하지 않는다.
- PLE prefetch-off는 이번 우선순위에서 제외한다. 기존 decode는 행수512 미만으로 이미 page advice를 생략해 주로 prefill/TTFT 실험이 된다. 새 GPU clock 후보도 활성 주파수 계측 근거가 없어 제외한다.
- 유망 후보는 총3회 새 서버로 확인하고 품질12문항 및 동일 chat/default/off로 검증한다. 비교는 기존 승자와 수행하며 단회 최대값으로 승격하지 않는다.
- 개선이 없으면 기존 권장점을 유지한다. 시간·메모리·정확성·GPU 오류 조건에 따라 미실행 항목을 명시한다.

23:38 KST 선별 후: MTP3는37.0989, full-vocab은27.5424, MTP5는37.8742 tok/s였다. 당일 기준37.7284 대비 MTP5의+0.39%는 작고 wall aggregate/최저 요청은 악화되어 두 새 서버를 더해 반복 확인한다. 자연 종료 대화는 MTP3와 MTP5를 각각 먼저 한 번 검사하고 현재 MTP4 대조를 추가한 뒤, 유망 후보만 총세 재시작으로 확인한다. Full-vocab은 고정 길이27% 회귀로 후속 반복 우선순위에서 제외한다. 같은4개 설정과 전체2시간 한도를 유지한다.

23:54 KST: MTP5 세 재시작 중앙값37.8742는 이전 MTP4 중앙값보다+0.11%뿐이고 전체 처리량·느린 입력은 악화됐다. 시간 예산 내 MTP4 기준선도 새 서버 두 번을 더해 이번 라운드의3대3 대조를 만든다. 새 설정을 추가하지 않으며 대화 선별/반복과 남은 시간을 함께 확인한다.

2026-11-08 00:41 KST: 고정 길이 MTP4/MTP5는 이번 라운드에서 각각3재시작을 완료했고, MTP4의 중앙값·wall aggregate·느린 입력 결과를 근거로 기본 권장을 유지한다. MTP3/MTP5 단회 대화와 새 MTP4 대조도 완료했다. MTP5의 off 평균 이득은 새 대조 대비+1.73%이며 작업별 퇴행이 있어 마지막 두 새 서버로 확인한다. 이 `mtp5-chat-confirmation` 완료 후 추가 설정 탐색을 닫고 전체 집계·환경 복원을 확인한다. 모델 작업은 기존4개 프로필 및 약2시간 범위 안에서 마무리한다.

## Tech doc

Screen: 정확512 input/256 output, C1, context1024, temperature0/seed20261104/ignore_eos, warmup2와 측정6. Chat: context4096, 기존 quality12→default10→off10 순서, 자연EOS. 출력·reasoning·usage·종료 이유는 기존 raw 형식으로 보존한다. Screen은 요청별 전후 speculative counter 차이, chat은 server log의 구간 counter만 있으며 chat의 요청별 수락률을 추정하지 않는다. 품질12 반복은 일반 모델 품질 벤치가 아니다. 현재 GPU idle sysfs cur_freq가 policy maximum보다 높게 보고돼, 실제 활성 요청의 tegrastats 없이 GPU 클럭 최적화 근거로 사용하지 않는다. GPU/EMC/전력 모드는 이번 선별에서 유지한다.

새 driver는 테스트 먼저 작성하고 기존 lifecycle 회귀검사 및 coverage80% 이상, 독립 검토 후 사용한다. CPU minimum 외 policy를 변경하지 않고 finally 복원, 실패와 후속 복구는 별도로 기록한다. source manifest와 CPU helper hash·측정 핵심 hash를 실행마다 확인한다.

## Task list

- [x] 기존 환경·GPU 정상·원본 CPU 정책·디스크 여유 확인
- [x] 기존 구현 재사용과 다음 후보 근거 조사 시작
- [x] 현재 기준점 재측정: 37.7284 tok/s, 6요청 유효·release·CPU 복원 완료
- [x] Round4 driver의 최소 허용목록 변경·테스트70개·coverage89.63%·독립 검토2건
- [x] 네 후보의 고정 길이 단회 선별 및 이전 승자 대비 비교
- [x] 유망 후보 반복·품질 확인: MTP4/MTP5 screen 각각3회, MTP5 chat3회, MTP3와 새 MTP4 chat 각1회
- [x] 결과·재현 명령·미실행 범위·환경 복원 확인: 13서버208요청, 원본7정책·메모리·GPU 정책 복원 및 기존agent-app 보존

2026-11-08 01:01 KST 종료. 첫 GPU 실행부터 약1시간56분 안에4개 설정의 측정과 마지막 복원을 마쳤다. 고정 길이 기본은MTP4, MTP5 thinking-off는 작업별 장단점이 있는 선택지로 남긴다. [최종 가이드](FINAL-GUIDE.md), [결과](ROUND4-RESULTS.md).

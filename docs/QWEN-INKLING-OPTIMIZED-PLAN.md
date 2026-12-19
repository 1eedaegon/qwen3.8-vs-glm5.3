# Thor Qwen / Inkling 최대 성능 후보 비교 — 2026-11-30

목적: 현재 Thor에서 **측정한 후보 중** 단일 사용자 코드+대화에 가장 빠른
설정을 선정한다. 전역 최적, 동등 정확도, 장문 최대 용량을 증명하는 실험은 아니다.
기존 11월 26일 비교와 다른 프로토콜이며 수치를 직접 합산하지 않는다.

## 설계와 탐색 예산

- 같은 입력 3개: 한국어 대화, Python LRU 구현, 약 11K 토큰 문서.
- C1 / text only / context 32768 / batch 8192 / prefix cache off.
- KV pool: Qwen 8GiB, Inkling 20GiB. Inkling은 batch8192의 KV+conv-state 계획에서
  17.77GiB 최소 용량이 요구되어 최초 8GiB 설정이 요청 실행 전에 거부됐다.
  해당 실패 로그를 보존하고 Inkling만 20GiB로 조정한다(커널/OOM 오류 없음).
- 요청마다 실제 tokenizer 입력 수 기록. 다른 모델의 token/s는 문자열 처리 속도와 다르다.
- fixed: 1024 토큰, min=max, ignore_eos. reasoning+content 합산 생성 처리량.
- natural: max4096, EOS 허용. 첫 reasoning / 첫 content / 전체 종료를 분리한다.
- Qwen thinking=false, Inkling reasoning_effort=none. Inkling이 실제로 추론을
  생략한다는 뜻은 아니다. 원문 reasoning/content를 저장한다.
- 같은 pinned 이미지·가중치 사용. 이미지 재빌드/다운로드/드라이버 교체 없음.
- screening 5개 × 입력별 warmup1 + fixed2 + natural1.
- Qwen MTP3→MTP4; Inkling DSpark7 BF16→FP8 head→FP8 target KV + BF16 draft KV.
  Inkling DSpark 길이 7은 유지한다. 각 단계에서 한 최적화만 바꾼다.
- 선정: 3개 입력별 fixed 전체 응답시간 중앙값의 기하평균 최소. 입력별 동일 가중치.
- 기준 설정과 선정 설정을 각각 새 프로세스에서 재측정한다(최대 4회 추가 기동).
  승자가 기준이면 해당 모델은 동일 설정으로 2회 추가 기동한다.
- 최종 표는 2회 이상 기동한 설정에 한해 재시작별 중앙값을 동일 가중치로 집계한다.
  1차 탐색 선정과 재확인 후 선정이 달라지면 둘 다 기록하고 변동 폭을 명시한다.
- 최대 9회 유효 측정 기동 + 위 캐시 용량 검증 실패 1회, 3시간, 유료 API 없음.
  유효성 실패는 제외하고 이유 기록.

## 검증과 안전

HTTP/SSE 성공, 정확한 출력 토큰 수, 캐시 재사용 없음, 자연 종료 여부와 실제
content를 검사한다. 의미 정확도 전체 검증은 별도이며 속도만으로 공개 기본값을
변경하지 않는다. FP8 head/KV는 출력 정확도에 영향을 줄 수 있다.
실험 제어 함수는 단위 테스트와 회귀 테스트로 확인한다. 실 GPU 실행이 통합 검증이다.

systemd user 서비스에서 실행하고 원시 응답·실행 argv·bootstrap hash·메모리·
커널 로그·boot ID를 저장한다. ComfyUI 큐가 비었을 때 중지하고 정상 종료 시 복원한다.
실 가용 메모리 8GiB 미만 또는 새 Xid/NV_ERR_NO_MEMORY/panic/OOM이면 중단한다.
다른 컨테이너는 건드리지 않으며, 이전 미확정 재부팅 원인 때문에 자동 재시작하지 않는다.

## 근거

- [공식 Inkling vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini)
- [Mjolnir Thor H1 실험/PR85](https://github.com/GoBrrr-ai/mjolnir/pull/85)
- [Qwen 기존 검증](THOR-VALIDATION-FINAL.md)
- [이전 공통 설정 비교](QWEN-INKLING-COMPARISON.md)

공개 H1 설정은 131K에서 보고된 결과다. 이번 약11K 이하 입력에서 이득이 재현되는지
직접 측정한다. 설치 이미지 안에 FP8 KV SM110 경로와 FP8 head 구현이 있는 것을 확인했다.

# 패키지 Qwen 코드·대화 연결 검증

상태: **complete**. 두 프로필의 대화·도구 검사와 종료·메모리 반환·기존 서비스 복원이 모두 통과했다. [보관한 검사 결과](analysis-assets/20261121-thor-container/agent-checks.json) · [복원 확인](analysis-assets/20261121-thor-container/restoration.json).

| 프로필 | 대화 유지 | 파일 수정·도구·테스트 | 종료 정리 |
|---|---|---|---|
| balanced | 통과 | 통과 | 통과 |
| responsive | 통과 | 통과 | 통과 |

코드 검사는 임시 stats.py를 읽고 수정하고6개 고정 테스트를 통과하는 짧은 도구 연결 시험이다. 모델 출력 코드는 네트워크가 없는 읽기 전용 CPU 컨테이너에서 실행한다. 일반 코딩 품질 벤치나 Codex·Claude Code UI 호환성 검증은 아니다. 한국어 대화와 이전 턴의 확인 암호 재현을 별도로 확인한다.

[컨테이너 실행 방법](THOR-QWEN-CONTAINER.md) · [성능 결과와 후보 설정](THOR-VALIDATION-FINAL.md)

각 프로필은4턴 동안 `read_file → write_file → run_tests`를 호출했고, 모델이 고친 파일은6개 고정 테스트와 마지막 독립 재검사를 통과했다. 테스트는 양수·음수·None 제외·generator·빈 입력·None만 있는 입력을 확인한다. 마지막 Qwen·채팅·ComfyUI HTTP는 모두200이었고 실제 Qwen 응답도 확인했다. 기존 채팅 UI는 원래 서버로 복원했다.

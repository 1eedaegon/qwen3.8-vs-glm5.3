# Qwen 재로딩 작업 계획

목표는 기존 추천 Qwen IQ3_XXS + DFlash Q8 n2 구성으로 전환하는 단일 sh 진입점이다. 사용자가 선택한 정리 범위를 적용한 뒤 고정 revision의 본체·초안을 준비하고, 검증된 기존 16K 서비스 lifecycle로 재로딩한다.

## 구성과 작업 순서

1. 설치된 서비스 config와 고정 다운로드 manifest가 같은 가중치·초안을 가리키는지 확인한다. 기본 실행은 모델 파일을 삭제하지 않으며 `--remove-deepseek`를 지정했을 때만 이번 벤치의 DeepSeek revision 폴더를 삭제한다. `--dry-run`은 정리 대상·누락 용량·서버를 보여주고 아무 변경도 하지 않는다.
2. 이 저장소의 알려진 Qwen/GLM foreground 서비스만 SIGTERM으로 종료한다. PID 재사용 방지용 pidfd, 종료 완료 기록, 정책 복원을 확인한다. 외부 서버·벤치 작업은 종료하지 않고 충돌로 보고한다.
3. 포트 잠금을 잡아 정리·다운로드를 직렬화한다. 삭제 경로의 symlink·mount·예상 밖 파일을 거부하고, 다른 모델·측정 원자료는 삭제 대상으로 삼지 않는다.
4. 기존 assets.download_candidate와 고정 size/SHA256을 재사용한다. 검증된 파일은 재사용하고 누락·변경된 파일만 준비한다. 전체 필요 공간과 20GiB 여유를 먼저 확인하며 실패하면 서버를 시작하지 않는다.
5. 기존 local_model.server_command로 Qwen 서비스를 foreground 실행한다. Ready·/v1/models·작은 채팅 요청으로 실제 전환을 확인한다. OpenCode는 기존 `opencode-local.sh qwen`으로 연결한다.

## 검증

먼저 실패하는 테스트를 작성한다. 삭제 경계·symlink·manifest/config 불일치·공간 부족·다운로드 실패 시 시작 방지·정상 서비스 종료를 검증하고 새 모듈 80% 이상 coverage를 확인한다. shell 진입점도 검사한다. 기존 서비스 lifecycle과 자산 다운로드 구현은 교체하지 않는다.

Hub API의 revision/local_dir 계약은 [공식 다운로드 안내](https://huggingface.co/docs/huggingface_hub/main/guides/download)를 확인했으며, 기존 검증 다운로드 코드를 재사용한다. 새 의존성은 추가하지 않는다.

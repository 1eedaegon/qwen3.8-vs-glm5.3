# Codex / Claude Code 로컬 연결 계획

## 요구사항

기존 Thor Qwen 서버를 Codex CLI와 Claude Code에서 차례로 사용한다. 두 shell 실행 진입점을 만들고 실제 파일 읽기·수정·테스트 실행을 검증한다. 사용자의 기존 전역 로그인·설정·staging은 보존한다.

## 구조와 설계

고정 llama.cpp 서버의 Responses API와 Anthropic Messages API를 직접 사용한다. 서버는 기존 `scripts/local-model.sh qwen`의 단일 서버 잠금·16K 컨텍스트·메모리 가드·종료 정리를 재사용한다. 클라이언트별 실행 옵션과 로컬 인증용 더미 값은 실행 프로세스에만 적용한다. 외부 모델로 fallback하지 않는다. 모델 선택은 서버 alias와 일치시킨다.

기존 CLI 전역 스킬·플러그인 때문에 입력이 16K를 초과할 수 있으므로 로컬 모드의 입력 구성을 명시하고 실제 사용 토큰을 기록한다. 권한 우회 옵션은 사용하지 않는다. 읽기·수정·명령 실행은 CLI의 정상 권한 및 sandbox 설정으로 처리한다.

## 기술 검증

기존 고정 llama.cpp revision의 서버 문서, 설치된 CLI 도움말, Codex 설정 스키마를 확인한 후 구현한다. 공통 실행 함수는 표준 라이브러리만으로 구성한다. 테스트를 먼저 작성해 실패를 확인한 뒤 구현하며, 모듈 단위·shell 진입점·실제 CLI 통합 검증을 수행한다. 변경 모듈 커버리지 80% 이상과 코드·보안 검토를 완료한다.

## 작업 순서

1. Qwen 서버 준비 및 두 native API 응답 확인.
2. Codex 실행 구성 구현·단위 테스트·임시 프로젝트 코딩 검증.
3. Claude Code 실행 구성 구현·단위 테스트·별도 임시 프로젝트의 같은 코딩 검증.
4. 실패한 요청과 수정 경위를 보존하고 사용법·실제 검증 한계를 문서화.
5. 테스트 서버 정상 종료·정책 복원·staging 보존 확인.

증거는 `runs/local-clients-20261112/`에 저장한다. Claude Code의 비-Claude 모델 연결은 Anthropic 공식 지원 범위 밖이다. 두 CLI의 성공을 다른 모델·장기 대화·모든 도구의 호환성으로 확대하지 않는다.

## 실행 중 확인한 변경

Codex의 호스트 Bubblewrap이 loopback 설정 및 UID 매핑에서 실패했다. 지원되는 legacy Landlock 경로도 파일시스템 제한 실행을 거부했다. 호스트 정책은 변경하지 않고, 기존 고정 이미지 안에서 Codex를 실행하도록 구성했다. 현재 프로젝트만 쓰기 가능한 bind mount이며 `/nix/store`는 읽기 전용이다. 컨테이너 rootfs는 읽기 전용, 사용자 UID 실행, capability 제거, 2GiB 메모리·CPU 2개 제한을 적용한다. 로컬 API 접근에는 host network를 사용한다. 컨테이너가 실행 격리를 제공하므로 내부 Codex sandbox 모드는 `danger-full-access`다. 호스트에서 이 모드로 직접 실행하는 경로는 제공하지 않는다.

Claude Code는 16K에서 자동 압축을 너무 일찍 시도했다. 로컬 실행 환경에 `DISABLE_AUTO_COMPACT=1`을 적용해 반복을 멈췄고 수동 `/compact`는 유지한다. 초기 실행 로그와 수정된 프로젝트 복사본을 보존하고, 결함이 있는 원본 fixture로 다시 검증했다.

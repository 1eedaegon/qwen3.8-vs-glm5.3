# Qwen을 Codex CLI / Claude Code에서 사용하기

코딩 도구 없이 일반 채팅을 하려면 [브라우저 채팅 실행법과 첫 응답 측정](BROWSER-CHAT.md)을 참고한다.

2026-11-12 KST, 설치된 **Codex 0.166.0 / Claude Code 2.1.318**에서 Qwen IQ3 + DFlash Q8 n2를 각각 연결했다. 별도 변환 프록시 없이 기존 llama.cpp의 Responses 및 Anthropic Messages API를 사용한다. 두 CLI 모두 별도의 임시 프로젝트에서 **파일 읽기 → 평균 함수 수정 → Python 테스트 4개 통과**를 확인했다. 이는 짧은 코딩 과제의 연결 검증이며 모델 간 성능 벤치는 아니다.

## 실행

먼저 서버 터미널에서:

```sh
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
sh scripts/local-model.sh qwen
```

`Ready`가 표시되면 다른 터미널에서 **작업할 프로젝트 폴더로 이동**하고 다음 중 하나를 실행한다:

```sh
# Codex
sh /home/benchmark/workspace/qwen3.8-vs-glm5.3/scripts/codex-local.sh qwen

# Claude Code
sh /home/benchmark/workspace/qwen3.8-vs-glm5.3/scripts/claude-local.sh qwen
```

두 클라이언트는 같은 Qwen 서버를 사용한다. 하나를 종료한 뒤 다른 것을 실행한다. 클라이언트 종료만으로 모델 서버가 종료되지는 않으며 서버 터미널의 Ctrl+C로 종료·메모리 반환을 완료한다.

모델 이름 다음에 각 CLI의 인수를 전달할 수 있다. 예를 들어 Codex 비대화형 실행은 `qwen exec --json '요청'`, Claude Code는 `qwen -p '요청'`이다. Claude Code 비대화형 작업에서 도구 승인이 필요하면 해당 작업에 필요한 `--allowedTools`를 명시한다. 일반 실행에서는 기존 CLI의 승인 절차를 따른다.

실행기는 `/v1/models`의 모델 ID와 `/props`의 실제 컨텍스트가 최소16384인지 확인한다. 서버가 꺼졌거나 다른 모델이면 시작 전에 오류를 낸다. `glm`, `deepseek` alias도 선택할 수 있으나 **이번 두 CLI의 실검증 대상은 Qwen뿐**이다. 서버 모델 전환은 [기존 로컬 서버 사용법](LOCAL-OPENCODE.md)을 따른다.

## Codex 실행 환경

이 Thor의 호스트 Bubblewrap은 `Failed RTM_NEWADDR: Operation not permitted`, UID 매핑은 `Permission denied`로 실패했다. 따라서 `codex-local.sh`는 **Codex 클라이언트만 Docker 컨테이너에서 실행**한다. Qwen 모델은 기존 호스트 서버에 한 번만 로드된다.

- 현재 프로젝트를 동일한 절대 경로에 쓰기 가능하게 마운트한다. 파일 수정 결과는 호스트 프로젝트에 남는다.
- 호스트 `/nix/store`는 읽기 전용으로 마운트해 설치된 Nix Codex 실행 파일을 사용한다. 호스트 로그인 파일과 사용자 홈은 마운트하지 않는다.
- 기존 설치 이미지 SHA를 고정하고 `--pull=never`를 사용한다. 추가 모델·이미지 다운로드는 하지 않는다.
- 컨테이너 rootfs는 읽기 전용이며 사용자 UID로 실행한다. capability 제거, `no-new-privileges`, 메모리2GiB·CPU2개·PID256 제한을 적용한다.
- 외부 격리를 컨테이너가 담당하므로 **컨테이너 내부 Codex에는 `--sandbox danger-full-access`**가 적용된다. 파일 쓰기는 프로젝트 및 컨테이너 임시 디렉터리에 한정된다. 직접 호스트 Codex를 이 모드로 실행하는 스크립트가 아니다.
- 모델 서버의 localhost 접근을 위해 host network를 사용한다. 네트워크 차단 sandbox는 아니다.
- 컨테이너 홈은 임시 메모리 파일시스템이다. 종료하면 CLI 대화 기록도 사라져 다음 실행에서 `resume`할 수 없다. 프로젝트 파일은 보존된다.

이 구성은 현재 Thor 사용자와 설치된 Nix Codex·고정 이미지용이다. Python·Git·Bash를 사용하는 과제를 검증했다. 호스트의 다른 SDK·개발환경이 모두 자동 공유되는 구성은 아니다. 다른 프로젝트의 빌드 도구가 필요한 경우 컨테이너에 해당 도구가 있는지 확인해야 한다. 홈 디렉터리·시스템 루트에서는 실행을 거부한다.

컨텍스트는16384, 자동 압축 기준은12000으로 설정했다. 스킬 목록·플러그인·앱·멀티에이전트·웹 검색은 로컬 모드에서 제외한다. `qwen` 모델 메타데이터가 없어 fallback metadata를 쓴다는 경고와 실험 기능 경고는 남아 있지만, 이번 파일 수정·명령 실행은 정상 완료했다. Codex의 장기 대화 압축은 이번에 검증하지 않았다.

## Claude Code 실행 환경

Claude Code는 호스트에서 `--bare`로 실행한다. 자동 CLAUDE.md 검색·플러그인 초기화·hooks 등을 생략하고, 스킬 명령과 외부 MCP를 제외한다. 제공 도구는 Read, Edit, Write, Bash, Glob, Grep이다. 프로젝트 지침이 필요하면 요청에서 해당 파일을 읽도록 명시한다.

API 주소는 `http://127.0.0.1:18080`, 모델과 보조 모델 alias는 모두 선택한 로컬 모델로 지정한다. 로컬 인증용 임의 값 `local-only`를 사용하며 기존 OAuth 토큰이나 클라우드 provider 선택 변수는 실행 프로세스에서 제외한다. 전역 로그인·설정 파일을 수정하는 코드는 없다.

실제 컨텍스트16384, 요청 출력 제한2048, 추론 비활성화를 설정했다. 초기 실행은 짧은 대화에서도 자동 압축을 반복했으므로 **이 스크립트에서는 자동 압축을 끈다. 수동 `/compact`는 유지**한다. `/context`로 사용량을 확인하고, 한도가 차기 전에 `/compact`하거나 `/clear` 후 요점을 전달한다. 자동 압축이 긴 입력을 처리해 줄 것이라고 가정하면 안 된다.

Claude Code가 로컬 모델의 비용 추정값을 출력할 수 있지만 실제 클라우드 사용료를 측정한 값은 아니다. 이번 요청은 Qwen localhost API로 처리했다. 비-Claude 모델 연결은 Anthropic 공식 지원 범위 밖이며 모든 Claude 기능의 동작을 보장하는 결과가 아니다.

## 실제 검증 결과

| 항목 | Codex | Claude Code |
|---|---|---|
| API | `/v1/responses` | `/v1/messages` |
| 과제 파일 읽기 | 통과 | 통과 |
| `stats.py` 실제 수정 | 통과 | 통과 |
| CLI가 Python 테스트 실행 | 4/4 통과 | 4/4 통과 |
| 검증 문자열 반환 | 통과 | 통과 |
| 최종 CLI 종료 코드 | 0 | 0 |

결함이 있는 `average(values)`의 분모 오류와 빈 목록 처리를 고치는 과제였다. 두 CLI는 테스트 파일을 수정하지 않았다. Codex 컨테이너에서는 프로젝트 외부 파일·호스트 인증 파일이 보이지 않고 rootfs 쓰기가 거부되는 것도 별도 검사했다.

원자료는 로컬 `runs/local-clients-20261112/`에 있다(Git ignore 대상). 첫 native Codex sandbox 실패, 컨테이너 홈 설정 수정 전 실패, Claude 자동 압축 반복 기록도 보존했다.

- Codex 실제 도구 호출과 최종 응답
- Claude Code 실제 도구 호출과 최종 응답
- 컨테이너 격리 검사
- 단위·HTTP 통합 테스트 · 커버리지
- [실행 계획과 변경 경위](LOCAL-CLIENTS-PLAN.md)

새 모듈과 기존 로컬 실행기 테스트57개 통과, 새 모듈 문장·분기 합산 커버리지95.74%, ShellCheck 통과를 확인했다. 실행 진입점은 [`codex-local.sh`](../scripts/codex-local.sh), [`claude-local.sh`](../scripts/claude-local.sh), 공통 구현은 [`local_clients.py`](../thorbench/local_clients.py)다.

참조: [고정 llama.cpp 서버 API](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfe/tools/server/README.md), [Codex provider 설정](https://developers.openai.com/codex/config-advanced/), [Claude gateway 규격](https://code.claude.com/docs/en/llm-gateway-protocol), [Claude 컨텍스트 설정](https://code.claude.com/docs/en/model-config#correct-the-window-for-a-gateway-or-custom-model-id), [수동 압축을 유지하는 환경변수](https://code.claude.com/docs/en/env-vars).

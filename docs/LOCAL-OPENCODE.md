# Qwen / GLM / DeepSeek를 OpenCode에서 사용하기

이 Thor에는 세 모델의 가중치와 고정 Docker 이미지가 이미 설치되어 있다.
Qwen은 IQ3_XXS + DFlash2 Q8 n2, GLM은 IQ1_S + DFlash2 Q8 n5다.
DeepSeek는 UD-IQ1_S + DSpark Q8 n5이며, CPU 배치와 전문가 캐시는 로컬 최종 선정 프로필을 따른다.
설치된 OpenCode 1.19.5의 전역 설정에 `thor-local/qwen`, `thor-local/glm`, `thor-local/deepseek`를 등록했다.

같은 서버에 Codex CLI 또는 Claude Code를 연결하려면 [추가 실행 스크립트와 Qwen 실검증 결과](LOCAL-CLIENTS.md)를 참고한다.

## 디스크 확인 → Qwen 준비 → 재로딩

새 진입점은 `scripts/reload-qwen.sh`다. 추천 Qwen IQ3_XXS + DFlash Q8 n2의 고정 파일을 준비한 뒤 기존 16K 서비스를 실행한다.

```sh
# 변경 없이 삭제 대상·누락 용량 확인
sh scripts/reload-qwen.sh --dry-run --remove-deepseek

# 파일 삭제 없이 공간 확인·누락분 다운로드·Qwen 재로딩
sh scripts/reload-qwen.sh

# 이번 DeepSeek 벤치 가중치 약 217GiB 삭제 → Qwen 준비 → 재로딩
sh scripts/reload-qwen.sh --remove-deepseek
```

`--remove-deepseek`는 `~/.cache/thorbench/models/deepseek/iq1/2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba` 폴더만 영구 삭제한다. 이 옵션 없이 실행하면 모델 파일은 삭제하지 않는다. 삭제 경로에 symlink·mount 또는 예상 밖 파일이 있으면 거부한다. 실제 정리 전에 이 저장소의 알려진 Qwen/GLM 서비스만 정상 종료하고 정책 복원·메모리 반환을 확인한다. 외부 서버나 벤치 작업이 있으면 변경을 중단한다.

DeepSeek 서비스가 실행 중이면 먼저 해당 서버를 Ctrl+C로 종료해야 한다. Qwen 재로딩 스크립트가 DeepSeek 서비스를 자동 종료하지는 않는다. 위 삭제 옵션은 본체 약217GiB만 대상으로 하며, 최적화 실험에서 추가한 DSpark 초안 약7.43GiB는 별도 경로에 남는다.

본체·초안의 revision, 파일 크기, SHA256은 [고정 다운로드 목록](../configs/qwen-local-assets.json)에 있다. 기존 SHA256 검증 영수증과 파일 크기·mtime이 일치하면 재사용한다. 누락되거나 변경된 파일은 기존 검증 다운로드 경로에서 처리하며, 새로 받은 파일은 크기·SHA256을 검사한다. 다운로드 전 전체 누락 용량과 디스크 여유20GiB를 확인한다. 실패하면 서버를 시작하지 않는다.

재로딩은 foreground로 실행된다. `Ready` 이후 아래 OpenCode 연결 명령을 사용하고, 종료는 서버 터미널에서 Ctrl+C를 누른다. 다른 터미널에서 이 스크립트를 다시 실행하면 기존 로컬 서비스를 정상 종료한 뒤 새 서버로 교체한다. 준비 기록은 `runs/qwen-reload-*/preparation.json`, 서버 기록은 출력되는 `runs/local-qwen-*/service`에 남는다.

현재 설치본에서는 Qwen 본체와 초안이 모두 있어 추가 다운로드가 필요하지 않았다. 재로딩 진입점과 기존 진입점 테스트46개 통과, 문장·분기 합산 coverage93.35%, ShellCheck 통과를 확인했다. 모델 전체의 무조건 재다운로드나 전역 Docker prune은 수행하지 않는다.

실제 `reload-qwen.sh`로 Qwen을 띄워 `/v1/models`와 `QWEN_RELOAD_OK` 응답을 확인한 뒤 스크립트를 다시 실행했다. 기존 서비스의 `shutdown_complete=true`, `policy_restored=true`, `cleanup_errors=[]`와 새 서버의 동일 응답을 확인했다. 재로딩 검증 기록. 이번 적용은 여유 공간이 충분해 DeepSeek 삭제 옵션을 사용하지 않았다.

## Qwen 시작

서버 터미널:

```sh
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
sh scripts/local-model.sh qwen
```

`Ready`가 표시되면 다른 터미널에서 작업할 프로젝트로 이동하고 실행한다:

```sh
cd /작업할/프로젝트
sh /home/benchmark/workspace/qwen3.8-vs-glm5.3/scripts/opencode-local.sh qwen
```

클라이언트 스크립트는 현재 작업 폴더를 유지하며 주 모델과 보조 모델을 모두
Qwen으로 선택한다. 16K 문맥에 맞춰 전체 스킬 목록은 기본 제외하고 자동 문맥
압축·오래된 도구 출력 정리를 켠다. 파일 읽기·수정·명령
실행 권한은 변경하지 않는다. 기존 `OPENCODE_CONFIG_CONTENT`에서 명시한
스킬 허용 목록과 압축 설정은 우선하며, 다른 설정도 유지한다.
OpenCode 추가 인수도 모델 이름 뒤에 전달할 수 있다.

## GLM으로 전환

OpenCode를 종료하고 서버 터미널에서 **Ctrl+C**를 누른다. 서버 정리가 끝나
프롬프트가 돌아온 다음 아래 명령을 실행한다:

```sh
sh scripts/local-model.sh glm
```

`Ready`가 표시되면 작업할 프로젝트에서:

```sh
sh /home/benchmark/workspace/qwen3.8-vs-glm5.3/scripts/opencode-local.sh glm
```

OpenCode의 모델 선택만 바꾸는 것은 서버 모델을 교체하지 않는다.
세 모델의 가중치는 디스크에 함께 보관하지만 서버는 하나씩 실행한다.
기존 서버가 있으면 새 서버 기동을 거부하며 기존 서버를 강제로 종료하지 않는다.

## DeepSeek 시작

기존 서버를 종료한 뒤:

```sh
sh scripts/local-model.sh deepseek
# 같은 서버를 직접 실행하는 진입점:
# sh scripts/serve-deepseek.sh
```

`Ready`가 표시되면 작업할 프로젝트에서:

```sh
sh /home/benchmark/workspace/qwen3.8-vs-glm5.3/scripts/opencode-local.sh deepseek
```

프로필은 `runs/deepseek-opt-20261110/selected-profile.json`에 기록한다. 실행기는 본체·초안 검증 영수증, 메모리 사전 검사, 단일 서버 잠금, 실행 중 메모리 감시를 재사용한다. 최종 프로필이 없으면 실행을 거부한다. 로컬 실험 파일이 포함된 현재 작업공간용 스크립트이며, 저장소를 새로 복제한 것만으로 모델·런타임·실험 파일이 설치되지는 않는다.

DeepSeek 로그는 `runs/deepseek-opt-20261110/service-*`에 남으며 Ctrl+C 종료 시 메모리 반환과 정책 복원을 확인한다. 클라이언트는 기존 Qwen/GLM과 같은 스킬·문맥 압축 기본값을 적용한다. [최적화 결과와 비교 조건](DEEPSEEK-OPTIMIZATION-RESULTS.md).

## 설정과 로그

- 전역 설정: `~/.config/opencode/opencode.jsonc`
- provider 설정 사본: [`scripts/opencode-local.json`](../scripts/opencode-local.json)
- API: `http://127.0.0.1:18080/v1`, 모델 ID `qwen`, `glm`, `deepseek` 중 실행 중인 모델
- context 16384, 동시 처리 1개, OpenCode 출력 한도 2048
- 실행 로그: 시작할 때 출력되는 `runs/local-qwen-*/service`, `runs/local-glm-*/service` 또는 DeepSeek `service-*`
- 종료 결과: 위 폴더의 `completion.json`에서 `shutdown_complete`,
  `policy_restored`가 true이고 `cleanup_errors`가 빈 배열인지 확인한다.

`local-only`는 인증 없는 localhost 서버에 전달하는 임의 값이며 외부 API 키가 아니다.
provider 등록은 OpenCode 공식 문서의 [custom provider](https://docs.opencode.ai/docs/providers/#custom-provider)
방식을 따른다. 다른 호스트에서는 모델 경로·고정 interpreter·이미지를 별도로 준비해야 한다.

기존 서비스의 메모리 감시와 정리 절차를 재사용한다. 사용 가능 RAM 4GiB 미만이면
서버 종료를 시도하지만 순간 할당 실패나 드라이버 장애를 완전히 방지하지는 못한다.
OpenCode가 실행하는 빌드·테스트의 메모리는 모델 서버 한도와 별개다.
GLM IQ1 설정의 일반 답변 품질 한계는 [Round6 결과](ROUND6-RESULTS.md)에 기록돼 있다.

## `request 64589 exceeds ... 16384` 오류

입력 길이 초과로 서버가 요청을 거절한 것이다. 메모리 부족 오류는 아니다.
이 장비에서는 기본 스킬 465개의 설명 목록이 시스템 입력을 234,539자로 키웠다.
로컬 실행 스크립트는 스킬 목록을 기본 제외해 같은 조건의 시스템 입력을
26,092자로 줄인다. 앞선 읽기 전용 연결 시험은 스킬도 제외했기 때문에 이
기본 설정 문제를 드러내지 못했다.

같은 짧은 진단 요청을 서버의 chat template과 tokenizer로 비교했을 때
수정 전 63,575토큰에서 수정 후 11,133토큰으로 줄었다. 사용자가 받은
64,589토큰 오류의 원래 대화와는 별도 요청이며, 프로젝트 지침·도구·첨부에
따라 실제 길이는 달라진다.
일반 권한 그대로 새 요청을 보낸 실제 OpenCode 실행도 입력 11,140토큰으로
`THOR_CONTEXT_OK`를 반환했다. 진단 요약,
실제 응답.
수정 후 실행 도우미 테스트 24개 통과, 문장·분기 합산 커버리지 97.85%다.

수정된 `opencode-local.sh`로 OpenCode를 다시 실행하고 `/new`로 새 대화를
시작한다. 이 수정에는 모델 서버 재시작이 필요 없다. 이전에 쌓인 긴 대화는
그대로 이어 쓰지 말고 필요한 요점만 옮긴다. 파일 전체·긴 로그를 한꺼번에
첨부하면 여전히 16K를 넘을 수 있다. 자동 압축은 과대 입력을 무조건 수용하는
기능이 아니며, 최초 시스템 입력이나 단일 대형 첨부도 줄여야 한다.

필요한 스킬만 선택하려면 예를 들어 다음처럼 실행한다:

```sh
OPENCODE_CONFIG_CONTENT='{"permission":{"skill":{"*":"deny","python-patterns":"allow"}}}' \
  sh /home/benchmark/workspace/qwen3.8-vs-glm5.3/scripts/opencode-local.sh qwen
```

스킬 파일이나 전역 OpenCode 설정은 삭제하지 않는다. 일반 `opencode` 실행에는
이 로컬 제한이 적용되지 않는다. `opencode.json`의 context 숫자만 올려도 서버의
실제 16K 제한은 바뀌지 않는다.

## 실제 확인 (2026-11-09)

OpenCode 1.19.5에서 두 모델 모두 별도 임시 폴더의 `SMOKE.txt`를 실제 `read`
도구로 읽고 파일의 식별 문자열을 정확히 반환했다. 이 확인에서는 읽기만
허용했으며, 전체 코드 수정·테스트 과제를 검증한 것으로 확대하지 않는다.

- Qwen OpenCode 응답
- GLM OpenCode 응답
- Qwen 기동 중 GLM 추가 기동은 포트 잠금으로 거부됐고 Qwen은 계속 응답했다.
- 이번 확인 중 최소 사용 가능 RAM은 Qwen 58.84GiB, GLM 23.98GiB였다.
  두 서비스 모두 정상 종료·정책 복원을 확인했고 테스트 종료 후 18080 포트는 비어 있다.
- 실행 도우미 및 기존 lifecycle 관련 테스트 63개 통과, 새 모듈 문장·분기
  합산 커버리지 97.44%, 두 shell 스크립트 ShellCheck 통과.

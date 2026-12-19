# Qwen 채팅에서 ComfyUI 호출

현재 기본 채팅 18780은 일반 Qwen 직접 연결로 복원했다. 아래 ComfyUI 도구 연결은 선택 모드이며, 기본 채팅에 지침을 추가하지 않는다. 선택 모드에서는 Qwen이 등록된 ComfyUI 작업을 실행한다. Qwen 18080과 ComfyUI 8188 사이에 loopback 연결 서버 18781을 두었다. 기존 실행 중인 Qwen 후보 모델과 ComfyUI 모델 설정은 유지한다.

## 사용

새 대화에서 다음처럼 요청한다.

- `ComfyUI에서 사용할 수 있는 워크플로와 현재 상태를 알려줘.`
- `flux_image로 안개 낀 산속 호수 풍경 이미지를 한 장 생성해줘.`
- `방금 생성한 작업의 결과와 이미지 ID를 알려줘.`
- `그 이미지 ID를 참조해서 h3_video로 잔잔한 움직임의 영상을 만들어줘.`
- `작업 ID …의 상태를 알려줘.` 또는 `작업 ID …를 취소해줘.`

접수 즉시 작업 ID와 **상태/결과 보기** 링크가 표시된다. 생성은 별도로 진행되며 결과 페이지가 5초마다 상태를 갱신한다. `queued`와 `running`은 완료가 아니다. 채팅 응답 중지·페이지 새로고침은 이미 접수한 생성 작업을 취소하지 않는다.

| 워크플로 ID | 고정 출력 | 입력 |
|---|---|---|
| `flux_image` | 512×512 이미지, 4 steps | 프롬프트 |
| `moody_image` | 512×768 기반, 1.5배 latent refinement 후 768×1152 | 프롬프트 |
| `h3_video` | 512×768, 107프레임, 24fps, 약 4.46초, 8 steps, 음성 포함 | 프롬프트와 등록 이미지 ID |

H3 입력에는 호수 풍경 이미지 `moody_lake` (먼저 `input/Moody-Lake-HD.png`로 저장) 또는 같은 브라우저 세션에서 생성한 이미지 ID를 쓴다. 채팅에 첨부한 이미지는 Qwen 이미지 인식 입력이며, ComfyUI 참조 이미지로 자동 등록되지는 않는다. 결과는 세션 쿠키로 구분하므로 다른 브라우저·시크릿 창·다른 호스트 주소에서 접근할 수 없다. 쿠키 삭제 시 기존 결과 소유권을 잃는다. 채팅 대화와 생성 결과의 공유/복구 UI는 없다.

## 실행과 복구

Qwen(18080)과 ComfyUI(8188)가 실행된 상태에서 각각 별도 터미널로 실행한다. 이미 떠 있으면 중복 실행하지 않는다.

```sh
sh scripts/comfy-chat.sh
# 다른 터미널에서 선택 모드 UI 실행:
THOR_CHAT_PORT=18782 node "$HOME/.cache/thorbench/browser-chat/runtime/node_modules/vite/bin/vite.js" preview --config scripts/browser-chat-comfy.config.mjs
```

연결 서버는 `127.0.0.1:18781`, 위 선택 모드 브라우저는 `127.0.0.1:18782`로 수신한다. 선택 모드에는 연결 서버가 필요하며, 기본 `scripts/browser-chat.sh`에는 필요하지 않다. Qwen이나 ComfyUI를 자동 재시작하지 않는다. `scripts/local-model.sh qwen`의 기본 설정은 원본 모델이므로 현재 수동 검증 중인 후보를 재현하는 명령으로 혼동하지 않는다.

작업과 세션은 `~/.cache/thorbench/comfy-chat/state.sqlite`에 보관하고 파일 권한은 600이다. 재시작해도 소유권과 진행 작업 ID는 유지된다. 같은 상태 파일을 쓰는 연결 서버의 중복 실행은 잠금으로 막는다. 제출 응답이 유실된 `unknown` 작업은 중복 생성하지 않고 조회를 계속한다. ComfyUI의 history/queue에서도 확인되지 않으면 운영자가 실제 작업 유무를 확인해야 한다. 상태 DB를 지우는 방식으로 재제출하지 않는다.

허용 접속 호스트는 `configs/comfy-chat-access.json`이다. IP가 바뀌면 운영자가 수정 후 연결 서버를 재시작한다. 템플릿은 `configs/comfy-chat-registry.json`의 SHA256으로 고정한다. 길이·해상도 변경은 템플릿과 해시를 함께 검토·수정하고 메모리를 재검증해야 한다.

이전 직접 채팅 프록시로 돌아가려면 웹 프로세스를 종료한 뒤 다음을 실행한다. 기존 Qwen/ComfyUI 프로세스에는 영향이 없다.

```sh
node "$HOME/.cache/thorbench/browser-chat/runtime/node_modules/vite/bin/vite.js" preview --config scripts/browser-chat.config.mjs
```

## 범위와 메모리

허용 도구는 `comfy_list_workflows`, `comfy_status`, `comfy_generate`, `comfy_result`, `comfy_cancel` 다섯 개다. 클라이언트가 보낸 도구 정의는 전달하지 않고 이 목록으로 대체한다. 임의 셸·파일·외부 URL·워크플로 JSON·노드 설치 API는 노출하지 않는다. 취소는 세션 소유 작업 ID에 대한 원자적 취소 API만 사용한다. 직접 접속하는 ComfyUI 8188의 기존 권한을 제한하는 변경은 아니다.

ComfyUI에 실행/대기 작업이 있거나 호스트 가용 메모리가 16GiB 미만이면 새 생성을 보류한다. 생성 중 2초 간격으로 확인하여 8GiB 미만이면 연결 서버가 접수한 해당 작업만 취소 요청한다. 이 값은 통합 메모리 기준이며 GPU 할당을 강제로 제한하는 기능이 아니다. 급격한 할당이나 취소 반영 지연에 따른 OOM 가능성을 없애지는 못한다. 수동 ComfyUI 작업은 이 감시의 취소 대상이 아니다.

해상도와 길이를 비교할 때 `가로×세로×프레임 수`는 작업량을 가늠하는 참고값이다. 모델 가중치·시간축 attention·음성·VAE decode 때문에 실제 최대 메모리와 비례한다고 보장하지 않는다. 현재 검증된 H3 설정을 넘어서는 긴 영상이나 자동 멀티샷 기능은 추가하지 않았다.

브라우저는 기존과 같이 신뢰하는 LAN용이며 별도 사용자 로그인은 없다. 동일 출처·허용 Host·세션 소유권 검사는 로그인 인증의 대체물이 아니다. 스트림 재연결 API는 제공하지 않으며, 끊긴 채팅은 새 요청으로 상태를 조회한다.

## 검증

- 입력 거부, 템플릿 해시, 소유권, 중복 제출 방지, 메모리 제한, 취소 범위, SSE와 HTTP 실패 경로를 단위/통합 테스트로 확인한다.
- 실제 Chromium에서 Qwen → `comfy_generate` → FLUX 512×512 풍경 이미지 → 결과 페이지 표시를 확인했다. 다른 세션의 결과 접근은 404, 브라우저 JavaScript 오류는 0개였다.
- 이번 실제 생성 E2E는 FLUX 기준이다. H3/음성은 기존 독립 워크플로 실행 기록과 연결 정책 테스트를 사용하며, 이번 연결 서버를 통한 실제 H3 생성은 별도로 측정하지 않았다.
- 원자료: `runs/comfy-chat-20261113/browser-e2e.json`, `browser-submission.png`, `browser-result.png`, `validation.json`. 자동 검증은 `tests/test_comfy_bridge.py`, `tests/test_comfy_chat.py`, `tests/test_comfy_http.py`, `tests/browser-chat.test.mjs`.

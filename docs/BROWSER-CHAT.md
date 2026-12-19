# 브라우저에서 Qwen 채팅

Qwen 서버가 준비되면 별도 터미널에서 웹 UI를 실행한다.

```sh
sh scripts/local-model.sh qwen
# Ready 이후 별도 터미널에서:
sh scripts/browser-chat.sh
```

브라우저에서 http://127.0.0.1:18780 을 연다.

## 첫 응답이 느린 이유와 실제 측정

모델 로딩과 첫 토큰 대기를 구분한다. 모델을 새로 띄울 때의 디스크 읽기·초기화는 요청 자체의 지연과 별개다. 질문을 보내면 시스템 지침과 이전 대화까지 먼저 처리한 뒤 답변을 생성한다. 반복되는 입력은 KV 캐시가 재사용될 수 있지만 모든 질문에 같은 효과가 보장되지는 않는다.

2026-11-12, 이미 실행 중인 Qwen에 도구 없이 같은 한국어 질문을 세 번 보냈다. 입력 28토큰, 출력 최대 64토큰, temperature 0, thinking off, 스트리밍 조건이다.

| 요청 | 첫 본문 토큰 | 64토큰 응답 소요 | 재사용 입력 토큰 |
|---|---:|---:|---:|
| 이번 측정의 첫 요청 | 0.586초 | 3.575초 | 0 |
| 동일 질문 두 번째 | 0.167초 | 3.118초 | 24 |
| 동일 질문 세 번째 | 0.132초 | 3.088초 | 24 |

이는 모델을 새로 켠 직후의 cold-start 측정이 아니다. [이전 네 모델 벤치](FOUR-MODEL-BENCHMARK-RESULTS.md)의 Qwen 서버 기동 중앙값은 76.87초, 워밍업 후 512토큰 입력의 TTFT는 1.945초였다. 이전 속도 벤치는 컨텍스트 1024 조건이므로 현재 16K 서비스와 직접 동등 비교하지 않는다.

OpenCode·Codex·Claude Code는 질문 외에도 도구 설명과 프로젝트 지침 등을 함께 보낸다. 기존 [OpenCode 진단](LOCAL-OPENCODE.md)에서는 정리 후에도 입력이 11,140토큰이었다. 따라서 일반 브라우저 채팅보다 첫 응답이 오래 걸릴 수 있다. 브라우저를 붙이는 것 자체가 모델 생성 속도를 높이는 것은 아니다. 초기 지연과 생성 중 속도, 서버 대기열, 긴 입력을 따로 확인해야 한다.

## 설치와 검증

- UI: [공식 llama-ui](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfe/tools/ui/README.md)의 사전 빌드 배포본 재사용. [공식 CMake 다운로드 경로](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfe/scripts/ui-assets.cmake)의 Hugging Face bucket에서 받은 archive의 게시 SHA256을 검증했다.
- 고정 archive SHA256: `75ee8d2f0b70c2338af2cfced9587e41357aaec78f2aa0452d5ad688edf96382`.
- 설치 캐시: `~/.cache/thorbench/browser-chat/`. `receipt.json`에 원본 주소·크기·SHA256을 보존했다. 수신 당시 `latest`를 받은 뒤 해당 hash 디렉터리로 고정했으며 실행 시 업데이트하거나 다운로드하지 않는다.
- 실행기: Vite `7.3.7`의 정적 preview·SPA fallback·스트리밍 proxy를 재사용. 현재 설치본 기준 추가 캐시 약45MB(브라우저 시험용 Playwright 포함). 모델 다운로드 없음.
- 기본 `/v1`, `/props`, `/slots`는 Qwen 18080으로 직접 전달한다. UI와 모델 서버는 별도 프로세스다. 현재 사용자의 설치 캐시에 의존하므로 저장소 복제만으로 다른 머신에 설치되지는 않는다. 캐시가 없으면 실행기가 오류를 내고 종료한다.
- 원격 접속 검증: `THOR_CHAT_TEST_URL=http://127.0.0.1:18780 node --test tests/browser-chat.test.mjs`로 화면·모델 메타데이터·스트리밍 3개 테스트를 통과했다. 테스트는 Thor 호스트에서 LAN IP를 통해 수행했으며 다른 장치의 방화벽·라우팅까지 확인한 것은 아니다.
- 통합 테스트: `node --test tests/browser-chat.test.mjs` (Qwen·웹 서버가 실행된 상태에서 수행). 화면·SPA URL·모델 메타데이터·실제 스트리밍 답변 3개 테스트를 확인했다.
- 실제 Chromium 브라우저에서 한국어 질문 → 답변 표시 → 새로고침 후 대화 유지까지 확인했다. JS 오류·외부 네트워크 요청은 없었다. UI 기본 도구 설명(get_datetime/get_info)은 요청에 포함되지만 서버 파일·명령 실행 도구는 활성화하지 않았다.
- 원자료: `runs/browser-chat-20261112/short-chat-latency.json`, `tests-red.txt`, `tests-green.txt`, `browser-e2e.json`, `browser-chat.png`.

최초 텍스트 UI 연결 때는 모델 서버를 재시작하지 않았다. 이후 이미지 입력을 활성화하면서 Qwen을 재시작했다. 전역 Codex·Claude·OpenCode 설정은 수정하지 않았다.

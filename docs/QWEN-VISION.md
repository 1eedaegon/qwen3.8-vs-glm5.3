# Qwen 이미지 입력

기존 Qwen3.8-Flash-Next IQ3_XXS에 동일 리비전의 `mmproj-F16.gguf`를 연결한다. 모델 원본은 그대로 사용한다. 브라우저 채팅은 http://127.0.0.1:18780 이며 이미지 첨부 후 내용·장면을 질문한다.

## 실행

```sh
sh scripts/local-model.sh qwen
sh scripts/browser-chat.sh
```

각 실행기는 별도 터미널에서 실행한다. 이미 켜져 있으면 주소만 열면 된다. Qwen 기본 실행은 `configs/qwen-local.config.json`과 `configs/qwen-local.native.json`을 사용한다. 16K 컨텍스트·동시 처리1개·기존 메모리 가드는 유지한다. 원래 벤치 설정은 변경하지 않았다.

현재 고정 llama.cpp에서 **DFlash2와 이미지 입력을 함께 사용하면 HTTP500이 발생**했다. 로그는 `non-consecutive token position`, `failed to process speculative batch`였다. 가속기의 draft KV 위치가 이미지 입력과 맞지 않는 오류이며 OOM은 아니었다. 따라서 기본 이미지 지원 실행에서는 DFlash를 비활성화한다. 이 모드의 텍스트 속도에 이전 DFlash 벤치 수치를 적용하면 안 된다.

텍스트 코딩의 기존 DFlash2 Q8 n2 가속을 사용하려면 현재 Qwen 터미널에서 Ctrl+C 후 정리가 끝나길 기다리고 다음처럼 실행한다. 두 모드의 포트가 같으므로 동시에 켜지 않는다:

```sh
sh scripts/local-model.sh qwen --text-only
```

`reload-qwen.sh`는 기본 이미지 지원 모드로 돌아온다. 이미지 모드에서도 일반 텍스트 및 기존 도구 호출 API를 사용할 수 있지만, Claude Code/Codex 전체 편집 작업의 이전 검증은 DFlash 텍스트 모드에서 수행됐다.

## 설치

- [고정 GGUF 리비전](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/766911a6b7369840a91dbcd95f9f997acaab6cd6): `mmproj-F16.gguf`, 904,004,000 bytes(약862MiB).
- SHA256: `1f7b7f0b984cf065c604360c29c8098362ed61b290db0ff12c6f360bb1a8a980`.
- 저장 위치: `~/.cache/thorbench/models/qwen/mmproj-f16/766911a6b7369840a91dbcd95f9f997acaab6cd6/`.
- 다운로드 메타데이터는 `configs/qwen-vision-assets.json`, 검증 영수증은 모델 폴더의 `verified.json`에 있다.
- [llama.cpp 공식 문서](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfe/docs/multimodal.md)의 `--mmproj` 방식을 재사용한다. projector는 기본 GPU offload다.
- 모델 파일을 다시 받아야 한다면 프로젝트 루트에서 설치된 Python 환경으로 기존 다운로드 기능을 실행한다:

```sh
python3 - <<'PY'
import json
from pathlib import Path
from thorbench.assets import download_candidate
for item in json.loads(Path('configs/qwen-vision-assets.json').read_text()):
    print(download_candidate(item, Path.home() / '.cache/thorbench'))
PY
```

이 Python 환경에는 `huggingface_hub`가 필요하다. 원본 LLM 가중치 복구는 기존 `reload-qwen.sh`가 담당한다.

Qwen의 이 projector는 시각 입력용이다. 서버가 보고하는 capability는 vision/video=true, audio=false이며 mmproj를 붙였다고 음성 인식이 추가되는 것은 아니다. 실제 영상 입력은 이번에 검증하지 않았다. 이미지 생성은 [ComfyUI/FLUX.2](IMAGE-GENERATION.md)에서 별도로 수행한다.

## 실제 검증 (2026-11-12)

- 이미지 지원 모드에서 `/props`: vision=true, video=true, audio=false.
- 512×512 이미지 한 장을 API로 보내 오두막·호수·나무·산을 설명하는 응답을 받았다. HTTP200, 입력283토큰, 출력64토큰, 전체7.18초, 출력 생성14.11 tokens/s. 단일 요청이며 일반 성능 벤치를 대체하지 않는다.
- LAN 주소를 통한 Chromium에서 이미지 첨부 → 스트리밍 답변 → 새로고침 후 대화 유지까지 성공했다. JS 오류와 외부 네트워크 요청은 없었다. 브라우저 기록17.5초에는 앞선 API 요청의 대기 및 새로고침 검증이 포함되므로 모델 지연으로 비교하지 않는다.
- 기존 텍스트 UI/API 회귀 테스트3개와 Python 테스트100개 통과. 변경 대상 실행 모듈 커버리지95%.
- 테스트 전후 `/proc/vmstat`의 `oom_kill`은2로 동일했다. 장기 부하나 여러 대형 이미지의 안전성을 보장하는 측정은 아니다.
- 원자료: `runs/qwen-vision-20261112/image-query.json`, `browser-image.json`, `browser-image.png`, `image-query-dflash-failure.json`, `review.json`.
- 현재 서비스 로그: `runs/local-qwen-1bj55tla/service/`. 실패한 DFlash 조합은 `runs/local-qwen-j9adgkw9/service/`에 보존했고 정상 종료·메모리 정책 복원까지 확인했다.

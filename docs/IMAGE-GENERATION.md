# 로컬 이미지 생성

ComfyUI v0.45.0에 **FLUX.2 Klein 4B distilled**를 설치했다. 브라우저 주소는 http://127.0.0.1:8188 이며 모든 IPv4 인터페이스(`0.0.0.0`)에서 수신한다. Qwen 채팅 화면(18780)과는 별도 UI다. Qwen이 채팅 요청으로 ComfyUI를 호출하는 도구 연동은 아직 없다.

## 실행과 사용

```sh
sh scripts/image-local.sh
```

이미 실행 중이면 기존 주소를 안내한다. 왼쪽 Workflows에서 `Thor-FLUX2-Klein`을 열거나 `configs/flux-klein-image.workflow.json`을 화면에 드래그한다. `CLIPTextEncode`의 문장을 수정하고 Run/Ctrl+Enter로 생성한다. 기본값은 1024×1024, batch 1, Euler, 4 steps, CFG 1이다.

생성 파일은 `~/.cache/thorbench/comfyui/output/`에 저장된다. 실행 터미널의 Ctrl+C로 종료한다. 모델과 가상환경은 보존된다. 웹 UI에는 별도 로그인을 설정하지 않았다.

## 설치 내역

- ComfyUI commit: `989d93d0d968e704c589ce0146bb18c77f6b50cc`.
- 공식 모델: [Comfy-Org/Flux-2-Klein-4B](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965). Diffusion 모델, Qwen3 4B text encoder, Flux2 VAE 세 파일의 크기와 SHA256을 `configs/image-local-assets.json`에 고정했다. 다운로드 후 전체 hash 검증을 완료했다.
- 세 모델 합계 16,132,299,052 bytes(약15.0GiB), 가상환경·소스 포함 설치 캐시는 약17GiB다. 기존 CUDA 13 ARM64 Docker 이미지를 재사용했다.
- 설치 위치: `~/.cache/thorbench/comfyui/`. 실행기는 현재 머신의 설치본을 사용하며 자동 설치·업데이트하지 않는다.
- 기본 노드만 사용하고 custom nodes는 비활성화했다. 실행 시 24GiB 이상 여유 메모리를 요구하고, 4GiB 미만 여유 메모리에서 종료하는 가드를 적용했다. 컨테이너 제한은40GiB이며 이는 통합 GPU 메모리 전체의 절대 상한을 보장하지 않는다.

## 측정

2026-11-12, Qwen을 종료한 상태에서 실제 API 이미지 생성을 확인했다.

| 조건 | 결과 |
|---|---|
| 512×512, 4 steps, 첫 모델 로딩 포함 | 성공, 서버 실행 구간35.455초 |
| 1024×1024, 4 steps, 모델이 이미 로딩됨 | 성공, 클라이언트 요청~완료 약5.03초 |

두 수치는 초기화 조건과 해상도가 달라 성능 비교 벤치로 해석하지 않는다. 각각 `Thor-FLUX2-Klein-512_00001_.png`, `Thor-FLUX2-Klein-1024_00001_.png`가 생성됐다. 원자료는 `runs/image-generation-20261112/history-512.json`, `history-1024.json`, `results-1024.json`이다.

이후 Qwen을 유지한 상태의 이미지·영상 생성 시험을 수행했다. 조건과 제한은 [영상 생성 시험](VIDEO-GENERATION.md)을 참고한다. Qwen 사용을 위해 ComfyUI 모델을 메모리에서 해제해도 파일과 UI는 남으며, 다음 생성 요청에서 다시 로딩한다. 해상도·프레임 수를 크게 늘릴 때는 추가 메모리 측정이 필요하다.

브라우저 워크플로를 검증하면서 원본 템플릿의 SaveImage 노드가 bypass 모드였던 것을 확인해 활성화했다. 브라우저가 출력하는 API 그래프에15개 노드와 SaveImage 출력 연결이 포함되는지 확인했다(`browser-validate.json`).

Chromium에서 워크플로 열기 → Ctrl+Enter → 실제 생성 → SaveImage까지 성공했다. 결과는 `Thor-FLUX2-Klein_00001_.png`(1024×1024), 브라우저 JS 오류0개였다. 기록: `runs/image-generation-20261112/browser-smoke.json`.

# Moody Gal 이미지 → Wan 영상 → 후처리

사용자 제공 `workflow.json`, `video-v5-workflow.json`, `img-to-vid-skills.md`를 참고해 성인 여성의 차량 내부 인물 장면을 생성했다. 원본 전체 노드를 그대로 실행한 것이 아니라 Moody-Moss 2단계 샘플링, Nomos 업스케일, Wan I2V, Lanczos+RIFE 후처리를 각각 검증했다. 선택적 Detailer, 피부 보정, SeedVR2는 이번 측정에 포함하지 않는다.

## 실행

`sh scripts/image-local.sh --moody`로 ComfyUI를 시작하고 http://127.0.0.1:8188 에서 아래 워크플로를 순서대로 실행한다. 4개 UI 그래프는 브라우저에서 로드한 뒤 API 입력이 보존되는지 확인했다.

| UI 워크플로 | 설정 | 다음 단계 입력 |
|---|---|---|
| Thor-Moody-Gal-01-image | Moody-Moss V4.1 FP8, 512×768 → latent 1.5배, 두 단계 샘플링 | 출력 PNG를 `input/Moody-Gal-Reference.png`로 저장 |
| Thor-Moody-Gal-02-hd | Nomos 4배 → 2048×3072 Lanczos | 출력 PNG를 `input/Moody-Gal-HD.png`로 저장 |
| Thor-Moody-Gal-03-video | Wan2.2 TI2V 5B, 704×1056, 49프레임, 24fps, 20단계 | 출력 MP4를 `input/Moody-Gal-Wan.mp4`로 저장 |
| Thor-Moody-Gal-04-post | Lanczos 1.75배 + RIFE4.9 4배 보간 | 1232×1848, 193프레임, 96fps MP4 |

입력·출력 경로는 `~/.cache/thorbench/comfyui/` 기준이다. 현재 시험 입력은 설치되어 있다. 새 결과로 다시 실행할 때는 표에 적힌 입력 파일을 교체하거나 Load Image/Load Video에서 새 파일을 선택한다. 모델 로딩과 작업은 순차 처리하며 모든 가중치를 GPU에 고정 상주시키는 구성은 아니다.

`configs/moody-gal-{image,hd,video,post}.{api,workflow}.json`에 API/UI 버전을 저장했다. RIFE는 전체 플러그인 대신 검토한 최소 파일만 허용한다. `configs/moody-rife-extension.json`의 SHA256 검증을 통과해야 `--moody`로 시작한다. RIFE 가중치 로딩은 `weights_only=True`다. 추가 모델 핀은 `configs/moody-post-assets.json`에 기록했다.

## Qwen과 동시 사용 측정

2026-11-12, 약 122.82GiB 통합 메모리, Qwen 이미지 입력 모드(16K/동시1/DFlash off)를 켠 상태에서 단계별 1회 측정했다. 아래 사용량은 **MemTotal−MemAvailable인 시스템 전체 추정 사용량**으로 OS와 Qwen을 포함한다. GPU 할당량만을 뜻하지 않으며 CPU RAM과 VRAM을 더하면 안 된다. Qwen만 켠 시작 기준은 71.52GiB였다. 캐시 상태가 달라 단계별 차이를 모델 단독 사용량으로 해석할 수 없다.

| 단계 | 요청~완료 | 최대 전체 사용량 | 최소 여유 |
|---|---:|---:|---:|
| Moody-Moss 이미지 | 48.80초 | 77.80GiB | 45.02GiB |
| HD 업스케일 | 6.11초 | 76.01GiB | 46.82GiB |
| Wan 영상 | 121.22초 | 93.82GiB | 29.00GiB |
| RIFE 포함 후처리 | 32.74초 | 101.71GiB | 21.12GiB |

모든 단계에서 OOM 증가와 보호 종료는 0회였다. Wan 생성 중 Qwen 요청도 응답했다. 시험 가드는 0.5초마다 확인해 host 여유 8GiB 미만 또는 Comfy cgroup 38GiB 초과 시 해당 Comfy 컨테이너만 종료한다. cgroup 수치는 통합 GPU 메모리 전체를 포함하지 않으며, 시험 가드가 일반 UI 실행에 그대로 적용되는 것은 아니다.

Wan 원본은 약 2.042초, 보간 결과는 약 2.010초다. RIFE의 `(49−1)×4+1=193` 프레임 처리 때문에 끝점 재생시간에 0.031초 차이가 있다. 전체 프레임 디코딩과 시작·중간·끝 이미지, WebM 브라우저 재생을 확인했다. 인물 외형과 의복은 유지되며 작은 고개 움직임과 눈 감기가 보인다. 이는 동작·얼굴 품질의 정량 평가가 아니다.

**Wan 및 후처리 결과는 무음이다.** video-v5의 오디오 연결은 입력 음성을 전달할 뿐 새로 생성하지 않는다. H3의 영상·음성 생성은 별도 시험이다.

## 결과 파일

- HD 이미지: `~/.cache/thorbench/comfyui/output/Moody-Gal-02-HD_00001_.png`
- Wan 원본: `~/.cache/thorbench/comfyui/output/video/Moody-Gal-03-Wan_00001_.mp4`
- 보간 영상: `~/.cache/thorbench/comfyui/output/video/Moody-Gal-04-Final_00001_.mp4`
- Chromium용 VP9 미리보기: 같은 이름의 `.webm`
- 측정·검증 원자료: `runs/moody-gal-20261112/summary.json`, 단계별 memory/history/result JSON, `playback-*.json`

레슬링 입력·출력·워크플로 50개(약 14.7MiB)는 요청에 따라 삭제했다. 모델과 과거 측정 기록은 유지했다. 삭제 목록은 `runs/moody-gal-20261112/deleted-wrestling-files.json`이다.

## H3 추가 시험

[H3 로컬 영상·음성 시험](H3-LOCAL.md)은 동일 HD 이미지를 입력으로 별도 실행했다. 512×768,약4.46초,음성 포함 출력에 성공했고 Qwen 포함 전체 최대 사용량106.19GiB,최소 여유16.64GiB였다. 이 출력은 Wan 영상에 음성을 덧붙인 결과가 아니다.

시험 완료 후 ComfyUI를 종료하고 Qwen 채팅을 http://127.0.0.1:18780 에서 유지했다. 실제 브라우저 응답과 새로고침 후 대화 유지를 검증했다. 종료 직후 전체 여유 메모리는 26.19GiB로 시작 기준과 달랐으므로, 재실행 전 여유를 다시 확인한다. 결과 파일은 그대로 보존했다.

이후 사용자 요청으로 Qwen 메모리 회수를 확인하고 두 서비스를 다시 켜 두었다. 최신 실행 상태와 측정은 [Qwen·ComfyUI 메모리](QWEN-COMFY-MEMORY.md)를 참고한다.

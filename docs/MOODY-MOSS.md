# Moody-Moss 이미지와 Wan 영상 생성

> 과거 시험 기록입니다. 2026-11-12 사용자 요청으로 레슬링 입력·출력 파일과 해당 UI/API 워크플로를 삭제했습니다. 아래 실행 예시와 출력 경로는 현재 사용할 수 없습니다. 모델과 측정 기록은 보존했으며, 현재 실행 방법은 [Moody Gal](MOODY-GAL.md)을 참고하세요.

ComfyUI의 Workflows에서 `Thor-Moody-Moss-Video`를 열고 Run을 누른다. 브라우저 주소는 http://127.0.0.1:8188 이다. 파일로 열 때는 `configs/moody-moss-video.workflow.json`을 드래그한다.

이 워크플로는 Moody-Moss로 시작 이미지를 만들고, 그 이미지를 Wan2.2 TI2V 5B에 직접 전달해 영상을 생성한다. Moody-Moss 자체는 이미지 모델이며 영상 프레임 생성은 Wan이 담당한다. Qwen 채팅 서버는 별도로 유지한다.

| 단계 | 설정 |
|---|---|
| Moody-Moss 시작 이미지 | 1280×704, batch 1, 25 steps, CFG 3, er_sde/simple |
| Wan 영상 | 1280×704, 49 frames, 24fps, 20 steps, CFG 5, uni_pc/simple, shift 8 |
| 영상 길이 | 약 2.04초 |

Moody-Moss Positive Prompt는 시작 이미지의 구도를, Wan Positive Prompt는 움직임을 지정한다. 기본 예시는 빨강·파랑 유니폼을 입은 성인 레슬링 선수 두 명이다. 시작 이미지와 MP4가 모두 `~/.cache/thorbench/comfyui/output/` 아래에 저장된다. 첫 이미지 전용 워크플로는 `Thor-Moody-Moss`이며 512×512로 설정했다.

## 모델 구성

- Diffusion: `Moody-Moss-Mix-V4.1_00001__clean-fp8.safetensors`, 5,082,776,746 bytes. [제작자 Hugging Face 저장소](https://huggingface.co/catlover1937/moody-moss-mix/tree/000e790fa249431477f505ee1f8e2fa6857dce31)의 고정 리비전에서 받았다. Civitai 접근은 403으로 실패했으므로 Civitai 파일과의 해시 일치는 확인하지 않았다.
- Text encoder: `qwen3.5_9b_w4a8_gptq.safetensors`, 7,343,591,088 bytes. [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image/tree/2929efe3cdd506c0a430bcfca70a9a8d805cc095)의 고정 리비전이며 CLIPLoader type은 `moss_image`다.
- VAE: 이미 설치한 `flux2-vae.safetensors`를 재사용한다. 공식 MOSS 배포본의 동일 파일과 SHA256이 일치한다.
- 두 신규 파일 합계는 약 11.57GiB다. 핀과 전체 SHA256은 `configs/moody-moss-assets.json`, `configs/moss-text-encoder-assets.json`에 기록했다. Wan은 기존 설치를 재사용한다.

ComfyUI 기본 노드만 사용한다. 프롬프트 자동 확장과 SLG는 사용하지 않는다. 모델 로딩 시 일부 `comfy_quant` 키가 unexpected라는 경고가 기록됐지만 512×512 이미지 생성은 완료됐으며 출력이 검은 화면이나 노이즈로 깨지지 않았다. 모든 변환 메타데이터의 호환성을 별도로 검증했다는 의미는 아니다.

## 측정 조건

2026-11-12, Jetson AGX Thor의 약 122GiB 통합 메모리에서 Qwen을 켜 둔 상태로 측정했다. 기존 FLUX/Wan 캐시를 수동으로 비우지 않았으며 ComfyUI의 동적 메모리 로딩을 유지했다. 모든 모델의 전체 가중치가 GPU에 고정 상주한다는 시험은 아니다.

512×512 첫 이미지 생성은 로딩 포함 31.88초, 최소 MemAvailable 25.33GiB, OOM kill 증가 0이었다. 별도 Qwen 요청도 정상 응답했다.

사용자가 영상 기준으로 요청하여 위 1280×704 파이프라인을 추가 실행했다.

| 영상 시험 결과 | 측정값 |
|---|---|
| 이미지 생성 → 영상 저장 전체 시간 | 204.65초, 약 3분 25초 |
| 전체 구간 최소 MemAvailable | 15.61GiB |
| Comfy cgroup 최대 사용량 | 18.20GiB; 전체 GPU 메모리를 뜻하지 않음 |
| OOM kill 증가 / 보호 종료 | 0 / 없음 |
| 영상 생성 중 Qwen 짧은 요청 | 1.10초, 정상 응답 |
| 저장 결과 | 1280×704, 49 frames, 24fps, 2.04초 |

샘플링 중에는 여유 메모리가 약 25GiB 이상이었으나 VAE 디코딩 구간에서 약 15.6GiB까지 줄었다. 해상도나 프레임 수를 늘릴 때는 이 구간도 포함해 다시 측정해야 한다. 이 2초짜리 영상 성공만으로 긴 영상의 메모리 여유를 보장하지 않는다.

전체 49프레임 디코딩과 시작·중간·끝 프레임을 확인했다. 두 선수의 색상과 인원수가 유지되고 자세를 낮추는 움직임이 있다. 손 접촉부의 흐림과 세부 형태 변화는 남아 있어 실제 경기 수준의 동작 정확도를 검증한 것은 아니다.

WebM은 이번 시험의 MP4에서 만든 미리보기다. 워크플로 자체는 MP4를 저장한다. 테스트용 Chromium은 H.264 재생을 지원하지 않아 VP9 WebM으로 브라우저 재생을 검증한다.

시험에서는 0.5초마다 메모리를 기록하고 MemAvailable 8GiB 미만 또는 Comfy 컨테이너 사용량 38GiB 초과 시 해당 컨테이너만 종료하는 가드를 사용했다. 이 시험용 가드는 일반 UI 사용 시 자동으로 적용되지 않는다. 일반 실행기의 보호 조건은 [이미지 생성 문서](IMAGE-GENERATION.md)를 참고한다. 컨테이너 메모리 수치만으로 통합 GPU 메모리 전체 사용량을 판단하지 않는다.

원자료와 검증 결과: `runs/moody-moss-test-20261112/`.

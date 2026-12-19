# Wan 영상 생성과 Qwen 동시 사용 시험

2026년 11월 12일 측정한 결과다. 현재 예제는 [호수 풍경 워크플로](MOODY-LAKE.md)를 참고한다.

## 설치와 시험 조건

- 공식 [Wan2.2 ComfyUI 안내](https://docs.comfy.org/tutorials/video/wan/wan2_2), [워크플로](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_5B_ti2v.json)를 재사용했다.
- 모델 repo `Comfy-Org/Wan-2.2`, revision `ee6f4a40737a995bf5818954cfce6d59443b0f04`, 세 파일 합계 약16.90GiB. `configs/video-local-assets.json`에 파일 크기·SHA256을 고정하고 전체 hash 검증을 완료했다.
- 기존 ComfyUI v0.45.0, CUDA13 ARM64 이미지와 기본 노드를 사용한다. 추가 custom node나 PyTorch 교체는 하지 않았다.
- Qwen 이미지 지원 서버(16K,동시1,DFlash off)를 유지하며 FLUX 이미지 생성 → Wan 영상 생성 순서로 시험한다. ComfyUI의 기존 동적 메모리 관리·자동 오프로딩을 유지한다.
- 각 시험은 host MemAvailable과 ComfyUI cgroup 사용량·OOM 카운터를0.5초 간격으로 기록한다. 여유 메모리8GiB 미만,ComfyUI cgroup38GiB 초과,OOM 카운터 증가 시 해당 ComfyUI 컨테이너만 중단하는 시험 가드를 둔다. 이는 시험 스크립트의 제한이며 일반 브라우저 실행에는 기존4GiB 가드만 적용된다.
- 작은 영상 한 번의 성공은 고해상도·긴 영상·여러 작업 동시 실행의 안전성 검증을 의미하지 않는다.

## 측정 결과

Qwen 서버를 종료하거나 ComfyUI 모델을 수동으로 해제하지 않고 다음 순서로 실행했다. 각 조건1회이며 준비·캐시 상태가 달라 속도 우열 비교용 평균은 아니다. 클라이언트 요청~결과 확인 시간을 기록했다.

| 단계 | 조건 | 전체 시간 | 최소 MemAvailable |
|---|---|---:|---:|
| Qwen 유지 + FLUX 이미지 | 512×320,4 steps | 14.49초 | 41.41GiB |
| FLUX 사용 뒤 Wan 텍스트→영상 | 512×320,49프레임,20 steps | 36.69초 | 28.69GiB |
| Wan 사용 뒤 다시 FLUX 이미지 | 새 프롬프트·seed,512×320 | 8.14초 | 25.73GiB |
| 기준 이미지→Wan 영상 | 512×320,81프레임,20 steps | 44.19초 | 27.53GiB |

위 네 단계는 모두 성공했고 추가 시스템 OOM·컨테이너 OOM·시험 가드 중단은0회였다. 첫 Wan 생성 중 Qwen 텍스트 응답2.36초, I2V 생성 중 Qwen 이미지 인식4.89초를 확인했다.

영상 파일은 PyAV로 실제 디코딩해 H.264·해상도·프레임 수·fps·재생시간을 검증했다. 프레임 간 변화도 확인했지만 변화량 수치 자체는 품질 점수가 아니다.

ComfyUI 로그는 `dynamic VRAM loading`이며 시험 중 `0 models unloaded`를 보고했다. 이는 모델 객체를 유지하면서 동적으로 가중치를 사용하는 방식이다. GPU 고정 상주나 모든 페이지의 동시 상주를 보장하지 않는다. 읽기 전용mincore 표본에서도 FLUX/Wan 파일 페이지 일부가 캐시에 없었다(`residency-during-i2v.json`); 이는 별도 CUDA 복사본을 포함하지 않는 측정이다.

세 기능을 함께 설치하고 Qwen을 유지한 채 번갈아 생성하는 것은 이번 조건에서 확인했다. 이미지 생성과 영상 생성 두 작업 자체를 병렬로 실행한 시험은 아니다. 일반 ComfyUI 큐는 순차 처리했다.

### 공식 워크플로 해상도 추가 확인

1280×704,49프레임,24fps,20steps의 I2V를 추가 실행했다. **136.46초**, 최소 MemAvailable **25.92GiB**, ComfyUI cgroup 최대19.05GiB, 추가 OOM0회, 가드 중단0회였다. 생성 도중 Qwen 텍스트 응답도 유지됐다. cgroup 숫자는 통합 GPU 메모리 전체를 나타내지 않는다.

1280×704 H.264 영상 49프레임을 디코딩했다. 재생 시간은 2.0417초였고, 다섯 작업을 실행하는 동안 최소 MemAvailable은 25.73GiB였다.

시험용 ARM Chromium 빌드는H.264 재생을 지원하지 않아 MP4 재생 검증에 실패했다(`canPlayType` 빈 문자열). MP4 자체는PyAV 디코딩에 성공했다. 동일 결과를VP9 WebM으로 변환해 브라우저 호환 미리보기를 제공한다. 변환은 생성 시간 측정 종료 후 수행했다.

가드 단위 테스트5개와 기존 이미지 실행기 테스트19개가 통과했다. 브라우저에서I2V 워크플로의81프레임·기준 이미지 연결을 확인했다. 단일 회 실행 결과이며 장시간·배치 증가·다중 영상 요청의 안전성은 별도 검증 대상이다.

WebM 미리보기도 Chromium에서HTTP200,1280×704,2.042초,실제 재생 진행과 디코더 오류 없음까지 확인했다. 초기 변환의 잘못된 타임베이스를1/24로 수정하고49프레임 길이를 재검증했다.

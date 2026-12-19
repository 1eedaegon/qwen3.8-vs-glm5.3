# MiniMax H3 로컬 영상·음성 시험

Wan 시험 이후 같은 `Moody-Gal-HD.png`를 시작 이미지로 사용한다. H3 FL2VA는 이 입력에서 영상과 음성을 함께 생성한다. Wan 영상을 H3에 video-to-video로 넘기는 시험은 아니다. 프롬프트는 사용자 제공 `img-to-vid-skills.md`의 6개 섹션을 적용하고 짧은 한국어 인사를 요청했다.

## 구성

공식 [ComfyUI H3 안내](https://docs.comfy.org/tutorials/video/minimax/minimax-h3)와 설치된 `video_minimax_h3_i2v.json` 템플릿의 기본 노드를 재사용했다. 가중치는 [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/54472221d27c695fca9621b0c3ed52f06c4af707)의 고정 리비전이다. 5개 파일 합계 34.50GiB를 받고 전체 SHA256을 검증했다. 이는 디스크 크기이며 실행 메모리 사용량이 아니다.

| 구성 요소 | 선택 |
|---|---|
| 영상·음성 diffusion | FL2VA pruned W6A8 |
| 전용 텍스트 인코더 | Qwen3VL 32B NVFP4 AWQ; 별도 Qwen 채팅 서버와 공유하지 않음 |
| 영상 VAE | INT8 convrot |
| 음성 VAE | FP32 |
| 가속 LoRA | FL2V Turbo 8-step BF16, 강도 1 |
| 샘플링 | res_multistep/simple, 8단계, seed420 |
| 첫 시험 출력 | 512×768, 107프레임, 24fps, 약4.46초 |

첫 시험은 해상도를 낮춘 실행·메모리 확인이다. native 768 short edge나 긴 영상의 품질·메모리 적합성을 검증한 것으로 확대 해석하지 않는다. 모델 설치만으로 음성 정확도와 립싱크를 보장하지 않는다.

모델 핀: `configs/h3-local-assets.json`. API/UI 워크플로: `configs/h3-moody-gal.{api,workflow}.json`. ComfyUI Workflows 이름은 `Thor-Moody-Gal-H3`. `extra_model_paths.yaml`에 `loras` 경로를 추가했다. `sh scripts/image-local.sh --moody`로 시작하면 기존 Wan 후처리 워크플로도 사용할 수 있다.

## 범위와 라이선스

H3의 로컬 모델은 open weights로 배포되지만, 모든 MiniMax 서비스와 모델이 같은 라이선스인 것은 아니다. [공식 H3 안내](https://design.minimax.io/h3)의 지역별 라이선스 제한과 실제 사용할 배포본의 조건은 별도로 확인해야 한다. 이번 시험은 공개 비게이트 저장소 파일을 일반 다운로드했으며 접근 제한을 우회하지 않았다.

측정·프롬프트·검증 원자료는 `runs/h3-moody-gal-20261112/`에 보관한다. Qwen을 유지하고 Comfy만 새로 시작해 이전 Wan 모델 캐시를 해제했다. 결과는 전체 시스템 `MemTotal−MemAvailable` 기준으로 기록하며 GPU 할당량만을 의미하지 않는다.

## 측정 결과

Qwen을 켠 채 첫 실행이 성공했다. 모델 로딩 포함 요청~완료 317.47초(약5분17초), 최소 MemAvailable 16.64GiB, 전체 시스템 최대 사용량 106.19GiB였다. Comfy cgroup 최대는 11.17GiB로 GPU 통합 메모리 전체를 나타내지 않는다. OOM 카운터 증가와 보호 종료는 모두 0회다. 로딩 중 Qwen은 `QWEN_ALIVE`에 1.47초 만에 응답했다. 긴 대화나 동시 다중 요청에 대한 검증은 아니다.

| 같은 Qwen 서버 유지 | 최대 전체 사용량 | 최소 여유 |
|---|---:|---:|
| Wan 704×1056,49프레임 | 93.82GiB | 29.00GiB |
| Wan 뒤 RIFE 후처리 | 101.71GiB | 21.12GiB |
| H3 512×768,107프레임,음성 포함 | 106.19GiB | 16.64GiB |

해상도·길이·캐시 상태가 다르므로 속도나 모델 효율의 동일 조건 비교는 아니다. 이번 H3 축소 설정은 동시 실행에 들어갔지만, native 768 short edge나 더 긴 영상은 별도 측정이 필요하다. 이미지·영상 모델이 여러 개 설치되어 있다는 이유만으로 전체 가중치가 GPU에 동시에 고정 상주한다고 볼 수 없다.

MP4의 107프레임을 전부 디코딩했다. 512×768,24fps,4.458초이며 **32kHz 스테레오 오디오 트랙 1개**가 들어 있다. 오디오142400샘플/채널,약4.45초,RMS0.19975,peak0.91337로 실제 비무음 샘플을 확인했다. 청취나 ASR에 의한 한국어 문장 정확도·립싱크 검증은 수행하지 않았다. 대표 프레임에서 인물·의복·차량 구도와 작은 고개·입 움직임이 유지된다.

- 원본: `~/.cache/thorbench/comfyui/output/video/Moody-Gal-H3_00001_.mp4`
- 음성 포함 브라우저 미리보기: `~/.cache/thorbench/comfyui/output/video/Moody-Gal-H3_00001_-audio.webm` (VP9+Opus)
- 측정 요약: `runs/h3-moody-gal-20261112/summary.json`
- 전체 프레임 검증: `~/.cache/thorbench/comfyui/output/moody-gal-review/Moody-Gal-H3_00001_/validation.json`
- 오디오 검증: 원본 MP4 옆 `.audio-validation.json`

가중치 추가 설치로 디스크34.50GiB를 사용했으며 설치 후 약57GiB가 남았다. 출력 영상과 모델은 보존한다.

시험 완료 후 ComfyUI를 종료하고 Qwen 채팅을 http://127.0.0.1:18780 에서 유지했다. 실제 브라우저 응답과 새로고침 후 대화 유지를 검증했다. 종료 직후 전체 여유 메모리는 26.19GiB로 시작 기준과 달랐으므로, 재실행 전 여유를 다시 확인한다. 결과 파일은 그대로 보존했다.

이후 사용자 요청으로 Qwen 메모리 회수를 확인하고 두 서비스를 다시 켜 두었다. 최신 실행 상태와 측정은 [Qwen·ComfyUI 메모리](QWEN-COMFY-MEMORY.md)를 참고한다.

## 재시작 후 추가 이미지→영상 생성

2026-11-12 동일 Moody Gal HD 이미지,seed421,512×768,107프레임으로 한 번 더 생성했다. Qwen 상주 상태에서227.78초에 완료했고 전체 최대 사용량102.73GiB,최소 여유20.10GiB,OOM 증가0이었다. 생성 중 Qwen 응답1.34초,전체107프레임 디코딩과32kHz 스테레오 비무음 오디오를 확인했다. 이전 실행과 캐시·초기 메모리 상태가 달라 속도 개선의 원인을 단정하지 않는다. 결과는 `output/video/Moody-Gal-H3-Repeat_00001_.mp4`, 원자료는 `runs/h3-repeat-20261112/`다. 사용자 요청대로 Qwen과 ComfyUI는 계속 켜 두었다.

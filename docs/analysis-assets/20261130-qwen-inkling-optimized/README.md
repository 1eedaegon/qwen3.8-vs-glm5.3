# Thor 최적화 후보 비교 자료

실험 계획: [QWEN-INKLING-OPTIMIZED-PLAN.md](../../QWEN-INKLING-OPTIMIZED-PLAN.md).
`render.py`는 완료 상태, 요청 수, 유효성, 컨테이너 종료 및 커널 오류를 검사한 후
CSV/JSON/PNG/SVG와 선정 설정의 독립 실행 payload를 내보낸다.
진행 중에는 최종 수치가 존재하지 않는다.

```sh
PYTHONPATH=. python docs/analysis-assets/20261130-qwen-inkling-optimized/render.py
```

원시 실험 자료는 `runs/qwen-inkling-optimized-20261130/`에 있다.
`experiment.py`는 기존 11월 26일 실험의 컨테이너 소유권 확인·정리·커널 감시를
재사용하는 실험용 제어기다. 최종 `*-bootstrap.py`는 해당 의존성 없이 컨테이너 안에서
실행할 수 있는 자체 포함 payload다. 과거 실험 데이터가 없는 환경에서 전체
탐색을 재현하려면 이전 제어기도 필요하다.

## 내보낸 선정 설정 실행

아래 명령은 결과 export 후 저장소 루트에서 실행한다. NVIDIA 컨테이너 런타임과
검증에 사용한 이미지, 기존 `qwen-data` / `inkling-data` 모델 캐시를 사용한다.
두 명령은 같은 포트를 쓰므로 하나씩 실행한다. 동시 적재 용량 검증은 하지 않았다.
공개 recipe의 기본값을 수정하지 않고, 별도 비교용 endpoint를 띄운다.

Qwen 혼합 사용 선정(MTP3):

```sh
docker run --rm --init --runtime=nvidia --ipc=host --stop-timeout=120 \
  -p 127.0.0.1:18092:8000 -v "$PWD/qwen-data:/data" \
  -e HF_HUB_DISABLE_XET=1 -e HF_HOME=/data/hf -e PYTHONUNBUFFERED=1 \
  --entrypoint python3 \
  vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e \
  -c "$(cat docs/analysis-assets/20261130-qwen-inkling-optimized/qwen-bootstrap.py)"
```

코드 처리량 우선(MTP4)은 위 명령의 `qwen-bootstrap.py`를
`qwen-code-bootstrap.py`로 바꾼다. 혼합 점수 차이는 1% 미만이므로 MTP3가
모든 작업에서 더 빠르다는 의미는 아니다. 기존 공개 레시피 기본값은 변경하지 않았다.

Inkling:

```sh
docker run --rm --init --runtime=nvidia --ipc=host --stop-timeout=120 \
  -p 127.0.0.1:18092:8000 -v "$PWD/inkling-data:/data" \
  -e NVIDIA_REQUIRE_CUDA='cuda>=13.0' \
  -e HF_HUB_DISABLE_XET=1 -e HF_HOME=/data/hf -e PYTHONUNBUFFERED=1 \
  --entrypoint python3 \
  narandill/mjolnir-vllm@sha256:d29566a9b783a846b79ee01b62b427d0976e9c4235ed2dff1b190125a28d57ca \
  -c "$(cat docs/analysis-assets/20261130-qwen-inkling-optimized/inkling-bootstrap.py)"
```

성능 비교 조건은 C1, context32K, batch8192, prefix cache off, text only다.
KV pool은 Qwen8GiB / Inkling20GiB다. Inkling의 batch8192 캐시 계획 제약에 맞췄다.
1차 탐색 선정은 `selection.json`, 재확인 후 선정은 `confirmed-selection.json`에 있다.
정확한 선정 옵션과 이미지 digest는 `*-launch.json`, `*-bootstrap.py`에 기록된다.
`gpu-memory-utilization=0.1`은 시작 시 admission 조건이며 메모리 10% 제한이
아니다. KV는 명시한 예산을 사용하고 모델 및 실행 버퍼 메모리는 추가로 필요하다.

그래프의 오차 막대는 재시작 중앙값의 최소–최대 범위이며 신뢰구간이 아니다.
생성 처리량에는 reasoning 토큰이 포함된다. 자연 종료 응답은 길이가 달라
전체 완료시간만으로 계산 속도나 정확도를 비교할 수 없다.

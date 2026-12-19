# Thor Qwen 컨테이너 — 두 프로필 검증 완료

**모델 다운로드까지 포함한 독립 실행은 [Docker 최초 실행 안내](THOR-ONE-COMMAND.md)를 사용한다.** 아래는 기존 장비의 모델 경로와 호스트 서비스 복원을 사용하는 연구용 구성이다.

2026-11-21 고정 vLLM 이미지에 검증된24개 overlay 파일과 draft vocabulary를 포함한 로컬 이미지를 빌드했다. 이미지 내부의 모든 overlay SHA256을 원본과 대조했다. **후속6기동·18/18조건 실행, 두 프로필의 실제 코드·대화 도구 검사, 종료·메모리 반환·기존 서비스 복원이 통과했다.** 이미지를 외부 레지스트리에 게시하지 않았다.

## 한 줄 실행

Nix는 호스트 Python 환경을 준비하는 방법이며 추론의 필수 조건이 아니다. 실제 모델은 Docker에서 실행된다. 아래 실행기는 기존 서비스 중지·메모리 반환·복원을 함께 관리한다. Docker 직접 실행은 다음 절에 있다.

현재 장비에서 이미지·모델 준비 후 프로젝트 루트에서 실행한다. 진행 중인 벤치가 있으면 공용 lock으로 실행을 거부한다.

```sh
nix develop -c sh scripts/qwen-container.sh balanced
```

대화 중 정지 시간을 줄이는 프로필:

```sh
nix develop -c sh scripts/qwen-container.sh responsive
```

이 실행기는 실제 모델을 Docker 컨테이너로 실행하며 호스트의 기존 메모리 수명주기를 유지한다. 기존 Qwen·채팅·idle ComfyUI를 중지하고, 종료 시 컨테이너 소유권 확인·메모리 반환·원래 서비스 복원과 응답 확인을 수행한다. ComfyUI에 작업이 있으면 시작하지 않는다. Ctrl+C/SIGTERM 뒤에는 정리와 기존 모델 재적재를 기다린다.

모델 API는 `http://127.0.0.1:18090/v1`, 모델 alias는 `qwen`이다. 기존18780 브라우저 UI를 이 API에 연결한 구성은 아직 아니다. 모델의 이미지 입력도 이번 텍스트 프로필에 포함하지 않는다.

## Nix 없이 Docker 직접 실행

현재 Thor에 준비된 모델·이미지를 사용한다. ComfyUI 작업이 끝난 것을 확인하고 기존 Qwen·채팅·ComfyUI를 중지한 상태에서 실행한다. 아래 명령 자체에는 호스트 서비스 자동 중지·복원이나 벤치 잠금이 없다. 컨테이너 내부의8GiB 가용 메모리 감시는 유지된다.

```sh
docker run --rm --init --pull=never --name thor-qwen \
  --runtime=nvidia --network=host --ipc=host --stop-timeout=120 \
  -e THOR_PROFILE=balanced \
  -v "$HOME/.cache/thorbench:$HOME/.cache/thorbench:ro" \
  -v "$HOME/.cache/thorbench/models/qwen/fp4-local/b9ce18a6887e18c089fdea8509a33e63429a3300-flat-aligned-text:/model:ro" \
  -v "$HOME/.cache/thorbench/engine-cache/aligned-vllm:/root/.cache" \
  -v "$HOME/.cache/thorbench/engine-cache/aligned-vllm/flashinfer:/ws" \
  thor-qwen:r8b-20261121
```

`THOR_PROFILE=responsive`로 바꾸면 batch4096이다. 모델21개 shard가 원본 저장소를 가리키는 링크이므로 첫 번째 원본 경로 마운트도 필요하다. 현재 가중치는 `/home/benchmark`의 경로를 사용하며, 다른 사용자·장비로 옮길 때에는 링크와 마운트를 함께 맞춰야 한다. `/model` 마운트에서21개 shard와 draft vocabulary 접근, 두 프로필의 기본 인자는 CPU 컨테이너에서 확인했다. 이 단축 명령 자체로 GPU 모델을 다시 적재하지는 않았다. 앞선 실제 GPU 검증은 같은 이미지·설정을 명시적 인자로 실행한 기록이다.

API는 `http://127.0.0.1:18090/v1`이다. 종료는 별도 터미널에서 `docker stop --time 120 thor-qwen`으로 요청한다. 이 명령은 기존 채팅 서비스를 자동 복원하지 않는다.

Podman은 현재 장비에 설치돼 있지 않아 실행 검증하지 않았다. NVIDIA의 일반적인 Podman GPU 연결 방법은 CDI의 `--device nvidia.com/gpu=all`이다. Docker 이미지 저장소와 별개이므로 이미지 이전도 필요하며, 이 Thor의 CDI 장치 접근부터 검증해야 한다. [NVIDIA CDI 공식 문서](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html).

## 레시피

| 항목 | balanced | responsive |
|---|---|---|
| 본체 | Qwen FP4-Local 동일 revision | 동일 |
| MTP | 3 | 3 |
| 최대 batch tokens | 8192 | 4096 |
| 최대 동시 요청 | 4 | 4 |
| context 설정 상한 | 262144 | 262144 |
| KV 메모리 예산 | 8GiB BF16 | 8GiB BF16 |
| PLE 캐시 | 0.5GiB | 0.5GiB |
| prefix caching | on | on |
| tool parser | qwen3_coder | qwen3_coder |

`balanced`는 코드·대화 동시 사용의 기본 후보, `responsive`는 긴 입력과 대화를 함께 처리할 때 스트림 정지 감소가 우선인 후보다.256K 설정 상한은256K 요청4개 동시 수용을 검증했다는 뜻이 아니다. thinking off는 시험 요청의 `chat_template_kwargs.enable_thinking=false`로 제어하며 서버가 모든 클라이언트에 강제하는 정책은 아니다.

## 이미지와 최초 준비

- 로컬 tag: `thor-qwen:r8b-20261121`.
- [고정 이미지 영수증](analysis-assets/20261121-thor-container/image.json) · [Dockerfile](analysis-assets/20261121-thor-container/Dockerfile) · [기본 인자·환경](analysis-assets/20261121-thor-container/defaults.json) · [24개 overlay SHA](analysis-assets/20261121-thor-container/overlays.json). 이 파일은 빌드 근거이며 overlay 원본·모델을 대신하는 완전한 build context는 아니다.
- 실제 실행기는 `runs/thor-followup-20261121/image.json`에 고정한 image ID를 사용한다. tag가 바뀌어도 다른 이미지를 조용히 실행하지 않는다.
- Dockerfile·기본 argv/env·overlay provenance는 `runs/thor-followup-20261121/image-context/`에 있다. 모델 가중치와 컴파일 캐시는 이미지에 넣지 않는다.
- 현재 checkout의 준비된 overlay·draft vocabulary·모델이 필요하다. 이 명령만으로 새 장비에 다운로드·설치가 모두 끝나는 배포물은 아니다.

최초 빌드를 다시 만들 때는 새 context 경로를 지정한다. 기존 빌드 근거를 덮어쓰지 않는다.

```sh
nix develop -c python -m thorbench.packaged_qwen build --out runs/my-thor-image-build
```

컨테이너 자체의 entrypoint에도 호스트 `MemAvailable`8GiB 감시와 자신이 시작한 서버 프로세스의 종료 처리를 넣었다. 다만 Docker 단독 실행은 호스트 systemd 서비스 중지·드라이버 메모리 반환 확인을 대신하지 않으므로 위 실행기를 사용한다. 강제 전원 종료·SIGKILL까지 정상 정리가 보장되는 것은 아니다.

## 검증 근거

- 첫 토큰 gate·패키징·entrypoint·도구·대화·후속 연결 CPU 회귀39개 통과,6모듈 커버리지90.75%.
- 이미지 내부 overlay24개 SHA 일치와 vocabulary 존재 확인.
- [후속 실측 결과](THOR-GENERATION-RELATIVE-RESULTS.md): 이 이미지를 실제6회 기동해18/18조건 실행 통과. 원자료는 `runs/thor-followup-20261121/gated/`.
- 코드 검증은 생성 코드를 호스트에서 실행하지 않고 네트워크 없는 CPU 컨테이너에서 고정 테스트를 수행한다. 사전 검증에서 잘못된 구현의 실패와 정상 구현의6개 테스트 통과를 확인했다. 이후 두 프로필 모두 실제 모델의 파일 수정·도구 호출·6개 고정 테스트·독립 재검사를 통과했다. [모델 연결 검사 결과](THOR-AGENT-CHECK.md).

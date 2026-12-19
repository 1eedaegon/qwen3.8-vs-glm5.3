# Thor Qwen — Docker 한 명령으로 모델 준비와 실행

**이미지 빌드 없이 실행하는 방식은 [공개 이미지 직접 실행](THOR-PUBLIC-IMAGE.md)에 별도로 기록한다.** 이 문서는 앞서 만든 로컬 이미지의 검증 기록이다.

NVIDIA Container Runtime과 Docker가 준비된 Thor를 대상으로 한다. 호스트에 Python·Nix·준비 스크립트를 설치할 필요가 없다. 컨테이너가 모델 준비와 서버 실행을 담당한다. ComfyUI는 사용하지 않는다.

**현재 배포 상태: 로컬 이미지 빌드와 실제 GPU 기동·대화·도구·종료·메모리 반환 검증 완료. 외부 레지스트리에는 아직 게시하지 않았다.** 따라서 아래 로컬 태그는 현재 장비에서만 사용할 수 있으며, 새 Thor가 곧바로 pull할 수 있는 주소는 아직 아니다.

## 현재 장비의 실행 명령

다른 대형 모델을 종료한 상태에서 실행한다. 현재 디렉터리 아래 `qwen-data`가 만들어지고 모델·검증 기록·컴파일 캐시가 유지된다.

```sh
docker run --rm --init --pull=never --name thor-qwen \
  --runtime=nvidia --ipc=host --stop-timeout=120 \
  -p 18090:8000 -v "$PWD/qwen-data:/data" \
  -e THOR_PROFILE=balanced \
  thor-qwen:portable-20261121
```

이미지를 레지스트리에 게시한 뒤에는 마지막 이미지 이름을 실제 게시 주소로 바꾸고 `--pull=never`를 제거하면 된다. 그러면 새 Thor에서도 같은 명령이 이미지 받기 → 모델 다운로드·검증 → 서버 실행을 수행한다. private 이미지라면 먼저 registry 로그인이 필요하므로 로그인 없는 최초 실행에는 public 배포가 필요하다.

## 최초 실행과 재실행

- 처음에는 고정된 `nvidia/Qwen3.8-Flash-Next-FP4-Local` revision `b9ce18a6887e18c089fdea8509a33e63429a3300`을 내려받는다. 모델 파일은 약95.24GiB이며 컨테이너 이미지 저장 공간은 별도다. 이미지의 로컬 비압축 크기는 약24.48GiB이고 컴파일 캐시도 별도로 생긴다. 다운로드 전에 남은 모델 크기와 추가10GiB 디스크 여유를 확인한다.
- 파일 크기와 SHA256을 검증한 뒤 텍스트 전용 설정과 상대 심볼릭 링크를 만든다. 가중치는 변경하거나 재양자화하지 않는다.
- 재실행에서는 검증 영수증·파일 크기·mtime/ctime·처음/끝 샘플을 비교해 재사용한다. 변경이 감지되면 전체 SHA256을 다시 확인한다. 영수증은 재시작 최적화이며, 사용자가 의도적으로 변조한 볼륨에 대한 암호학적 인증 수단은 아니다.
- 다운로드 중단 후 같은 명령으로 재개한다. 준비가 끝나기 전에는 추론 서버를 시작하지 않는다. 같은 볼륨으로 두 서버를 동시에 실행하려 하면 잠금으로 거부한다.
- 모델만 준비하려면 명령 마지막에 `--prepare-only`를 붙인다. 이 모드는 GPU 모델을 적재하지 않는다.

## 프로필과 API

`THOR_PROFILE=balanced`는 MTP3/batch8192, `responsive`는 MTP3/batch4096이다. KV8GiB, PLE0.5GiB, prefix caching과 tool parser를 유지한다. 기존8GiB 호스트 가용 메모리 가드가 서버 실행 중에도 작동한다.

컨테이너는 `0.0.0.0:8000`에서 수신하며 위 명령은 호스트18090으로 공개한다. API는 `http://THOR주소:18090/v1`, 모델 이름은 `qwen`이다. 현재 PC에서만 접속하려면 `-p 127.0.0.1:18090:8000`으로 바꾼다. thinking off는 클라이언트 요청의 `chat_template_kwargs.enable_thinking=false`로 선택한다.

다른 터미널에서 `docker stop --time 120 thor-qwen`으로 종료한다. 이 독립 컨테이너는 호스트의 기존 Qwen 서비스를 자동 중지하거나 복원하지 않는다. 서버가 준비될 때까지는 모델 적재·첫 커널 준비 시간이 필요하다.

## 재현과 검증 근거

이미지는 앞서 검증한 R8b 이미지에 작은 최초 준비 모듈을 추가했다. 원래 벤치 이미지·실험 기록은 보존했다. 원자료는 `runs/thor-portable-20261121/`에 저장한다. [이미지 ID](analysis-assets/20261121-thor-portable/image.json) · [Dockerfile](analysis-assets/20261121-thor-portable/Dockerfile) · [모델 파일별 해시](analysis-assets/20261121-thor-portable/model-lock.json) · [기본 설정](analysis-assets/20261121-thor-portable/defaults.json). NemoClaw-Thor의 고정 커밋 라이선스도 이미지에 포함했다. 이 Dockerfile은 로컬 부모 이미지에 의존하며, 독립적으로 전체 이미지를 처음부터 재빌드하는 파일은 아니다.

- CPU 회귀36개 통과, 신규3모듈 커버리지95.17%.
- 실제 Hub에서 고정 revision의 모델 설정·토크나이저·인덱스10개 파일을 다운로드하고 SHA256을 모두 확인했다.
- 원래 가중치를 새 볼륨에 하드링크로 연결한 뒤 전체 파일을 검증하고 준비를 완료했다.95GiB를 중복 복사하지 않았다.
- 네트워크를 차단한 실제 컨테이너에서 준비된 전체 모델의 재사용을 확인했다.
- 빈 저장소에서95GiB 전체를 네트워크로 다시 받는 실측은 하지 않았다. 현재 장비의 남은 공간과 중복 다운로드를 고려해 다운로드 경로와 전체 모델 준비·실행을 나누어 검증한다.
- portable `balanced` 프로필로 실제 GPU 기동 후 대화 이력 유지, 파일 읽기·수정·테스트 도구 호출, 고정 테스트6개와 독립 재검사를 두 번 통과했다. 두 프로필의 이전 부모 이미지 검증과 구분하며, portable `responsive`의 GPU 검사를 추가 반복한 것은 아니다.
- 준비된 모델에서 빈 컴파일 캐시로 첫 API 기동은815.73초, 캐시가 남은 두 번째 기동은309.23초였다. 각각1회 관측이며 다운로드·최초 전체 SHA 검증 시간, 요청 TTFT와는 별도다.
- 첫 시도는 Docker의 소문자 `no such object` 메시지를 종료 확인 코드가 인식하지 못해 실패로 기록됐다. 실제 대화·도구 검사는 통과했고 기존 서비스도 복원됐다. 이름이 정확히 일치하는 부재 메시지만 대소문자 구분 없이 허용하도록 검사 코드를 고쳤으며 회귀7개를 통과했다. 이미지 실행 코드를 바꾼 것은 아니다. 첫 실패 기록은 보존한다.
- 두 번째 시도는 컨테이너 종료·메모리 반환·기존 Qwen/채팅 서비스 응답 복원까지 완료했다. 메모리 가드 종료는 없었다. [최종 연결 검사](analysis-assets/20261121-thor-portable/acceptance.json) · [종료·메모리 반환](analysis-assets/20261121-thor-portable/completion.json) · [기존 서비스 복원](analysis-assets/20261121-thor-portable/restoration.json) · [원자료 SHA256·첫 실패 설명](analysis-assets/20261121-thor-portable/provenance.json).

이 구성은 검증된 CUDA13.0.2 기반 이미지다. 호스트 NVIDIA 드라이버·컨테이너 런타임은 이 이미지와 호환돼야 한다. Podman 검증은 포함하지 않는다.

[설정별 성능 결과](THOR-VALIDATION-FINAL.md) · [기존 연구용 실행기](THOR-QWEN-CONTAINER.md)

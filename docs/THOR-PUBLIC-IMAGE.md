# 공개 vLLM 이미지로 직접 실행

Docker와 NVIDIA Container Runtime이 준비된 Thor에서 기존 공개 이미지를 실행하고, 시작 시 검증한 패치를 적용한다. `docker build`, `docker commit`, 자체 이미지 게시를 사용하지 않는다. **2026-11-21 실제 GPU 기동·대화·도구 호출·종료·메모리 반환 검증 완료.**

## 실행 명령

실행할 때 다른 대형 모델은 종료해 둔다. [완전한 Docker 명령](../scripts/qwen-public-image.sh)은 `docker run` 한 개와 그 명령에 전달하는 Python heredoc으로 구성된다. 이 파일의 명령 전체를 복사해 Thor의 셸에 붙여넣을 수 있다. 현재 저장소에서는 다음처럼 실행해도 같다.

```sh
sh scripts/qwen-public-image.sh
```

호스트 Python·Nix·저장소 마운트는 필요 없다. 명령에 준비 코드·고정 설정·모델 파일 해시가 포함돼 약50KB로 길다. 이 파일은 명령을 전달하기 위한 것으로, 컨테이너가 호스트의 별도 준비 스크립트를 읽는 구조는 아니다. 저장소를 받지 않은 새 Thor에서는 이 명령 전체를 전달해야 하며, 위 `sh scripts/...`만으로 파일이 생기는 것은 아니다.

공개 이미지:

```text
vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e
```

컨테이너 이름은 `thor-qwen`, API는 `http://THOR주소:18090/v1`, 모델 이름은 `qwen`이다. 내부는 `0.0.0.0:8000`에서 수신한다. `-e THOR_PROFILE=responsive`로 바꾸면 batch4096이며, 이번 공개 이미지 GPU 검증은 기본 `balanced` batch8192를 대상으로 한다. thinking off는 요청에 `chat_template_kwargs.enable_thinking=false`를 넣는다.

현재 디렉터리의 `qwen-data`에 모델·컴파일 캐시·공개 패치 캐시를 보관한다. 모델은 약95.24GiB, 이미지 로컬 비압축 크기는 약24.48GiB이며 컴파일 캐시와 디스크 여유는 별도다. 모델 준비 시 남은 다운로드 크기+10GiB 디스크 여유를 확인한다. 종료는 `docker stop --time 120 thor-qwen`이다.

## 시작 시 처리

1. 고정 NemoClaw-Thor 커밋과 vLLM PR 커밋의 파일을 내려받고 SHA256을 확인한다. 캐시도 매번 해시를 확인한다.
2. 컨테이너 안에 패치를 적용한다. 로더2개는 기존 vLLM 버전에 맞춘 변경분을 적용하고, QSA는 Thor 조건1줄을 추가한다. 공개 PR 전체 파일로 무조건 교체하지 않는다.
3. 최종 패치24개가 사전 빌드 방식의 검증본과 동일한 SHA256인지 확인한 구성을 사용한다.
4. 같은 모델 준비 코드로 고정 revision을 다운로드·검증하거나 기존 파일을 재사용하고 텍스트 전용 서버를 시작한다. 가중치를 학습·재양자화하지 않는다.

최초 준비·재실행·볼륨 잠금·8GiB 호스트 가용 메모리 가드는 [이전 준비 코드 안내](THOR-ONE-COMMAND.md)와 같다. 기존 서비스 자동 중지·복원은 독립 실행 명령에 포함하지 않는다. 검증 하네스에서만 실험 전 서비스를 일시 중지하고 실험 후 복원한다.

## 검증 범위

- 공개 digest의 registry pull 확인. 이미 로컬에 있던 레이어를 재사용했다.
- 실제 공개 CPU 컨테이너에서 고정 공개 파일25개(패치·PR 원문·어휘·라이선스)를 받아 검증했다. 최종 패치24개 해시 모두 기존 이미지 구성과 일치했다.
- 네트워크를 차단한 새 공개 컨테이너에서도 패치 캐시 재사용과 적용에 성공했다.
- 준비 모듈 테스트21개 통과, 커버리지98.88%. 다운로드 실패·잘못된 해시·경로 이탈·변경된 base 파일은 서버 실행 전에 실패한다.
- 처음에는 PR 전체 파일2개의 해시가 이전 검증본과 달라 CPU 준비 단계에서 중단됐다. 이전 버전에 적용한 변경분으로 맞춘 뒤 재검사했다. 실패 로그도 보존했다.
- 기존 검증 모델과 컴파일 캐시를 재사용한다. 빈 디스크에서 모델95GiB 전체를 다시 내려받는 검사는 하지 않았다. 새 Thor 장비 자체에서 수행한 시험도 아니다.
- 공개 이미지의 `balanced` 프로필이 API 준비까지306.67초 걸렸다. 준비된 모델과 남아 있던 컴파일·패치 캐시를 사용한1회 관측이며 다운로드 시간·요청 TTFT와 다르다.
- 대화 이력 유지와4턴의 `read_file` → `write_file` → `run_tests` 호출이 통과했다. 실제 파일 변경, 고정 테스트6개, 독립 재검사6개도 통과했다. 새 성능 벤치나 일반적인 코딩 품질 평가는 아니다.
- 종료·메모리 반환·기존 Qwen/채팅 서비스 응답 복원까지 통과했다. 메모리 가드 종료는 없었다. 검증을 마친 서버는 종료했으며 기본 채팅의 모델을 변경하지 않았다.

[결과 요약·최소 가용 메모리](analysis-assets/20261121-thor-public-image/summary.json) · [대화·도구 호출](analysis-assets/20261121-thor-public-image/acceptance.json) · [패치24개 동일성](analysis-assets/20261121-thor-public-image/patch-verification.json) · [종료·메모리 반환](analysis-assets/20261121-thor-public-image/completion.json) · [서비스 응답 복원](analysis-assets/20261121-thor-public-image/restoration.json) · [검증 근거 SHA256](analysis-assets/20261121-thor-public-image/provenance.json).

원자료: `runs/thor-public-image-20261121/`. 실행 명령은 고정된 생성물이므로 코드를 변경하면 다시 생성하고 검증해야 한다.

[작업 계획](THOR-PUBLIC-IMAGE-PLAN.md) · [기존 설정별 성능](THOR-VALIDATION-FINAL.md) · [Docker run 공식 문서](https://docs.docker.com/reference/cli/docker/container/run/)

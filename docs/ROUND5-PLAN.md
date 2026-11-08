# Round5 — NemoClaw 외 경로, Qwen 다음 GLM

2026-11-08 KST. 사용자는 NemoClaw-Thor 없이 더 빠른 설정을 찾고, 같은 모델 계열 내 양자화 변경을 허용했다. 실행 순서는 **Qwen 계열을 마친 뒤 GLM 계열**이다. 기존 Round4 결과와 소스·성공한 기준선은 보존한다.

## PRD

NemoClaw 제공 이미지·전용 패치를 사용하지 않는 후보를 구분해 같은 Thor에서 성능·품질·메모리 반환을 측정한다. 현재 Qwen 고정 P512/O256/C1 기준은37.8825 tok/s이며 고정 길이40 목표는 유지한다. 기존 독립 llama.cpp IQ3 MTP3는23.3549 tok/s였다. 양자화 또는 파생 가중치가 바뀌면 동일 품질·동일 연산의 엔진 가속으로 해석하지 않는다.

## Architecture / System design

- 실제 요청은 이미 vLLM에 직접 전달되고 있다. NemoClaw 에이전트/게이트웨이 제거로 줄일 오버헤드를 전제하지 않는다.
- 새 NVIDIA Jetson AI Lab Qwen recipe를 우선 사용한다. `ghcr.io/nvidia-ai-iot/vllm:qwen3.8-next-jetson-thor`의 registry digest는 `sha256:512bf772c7ef221df1a66ab9c95546d77daeba6ba61723692852e6eb0cae7526`, upstream label은 vLLM `385dce36bcee42309924a5ece951a96db3dce7f2`다. 추출한 실제 Thor patch는 native NVFP4 PLE와 SM110 QSA quant top-k 제한을 구현하며 Nemo import/path는 없다. NVIDIA의 수정판이며 무수정 stock vLLM으로 표시하지 않는다.
- **첫 시도는 이미 보유한 `nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6887e18c089fdea8509a33e63429a3300`과 새 NVIDIA 이미지의 조합**이다. cached config는 qwen4_exp이며 packed PLE의 U8 weight/F8 scale/F32 global scale 형식이 Thor patch의 선언과 맞는다. 이는 전체 loader/kernel 호환이나 성능 검증을 뜻하지 않는다. 캐시 SHA 재검증을 보존하고, 공식 checkpoint와 다른 새 조합으로 기록한다. 이 준비에서 가중치를 새로 내려받거나 삭제하지 않았다.
- 공식 recipe 저장소는 `local-inference-lab/Qwen3.8-Flash-Next-NVFP4`다. 최신 revision `6c01ac378d22f6652c9f392c87700496eca8e5dc`는43 shards의 QAD 파생본이지만, 실제 이미지의 MTP alias는 **`ada4da32a583a78aa47299f45a70603c950490b8`**를 가리킨다. 해당 config의 architecture/model_type을 공식 hf-overrides로 바꾸면 baked config와 완전히 같고, index SHA도 같다. 이 ada revision의35개 필수 가중치(98.57075GiB)는 첫 재사용 조합이 성립하지 않을 때 검토할 별도 fallback이다. 최신 QAD 설명을 오래된 ada revision에 소급하지 않는다. 기존 FP4-Local21 shards 또는 Radix 가중치와 동일 blob이 없으므로 같은 checkpoint의 파일 대체로 취급하지 않는다.
- FP4-Local 첫 시도는 `method=mtp`의 same-checkpoint 자동 선택을 사용한다. 고정 vLLM 소스는 별도 draft model이 없을 때 target을 선택하고 qwen4_exp를 Qwen4ExpMTP 설정으로 변환한다. 공식 ada용 baked `/opt/qwen38-mtp-model`을 FP4-Local에 섞지 않는다. 전체 모델 실행에서 실제 선택 경로를 확인하며 silent fallback을 허용하지 않는다.
- 기존 독립 llama.cpp 이미지·Qwen IQ3/Q8 draft와 GLM IQ1/Q4 draft는 보존하며, 신규 runtime이 성립하지 않으면 이 경로에서 MTP/CPU 정책을 제한적으로 탐색한다.
- 원본 측정6모듈과 Round3/4 검증 소스를 바꾸지 않는 재사용을 우선한다. 새 기능이 불가피하면 별도 파일/출력 경로에서 계획→RED/GREEN→coverage80% 이상→독립 검토 후 실행한다.

## Tech doc / 예산

- GPU 모델·probe·tuner는 root가 한 번에 하나만 실행한다. Qwen 실행이 끝나기 전 GLM 모델을 시작하지 않는다. 자료·메타데이터 조사는 병렬로 가능하다.
- 첫 선별은 계열별 최대4개 설정, 유망 후보만 총3개 새 서버로 확인한다. 첫 모델 실행부터 계열별 약2시간을 최초 GPU 예산으로 둔다. 준비/다운로드는 별도이며 속도 측정과 겹치지 않는다. 유료 API 사용 없음.
- 디스크20GiB 여유, 기존 reserve6GiB·live available4GiB·release tolerance3GiB를 유지한다. 이미지 pull 완료 기록의 잔여 디스크는43,157,618,688bytes(약40.19GiB)로, 새99GiB 모델을 바로 추가할 수 없다. 첫 시도는 보유 FP4-Local을 재사용한다.
- 이미지 pull과 기본 SM110 GPU kernel probe는 완료했다. 원본 probe는 kernel 성공이지만 최초120초 반환 검사가 실패한 상태로 보존한다(plain MemAvailable113.8GiB, baseline118GiB). 이후 별도 반환 재검사는 같은 plain MemAvailable baseline118GiB·tolerance3GiB·20초 안정 구간에서 통과했고, available126,943,690,752bytes를 기록했다. CPU7정책 원본(min972000/max2601000/schedutil), vm45390, GPU power auto도 확인됐다. 최초 실패와 후속 통과 차이의 원인은 확정하지 않으며 후속 통과로 최초 실패를 덮지 않는다. 기본 kernel probe는 전체 모델 검증이 아니다.
- 별도 가중치가 필요한 fallback은 새 용량 gate와 구체적인 자산 계획을 먼저 기록한다. 현재 FP4-Local은 첫 시도의 재사용 자산으로 보존한다. 성공한 Qwen/GLM 기준선·raw 결과·agent-app도 보존하며 포괄적 Docker prune이나 임의 가중치 삭제를 하지 않는다.
- 고정 길이: P512/O256/C1, 정확 token 수, seed20261104, temperature0, ignore EOS, warmup2+측정6. Chat: 자연EOS, 실제 template와 thinking 정책을 명시하고12문항 회귀 검사 및 작업별 속도·종료 이유를 별도로 기록한다.
- 모델·양자화가 바뀌면 tokenizer/본문·정답률 차이를 기록한다. 입력 길이 처리량 비교와 같은 원문 업무 완료시간을 혼동하지 않는다. 큰 품질 우위는 작은12문항으로 주장하지 않는다.
- 사용자 추가 요청으로 **각 계열에 코딩 에이전트 평가**를 추가한다. 별도 새 context16384/C1 서버에서 고정된 작은 Python 저장소3과제만 실행하며 core chat4096/32요청과 합치지 않는다. native OpenAI tool_calls로 read_file/write_file/run_tests를 수행하며 최대8turns·turn당2048output·과제당8192reported completion token·600초 상한을 둔다. 성공한 읽기·쓰기와 최종 수정본의 공개 테스트 통과, 그 결과 이후 assistant 종료 및 별도 최종 검사를 요구한다. 공식 SWE-bench 점수로 표시하지 않는다. 성공률·완료시간·토큰·도구실패·최종검사를 저장한다.
- 모델이 생성한 코드는 GPU 없는 별도 CPU Docker sandbox에서만 실행한다(network none, cap drop, no new privileges, 읽기 전용 root, task-only mount, CPU/RAM/time 제한). 호스트 명령 실행·docker.sock·비밀 파일·전체 workspace 마운트를 허용하지 않는다. 도구 경로·symlink·출력 크기를 검증한다. 평가 엔진 자체는 테스트 먼저 작성하고 독립 검토한다.
- 최종 가이드에 모델별 서버 설정·API주소·모델 ID·reasoning/tool parser·코딩 에이전트 클라이언트 연결 방법과 실제 검증 범위를 기록한다.
- 기동 실패/지원 거부/메모리 gate는 속도0이 아닌 별도 상태로 보존한다. 아키텍처 guard를 속이지 않는다.

## GLM 정책 실패 후속 검증

MTP 선별·반복 뒤 원래 GLM chat 검사에서 `enable_thinking=false`에도 추론이 출력되거나 추론 중 출력 한도에 도달했다. 원래32요청과 코딩3과제를 보존한 뒤, pinned llama.cpp에서 지원하는 `--reasoning-budget 0`을 추가한 별도 case로 같은 chat32·coding3을 확인한다. 템플릿·가중치·측정/판정 코드·과제·출력 예산을 바꾸지 않는다. 새 MTP 성능 후보를 추가하는 것이 아니라 관측된 정책 실패의 후속 검증이며, 최초 GLM2시간 예산 안에서 수행한다. 후속 계획, 소스 근거.

## Task list

- [x] Qwen 우선·GLM 후속 및 양자화 변경 허용 확인
- [x] 기존 독립 결과·가중치·디스크 확인
- [x] NVIDIA Thor image provenance·실제 patch·MTP 경로·기본 SM110 GPU kernel 확인(최초 반환 실패와 별도 재검사 통과 보존)
- [x] 디스크 확인 및 cached FP4-Local 재사용 첫 시도 준비(전체 모델 호환은 미검증)
- [x] 코딩 에이전트3과제·sandbox·실패/성공 판정·클라이언트 연결 지침 검증
- [x] Qwen 선별·반복·품질·반환 및 최종 선택
- [x] Qwen 종료 후 GLM 선별·반복·품질·반환 및 최종 선택
- [x] 가이드·설정·선택 이유·재현 명령·최종 호스트 확인 갱신

공식 자료: [Jetson AI Lab Qwen3.8 Flash Next](https://www.jetson-ai-lab.com/models/qwen3-8-flash-next/), [NVIDIA vLLM package](https://github.com/orgs/nvidia-ai-iot/packages/container/package/vllm). 현재 자료는 후보 근거이며 새 성능 측정 결과가 아니다.

완료 기록: [결과](ROUND5-RESULTS.md), [사용 가이드](ROUND5-FINAL-GUIDE.md), 최종 환경. 실패한 설정은 성공으로 바꾸지 않고 원문과 후속 재검증을 따로 보존했다.

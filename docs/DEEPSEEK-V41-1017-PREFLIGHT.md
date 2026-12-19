# DeepSeek V4.1 Flash 1017 추가 벤치 준비

2026-11-10. **NemoClaw와 FP4-local 정리 완료, 전체 모델 다운로드·SHA256 검증과 추가 벤치 완료.**
저장 공간 확보 후 실제 로딩·속도3회·Chat18·코딩3을 검증했다.
최종 결과는 [추가 벤치 보고서](DEEPSEEK-V41-1017-RESULTS.md)에 있다. 아래는 준비 당시의 검토와 실행 계획 기록이다.

## 고정 대상과 저장 공간

- 원본: `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- 원본 revision: `1bae0e1088993b9b82de08f59de5be5a34e42170`
- GGUF: `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, `UD-IQ1_S`
- GGUF revision: `2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba`
- 5개 shard 합계: **232,979,608,420 bytes = 216.98GiB**
- 마지막 Engram shard: 110,595,290,592 bytes = 103.00GiB
- 나머지 가중치: 약 113.98GiB
- 조사 당시 디스크 여유: 약 47.3GiB
- 저장소의 기존 다운로드 여유 20GiB를 유지하려면 **추가 약 189.7GiB** 필요

파일별 크기·SHA256·정확한 여유 공간은
사전 확인 JSON에 보관했다.
Hugging Face 메타데이터도 고정했다.

## 공간 확보 검토

현재 OpenCode용 Qwen IQ3·GLM IQ1과 별도로 다음 과거 벤치 가중치가 있다.

| 삭제 검토 대상 | 대략적인 사용량 | 삭제 시 영향 |
|---|---:|---|
| `~/.cache/thorbench/models/qwen/fp4-local` | 96GiB | SGLang FP4 등 과거 설정 재실행 시 가중치 재준비 필요 |
| `~/.cache/thorbench/models/qwen/nemoclaw` | 139GiB | NemoClaw FP8 과거 설정 재실행 시 가중치 재준비 필요 |

초기 검토에서는 두 폴더를 정리하면 다운로드 공간을 확보할 수 있었다. 기존 모델
파일 삭제는 사용자 선택 범위에 한정한다. 대안은 250GiB 이상 여유가
있는 별도 SSD 경로다. Engram을 SSD에서 읽으므로 저장장치 성능도 결과에 기록한다.

### 이후 승인·정리 결과

사용자가 NemoClaw 관련 삭제를 승인했다. `models/qwen/nemoclaw`,
`engine-cache/vllm-nemoclaw`, `engine-cache/vllm-nemoclaw-profile`과
`nemoclaw-thor/qwen38-flash-next-vllm`의 `sm110`, `sm110-flashinfer-moe`,
`sm110-gdn-cuda`, `sm110-fast-v3` 이미지 태그를 삭제했다. 측정 기록과 소스는
보존했다. 현재 OpenCode용 Qwen IQ3·GLM IQ1 및 DFlash는 유지했다.

정리 후 여유는 약 **189.25GiB**다. 모델만으로도 약 **27.73GiB**, 기존
20GiB 작업 여유를 포함하면 약 **47.73GiB** 추가 확보가 필요하다.
Docker 이미지 표시 용량은 공유 레이어 때문에 합산한 만큼 회수되지 않는다.
삭제 대상·이미지 식별자·전후 디스크 기록.

이후 사용자가 FP4-local 삭제도 승인했다. 해당 가중치 폴더 약 95.3GiB를
삭제해 여유 **284.48GiB**를 확보하고 전체 다운로드를 시작했다.
FP4 삭제 기록.

### 메타데이터 검사

첫 shard 5,780,868 bytes만 내려받아 SHA256을 확인했다. `gguf==0.19.0`으로
읽은 결과 architecture `deepseek41`, 이름 `DeepSeek-V4.1-Flash-1017`,
5개 shard·전체 tensor 1,043개·40개 block이 확인됐다. 첫 shard의 tensor는
0개로 모델 metadata 전용이다. 나머지 shard도 전체 다운로드·SHA256 검증을 마쳤으며, 모델
추론 성공이나 벤치 측정으로 세지 않는다. HTTP range로 각 shard 헤더를
검사해 Engram 103GiB, 첫 8개 block의 CPU 배치 후보 전문가 약 19.78GiB를 확인했다.
헤더 검사.

## 런타임과 메모리 조사

기존 llama.cpp `13ec8f614cfef964fe97bbf872bc436dbc484a1f`에
`src/models/deepseek41.cpp`가 존재하며 Engram metadata와 lazy tensor 코드가 있다.
이는 소스 지원 확인이지 이 GGUF의 실제 로딩 성공 증명은 아니다.

전체 파일 크기는 물리 RAM보다 크다. 배포자는 Engram을 SSD에 두고 필요한
행을 읽는 `mmap`·lazy loading을 설명한다. 비-Engram 가중치만 약 114GiB라
122GiB 물리 RAM에서 버퍼·KV·운영체제 여유가 작다. GPU/CPU가 RAM을 공유하는
Thor에서 CPU로 옮기는 것만으로 물리 메모리가 늘지는 않는다.

따라서 초안 모델 없이 context1024/C1부터 준비한다. 기존 reserve 6GiB,
live guard 4GiB와 종료 후 메모리 반환 검사를 유지한다. 파일 전체를 resident로
보는 기존 preflight는 그대로 통과시킬 수 없으며, Engram lazy 상태와 실제
상주량을 검증하는 별도 경로가 필요하다. 안전 검사를 우회해 로딩하지 않는다.

## 벤치 계획

1. 저장 위치 확정 후 고정 revision의 5개 shard만 내려받아 크기·SHA256 검사.
2. 고정 런타임에서 metadata·Engram lazy 배치·채팅 템플릿·도구 parser 확인.
   장비에 다른 모델 서버가 있다면 먼저 정상 종료·메모리 반환을 확인한다.
3. context1024/C1에서 작은 생성 smoke. 초기 로딩과 실제 메모리 여유 기록.
4. 기존 비교와 같은 P512/O256/C1, seed20261104, temperature0,
   warmup2 + 측정6, 독립 서버3회. TTFT·E2E tok/s·메모리·종료 여부 기록.
5. 메모리가 허용하면 기존 Chat18과 코딩3을 동일 조건으로 실행.
   thinking-off를 명시·응답으로 확인하고, 지원 불일치 시 별도 조건으로 표시.
6. DSpark는 추가 메모리가 필요하므로 기본 생성 완료 후에만 별도 검토.

기존 Qwen·GLM 측정은 과거 참고값으로 표시하며 새 동시 대조군처럼 취급하지
않는다. 성능 결과에는 quant·SSD offload·runtime·context 차이를 함께 기록한다.
실측 전에는 토큰 속도·정답률·OpenCode 호환성을 추정 결과로 채우지 않는다.

## 근거

- [DeepSeek 공식 모델 카드](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
- [Unsloth GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)
- [배포자의 Engram SSD 실행 안내](https://unsloth.ai/docs/models/deepseek-v4.1-flash)
- [고정 runtime의 DeepSeek 4.1 소스](https://github.com/ggml-org/llama.cpp/blob/13ec8f614cfef964fe97bbf872bc436dbc484a1f/src/models/deepseek41.cpp)

## 실행 구성과 검증 계획

기존 runner/runtime의 순차 실행·메모리 감시·종료 후 반환 확인과, 동결된
Round6 chat18/ Round5 coding3 평가기를 재사용한다. 역사적 실행 코드는 수정하지
않는다. 새 실험 폴더의 얇은 실행기만 이들을 연결하고 파일 검증 영수증,
실행기·평가기 SHA256, 실행 인자와 원시 결과를 남긴다.

초기 후보는 Engram CPU lazy + 첫 8 block CPU MoE, 나머지 GPU다. GPU 가중치
약 94.2GiB에 CPU 작업 집합 추정 8GiB + Engram 페이지 추정 4GiB를 더하고
기존 reserve 6GiB를 별도로 둔다. 이는 **실측 상주량이나 상한 보장이 아닌
시작 전 추정치**다. CPU mmap 페이지는 회수 가능하며, 실제 부하에서 달라진다.
4GiB live guard와 작은 smoke로 실제 적합성을 판정한다. smoke 실패 시 같은
설정으로 본 벤치를 강행하지 않는다.

실행기 검증은 먼저 실패하는 테스트를 작성한 뒤, 텐서 합산/CPU 전문가 선정,
검증 후 파일 변경 거부, 각 평가 context/반복수 보존을 확인한다. 파일 접근과
컨테이너 범위·종료 경로를 검토하며, 생성 코드는 기존 격리 sandbox에서만 실행한다.

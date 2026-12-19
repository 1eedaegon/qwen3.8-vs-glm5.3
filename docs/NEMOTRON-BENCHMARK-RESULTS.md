# Nemotron 3.5 Lightning: Thor 레시피 기반 비교

2026-11-10. **Nemotron 3.5 Lightning 30B-A3B NVFP4는 빠르지만, 이번 기본 구성은 기존 Qwen·DeepSeek과 비슷한 정확도라는 선정 기준을 충족하지 못했다.** 초안 없는 FP8 KV 구성은 E2E **57.55 tok/s**, 첫 토큰 **0.193초**, 정답·형식 **9/12**, 정보 추출 **0/2**, 도구 호출 코딩 **2/3**이었다. 코딩 총32.18초에는 실패한 과제도 포함된다. 성공한3과제의 완료시간으로 해석하면 안 된다.

## 기존 결과와 비교

| 구성 | E2E tok/s | TTFT p50 | 정답·형식 | 추출 | 코딩 | 코딩 총 시간 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen IQ3 + DFlash Q8 n2 | 24.98 | 1.947초 | 12/12 | 2/2 | 3/3 | 82.18초 |
| GLM IQ1 + DFlash Q8 n5 | 17.15 | 4.360초 | 6/12 | 1/2 | 3/3 | 106.99초 |
| DeepSeek IQ1 + DSpark Q8 n5 + 캐시2GiB | 8.05 | 11.869초 | 11/12 | 2/2 | 3/3 | 252.95초 |
| **Nemotron Lightning NVFP4, 초안 없음, FP8 KV** | **57.55** | **0.193초** | **9/12** | **0/2** | **2/3** | **32.18초·1과제 실패** |

Qwen·GLM은11월8일, DeepSeek은11월10일의 기존 결과이며 Nemotron과 동시에 재측정한 대조군이 아니다. 모델·양자화·런타임·템플릿·토크나이저가 다르다. 동일 토큰 길이도 동일 입력 문자열을 뜻하지 않는다. 따라서 전체 구성의 비교이며, 통합 메모리 아키텍처나 특정 커널 하나의 효과를 분리한 결과가 아니다.

[Qwen·GLM 원자료와 조건](ROUND6-RESULTS.md) · [DeepSeek 최적화](DEEPSEEK-OPTIMIZATION-RESULTS.md) · [이번 계획](NEMOTRON-BENCHMARK-PLAN.md)

## 고정 길이 속도

P512/O256, context1024, C1, temperature0, seed20261104, ignore EOS. 각 서버에서 워밍업2회 후6회 측정, 독립 서버3개·총18개 측정 요청이다. 기존 OpenAI completion 측정기를 재사용하고 실제 usage의 입력·출력 토큰 수를 검증했다. 요청마다 다른 접두사와 새 연결을 사용했다. prefix cache는 공식 레시피대로 켰다.

| 새 서버 | E2E 중앙값 | TTFT p50 | 기동 시간 |
|---|---:|---:|---:|
| 1 | 57.551 tok/s | 0.1931초 | 83.96초 |
| 2 | 57.850 tok/s | 0.1930초 | 83.90초 |
| 3 | 57.305 tok/s | 0.1938초 | 84.32초 |

대표값은 서버별 중앙값3개의 중앙값이며 범위57.30~57.85는 신뢰구간이 아니다. 대응하는 여섯 출력 SHA256은 세 서버에서 모두 같았다. 초기2요청 탐색56.57 tok/s는 위 집계에서 제외했다.

**TTFT는 워밍업 후512토큰 요청의 첫 토큰 지연이다.** 최초 탐색 서버의 준비에는229.12초가 걸렸다. 커널·컴파일 캐시가 준비된 최종 서버들의 기동 시간도 위 표에 별도로 기록했다. DeepSeek OpenCode 첫 요청의433.69초는 약1.1만 입력 토큰을 처리한 별도 작업이므로0.193초와 직접 비교할 수 없다. 이 Nemotron 구성의 실제 OpenCode 첫 요청은 측정하지 않았다.

속도 검증에서 관측한 최소 가용 RAM은 **71.03GiB**였다. 서버는 모델 로딩 사용량17.82GiB를 보고했으며, 이는 KV·컴파일·운영체제를 포함한 총 메모리 사용량이 아니다. vLLM은 사용률0.35 예산에서 KV/Mamba 풀을 마련하므로, 풀 크기와 실제 대화가 사용한 KV 크기도 구분해야 한다.

속도·메모리 집계와 각 실행 경로

## 정확도와 실제 코딩

기존 Chat18의 질문·정답·형식 검사·출력 상한·thinking off 설정을 유지했다. 정답 채점12개와 추출2개를 평가했고, 코드·이야기4개는 관찰만 했다. 요청 전송 오류·잘림·reasoning 누출은 없었지만 다음 문항이 실패했다.

| 문항 | 실패 |
|---|---|
| C1 | 올바른 배열을 Markdown 코드블록에 넣어 JSON-only 위반 |
| R2 | `자료 없음` 앞에 `주차 요금:`을 붙여 정확한 출력 조건 위반 |
| J3 | 올바른 객체를 Markdown 코드블록에 넣어 JSON-only 위반 |
| W-E1 | 작업 이름 `alpha, gamma` 대신 문서 ID `A, C` 추출 |
| W-E2 | 최신 aurora 객체 하나 대신 aurora 기록 세 개의 배열 반환 |

코딩은 context16384에서 동결된 도구·공개/숨김 테스트·sandbox를 그대로 사용했다.

| 과제 | 결과 | 시간 |
|---|---|---:|
| stats-bugfix | 통과 | 7.75초 |
| korean-slug-feature | 통과 | 10.10초 |
| cart-multifile | 숨김 테스트 실패 | 14.30초 |
| 합계 | **2/3** | **32.18초** |

실제 read_file/write_file/run_tests 도구를 사용했고 총13번 모델에 요청했다. 장바구니는 소계999·할인149·배송비500에서 총액1350이어야 하지만1349를 반환해 반올림/버림 순서 검사를 실패했다. 생성 코드를 사후 수정하거나 실패를 제외하지 않았다. 작은 고정 과제 묶음으로 광범위한 코딩 능력을 일반화하지 않는다.

코딩 집계·원자료

## KV 정밀도 대조

FP8 attention의 q/prob 보정값 경고를 근거로 KV 정밀도 대조를 계획했다. 첫 `--kv-cache-dtype auto` 시도는 체크포인트 설정에 따라 **FP8 E4M3로 해석됐다.** 엔진 설정과 FlashInfer 로그로 확인했으며, 이 실행은 BF16 대조가 아니다. 결과는9/12·추출0/2, 18개 중15개 출력이 원래 FP8 실행과 동일했고 다섯 실패 문항 답변은 모두 같았다. 이를 근거로 KV 정밀도의 인과 효과를 판단하지 않는다.

실제 대조는 `--kv-cache-dtype bfloat16`을 명시하고 나머지 실행 옵션·가중치·질문을 유지했다. 엔진의 BF16 적용을 확인했으며 결과는 **정답·형식9/12, 추출0/2**로 개선되지 않았다. 18개 중14개 출력이 FP8 실행과 완전히 같았고 실패 문항도 동일했다. 다만 런타임의 자동 선택으로 attention backend도 FLASHINFER에서 FLASH_ATTN으로 바뀌었다. 따라서 실행 옵션 하나의 대조이며, 커널을 고정한 순수 정밀도 실험은 아니다. 다른 런타임이나 가중치 양자화의 영향을 배제한 결과도 아니다.

원래 결정 · auto 적용 확인과 정정 · 명시적 BF16 대조 결정 · BF16 결과·실제 자료형·backend · 세 Chat18 전체 판정

## 레시피와 재현 범위

[공식 Thor compose 레시피](https://github.com/NVIDIA-AI-Blueprints/nemotron-voice-agent/blob/1f5bd71050d79d94890675800b20533178f28abe/docker/docker-compose.nemotron35-lightning.yaml)의 모델·Marlin MoE·FP8 KV·FlashInfer Mamba·align cache·prefix caching·async scheduling·GPU 사용률0.35·네이티브 reasoning/tool parser를 적용했다. 모델은 이전에 예로 든9B가 아닌 최신 Thor 레시피의30B-A3B다.

공식 배포 스택 전체를 동일하게 재현한 것은 아니다. 음성/웹 서비스를 제외하고 기존 OpenAI HTTP 서버와 동결된 평가기를 사용했다. 레시피의 vLLM0.31.0 대신 이미 설치된 CUDA13 ARM64 이미지와 SM110 안전 커널 제외 설정을 재사용했다. 기존 JetPack 환경에서 CUDA 실행과 실제 모델 기동을 검증했으며 OS 업그레이드는 하지 않았다. C1·문맥 길이·thinking off·생성 설정은 기존 벤치 계약에 맞췄다.

- 본체: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, revision `bee7596271d1495f6992ae224aefde4410e816b8`.
- 초안: 같은 계열 `NVFP4-DSpark`, revision `6d127b50ecd98562cea85d0087680b7d86091fb0`. 다운로드·SHA 검증만 했으며 기본 정확도 기준 미달로 DSpark 실행은 보류했다.
- 런타임: vLLM `0.1.dev23337+g3af35c188`, image `sha256:30fcb89fc40b20d28dc7b96734ba3dcfdba46ae1e61e14c8a08af7f63d4d2774`, PyTorch2.14.0+cu130, SM110.
- 신규 다운로드 약21.36GiB. 기존 Qwen·GLM·DeepSeek 가중치는 보존했다. 측정 중 다운로드는 없었다.
- reserve6GiB·live guard4GiB·단일 서버 잠금·종료 후 반환 검사를 유지했다. CPU/메모리 클럭 고정은 하지 않았다.

```sh
# 이 작업공간의 고정 interpreter·모델·실험 파일을 사용하는 재현 명령
PYTHONPATH="$PWD" /nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python \
  runs/nemotron-20261110/harness/campaign.py screen \
  --out runs/nemotron-recheck-screen
# screen 대신 chat 또는 coding; 기존 결과 폴더를 덮어쓰지 않도록 새 out 사용
```

새 실행기 단위 테스트16개·문장/분기 커버리지95.49%를 통과했고, 실제 HTTP·도구·sandbox 실행으로 통합 경로를 검증했다. 실행 완료와 모델 정답 통과를 구별한다. 코드·명령 구성·파일 검증·종료 처리는 inline 검토했다. 원자료와 하네스는 Git ignore 대상인 `runs/nemotron-20261110/`에 보존하며, 변경 전 소스도 manifest SHA와 대응시켰다. 이 실행기는 해당 로컬 파일과 모델이 설치된 작업공간용이다.

총8개 서버 실행이 모두 종료·메모리 반환을 완료했고, 전체 관측 최소 가용 RAM은 **70.27GiB**였다. 커널 `oom_kill`은2→2로 증가하지 않았다. 원래 GPU 전력 제어·최소 여유 메모리 정책을 복원했으며 현재 모델 서버는 종료 상태다. 남은 디스크는38.36GiB다. 정확도 선정 기준 미달로 기본 모델 변경·OpenCode 등록·DSpark 속도 탐색은 하지 않았다. 기존 staging 해시는 그대로이며 커밋하지 않았다. 완료·메모리·정책·staging 감사.

하네스 검토 · 소스 버전 대응 · 다운로드 검증

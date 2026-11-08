# Qwen3.8-Flash-Next — Thor 권장 설정과 검증 범위

2026-11-07 최종. 검증한 C1 범위의 속도 우선 권장 설정은 **Qwen3.8-Flash-Next FP8 hybrid + NemoClaw fast-v3 + block FP8 CUTLASS + MTP4 + graph `[1,2,4,5,8]` + CPU 최소 2601 MHz**다. 고정 길이와 대화를 각각 새 서버 세 번으로 확인했다. 고정 길이 40 tok/s 목표는 미달이며 탐색하지 않은 조합의 전역 최적을 뜻하지 않는다. [전체 결과](ROUND3-RESULTS.md), 정확한 환경·실행 명령, [전체 모델 비교와 실패 재시도](ROUND2-RESULTS.md).

## 고정 길이 C1 — CPU+CUTLASS 세 재시작

입력512/출력256/동시1의 e2e는 **37.8220 / 37.9739 / 37.8314 tok/s**, 중앙값 **37.8314 tok/s**다. 같은 CUTLASS의 원래 CPU 정책 단회 36.5329 대비 약 **+3.55%**이며 출력 해시·MTP 수락 카운터는 기준선과 세 실행에서 모두 같다. CPU minimum만 기존 maximum인 **2601 MHz**로 올렸다. GPU/EMC/governor/max 정책은 유지했고 실험 종료 후 원래 minimum 972 MHz 복원을 확인했다.

| 프로필 | C1 e2e tok/s | 검증 범위 |
|---|---:|---|
| CUTLASS MTP4, 원래 CPU 정책 | 36.5329 | 1회 기준선 |
| CUTLASS MTP4, CPU min2601 | **37.8314** | 3회 중앙값, 범위37.8220–37.9739 |
| Triton MTP4, CPU min2601 | 38.0148 | 단회 관측값, 해당 CPU 모드의 대화 품질 미측정 |

CPU+Triton의 단회 최고값을 반복 검증값과 같은 확실성으로 보지 않는다. **세 재시작 각각 40 tok/s 이상** 목표는 여전히 미달이다. 원본 반복 결과, 자동 복원 완료.

## C1 대화 — CPU 고정 후보와 원래 정책의 비교

출력 상한 안에 최종 답변을 받는 이번 대화 프로필은 `chat_template_kwargs.enable_thinking=false`를 사용했다. reasoning을 끄는 것이 일반 품질 향상을 뜻하지는 않는다. 아래 각 행은 독립 서버 세 번이다.

| 조건 | 서버별 tok/s | 재시작 중앙값 | 완료·품질 |
|---|---|---:|---|
| 원래 CPU, 기본 thinking | 39.1588 / 40.9269 / 44.5238 | 40.9269 | 30개 중 18개는 추론 중 length 종료 |
| CPU min2601, 기본 thinking | 44.9564 / 47.8181 / 47.9778 | 47.8181 | 30개 중 18개는 추론 중 length 종료 |
| 원래 CPU, thinking off | 59.0621 / 59.9457 / 59.9329 | 59.9329 | 30/30 본문 + stop |
| CPU min2601, thinking off | 62.6515 / 62.8166 / 62.6829 | **62.6829** | 30/30 본문 + stop |

속도는 각 서버의 completion_tokens 합 / HTTP 경과 시간 합을 구한 뒤 세 서버의 중앙값을 취했다. CPU 고정의 off 관측 범위는 **62.6515–62.8166 tok/s**, 기존 중앙값 대비 **+4.59%**다. 기본 thinking의 관측 개선은 +16.84%지만 추론 토큰을 포함하며 완성 답변 속도가 아니다. 기준선과 후보를 시간순 묶음으로 실행했고 동적 memory fraction·캐시·순서 영향이 남아 있어 CPU만의 인과 효과로 확정하지 않는다.

CPU 고정 후보에서 고정 12문항을 세 번 재생해 **36/36 판정 통과**했다. 고유한 문제 36개를 평가했다는 뜻은 아니다. 후보 품질 답변 36개와 속도 응답 60개 모두 기준선의 대응 답변 본문·추론·토큰 수·종료 이유가 일치했다. 생성 코드 실행이나 일반 모델 지능 평가는 하지 않았다. CPU 대화 최종 감사, 원래 CPU 정책의 재현성.

## 유지할 설정

| 항목 | 값 |
|---|---|
| 이미지 | `sha256:582de206cd5f6cde5d47f6922285c8784c3ba6c154561a1d57a24db786b00498` |
| 모델 | RadixArk Qwen3.8-Flash-Next-NVFP4의 기존 `7b719225…-fp8hybrid` 파생 snapshot |
| speculative | MTP4 |
| CUDA graph | PIECEWISE, `[1,2,4,5,8]` |
| KV / SSM | auto / bfloat16 |
| PLE | mmap, workers14, MADV_RANDOM1, prefetch1/min_rows512, FAST_ROWS0 |
| GDN / MoE | cuda / flashinfer_cutlass |
| draft vocabulary | 기존 coding 47,149행 |
| block FP8 | CUTLASS; tensorwise FP8·INT8 제외는 유지 |
| GPU memory fraction | 기존 runner의 가용 메모리 기반 계산과 reserve/guard 유지 |
| CPU | 실험 중 7개 policy minimum 2601000 kHz; 기존 maximum/governor 유지, 종료 후 minimum 972000으로 복원 |
| 전력 모드 | 기존 120W mode1 |

CUTLASS 프로필의 실제 제외 목록은 다음과 같다. 전체 blacklist를 비우지 않는다.

```text
VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel,CutlassInt8ScaledMMLinearKernel
```

기존 `/v1/completions` P512/O256/C1은 context1024, 대화 검증은 context4096이다. 이 C1 결과를 새 CUTLASS 설정의 32K·동시성4 결과로 외삽하지 않는다. 기존 Triton/MTP4의 32K 및 동시성4 실측은 [Round2 설정](ROUND2-SETTINGS.md)에 남아 있다.

## 탐색 결과를 읽는 기준

- MTP5/block48/graph6는 대화 off 단회 60.9647 tok/s였으나 답변 길이·내용이 달랐다. 기본 thinking 속도는 36.0997 tok/s였다. 단회 최고값만으로 MTP4를 대체하지 않는다.
- Triton kernel 설정 탐색은 두 cold 측정법에서 최종 채택 후보가 없었다. 모델용 새 overlay는 실행하지 않았다.
- CPU min 972→2601 MHz의 Triton 단회 screen은 38.0148 tok/s였다. 같은 출력·수락 패턴에서 약 3.84% 빨랐지만 반복 검증을 마친 값은 아니다.
- 고정 P512/O256/C1의 **세 재시작 모두 40 tok/s 이상** 목표와 자연 대화의 약 63 tok/s는 다른 판정이다. 서로 바꾸어 목표 달성으로 표시하지 않는다.

## 재현

실제 실행은 재현 문서의 pinned Python과 source manifest를 사용한다. CPU 고정 프로필은 wrapper가 snapshot/apply/기존 runner/restore 순서로 수행하며, 매번 새 출력 디렉터리를 지정한다. 다음은 검증한 대화 프로필의 재현 명령이다. 고정 길이는 별도 새 출력 폴더에 `--workload screen`으로 실행한다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
/nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python \
  runs/round3-20261107/cpu-clock-experiment/run.py \
  --source runs/round2-20261107/qwen-screen/manifest.json \
  --out runs/round3-20261107/repro-cpu-cutlass-chat-03 \
  --variant cutlass --workload chat --repeats 3 --timeout 2000 --port 18080
```

마지막 실험 후 CPU 원본 7개 정책, 메모리 reserve 정책, GPU power control 복원과 GPU 정상·벤치 컨테이너 부재를 실제 호스트에서 확인했다. 영구 CPU 고정은 적용하지 않았다. 최종 환경 확인.

# Thor 권장 설정·벤치 목록 — Round4

2026-11-08 KST. 현재 검증한 C1 범위의 기본 설정은 **Qwen3.8-Flash-Next FP8 hybrid / NemoClaw fast-v3 / block FP8 CUTLASS / MTP4 / CPU 최소2601 MHz**로 유지한다. 고정 P512/O256/C1 세 재시작 중앙값은 **37.8825 tok/s**다. 전역 최적이나 40 tok/s 달성이라는 뜻은 아니다. [측정 결과](ROUND4-RESULTS.md), 재현 환경·명령, [이전 전체 모델 비교·실패 재시도](ROUND2-RESULTS.md).

## 용도별 선택

| 용도 | 설정과 판단 |
|---|---|
| 고정 길이 C1·범용 기준점 | MTP4 + graph `[1,2,4,5,8]`. MTP5와 중앙값은 비슷하지만 전체 처리량과 느린 입력에서는 유리했다. |
| 제한된 출력 예산 안의 대화 | 같은 MTP4에 `chat_template_kwargs.enable_thinking=false`. 새 대조62.8559 tok/s, 이전 세 서버 중앙값62.6829. 본문+stop을 확인한 범위의 권장이다. |
| JSON·긴 코드 중심의 대화 | MTP5 + block48 + graph `[1,2,4,6,8]` + thinking-off를 별도 선택지로 유지. 세 서버 중앙값64.9063 tok/s, 범위63.9459–65.0158. 새 MTP4 대조 대비+3.26%지만 Q&A·Math는 약6% 느렸다. |
| 기본 thinking | 속도와 최종 답변 유무를 함께 확인한다. 같은 cap에서 MTP5의 Code는 최종 본문+stop을 반환했지만 MTP4는 추론 중 종료됐다. 생성 코드의 실행 정확성은 채점하지 않았다. |
| 32K·동시성4 | 새 CUTLASS+CPU 설정의 실측이 없다. 기존 [Round2 Triton 결과](ROUND2-SETTINGS.md)를 별도 참조하며 C1 수치를 외삽하지 않는다. |

MTP5와 MTP4는 자연 종료 출력 길이·본문도 달랐다. Code는 최초 실행에서 느렸으나 최종 세 서버의 작업별 중앙값은 새 MTP4 대조보다6.42% 높았다. 범위54.5640–64.5715로 변동이 커 단회 결과를 일반화하지 않는다. JSON·LongCode가 생성 토큰의87.85%를 차지하므로 전체 평균으로 모든 작업을 대표하지 않는다. 작업별·품질·종료 이유 비교.

## 유지할 값

| 항목 | 값 |
|---|---|
| 이미지 | `sha256:582de206cd5f6cde5d47f6922285c8784c3ba6c154561a1d57a24db786b00498` |
| 모델 | RadixArk Qwen3.8-Flash-Next-NVFP4, base revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594`에서 변환한 로컬 snapshot `7b719225242aacd3dbd3f9407468c2ee9a9d2594-fp8hybrid` |
| 기본 draft·graph | MTP4, PIECEWISE, `[1,2,4,5,8]` |
| KV·SSM | auto / bfloat16 |
| PLE | mmap1, workers14, prewarm0, MADV_RANDOM1, FAST_ROWS0, prefetch1/min_rows512 |
| GDN·MoE | cuda / flashinfer_cutlass |
| draft vocabulary | 기존 coding 47,149행 파일 유지 |
| block FP8 | CUTLASS. tensorwise FP8·INT8 제외는 유지 |
| 메모리 | runner의 동적 fraction과 reserve/guard 유지; 완료 screen의0.844–0.847 관측값을 상수로 강제하지 않음 |
| CPU | 7개 policy의 minimum만 기존 maximum2601000 kHz로 올린 후 종료 시972000으로 복원 |
| 전력·GPU·EMC | 기존120W mode1·기존 GPU/EMC 정책 유지 |
| 문맥·동시성 | 고정 길이 context1024/C1, 대화 context4096/C1 |

```text
VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel,CutlassInt8ScaledMMLinearKernel
```

전체 blacklist를 비우지 않는다. 전체 launch와 splitting_ops는 저장된 `launch.json` 및 기존 runner를 재사용한다. 일반 vLLM 이미지에 일부 플래그만 복사한 결과와 같지 않다.

## 우선순위가 높은 벤치

| 순서 | 벤치와 조건 | 이번 증거·다음 판단 |
|---|---|---|
| 1 | 정확 P512/O256/C1, warmup2+측정6, 새 서버3회 | MTP4/MTP5 각각 완료. 요청 e2e·wall aggregate·입력별 지연·MTP counter를 함께 본다. |
| 2 | 자연 종료 Q&A/Code/JSON/Math/LongCode, 각2회, default/off 분리 | 길이·reasoning·finish·전체 응답과 작업별 속도를 비교한다. 두 라운드를 독립 서버 두 개로 세지 않는다. |
| 3 | 한국어·코드·JSON·문서 QA 품질12문항 | exact/JSON/static AST의 작은 회귀 gate다. 반복 통과 수와 고유12문항을 구분하며 생성 코드는 실행하지 않았다. |
| 4 | 새 CUTLASS 설정의 P2K/8K/32K 및 C2/C4 | 아직 미실행. 기존 Triton 결과와 분리하고 메모리·실패율·요청 지연도 기록한다. |
| 5 | 독립 업무 holdout, 코드 실행·지시 준수·긴 문맥 정확도 | 아직 미실행. 공개 평가와 준비 조건은 [기존 벤치 목록](BENCHMARK-RECOMMENDATION.md)의3절을 참조한다. |
| 6 | 캐시 hit/miss·교차 순서·지속 운전 | 아직 독립 검증하지 않았다. 현재 default→off 고정 순서와 작은 표본의 한계를 해소한다. |

현 시점에서 MTP3나 full vocabulary를 속도 후보로 반복할 우선순위는 낮다. Full-vocab은6요청 모두 느렸고 수락률도 개선되지 않았다. 다음 최적화는 **FAST_ROWS의 실제 warm-cache 대조**, 독립 calibration을 갖춘 더 작은 draft vocabulary, 계측을 선행한 QSA metadata 갱신 구현 순서로 검토할 수 있다. 새 가설의 효과는 아직 측정하지 않았다. 근거·준비 조건.

## 재현

새 출력 폴더에서 다음 명령으로 기본 설정의 대화3회를 실행한다. 고정 길이는 별도 새 폴더에 `--workload screen`을 사용한다. CPU wrapper가 snapshot→apply→benchmark→restore를 수행한다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
/nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python \
  runs/round4-20261107/cpu-clock-experiment/run.py \
  --source runs/round2-20261107/qwen-screen/manifest.json \
  --out runs/round4-20261107/repro-cutlass-chat-01 \
  --variant cutlass --workload chat --repeats 3 --timeout 2100
```

MTP5 비교는 새 폴더와 `--variant cutlass-mtp5`를 함께 지정한다. CLI의 `baseline`은 Triton이며 이 문서의 MTP4 대조는 `cutlass`다. CPU를 영구 고정하는 설정은 적용하지 않았다. 전체13서버·208요청과 최종 실제 환경 복원을 확인했다. [사용자 확인 가이드](FINAL-GUIDE.md), 전체 집계, 호스트 복원 근거.

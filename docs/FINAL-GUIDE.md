# Thor 벤치 최종 확인 가이드

후속 독립 런타임·Qwen/GLM 코딩 과제·OpenCode 연결·최종 환경 확인은 [Round5 최종 가이드](ROUND5-FINAL-GUIDE.md)를 먼저 확인한다. 아래는 기존 Round4 기준선과 결과를 보존한 기록이다.

2026-11-08 KST 최종. 마지막 MTP5 재시작과 실제 호스트의 환경 복원 확인까지 완료했다. 이번 라운드는 **13서버·208개 측정 요청**, 품질은 **고유12문항×5서버=60/60 판정 통과**다. 이 문서는 **무엇을 쓰고, 왜 선택했고, 직접 어디를 확인하면 되는지**를 위한 진입점이다.

## 1. 먼저 볼 결론

**고정 길이 C1의 기본 설정은 Qwen3.8-Flash-Next FP8 hybrid + NemoClaw fast-v3 + CUTLASS + MTP4 + CPU 최소2601 MHz다.** 이번 세 재시작의 e2e 중앙값은 **37.8825 tok/s**다. MTP5는 같은 지표에서37.8742로 비슷했지만 wall aggregate가3.16% 낮고 느린 입력도 악화됐다. 따라서 기본 설정을 바꾸지 않는다.

대화 속도는 다른 지표다. MTP4의 새 thinking-off 대조는62.8559 tok/s였다. MTP5의 세 서버 중앙값은 **64.9063 tok/s**, 범위63.9459–65.0158로 새 대조보다 **3.26% 높았다**. JSON·긴 코드 중심에는 MTP5를 별도 선택지로 둘 수 있으나 Q&A·Math는 약6% 느렸다. **고정 길이40 tok/s 목표는 미달**이며 자연 대화의60대 수치로 달성을 판정하지 않는다.

Code는 첫 MTP5 실행에서 느렸지만 최종 작업별 중앙값은 새 MTP4보다6.42% 높았다. 실행별 변동이 있어 첫 관측을 일반화하지 않는다. JSON·LongCode가 MTP5 off 생성 토큰의87.85%를 차지하므로 pooled 평균을 모든 작업의 체감 속도로 해석하지 않는다. 현재 MTP4 대화 대조는1회, MTP5는3회이며 이전 MTP4 세 서버는 별도 참고값이다.

바로 볼 문서:

- [권장 설정과 벤치 우선순위](ROUND4-SETTINGS.md): 실행할 값과 적용 범위.
- [Round4 전체 결과](ROUND4-RESULTS.md): 선별·반복·품질·검증 한계.
- 고정 길이 원문 비교, 대화 원문 비교: 서버별 값과 응답 비교.
- [전체 모델 비교와 실패 재시도](ROUND2-RESULTS.md), [CPU helper 실패·복구와 CUTLASS 검증](ROUND3-RESULTS.md): 이전 실패를 포함한 이력.

## 2. 설정을 선택한 이유

| 항목 | 적용 값 | 이유와 한계 |
|---|---|---|
| 모델·런타임 | 기존 FP8 hybrid + NemoClaw fast-v3 이미지 | 이 Thor SM110에서 실제 로딩·요청·반환까지 성공한 경로다. Qwen/GLM의 전체 품질 우위를 판정한 것은 아니다. |
| block FP8 | CUTLASS | 이전 수치 검증과 대화 회귀 검사를 통과한 경로다. tensorwise FP8·INT8 제외 목록은 유지한다. |
| MTP | 기본4 | 이번3대3 고정 길이 비교에서5로 바꿀 속도 근거가 없다. MTP3 단회는37.0989로 느렸다. |
| CUDA graph | PIECEWISE, `[1,2,4,5,8]` | 기존 MTP4 프로필과 함께 검증한 크기다. MTP5는 block48 및 graph `[1,2,4,6,8]`를 함께 바꾼 별도 묶음이다. |
| CPU | 측정 중 minimum2601000 kHz, 종료 후972000 복원 | 기존 maximum/governor를 유지한 채 CPU minimum을 기존 maximum으로 높이는 후보를 실측했다. GPU·EMC 최대 클럭 고정과 다르며 영구 적용하지 않았다. |
| draft vocabulary | 기존47,149행 유지 | full vocabulary는 단회6요청 모두 느렸고 중앙값이27.5424로 하락했다. 수락률 개선도 없었다. |
| PLE | mmap, workers14, FAST_ROWS0, 기존 prefetch 조건 | 성공한 메모리 배치와 비교 조건을 유지한다. FAST_ROWS의 warm-cache 최적값은 아직 별도 검증하지 않았다. |
| 메모리 | runner의 동적 fraction·reserve·guard | UMA에서 모델·KV·page cache가 RAM을 공유한다. 이번 screen의0.844–0.847 관측값을 무조건 고정하지 않는다. |
| thinking | 제한된 출력 예산의 대화에서는 off를 별도 사용 | 평가한 off 요청은 최종 본문+stop을 반환했다. 기본 thinking은 일부 문제에서 추론 중 length로 끝났다. 일반 추론 품질 향상을 뜻하지 않는다. |
| 전력 | 기존120W mode1 | 모든 후보의 비교 조건을 유지했다. GPU/EMC 주파수 축은 활성 계측 근거가 부족해 변경하지 않았다. |

모델 revision·이미지 SHA·전체 환경변수는 [설정 표](ROUND4-SETTINGS.md)와 재현 문서에 있다. 작은 플래그 일부만 다른 vLLM 이미지에 복사해 같은 성능을 기대하지 않는다.

## 3. 직접 다시 실행하기

다음은 **벤치 재현 명령**이다. 서버를 자동 시작하고 측정 후 종료·반환·CPU 복원까지 수행한다. 상시 서비스 배포 명령이 아니다. 한 번에 하나만 실행하며 사용하지 않은 새 출력 폴더를 지정한다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
/nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python \
  runs/round4-20261107/cpu-clock-experiment/run.py \
  --source runs/round2-20261107/qwen-screen/manifest.json \
  --out runs/round4-20261107/my-cutlass-screen-01 \
  --variant cutlass --workload screen --repeats 3 --timeout 1800
```

대화 재현은 별도 폴더에서 실행한다. 품질12문항→default10요청→thinking-off10요청을 각 새 서버에서 수행한다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
/nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python \
  runs/round4-20261107/cpu-clock-experiment/run.py \
  --source runs/round2-20261107/qwen-screen/manifest.json \
  --out runs/round4-20261107/my-cutlass-chat-01 \
  --variant cutlass --workload chat --repeats 3 --timeout 2100
```

MTP5 비교 시 출력 폴더를 새로 지정하고 `--variant cutlass-mtp5`로 바꾼다. CLI의 `baseline`은 Triton이다. 이 가이드의 MTP4 대조는 **`cutlass`**다. 기존 결과 폴더를 지우거나 덮어써서 재사용하지 않는다.

## 4. 결과 파일을 읽는 순서

예를 들어 `my-cutlass-chat-01`로 실행했다면 다음 경로를 차례로 확인한다.

| 파일 | 확인할 내용 |
|---|---|
| `completion.json` | CPU wrapper의 `ok=true`, benchmark returncode0, restore의 `ok=true`와 `phase=restored`. 속도 결과와 복원 결과는 별개다. |
| `benchmark/completion.json` | 요청 실행의 완료 여부. 전체 품질 통과는 각 result의 별도 필드도 확인한다. |
| `benchmark/attempts/*/launch.json` | 실제 이미지·환경변수·argv·동적 memory fraction·context. 문서의 기대값보다 실제 실행값을 우선한다. |
| `benchmark/attempts/*/result.json` | `status=ok`, summary.valid, release 기록. Chat은 execution_complete와 quality_passed도 확인한다. |
| 같은 폴더의 `replay.json` | 12개 품질 판정과 실제 본문·reasoning·usage·finish. 고유12문항 반복임을 확인한다. |
| 같은 폴더의 `sgbench.json`, `sgbench-thinking-off.json` | 모드별10요청, 토큰 합·시간 합·aggregate_tps, 작업별 답변과 종료 이유. |
| 같은 폴더의 `server.log` | 시작·compile·graph·경고·cleanup 로그. cleanup traceback 하나만으로 최종 release 실패/성공을 단정하지 않는다. |

고정 길이 `summary.e2e_tps_median`은6요청의 출력 토큰/HTTP 경과 시간 중앙값이다. 세 서버의 중앙값을 다시 구해 비교한다. `aggregate_tps`는 요청 사이의 계측 시간을 포함한 wall 분모이므로 다른 지표다.

Chat의 속도는 `sum(completion_tokens)/sum(HTTP elapsed)`다. reasoning 토큰도 포함하며 모델 로딩·품질 검사·요청 사이 대기 시간은 제외한다. Default에서 본문 없이 `finish_reason=length`로 끝난 응답을 완성 답변으로 세지 않는다. 생성 코드가 있어도 실행 정확성을 검사했다는 뜻은 아니다.

## 5. 채택·보류를 판단하는 기준

- 고정 길이 합격선은 **세 재시작 각각 e2e 중앙값40 이상**이다. 최고 한 번의 값이나 자연 종료 대화 값으로 바꾸지 않는다.
- 전체 평균과 요청별 지연을 함께 본다. MTP5처럼 출력 길이·본문이 달라지면 동일 답변의 순수 가속이라고 부르지 않는다.
- 품질12문항은 작은 회귀 검사다. 12문항×3의36통과를 고유36문제나 일반 품질 보증으로 해석하지 않는다.
- 세 재시작은 관측 범위 확인이며 통계적 우위를 확정한 대규모 표본이 아니다. 현재 프로필의32K·C4 성능도 아직 검증하지 않았다.
- 새 설정은 기존 기록을 보존하고 따로 측정한다. 기본값 변경은 속도·느린 입력·완성 여부·품질·반환을 함께 확인한 뒤 판단한다.

## 6. 실험이 끝난 뒤 확인할 환경

벤치가 모두 끝난 상태에서 다음을 확인한다. 실행 중에는 CPU minimum이나 메모리 reserve가 의도적으로 올라가 있으므로 종료 후 검사와 혼동하지 않는다.

```bash
cd /home/benchmark/workspace/qwen3.8-vs-glm5.3
python3 - <<'PY'
from pathlib import Path
for p in sorted(Path('/sys/devices/system/cpu/cpufreq').glob('policy*')):
    fields = ('scaling_min_freq', 'scaling_max_freq', 'scaling_governor')
    print(p.name, *(p.joinpath(f).read_text().strip() for f in fields))
print('vm.min_free_kbytes', Path('/proc/sys/vm/min_free_kbytes').read_text().strip())
print('GPU power control', Path('/sys/bus/pci/devices/0000:01:00.0/power/control').read_text().strip())
PY
nvpmodel -q
nvidia-smi -L
docker ps -a --format '{{.Names}} {{.Status}}'
ss -H -ltn 'sport = :18080'
```

이번 세션 원본은 CPU7정책 `972000 2601000 schedutil`, `vm.min_free_kbytes=45390`, GPU power control=`auto`, 전력120W mode1이다. GPU가 조회되고 벤치 포트18080에는 listener가 없어야 한다. 관련 없는 기존 `agent-app`은 그대로 보존한다. 이후 다른 작업으로 환경이 바뀌었다면 이번 세션의 원본값을 무조건 덮어쓰지 않는다.

이번에 확인한 최종 증거는 전체 요청·서버 집계, 기계 판독 집계, 실제 호스트 복원 확인에 보존했다. 호스트 확인의 `ok` 및 `checks`가 모두true인지 직접 볼 수 있다. 변경한 CPU driver는 70개 테스트·coverage89.63%와 독립 검토를 통과했고 기존 측정 코드·CPU helper는 유지했다.

다음 최적화는 후속 가설 문서의 준비 조건부터 시작하면 된다. FAST_ROWS warm-cache 대조, 독립 calibration으로 만든 작은 draft vocabulary, 계측을 선행한 QSA metadata 구현은 이번에 효과를 측정하지 않은 후속 후보다. 기존 실패를 성공으로 덮어쓰거나 아직 실행하지 않은 설정을 최적값으로 표시하지 않았다.

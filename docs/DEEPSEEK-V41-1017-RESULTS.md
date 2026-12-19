# DeepSeek V4.1 Flash 1017: Thor 추가 벤치 결과

2026-11-10 KST. **현재 이 Thor에서 일반 작업·코딩용 선택은 Qwen IQ3 + DFlash Q8 n2를 유지한다.** DeepSeek UD-IQ1_S는 Engram SSD 읽기와 첫 16개 층 CPU MoE 배치에서 실행됐다. 고정 길이 E2E 중앙값은 **5.06 tok/s**, 정답·형식 검사는 **11/12**, 정보 추출은 **2/2**, 실제 도구 호출 코딩 과제는 **3/3·324.94초**였다.

## 비교

| 구성 | 고정 길이 E2E | 정답·형식 12문항 | 코딩 3과제 | 코딩 총 시간 |
|---|---:|---:|---:|---:|
| Qwen IQ3_XXS + DFlash Q8 n2 | **24.98 tok/s** | **12/12** | 3/3 | **82.2초** |
| GLM IQ1_S + DFlash Q8 n5 | 17.15 tok/s | 6/12 | 3/3 | 107.0초 |
| DeepSeek V4.1 Flash 1017 UD-IQ1_S, CPU MoE 16, Engram SSD | 5.06 tok/s | 11/12 | 3/3 | 324.9초 |

Qwen·GLM은 **11월 8일의 기존 측정값**이며 이번에 함께 재측정한 대조군이 아니다. 고정 길이 요청 규칙과 동결된 평가 과제는 재사용했으나 모델·양자화·초안 유무·CPU/SSD 배치가 다르다. 이 표는 설정 전체의 실사용 비교이며 순수 엔진 가속률이나 모델의 일반 지능 순위가 아니다. Qwen의 기존 처리량은 이번 DeepSeek보다 약 4.94배 높았고, 같은 제한된 코딩 3과제의 소요 시간은 DeepSeek가 약 3.95배 길었다.

[기존 결과](ROUND6-RESULTS.md) · 비교 원본 경로와 수치

## 실행 조건과 고정 길이 속도

- 장비: Jetson AGX Thor, 물리 RAM 약 122GiB, swap 없음. SSD는 WD PC SN5000S SDEPNSJ-1T00 NVMe.
- GGUF: `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, revision `2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba`, `UD-IQ1_S` 5개 shard. 전체 파일 크기·SHA256 검증 완료.
- llama.cpp: commit `13ec8f614cfef964fe97bbf872bc436dbc484a1f`, 기존 고정 CUDA/SM110 이미지 `sha256:68b923110f886bb17d54349c430d94cd029de5525859f0ec751cef3cc5de3412`.
- `mmap`, lazy 읽기, `per_layer_token_embd.weight=CPU`, `--n-cpu-moe 16`, 나머지 GPU. GPU 모델 버퍼 약 73.92GiB. CPU mmap 가중치는 회수 가능한 파일 페이지이며 CPU/GPU는 같은 RAM을 공유한다.
- 초안 없음, KV f16, flash attention on, ubatch512, CPU threads14. 모델 내장 Jinja 템플릿, thinking off. 별도 ChatML 교체 없음.
- 입력512·출력256·C1·context1024, temperature0, seed20261104, ignore EOS, fresh connections. 새 서버마다 warmup2 + 측정6, 총 3개 서버·18개 측정 요청.
- 호스트 reserve6GiB, live guard4GiB, 종료 후 메모리 반환 확인. 로딩·워밍업 시간은 생성 처리량에 포함하지 않는다.

| 새 서버 | E2E 중앙값 | TTFT p50 | 관측 최소 가용 RAM |
|---|---:|---:|---:|
| 1 | 4.886 tok/s | 6.847초 | 31.86GiB |
| 2 | 5.060 tok/s | 6.604초 | 24.47GiB |
| 3 | 5.073 tok/s | 6.495초 | 21.58GiB |

주 지표는 각 서버의 측정6개 중앙값을 구한 뒤 세 중앙값의 중앙값을 취한 **5.060 tok/s**다. 모든 요청의 입력512·출력256 검사가 통과했고, 대응하는 6개 출력 SHA256은 세 재시작에서 모두 일치했다. 가용 RAM은 모델의 RSS나 최대 수용 컨텍스트를 뜻하지 않는다.

속도 집계와 원본 결과 경로

## 답변과 도구 호출 코딩

4K 컨텍스트의 Chat18은 새 서버 1회에서 18개 응답을 모두 정상 수신했다. 정답·형식 12문항 중 **11개**를 통과했다. 실패한 J2는 정렬된 JSON 배열 자체는 맞았지만 `JSON 배열만`이라는 요청에 Markdown 코드블록을 덧붙였다. 평가 규칙을 바꾸어 합격 처리하지 않았다. 추가 정보 추출은 **2/2** 통과했으며, thinking 누출·빈 본문·출력 잘림·전송 오류는 없었다. 코드2·이야기2는 기존 규칙대로 관찰만 하고 정답 점수를 매기지 않았다.

16K 컨텍스트의 코딩 평가는 기존 Round5/6의 동결된 과제·도구·테스트·시간 제한과 동일한 sandbox 이미지로 실행했다. 네트워크 없는 읽기 전용 컨테이너에서 공개·숨겨진 테스트를 실행했다. 세 과제 모두 `read_file`, `write_file`, `run_tests` 도구를 사용했고 최종 숨겨진 테스트도 통과했다.

| 과제 | 결과 | 시간 | 모델 요청 |
|---|---:|---:|---:|
| stats-bugfix | 통과 | 91.68초 | 4 |
| korean-slug-feature | 통과 | 99.62초 | 4 |
| cart-multifile | 통과 | 133.62초 | 4 |
| 합계 | **3/3** | **324.94초** | **12** |

합계 입력11,932·출력1,458토큰이다. 코딩 시간은 도구 실행을 포함하며 모델 기동은 제외한다. 이 결과는 작은 로컬 과제 3개에 한정되며 SWE-bench나 광범위한 코딩 성능 점수가 아니다. 16K 서버에서 이 과제들을 실행한 결과이지 16K 길이 입력 전체를 채운 부하 검사는 아니다. DeepSeek의 OpenCode 앱 자체 연결·전체 세션은 이번에 별도로 시험하지 않았다.

답변 결과와 실패 원문 · 코딩 결과

## 실패와 제외한 실행

초기 CPU MoE 8개 층 구성은 작은 생성에서 성공했지만 다음 새 서버의 로딩에서 메모리 가드가 종료시켰다. 1초 간격 기록의 최소 가용량은 **1.17GiB**였다. 커널 OOM 횟수는 증가하지 않았고 서버 종료 후 메모리가 반환됐다. CPU 배치를 16개 층으로 늘린 뒤 작은 생성, 속도3회, Chat18, 코딩을 완료했다. 따라서 CPU8 작은 테스트의 속도를 본 측정과 합치지 않는다.

첫 코딩 시도에는 실행기가 Python 없는 Debian 기본 이미지를 잘못 지정했다. 테스트 컨테이너가 시작하지 못한 환경 오류이므로 모델의 코딩 실패로 집계하지 않았다. 실행을 중단·정리하고 기존 Qwen/GLM 평가의 정확한 이미지 `sha256:df9f8524fe22ebab73129d3f29314933cdbd25595dacadb5b61eb58ad2e4a6a3`로 수정했다. Python 기동과 이미지 일치 회귀 검사를 거쳐 새 서버·새 출력 폴더에서 3과제를 다시 실행했다. 위 코딩 수치는 수정 후의 실행이다. 이전 원본과 변경 전 실행기를 보존했다.

CPU 배치 변경 근거 · sandbox 수정·제외 기록

## 디스크 정리와 종료 상태

사용자 요청으로 NemoClaw 가중치·전용 엔진 캐시·이미지 태그와 FP4-local 가중치를 정리했다. FP4-local은 약 **95.3GiB**였다. 정리 후 여유 약284.48GiB에서 DeepSeek **216.98GiB**를 받았고 최종 여유는 약 **67.4GiB**다. DeepSeek 중 Engram 테이블만 약103GiB다.

모든 시도의 서버 종료·메모리 반환을 확인했다. 최종 가용 RAM은 약117GiB, 실행 중인 벤치 서버는 0개다. GPU power/control과 min_free_kbytes는 각각 원래의 `auto`, `45390`으로 복원됐다. 커널 OOM 카운터는 전 과정에서 증가하지 않았다.

[정리·준비 기록](DEEPSEEK-V41-1017-PREFLIGHT.md) · 최종 감사

## 재현 파일

실행기는 기존 runner와 동결된 Chat18·코딩3 평가기를 연결한다. 기존 Round5/6 코드를 수정하지 않았다. 새 실행기의 테스트16개가 통과했고 statement coverage는97.44%다. 각 실행 폴더의 manifest, launch.json, server.log, memory.jsonl, result.json에 설정·출력·메모리·종료 증거가 있다.

- 실행기: `smoke`, `screen`, `chat`, `coding`; `--cpu-blocks 16 --out <새 폴더>`.
- 검증 영수증, 메모리 구성, 검토 기록.
- Python 환경·컨테이너 이미지·실제 명령은 각 manifest/launch에 고정돼 있다. 원자료는 이 작업공간의 `runs/`에 있으며 저장소의 공개 번들에 포함됐다고 가정하지 않는다.

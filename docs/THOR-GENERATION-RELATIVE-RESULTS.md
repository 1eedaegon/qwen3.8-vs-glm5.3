# Thor 동시 생성 후속 검증 — 6기동 완료

2026-11-21, 고정 패키지 이미지를 독립6회 기동해18/18조건 실행이 통과했다. 측정54파형·216요청이며 워밍업72요청은 통계에서 제외했다. 각 기동의 메모리 가드 중단·정리 실패는0회였고, 종료 후 기존 Qwen·채팅·ComfyUI HTTP200과 Qwen 실제 응답을 확인했다.

## 측정 조건

짧은 P512/O512 요청3개가 **모두 첫 생성 토큰을 낸 뒤1초 후** 장문 P8K/32K/128K·O64를 투입했다. 총동시성4, MTP3, warm 조건, 설정별 독립3기동, 길이별 워밍업1파형 뒤3파형을 측정했다. 각 파형의 실제 SSE 타임스탬프로 생성 구간 겹침을 다시 검증했다. 모든 요청의 prefix cache 적중은0으로 통제했다.

원래 요청 시작1초 기준의 제외36조건을 성공으로 바꾸는 실험이 아니다. [원래93기동 결과](THOR-VALIDATION-FINAL.md)는 그대로 보존한다. 아래 값은 기동 내3파형 중앙값을 구한 뒤 독립3기동의 중앙값이다.

| 입력 | batch | 최대 짧은 응답 간격 | 장문 TTFT | 전체 완료시간 |
|---|---:|---:|---:|---:|
| 8K | 8192 | 1.694초 | 2.974초 | 18.535초 |
| 8K | 4096 | 1.169초 | 3.320초 | 18.770초 |
| 32K | 8192 | 2.480초 | 11.233초 | 24.860초 |
| 32K | 4096 | 1.214초 | 12.147초 | 25.555초 |
| 128K | 8192 | 2.616초 | 45.050초 | 57.178초 |
| 128K | 4096 | 1.280초 | 49.349초 | 60.484초 |

## 최적 조건에 대한 결론

**기본은 MTP3/batch8192, 대화 응답 간격이 우선이면 MTP3/batch4096**이라는 선택을 유지한다. 32K에서 batch4096은 최대 간격을 약51% 줄였지만 장문 TTFT는 약8%, 전체 완료시간은 약3% 늘었다. 128K에서는 간격 약51% 감소와 TTFT 약10%·완료시간 약6% 증가가 함께 나타났다. 8K에서는 간격 약31% 감소, TTFT 약12% 증가였다. 모든 목표에서 하나의 설정이 우월한 결과는 아니다.

기록한 호스트 최소 MemAvailable은 18.47GiB다. 전용 VRAM 사용량이 아니며, 비전·ComfyUI 동시 상주나256K 요청4개 동시 수용은 검증하지 않았다. 실제 도구 호출과 대화 유지 검사는 [별도 결과](THOR-AGENT-CHECK.md)로 확인한다.

## 그래프와 재현

![생성 중 장문 간섭 비교](analysis-assets/20261121-thor-generation-relative/comparison.png)

점은 독립3기동 중앙값, 오차 막대는 최소–최대 범위다. 신뢰구간이나 p95가 아니다.

[18행 CSV](analysis-assets/20261121-thor-generation-relative/conditions.csv) · [집계 JSON](analysis-assets/20261121-thor-generation-relative/comparison.json) · [SVG](analysis-assets/20261121-thor-generation-relative/comparison.svg) · [이미지·원본·산출물 SHA256](analysis-assets/20261121-thor-generation-relative/provenance.json)

보관한 CSV로 그림을 재생성한다. GPU와 서비스는 사용하지 않는다.

```sh
nix develop -c python docs/analysis-assets/20261121-thor-generation-relative/plot.py
```

원자료: `runs/thor-followup-20261121/gated/`. 두 프로필의 [컨테이너 실행법](THOR-QWEN-CONTAINER.md).

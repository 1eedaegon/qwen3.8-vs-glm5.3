# SGLang source and patch notice

Round7 uses SGLang at upstream commit [`797af7170f34dd4cb9e397e0038c52371ef5e050`](https://github.com/sgl-project/sglang/tree/797af7170f34dd4cb9e397e0038c52371ef5e050), with selected changes from three upstream pull requests. SGLang and the pull-request contributors retain attribution for their source; this repository records the benchmark-specific combination and conflict resolutions.

The accompanying [LICENSE](LICENSE) is an unchanged copy of the [official Apache-2.0 license at that commit](https://raw.githubusercontent.com/sgl-project/sglang/797af7170f34dd4cb9e397e0038c52371ef5e050/LICENSE), retrieved on 2026-11-09. Its copyright notice names the SGLang Team. The LICENSE files retrieved at all three pinned PR heads below were byte-identical: 11,346 bytes, SHA-256 `1495e1e757ef4d0925a2350563cf5754bb23c51701a8ec4fb3c5cdcbedae6747`.

| Upstream contribution | Pinned head commit | Preserved source evidence |
|---|---|---|
| [PR #41624](https://github.com/sgl-project/sglang/pull/41624) | `e12b074f742d3fc30ba90b5930a7e5461cbd54d4` | Metadata, original diff |
| [PR #46153](https://github.com/sgl-project/sglang/pull/46153) | `46da368e4b62c977b7e062795fa39b1fc671c21a` | Metadata, original diff |
| [PR #46128](https://github.com/sgl-project/sglang/pull/46128) | `4e07fb645877a68fbbf425af67c4ab473114ec2e` | Metadata, original diff |

All three PRs were **open and unmerged when their metadata was captured**. Their inclusion here does not claim upstream acceptance or an official SGLang release containing the combined changes.

The [combined patch](../../../runs/round7-20261109-radixark/runtime/sglang-fp4local.patch) changes 17 files relative to the pinned base. Its SHA-256 is `9136bc1dd50d5db78e967318c1aff74dbb56c1c11432c233e7973d3baa914e4b`. The patch provenance records original diff hashes, before/after file hashes, and five conflict resolutions made while adapting the upstream changes to this base. That preparation snapshot is preserved as recorded; subsequent build and validation outcomes have separate receipts.

Publication includes selected diffs and provenance needed to reproduce these changes, not a full upstream clone or nested Git repository. This notice covers those SGLang source excerpts; it does not grant rights to model weights or unrelated third-party components.

Round7의 별도 [CUTLASS scale 초기 할당 지연 패치](../../../runs/round7-20261109-radixark/runtime/memory-repair/sglang-cutlass-deferred-scales.patch)는 위 소스에 대한 로컬 수정이다. 공개 PR에 병합됐다고 표시하지 않는다. 변경 범위와 수정 전후 SHA·검증은 별도 기록에 남겼다.

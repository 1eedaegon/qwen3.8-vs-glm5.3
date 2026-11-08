"""Per-token decode breakdown of a vLLM nsys capture (one request): kernels after the
prefill (first `skip_s` of the capture) are summed by group and divided by decoded tokens."""
import collections
import csv
import json
import re
import sys

GROUPS = (
    ("moe grouped gemm (NVFP4 experts)", r"cutlass.*GroupProbl|GemmUniversal.*Group|moe_gemm|fp4.*group"),
    ("moe routing/finalize", r"tensorrt_llm::kernels::cutlass_kernels|expertPrefix|finalizeMoe|topk|router|moe_align|permute"),
    ("fp8 block mm (hybrid dense)", r"w8a8|block_scaled|fp8"),
    ("bf16 gemm (cublasLt nvjet)", r"nvjet|cublasLt|gemv|gemm|splitKreduce|dot_kernel|reduce_1Block"),
    ("attention (QSA/MLA/flash)", r"qsa|attention|flash|mla|paged"),
    ("linear attn (gated delta)", r"gated_delta|delta_rule|conv1d|causal_conv"),
    ("hyper-connection", r"_hc_|hc_"),
    ("norm", r"norm"),
    ("sampling/logits", r"sampl|argmax|rejection|logits|softmax|scan_innermost"),
    ("torch elementwise/copy/index", r"at::native|triton_|copy|elementwise"),
)


def main(path, tokens, skip_s):
    rows = []
    with open(path, newline="") as handle:
        for r in csv.DictReader(handle):
            rows.append((int(r["Start (ns)"]), int(r["Duration (ns)"]), r["Name"]))
    rows.sort()
    t0 = rows[0][0]
    decode = [x for x in rows if x[0] >= t0 + skip_s * 1e9]
    kernels = [x for x in decode if not x[2].startswith("[")]
    span = (decode[-1][0] + decode[-1][1] - decode[0][0]) / 1e6
    busy, cur = 0, None
    for s, d, _ in decode:
        e = s + d
        if cur is None or s >= cur:
            busy, cur = busy + d, e
        elif e > cur:
            busy, cur = busy + e - cur, e
    groups = collections.Counter()
    counts = collections.Counter()
    names = collections.Counter()
    for s, d, n in kernels:
        g = next((g for g, p in GROUPS if re.search(p, n, re.I)), "other")
        groups[g] += d
        counts[g] += 1
        names[n[:90]] += d
    out = {"tokens": tokens, "span_ms_per_token": round(span / tokens, 2),
           "gpu_busy_ms_per_token": round(busy / 1e6 / tokens, 2),
           "idle_ms_per_token": round((span - busy / 1e6) / tokens, 2),
           "kernels_per_token": round(len(kernels) / tokens),
           "groups_ms_per_token": {g: [round(v / 1e6 / tokens, 2), round(counts[g] / tokens)] for g, v in groups.most_common()},
           "top": [(n, round(v / 1e6 / tokens, 3)) for n, v in names.most_common(12)]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))

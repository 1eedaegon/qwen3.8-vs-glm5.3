"""Why each recipe is as fast as it is: bandwidth roofline + MTP + prefill accounting.

Metrics (docs/ANALYSIS.md explains them):
  bw_gbps          achievable GPU read bandwidth, measured (runtime-analysis/bandwidth.cu)
  bytes_per_token  weights read per decoded token: dense + routed experts x (used/total)
                   + output head; PLE / token-embedding rows and the MTP head excluded
  roofline_tps     bw_gbps / bytes_per_token  (upper bound for one-token-per-step decode)
  efficiency       measured decode (no MTP) / roofline_tps
  accept_len       tokens accepted per verification step (server logs)
  ttft_share       TTFT / request latency
Sizes come from GGUF / safetensors headers only (local file or HTTP range request).
"""
import json
import re
import statistics
import struct
import urllib.request
from pathlib import Path

# (block size, bytes per block) from gguf-py GGML_QUANT_SIZES at llama.cpp 13ec8f6.
GGML = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
        10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
        16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
        22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
        29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36),
        41: (128, 18), 42: (64, 18), 43: (1, 1)}
SAFETENSORS_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "U8": 1, "I8": 1, "I32": 4, "I64": 8,
                     "F8_E8M0": 1, "U32": 4}
GIB, GB = 2**30, 1e9


class Source:
    """Random access to the start of a file, local or over HTTP (Range requests)."""

    def __init__(self, location):
        self.location, self.cache = location, b""

    def read(self, offset, size):
        while len(self.cache) < offset + size:
            want = max(offset + size, 2 * len(self.cache), 8 << 20)
            if str(self.location).startswith("http"):
                req = urllib.request.Request(self.location, headers={"Range": f"bytes=0-{want - 1}"})
                with urllib.request.urlopen(req, timeout=120) as response:
                    self.cache = response.read()
            else:
                with open(self.location, "rb") as handle:
                    self.cache = handle.read(want)
            if len(self.cache) < want and len(self.cache) < offset + size:
                raise EOFError(f"{self.location}: header longer than file")
        return self.cache[offset:offset + size]


def gguf_tensors(location):
    """[(name, dims, type, nbytes)] and the key/value metadata of one GGUF shard."""
    src, pos = Source(location), 0

    def take(fmt):
        nonlocal pos
        size = struct.calcsize(fmt)
        value = struct.unpack("<" + fmt, src.read(pos, size))
        pos += size
        return value[0] if len(value) == 1 else value

    def string():
        nonlocal pos
        length = take("Q")
        value = src.read(pos, length).decode("utf-8", "replace")
        pos += length
        return value
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            inner, count = take("I"), take("Q")
            if inner in scalar and count > 64:  # Skip big arrays (vocab, merges) without decoding.
                nonlocal pos
                pos += struct.calcsize(scalar[inner]) * count
                return None
            return [value(inner) for _ in range(count)]
        return take(scalar[kind])
    if src.read(0, 4) != b"GGUF":
        raise ValueError(f"not a GGUF file: {location}")
    pos = 4
    take("I")  # version
    n_tensors, n_kv = take("Q"), take("Q")
    meta = {}
    for _ in range(n_kv):
        key = string()
        meta[key] = value(take("I"))
    tensors = []
    for _ in range(n_tensors):
        name = string()
        dims = [take("Q") for _ in range(take("I"))]
        kind = take("I")
        take("Q")  # offset
        count = 1
        for d in dims:
            count *= d
        block, size = GGML[kind]
        tensors.append((name, dims, kind, count // block * size))
    return tensors, meta


def safetensors_tensors(location):
    src = Source(location)
    length = struct.unpack("<Q", src.read(0, 8))[0]
    header = json.loads(src.read(8, length))
    return [(name, info["shape"], info["dtype"],
             _count(info["shape"]) * SAFETENSORS_BYTES.get(info["dtype"], 1))
            for name, info in header.items() if name != "__metadata__"]


def _count(shape):
    total = 1
    for d in shape:
        total *= d
    return total


def classify(name):
    lowered = name.lower()
    if any(k in lowered for k in ("visual", "vision", "mmproj", "audio")):
        return "vision"
    if "per_layer_token_embd" in lowered or "per_layer" in lowered and "embed" in lowered or ".ple" in lowered:
        return "ple"
    if lowered.startswith(("token_embd", "model.embed_tokens", "model.language_model.embed_tokens")):
        return "embed"
    if "nextn" in lowered or lowered.startswith(("mtp.", "model.mtp")):
        return "mtp"
    if "_exps" in lowered or re.search(r"\.experts\.\d+\.", lowered):
        return "experts"
    return "dense"


def account(tensors, used, total, mtp_blocks=()):
    """Bytes per class, with GGUF blocks belonging to the MTP head moved to 'mtp'."""
    sums = {}
    for name, _dims, _kind, nbytes in tensors:
        cls = classify(name)
        block = re.match(r"blk\.(\d+)\.", name)
        if block and int(block[1]) in mtp_blocks:
            cls = "mtp"
        sums[cls] = sums.get(cls, 0) + nbytes
    per_token = sums.get("dense", 0) + sums.get("experts", 0) * used / total
    return {"by_class_gib": {k: round(v / GIB, 2) for k, v in sorted(sums.items())},
            "experts_used": used, "experts_total": total,
            "bytes_per_token_gb": round(per_token / GB, 3),
            "gpu_resident_gib": round((sums.get("dense", 0) + sums.get("experts", 0)) / GIB, 2)}


def gguf_model(shards):
    tensors, meta = [], {}
    for shard in shards:
        t, m = gguf_tensors(shard)
        tensors += t
        meta.update({k: v for k, v in m.items() if v is not None})
    arch = meta.get("general.architecture", "")
    total = meta.get(f"{arch}.expert_count") or 1
    used = meta.get(f"{arch}.expert_used_count") or 1
    nextn_blocks = {int(re.match(r"blk\.(\d+)\.", n)[1]) for n, *_ in tensors if "nextn" in n and n.startswith("blk.")}
    result = account(tensors, used, total, nextn_blocks)
    result["arch"] = arch
    return result


def roofline(bytes_per_token_gb, bw_gbps):
    return round(bw_gbps / bytes_per_token_gb, 1) if bytes_per_token_gb else None


# ----- per-run metrics from attempt directories -----------------------------------
def acceptance(log_text):
    """MTP mean accepted length: llama.cpp 'mean acc len', vLLM 'Mean acceptance length'."""
    llama = re.findall(r"#mean acc len = ([\d.]+)", log_text)
    if llama:
        return float(llama[-1])
    # vLLM logs per 10 s interval; pool the counters: 1 + accepted / (drafted / draft_len).
    rows = re.findall(r"Accepted: (\d+) tokens, Drafted: (\d+) tokens, Per-position acceptance rate: ([\d., ]+)",
                      log_text)
    if rows:
        draft_len = len([x for x in rows[0][2].split(",") if x.strip()])
        accepted, drafted = sum(int(a) for a, _, _ in rows), sum(int(d) for _, d, _ in rows)
        return round(1 + accepted / (drafted / draft_len), 2) if drafted else None
    vllm = [float(v) for v in re.findall(r"Mean acceptance length: ([\d.]+)", log_text)]
    return round(statistics.mean(vllm), 2) if vllm else None


def tegra(log_text):
    gpu = [int(v) for v in re.findall(r"VDD_GPU (\d+)mW", log_text)]
    cpu = [statistics.mean(int(x) for x in re.findall(r"(\d+)%@", block))
           for block in re.findall(r"CPU \[([^\]]*)\]", log_text)]
    return {"gpu_power_w_p90": round(sorted(gpu)[int(len(gpu) * .9)] / 1000, 1) if gpu else None,
            "cpu_util_avg_pct": round(statistics.mean(cpu), 1) if cpu else None}


def run_metrics(directory):
    directory = Path(directory)
    try:
        result = json.loads((directory / "result.json").read_text())
    except (OSError, ValueError):
        return None
    if result.get("status") != "ok":
        return None
    rows = result["requests"]
    log = (directory / "server.log").read_text(errors="replace") if (directory / "server.log").exists() else ""
    tel = (directory / "tegrastats.log").read_text(errors="replace") if (directory / "tegrastats.log").exists() else ""
    decode = result["summary"].get("server_decode_tps_median") or statistics.median(
        r["decode_estimate_tps"] for r in rows if r.get("decode_estimate_tps"))
    return {"case": result["case"]["id"], "engine": result["case"].get("engine") or "llama.cpp",
            "workload": result["workload"]["id"], "e2e": result["summary"]["e2e_tps_median"],
            "decode": decode, "ttft_s": result["summary"]["ttft_p50_s"],
            "ttft_share": statistics.median(r["ttft_s"] / r["elapsed_s"] for r in rows),
            "accept_len": acceptance(log), **tegra(tel)}


def spec_steps(row):
    """Per-request MTP metrics from the spec-decode counter deltas (vLLM):
    steps = verification steps during decode, accept_len = tokens per step,
    step_ms = decode time per step (separates the setting's step cost from the
    content-dependent acceptance)."""
    counters = row.get("spec_counters") or {}
    steps = counters.get("num_drafts_total") or counters.get("num_drafts")
    accepted = counters.get("num_accepted_tokens_total") or counters.get("num_accepted_tokens")
    decode = row.get("decode_estimate_tps")
    if not (steps and decode and row.get("output_tokens")):
        return None
    decode_s = (row["output_tokens"] - 1) / decode
    return {"steps": steps, "accept_len": round(1 + (accepted or 0) / steps, 3),
            "step_ms": round(1000 * decode_s / steps, 2), "decode_tps": round(decode, 2)}


def collect(run_dirs, workload="p512-o256-c1"):
    rows = {}
    for stage in run_dirs:
        for attempt in sorted(Path(stage).glob("attempts/*/")):
            metrics = run_metrics(attempt)
            if metrics and metrics["workload"] == workload:
                rows.setdefault(metrics["case"], []).append(metrics)
    summary = {}
    for case, group in rows.items():
        med = lambda key: (statistics.median(v[key] for v in group if v[key] is not None)
                           if any(v[key] is not None for v in group) else None)
        summary[case] = {"engine": group[0]["engine"], "runs": len(group), "e2e": med("e2e"),
                         "decode": med("decode"), "ttft_s": med("ttft_s"), "ttft_share": med("ttft_share"),
                         "accept_len": med("accept_len"), "gpu_power_w_p90": med("gpu_power_w_p90"),
                         "cpu_util_avg_pct": med("cpu_util_avg_pct")}
    return summary


# ----- derived metrics -------------------------------------------------------------
def linear_fit(points):
    """Least squares t = a + b * x over [(x, t)]; returns (a, b, r2)."""
    n = len(points)
    mx, mt = sum(x for x, _ in points) / n, sum(t for _, t in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    b = sum((x - mx) * (t - mt) for x, t in points) / sxx
    a = mt - b * mx
    ss_res = sum((t - a - b * x) ** 2 for x, t in points)
    ss_tot = sum((t - mt) ** 2 for _, t in points)
    return a, b, 1 - ss_res / ss_tot if ss_tot else 1.0


def mtp_step_cost(accept_len, decode_mtp, decode_plain):
    """How many single-token steps one draft+verify step costs.
    tokens/s with MTP = accept_len / step_time  ->  step_time = accept_len / decode_mtp."""
    if not (accept_len and decode_mtp and decode_plain):
        return None
    return round(accept_len * decode_plain / decode_mtp, 2)


def main():
    import sys
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    data = json.loads((root / "runs/analysis/bytes_per_token.json").read_text())
    runs = json.loads((root / "runs/analysis/run_summary.json").read_text())
    bw, models = data["bw_gbps"], data["models"]
    points = [(models[m]["bytes_per_token_gb"], 1000 / runs[c]["decode"])
              for m, c in [("qwen/q2", "qwen-gguf-q2"), ("qwen/iq3", "qwen-gguf-baseline"),
                           ("qwen/iq4", "qwen-gguf-iq4"), ("qwen/nvfp4", "qwen-nvfp4-baseline")]
              if m in models and c in runs]
    a, b, r2 = linear_fit(points)
    result = {"llama_cpp_fit": {"fixed_ms_per_token": round(a, 1), "ms_per_gb": round(b, 2),
                                "effective_bw_gbps": round(1000 / b, 1), "r2": round(r2, 3), "points": points},
              "mtp_step_cost": {
                  "qwen llama.cpp IQ3": mtp_step_cost(runs["qwen-gguf-mtp3"]["accept_len"], runs["qwen-gguf-mtp3"]["decode"], runs["qwen-gguf-baseline"]["decode"]),
                  "glm llama.cpp IQ1_S": mtp_step_cost(runs["glm-gguf-mtp3"]["accept_len"], runs["glm-gguf-mtp3"]["decode"], runs["glm-gguf-baseline"]["decode"]),
                  "qwen vLLM NemoClaw FP8-hybrid": mtp_step_cost(runs["qwen-radixark-vllm-nemoclaw-recipe"]["accept_len"], runs["qwen-radixark-vllm-nemoclaw-recipe"]["decode"], runs["qwen-radixark-vllm-nemoclaw-recipe-mtp0"]["decode"]),
              }}
    (root / "runs/analysis/derived.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


# ----- ncu kernel traces ---------------------------------------------------------------
KERNEL_GROUPS = (  # first match wins; names are llama.cpp CUDA kernels at 13ec8f6
    ("moe-weights", r"mul_mat_vec_q.*(ids|id\b)|mmid|mul_mat_q.*id|moe|expert"),
    ("dense-weights", r"mul_mat_vec|mul_mat_q|mmq|mmvq|gemv|gemm|cutlass|cublas|sgemm|dequantize"),
    ("attention", r"flash_attn|fattn|soft_max|rope"),
    ("linear-attn/ssm", r"ssm|gated_delta|delta|conv|scan|rwkv|wkv"),
    ("norm/elementwise", r"norm|add|mul|scale|silu|gelu|sigmoid|unary|binary|glu|clamp|exp|sqr|sum|softplus"),
    ("copy/get_rows", r"cpy|copy|get_rows|set_rows|concat|cont|transpose|permute|repeat|fill"),
    ("sort/topk/argsort", r"argsort|top_k|topk|sort|argmax"),
)


def ncu_kernels(csv_path):
    """[(kernel name, ns)] from `ncu --metrics gpu__time_duration.sum --csv --print-units base`."""
    import csv
    rows = []
    with open(csv_path, newline="", errors="replace") as handle:
        lines = [line for line in handle if line.startswith('"')]
    for row in csv.DictReader(lines):
        if row.get("Metric Name") == "gpu__time_duration.sum":
            rows.append((row["Kernel Name"], float(row["Metric Value"].replace(",", ""))))
    return rows


def kernel_breakdown(kernels, steps):
    """Per-step kernel count and GPU time by group, plus a small-kernel census."""
    groups = {}
    for name, ns in kernels:
        group = next((g for g, pattern in KERNEL_GROUPS if re.search(pattern, name, re.I)), "other")
        count, total = groups.get(group, (0, 0.0))
        groups[group] = (count + 1, total + ns)
    durations = sorted(ns for _, ns in kernels)
    small = [ns for ns in durations if ns < 10_000]
    return {"kernels_per_step": round(len(kernels) / steps),
            "gpu_ms_per_step": round(sum(durations) / steps / 1e6, 2),
            "median_kernel_us": round(durations[len(durations) // 2] / 1e3, 2) if durations else None,
            "kernels_under_10us_per_step": round(len(small) / steps),
            "ms_in_kernels_under_10us_per_step": round(sum(small) / steps / 1e6, 2),
            "by_group": {g: {"kernels_per_step": round(c / steps), "ms_per_step": round(t / steps / 1e6, 2)}
                         for g, (c, t) in sorted(groups.items(), key=lambda kv: -kv[1][1])}}


# ----- nsys timelines -------------------------------------------------------------------
WEIGHT_KERNEL = re.compile(r"mul_mat_vec|mul_mat_q|gemm|gemv|cutlass", re.I)


def token_steps(path):
    """Decode steps of an nsys cuda_gpu_trace CSV, split at each Device-to-Host copy (the
    sampled token / logits readback that ends every step in llama.cpp and vLLM)."""
    import csv
    rows = []
    with open(path, newline="") as handle:
        for r in csv.DictReader(handle):
            rows.append((int(r["Start (ns)"]), int(r["Duration (ns)"]), r["Name"]))
    rows.sort()
    marks = [s for s, _, n in rows if n == "[CUDA memcpy Device-to-Host]"]
    out, i = [], 0
    for a, b in zip(marks, marks[1:]):
        while rows[i][0] <= a:
            i += 1
        j, inside = i, []
        while j < len(rows) and rows[j][0] <= b:
            inside.append(rows[j])
            j += 1
        busy, cursor = 0, None
        for s, d, _ in inside:
            e = s + d
            if cursor is None or s >= cursor:
                busy, cursor = busy + d, e
            elif e > cursor:
                busy, cursor = busy + e - cursor, e
        out.append({"wall_ms": (b - a) / 1e6, "busy_ms": busy / 1e6,
                    "kernels": [(n, d) for _, d, n in inside if not n.startswith("[")]})
    return out


def token_summary(path, label):
    """Median step among steps with the modal kernel count: wall, GPU busy, host gap,
    weight-kernel vs other-kernel time, top kernels."""
    steps = token_steps(path)
    modal = statistics.mode(len(s["kernels"]) for s in steps)
    same = sorted((s for s in steps if len(s["kernels"]) == modal), key=lambda s: s["wall_ms"])
    pick = same[len(same) // 2]
    names = {}
    for n, d in pick["kernels"]:
        key = (re.sub(r">\(.*", ">", n) if "<" in n else re.sub(r"\(.*", "", n))[:90]  # Drop the argument list.
        c, t = names.get(key, (0, 0))
        names[key] = (c + 1, t + d)
    durations = sorted(d for _, d in pick["kernels"])
    weight = [d for n, d in pick["kernels"] if WEIGHT_KERNEL.search(n)]
    other = [d for n, d in pick["kernels"] if not WEIGHT_KERNEL.search(n)]
    return {"label": label, "steps": len(steps), "modal_kernels": modal,
            "wall_ms": round(pick["wall_ms"], 2), "gpu_busy_ms": round(pick["busy_ms"], 2),
            "host_gap_ms": round(pick["wall_ms"] - pick["busy_ms"], 2),
            "kernel_ms": round(sum(durations) / 1e6, 2),
            "weight_kernels": len(weight), "weight_ms": round(sum(weight) / 1e6, 2),
            "other_kernels": len(other), "other_ms": round(sum(other) / 1e6, 2),
            "other_median_us": round(statistics.median(other) / 1e3, 2) if other else None,
            "top": [(k, c, round(t / 1e6, 3)) for k, (c, t) in sorted(names.items(), key=lambda kv: -kv[1][1])[:20]]}

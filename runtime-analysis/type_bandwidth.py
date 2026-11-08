"""Achieved bandwidth per weight quant type in one decode step:
bytes read per token (GGUF headers; routed experts x used/total) vs. mmvq kernel time (nsys)."""
import collections
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thorbench.analysis import classify, gguf_tensors, token_steps  # noqa: E402

NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
         16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
         23: "IQ4_XS", 29: "IQ1_M", 30: "BF16"}


def bytes_by_type(files):
    meta, tensors = {}, []
    for f in files:
        t, m = gguf_tensors(f)
        meta.update({k: v for k, v in m.items() if v is not None})
        tensors += t
    arch = meta["general.architecture"]
    used, total = meta[f"{arch}.expert_used_count"], meta[f"{arch}.expert_count"]
    nextn = {int(re.match(r"blk\.(\d+)\.", n)[1]) for n, *_ in tensors if "nextn" in n}
    per = collections.Counter()
    for name, _dims, kind, nbytes in tensors:
        block = re.match(r"blk\.(\d+)\.", name)
        if block and int(block[1]) in nextn:
            continue  # MTP head: not read by a plain decode step
        cls = classify(name)
        label = NAMES.get(kind, str(kind))
        if cls == "dense" and name != "token_embd.weight":
            per[(label, "dense")] += nbytes
        elif cls == "experts":
            per[(label, "routed")] += nbytes * used / total
    return per


def time_by_type(csv_path):
    steps = token_steps(csv_path)
    modal = statistics.mode(len(s["kernels"]) for s in steps)
    same = sorted((s for s in steps if len(s["kernels"]) == modal), key=lambda s: s["wall_ms"])
    pick = same[len(same) // 2]
    times = collections.Counter()
    for name, dur in pick["kernels"]:
        m = re.match(r"void mul_mat_vec_q(_moe)?<\(ggml_type\)(\d+)", name)
        if m:
            times[NAMES.get(int(m[2]), m[2])] += dur
        elif name.startswith("void mul_mat_vec_f"):
            times["F32" if "<float, float" in name else "BF16"] += dur
    return times, pick["wall_ms"]


def main(files, csv_path):
    per, (times, wall) = bytes_by_type(files), time_by_type(csv_path)
    rows = []
    for label in sorted({k for k, _ in per} | set(times), key=lambda t: -times.get(t, 0)):
        nbytes = sum(v for (k, _), v in per.items() if k == label)
        kinds = "+".join(sorted(kind for (k, kind) in per if k == label))
        ms = times.get(label, 0) / 1e6
        rows.append({"type": label, "role": kinds, "mb_per_token": round(nbytes / 1e6, 1), "ms": round(ms, 2),
                     "gbps": round(nbytes / 1e9 / (ms / 1e3), 1) if ms else None})
    print(json.dumps({"wall_ms": round(wall, 2), "types": rows}, indent=1))


if __name__ == "__main__":
    main(sys.argv[2:], sys.argv[1])

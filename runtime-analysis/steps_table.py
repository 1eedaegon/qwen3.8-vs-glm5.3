"""Per-setting step cost from the -steps stage (per-request spec counters)."""
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thorbench.analysis import spec_steps  # noqa: E402

stage = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/campaign/qwen-radixark-vllm-nemoclaw-steps")
rows = collections.defaultdict(list)
for result in sorted(stage.glob("attempts/*/result.json")):
    r = json.loads(result.read_text())
    if r.get("status") != "ok":
        continue
    case = r["case"]["id"].replace("qwen-radixark-vllm-nemoclaw-", "")
    for q in r["requests"]:
        s = spec_steps(q) or ({"step_ms": round(1000 / q["decode_estimate_tps"], 2), "accept_len": 1.0,
                               "decode_tps": q["decode_estimate_tps"]} if q.get("decode_estimate_tps") else None)
        if s:
            rows[case].append({**s, "e2e": q["output_tokens"] / q["elapsed_s"], "repeat": r["repeat"] if "repeat" in r else None})
print(f"{'setting':14} {'n':>2} {'step_ms':>16} {'accept':>12} {'decode':>12} {'e2e':>6}")
for case, v in sorted(rows.items()):
    st = [x["step_ms"] for x in v]
    print(f"{case:14} {len(v):2d} {statistics.median(st):7.1f} ({min(st):5.1f}-{max(st):5.1f}) "
          f"{statistics.median(x['accept_len'] for x in v):5.2f} ({min(x['accept_len'] for x in v):.2f}-{max(x['accept_len'] for x in v):.2f}) "
          f"{statistics.median(x['decode_tps'] for x in v):6.1f}      {statistics.median(x['e2e'] for x in v):5.1f}")

"""Per-stage report (report.md + summary.csv) and the one-shot final report."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .factors import attempt_factors
from .metrics import qualify

COLUMNS = ["case", "workload", "repeat", "status", "concurrent_download", "gpu_layers",
           "fa_on_cpu", "startup_s",
           "aggregate_tps", "e2e_tps_median", "server_decode_tps_median",
           "server_prefill_tps_median", "ttft_p95_s", "reason"]


def load_records(directory):
    return [json.loads(p.read_text()) for p in sorted((Path(directory) / "state").glob("*.json"))]


def report(directory):
    directory = Path(directory)
    bench = json.loads((directory / "manifest.json").read_text())["config"]["benchmark"]
    records = load_records(directory)
    rows = [{**r.get("summary", {}), **r.get("placement", {}), "case": r["case"]["id"],
             "workload": r["workload"]["id"], "repeat": r["repeat"], "status": r["status"],
             "concurrent_download": r.get("concurrent_download", False),
             "startup_s": r.get("startup_s"), "reason": r.get("reason", ""),
             **{f"factor_{k}": v for k, v in attempt_factors(r.get("directory", "")).items()}}
            for r in records]
    factor_columns = sorted({k for row in rows for k in row if k.startswith("factor_")})
    with (directory / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=COLUMNS + factor_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for record in records:
        groups[(record["case"]["id"], record["workload"]["id"])].append(record)
    lines = ["# Thor benchmark results", "",
        f"Target: {bench['target_tps']} tok/s, metric: **{bench['target_metric']}**, concurrency=1.",
        "Requires >=3 independent restarts, all repeats valid and above target. No semantic quality claim.",
        "", "| Experiment | Workload | OK / attempted | median e2e tok/s | Target met | Download overlap |",
        "|---|---|---:|---:|---|---|"]
    for (case, shape), group in sorted(groups.items()):
        successful = [r["summary"] for r in group if r["status"] == "ok"]
        passed = (len(successful) == len(group) == bench["repeats"] and
                  qualify(successful, bench["target_metric"], bench["target_tps"]))
        speed = (f"{statistics.median(s['e2e_tps_median'] for s in successful):.1f}"
                 if successful else "-")
        overlap = sum(bool(r.get("concurrent_download")) for r in group)
        lines.append(f"| {case} | {shape} | {len(successful)} / {len(group)} | {speed} | "
                     f"{'YES' if passed else 'NO'} | {overlap}/{len(group)} |")
    lines += ["", "Missing jobs are pending, not successful. Full metrics: summary.csv.",
              "Download overlap: runs measured while a model was downloading/verifying in the",
              "background. GPU-resident weights are unaffected, but CPU-MoE, no-mmap load and",
              "PLE lazy reads share the disk; re-check those cases if they are close to target.",
              "summary.csv gpu_layers/fa_on_cpu come from the server log: fa_on_cpu=True means",
              "llama.cpp silently ran Flash Attention on the CPU for that configuration.",
              "factor_* columns: every verified condition of that run (runtime, image, container,",
              "load mode, actual placement, GPU power/min_free policy, memory before/min/after,",
              "engine log evidence). Compare them against speed in summary.csv.",
              "Client decode estimates and chunk gaps are diagnostic only (MTP may batch tokens)."]
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    return records


def screen_ranking(records, limit=8):
    by_case = defaultdict(list)
    for record in records:
        if record["status"] == "ok" and record["summary"]["valid"]:
            by_case[record["case"]["id"]].append(record["summary"]["e2e_tps_median"])
    ranked = sorted(((statistics.median(v), k, len(v)) for k, v in by_case.items()), reverse=True)
    return [f"  - {case}: {speed:.1f} tok/s ({count} valid restarts)"
            for speed, case, count in ranked[:limit]]


def final_report(out, outcomes, plan):
    lines = ["# One-shot results", "",
             "Target: 40 tok/s single-stream end-to-end (TTFT included), 3 restarts each.",
             "Synthetic prompts; speed only, no accuracy claim. Check IQ1/IQ2/KV-q4 quality separately.", ""]
    for result in outcomes:
        lines += [f"## {result['model']}: **{result['status']}**"]
        if result.get("reason"):
            lines += [f"- reason: {result['reason']}"]
        if result.get("baseline"):
            lines += [f"- baseline quant: {result['baseline']}"]
        if result.get("finalists"):
            lines += [f"- finalists: {', '.join(result['finalists'])}"]
        for quant, error in result.get("download_errors", {}).items():
            lines += [f"- download failed for {quant}: {error}"]
        ranking = screen_ranking(result.get("records", []))
        if ranking:
            lines += ["- fastest screen cases (p512-o256-c1):"] + ranking
        lines += [f"- [{Path(stage).name}]({stage}/report.md)" for stage in result.get("stages", [])]
        lines += [""]
    lines += ["## Not executed"] + [f"- {reason}" for reason in plan["unsupported"]]
    lines += [f"- {c['model']}/{c['quant']}: {c['reason']}" for c in plan["skipped"]]
    (Path(out) / "report.md").write_text("\n".join(lines) + "\n")

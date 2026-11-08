"""Read-only recheck of source hashes and published comparison aggregations.

Run from any directory: python audit_data.py
This never starts a model, runs generated code, or rewrites source evidence.
Full extraction definitions and the six legacy elapsed differences are retained
in data/comparison.json; this script independently checks the main chart inputs.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def check_metric(actual, expected, label):
    if actual is None or expected is None:
        matches = actual is expected
    else:
        matches = math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10)
    if not matches:
        raise ValueError(f"metric mismatch: {label}: {actual!r} != {expected!r}")


def percentile(values, fraction):
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def server_metrics(raw):
    rows = raw["requests"]
    if len(rows) != 6 or not all(row["prompt_tokens"] == 512 and
                                row["output_tokens"] == 256 for row in rows):
        raise ValueError("screen usage/count differs from P512/O256 x6")
    result = {
        "e2e_tps": statistics.median(256 / row["elapsed_s"] for row in rows),
        "ttft_p50_s": percentile([row["ttft_s"] for row in rows], .5),
        "ttft_p95_s": percentile([row["ttft_s"] for row in rows], .95),
        "latency_p95_s": percentile([row["elapsed_s"] for row in rows], .95),
        "mean_client_ttft_s": statistics.mean(row["ttft_s"] for row in rows),
        "mean_client_after_first_token_s": statistics.mean(
            row["elapsed_s"] - row["ttft_s"] for row in rows),
        "mean_client_elapsed_s": statistics.mean(row["elapsed_s"] for row in rows),
    }
    for field, source_key in (("server_reported_decode_tps", "predicted_per_second"),
                              ("server_timing_prefill_tps", "prompt_per_second")):
        values = [row.get("server_timings", {}).get(source_key) for row in rows]
        result = {**result, field: statistics.median(values)
                  if all(value is not None for value in values) else None}
    return result


def check_screen(profile, documents):
    servers = profile["screen_servers"]
    values = [server_metrics(documents[row["source_path"]]) for row in servers]
    for recorded, recomputed in zip(servers, values):
        for field, expected in recomputed.items():
            check_metric(recorded[field], expected, field)
    aggregate = profile["screen"]
    for field in values[0]:
        numbers = [row[field] for row in values]
        if field.startswith("mean_client_"):
            check_metric(aggregate[field], statistics.mean(numbers), field)
            continue
        for suffix, operation in (("median", statistics.median), ("min", min), ("max", max)):
            expected = operation(numbers) if all(n is not None for n in numbers) else None
            check_metric(aggregate[f"{field}_{suffix}"], expected, field)
    check_metric(aggregate["mean_client_ttft_s"] + aggregate["mean_client_after_first_token_s"],
                 aggregate["mean_client_elapsed_s"], "phase mean additivity")


def check_quality_and_coding(profile, documents):
    if "coding" in profile:
        recorded = profile["coding"]
        raw = documents[recorded["source_path"]]
        for field in ("elapsed_s", "model_requests", "prompt_tokens", "completion_tokens", "passed_tasks"):
            check_metric(recorded[field], raw["summary"][field], f"coding.{field}")
        check_metric(recorded["tool_calls"], sum(t["tool_call_count"] for t in raw["tasks"]),
                     "coding.tool_calls")
    if "quality" in profile:
        recorded = profile["quality"]
        raw = documents[recorded["source_path"]]
        passed = sum(row["judgment"]["passed"] is True for row in raw["replay"]["results"])
        check_metric(recorded["quality_passed"], passed, "quality.quality_passed")
        extraction = [row for row in raw.get("workload6", {}).get("results", [])
                      if row["fixture"]["category"] == "extract"]
        expected = sum(row["judgment"]["passed"] is True for row in extraction) if extraction else None
        check_metric(recorded["extraction_passed"], expected, "quality.extraction_passed")


def check_chart_csv(rows, name, profiles):
    sections = {"screen_profiles": "screen", "coding_profiles": "coding",
                "quality_profiles": "quality"}
    if name not in sections:
        return
    for row in rows:
        expected = profiles[row["profile_key"]][sections[name]]
        for field, actual in row.items():
            value = expected.get(field)
            formatted = (json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                         if isinstance(value, (dict, list)) else str(value)
                         if value is not None else "")
            if actual != formatted:
                raise ValueError(f"CSV value mismatch: {name}.{field}")


def audit(root, data_dir):
    root, data_dir = Path(root).resolve(), Path(data_dir).resolve()
    document = json.loads((data_dir / "comparison.json").read_text())
    documents = {}
    for source in document["sources"]:
        path = (root / source["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("source path escapes the checkout")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != source["sha256"]:
            raise ValueError(f"source SHA mismatch: {source['path']}")
        if path.suffix == ".json":
            documents = {**documents, source["path"]: json.loads(content)}
    for name, count in document["verification"]["row_counts"].items():
        filename = "r7_chat_speed" if name == "r7_chat_speed_requests" else name
        with (data_dir / f"{filename}.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != count:
            raise ValueError(f"CSV row count mismatch: {name}")
        check_chart_csv(rows, name, document["profiles"])
    for profile in document["profiles"].values():
        check_screen(profile, documents)
        check_quality_and_coding(profile, documents)
    return {"status": "passed", "sources": len(document["sources"]),
            "profiles": len(document["profiles"]), "source_files_modified": False,
            "scope": "Source SHA, CSV counts, primary chart aggregates; no model execution."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parents[2])
    parser.add_argument("--data", type=Path, default=HERE / "data")
    args = parser.parse_args(argv)
    print(json.dumps(audit(args.root, args.data), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

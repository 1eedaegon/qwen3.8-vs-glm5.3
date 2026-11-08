"""Render archived measurements only; never launches a model or modifies a run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COLORS = ("#197c99", "#cf693e")
MODELS = ("Qwen · IQ3_XXS", "GLM · IQ1_S")
METHODS = ("Off", "MTP", "DFlash2")
KEYS = (
    ("r6:qwen-off", "r6:qwen-mtp1", "r6:qwen-dflash-q8-n2"),
    ("r6:glm-off", "r6:glm-mtp4", "r6:glm-dflash-q8-n5"),
)
R6_NOTE = (
    "R6 | llama.cpp | P512 / O256 / C1 | Qwen: MTP Q8 n1, DFlash Q8 n2; "
    "GLM: MTP Q4 n4, DFlash Q8 n5"
)
RANGE_NOTE = "Top row: median of 3 server summaries; whiskers: observed min–max, not a confidence interval. Bottom row: 1 suite."


def number(value):
    """Reject absent and non-finite values instead of silently drawing zeros."""
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid measurement: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"Non-finite measurement: {value!r}")
    return result


def one(rows, key):
    found = [row for row in rows if row["profile_key"] == key]
    if len(found) != 1:
        raise ValueError(f"Expected one row for {key}, found {len(found)}")
    return found[0]


def change(value, baseline):
    denominator = number(baseline)
    if denominator <= 0:
        raise ValueError("Baseline must be positive")
    return (number(value) / denominator - 1) * 100


def check_sources(root, sources):
    """Check the explicitly requested sources; reject paths outside the repo."""
    for source in sources:
        path = (root / source["path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"Source outside repository: {source['path']}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != source["sha256"]:
            raise ValueError(f"SHA256 mismatch: {source['path']}")
    return len(sources)


def read_data(directory):
    manifest = json.loads((directory / "render-inputs.json").read_text())
    check_sources(directory, manifest["sources"])
    names = {"screen": "screen_profiles", "coding": "coding_profiles", "quality": "quality_profiles"}
    result = {}
    for name, filename in names.items():
        with (directory / f"{filename}.csv").open(newline="", encoding="utf-8") as stream:
            result[name] = list(csv.DictReader(stream))
    return {**result, "history": json.loads((directory / "historical-profile.json").read_text()),
            "factors": json.loads((directory / "factor-coverage.json").read_text())}


def validate(data):
    for key in sum(KEYS, ()):
        screen = one(data["screen"], key)
        if screen["cohort"] != "r6_selected" or number(screen["server_count"]) != 3:
            raise ValueError(f"Invalid R6 repeated cohort: {key}")
        for stem in ("e2e_tps", "ttft_p50_s", "server_reported_decode_tps", "server_timing_prefill_tps"):
            lo, mid, hi = [number(screen[f"{stem}_{suffix}"]) for suffix in ("min", "median", "max")]
            if not 0 < lo <= mid <= hi:
                raise ValueError(f"Invalid bounds for {key}: {stem}")
        quality = one(data["quality"], key)
        if not 0 <= number(quality["quality_passed"]) <= number(quality["quality_denominator"]) == 12:
            raise ValueError(f"Invalid quality denominator: {key}")
        coding = one(data["coding"], key)
        if number(coding["task_denominator"]) != 3 or number(coding["passed_tasks"]) != 3 or number(coding["elapsed_s"]) <= 0:
            raise ValueError(f"Invalid coding summary: {key}")
        phase_sum = number(screen["mean_client_ttft_s"]) + number(screen["mean_client_after_first_token_s"])
        if not math.isclose(phase_sum, number(screen["mean_client_elapsed_s"]), abs_tol=1e-9):
            raise ValueError(f"Non-additive client phases: {key}")
    validate_r7(data)


def validate_r7(data):
    expected = {"r7:sglang-fp4local-off-agent", "r7:nemoclaw-fp8hybrid-off"}
    rows = [row for row in data["screen"] if row["cohort"] == "r7_qwen_target_only"]
    if len(rows) != 2 or {row["profile_key"] for row in rows} != expected:
        raise ValueError("R7 comparison must contain exactly the two selected profiles")
    for row in rows:
        if number(row["server_count"]) != 3 or number(row["draft_n_max"]) != 0:
            raise ValueError("R7 target-only comparison requires 3 servers and no draft")
        coding_row = one(data["coding"], row["profile_key"])
        if number(coding_row["passed_tasks"]) != 3 or number(coding_row["task_denominator"]) != 3:
            raise ValueError("R7 coding caption requires 3/3 tasks")


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelcolor": "#334155",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": False,
        "axes.axisbelow": True, "axes.grid": True, "grid.alpha": .16,
        "figure.facecolor": "white", "axes.facecolor": "white", "svg.hashsalt": "thorbench-20261109",
        "savefig.dpi": 170,
    })


def frame(rows, cols, title, subtitle, footer, size=None):
    fig, axes = plt.subplots(rows, cols, figsize=size or (13.8, 4.7 * rows), squeeze=False)
    fig.suptitle(title, x=.06, y=.98, ha="left", fontsize=19, fontweight="bold", color="#173047")
    fig.text(.06, .88 if rows == 1 else .93, subtitle, fontsize=10, color="#475569")
    fig.text(.06, .022, footer, fontsize=9, color="#475569", va="bottom")
    fig.subplots_adjust(left=.075, right=.97, top=.76 if rows == 1 else .84,
                        bottom=.22 if rows == 1 else .14, wspace=.28, hspace=.55)
    return fig, axes.ravel()


def grouped(ax, data, table, metric, title, unit, bounds=False, fmt=".2f", denominator=None):
    x = np.arange(3)
    for model_index, keys in enumerate(KEYS):
        rows = [one(data[table], key) for key in keys]
        values = np.array([number(row[metric]) for row in rows])
        positions = x + (model_index - .5) * .36
        bars = ax.bar(positions, values, .32, color=COLORS[model_index], label=MODELS[model_index])
        if bounds:
            stem = metric.removesuffix("_median")
            lo = [row[f"{stem}_min"] for row in rows]
            hi = [row[f"{stem}_max"] for row in rows]
            ax.errorbar(positions, values, yerr=[values - np.array(lo, float), np.array(hi, float) - values],
                        fmt="none", ecolor="#263547", capsize=4, linewidth=1.1)
        labels = [f"{v:{fmt}}" + (f"/{denominator}" if denominator else "") for v in values]
        ax.bar_label(bars, labels=labels, padding=7, fontsize=10)
    ax.set(title=title, ylabel=unit, xticks=x, xticklabels=METHODS)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax.grid(axis="x", visible=False)


def overview(data):
    fig, axes = frame(2, 2, "Qwen vs GLM: the measured configurations", R6_NOTE,
                      RANGE_NOTE + "\nDifferent target quantization: these are not architecture-only comparisons.")
    grouped(axes[0], data, "screen", "e2e_tps_median", "Fixed-length generation ↑", "output tok/s", True)
    grouped(axes[1], data, "screen", "ttft_p50_s_median", "Time to first token ↓", "seconds", True)
    grouped(axes[2], data, "coding", "elapsed_s", "Coding tasks: total time ↓  ·  1 suite", "seconds", fmt=".1f")
    grouped(axes[3], data, "quality", "quality_passed", "Graded chat checks ↑  ·  1 suite", "passed checks", fmt=".0f", denominator=12)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    return fig


def phases(data):
    fig, axes = frame(2, 2, "Where the request time and memory go", R6_NOTE,
                      "Top panels: 3-server median with min–max whiskers, not confidence intervals.\n"
                      "Server timing is a serving measurement, not isolated GPU-kernel timing.\n"
                      "Client phase bars use means; memory is the minimum host MemAvailable, not model VRAM.")
    fig.subplots_adjust(left=.13)
    grouped(axes[0], data, "screen", "server_timing_prefill_tps_median", "Server-reported prefill ↑", "input tok/s", True, ".0f")
    grouped(axes[1], data, "screen", "server_reported_decode_tps_median", "Server-reported generation ↑", "predicted tok/s", True)
    phase_bars(axes[2], data)
    grouped(axes[3], data, "screen", "minimum_lifecycle_available_gib_min", "Observed host memory headroom", "GiB", fmt=".1f")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=2,
               loc="upper right", bbox_to_anchor=(.97, .90))
    return fig


def phase_bars(ax, data):
    keys = sum(KEYS, ())
    rows = [one(data["screen"], key) for key in keys]
    first = np.array([number(row["mean_client_ttft_s"]) for row in rows])
    rest = np.array([number(row["mean_client_after_first_token_s"]) for row in rows])
    labels = [f"{model} / {method}" for model in ("Qwen", "GLM") for method in METHODS]
    ax.barh(labels, first, color="#576a80", label="To first token")
    bars = ax.barh(labels, rest, left=first, color="#b8c7d8", label="After first token")
    ax.bar_label(bars, labels=[f"{v:.1f}" for v in first + rest], padding=4, fontsize=9)
    ax.invert_yaxis()
    ax.set(title="Client-observed request phases ↓", xlabel="mean seconds / request")
    ax.set_xlim(0, max(first + rest) * 1.16)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")


def coding(data):
    fig, axes = frame(2, 2, "Coding time is not decoder speed", "R6 | Same 3 local read / edit / test tasks | Every configuration passed 3/3",
                      "One fresh-server suite per configuration; no repeat uncertainty is available. Startup excluded; tools included.\n"
                      "The last panel compares DFlash2 with each model's MTP configuration, not with Off.")
    grouped(axes[0], data, "coding", "elapsed_s", "Task completion time ↓", "seconds", fmt=".1f")
    grouped(axes[1], data, "coding", "completion_tokens", "Generated tokens", "tokens", fmt=".0f")
    grouped(axes[2], data, "coding", "model_requests", "Model requests including retries", "requests", fmt=".0f")
    coding_deltas(axes[3], data)
    axes[0].legend(frameon=False, fontsize=9)
    return fig


def coding_deltas(ax, data):
    for index, keys in enumerate(KEYS):
        values = []
        for table, metric in (("screen", "e2e_tps_median"), ("coding", "elapsed_s"), ("coding", "completion_tokens")):
            baseline, candidate = [one(data[table], key) for key in keys[1:]]
            values.append(change(candidate[metric], baseline[metric]))
        bars = ax.bar(np.arange(3) + (index - .5) * .36, values, .32, color=COLORS[index])
        ax.bar_label(bars, labels=[f"{value:+.1f}%" for value in values], padding=4, fontsize=9)
    ax.axhline(0, color="#718096", linewidth=.8)
    ax.set(title="DFlash2 vs MTP: different effects", ylabel="change (%)", ylim=(-55, 20),
           xticks=np.arange(3), xticklabels=("Fixed-length\nspeed", "Coding\ntime", "Coding\noutput tokens"))
    ax.grid(axis="x", visible=False)


def draft(data):
    fig, axes = frame(1, 2, "Draft quantization: Q4 vs Q8 at n3", "R6 exploratory runs | DFlash2 | Same target checkpoint within each model",
                      "One server per setting, 6 timed requests each. These small differences were not independently repeated.\n"
                      "This compares DFlash draft quantization; it does not compare target-model quantization.", size=(12, 5.4))
    for index, model in enumerate(("qwen", "glm")):
        rows = [one(data["screen"], f"r6:{model}-dflash-{quant}-n3") for quant in ("q4", "q8")]
        values = [number(row["e2e_tps_median"]) for row in rows]
        bars = axes[index].bar(("Q4 draft", "Q8 draft"), values, color=COLORS[index], width=.5)
        axes[index].bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=6)
        axes[index].set(title=f"{MODELS[index]}  ·  Q8 change {change(values[1], values[0]):+.2f}%", ylabel="e2e output tok/s", ylim=(0, max(values) * 1.25))
        axes[index].grid(axis="x", visible=False)
    return fig


def r7(data):
    rows = [row for row in data["screen"] if row["cohort"] == "r7_qwen_target_only"]
    rows = sorted(rows, key=lambda row: "sglang" not in row["profile_key"])
    if len(rows) != 2:
        raise ValueError("Expected exactly two R7 repeated target-only configurations")
    fig, axes = frame(1, 3, "SGLang vs NemoClaw: Qwen configuration comparison", "R7 | SGLang FP4-Local / Nemo FP8 hybrid | No speculative draft in either repeated configuration",
                      "Speed and TTFT: 3 fresh servers, min–max whiskers. Coding: one suite, both passed 3/3.\n"
                      "Weights, quantization, cache and PLE differ. SGLang output repeatability / QSA warning remain unresolved.", size=(14.5, 5.6))
    labels = ("SGLang\nFP4-Local", "Nemo off\nFP8 hybrid")
    for ax, metric, title, unit in zip(axes[:2], ("e2e_tps", "ttft_p50_s"), ("Fixed-length generation ↑", "Time to first token ↓"), ("output tok/s", "seconds")):
        values = np.array([number(row[f"{metric}_median"]) for row in rows])
        error = [values - [number(row[f"{metric}_min"]) for row in rows], [number(row[f"{metric}_max"]) for row in rows] - values]
        bars = ax.bar(labels, values, color=("#6b68b2", "#6c889b"), yerr=error, capsize=4, width=.5)
        ax.bar_label(bars, fmt="%.3f", padding=6)
        ax.set(title=title, ylabel=unit, ylim=(0, max(values) * 1.28))
    coding_rows = [one(data["coding"], row["profile_key"]) for row in rows]
    times = [number(row["elapsed_s"]) for row in coding_rows]
    bars = axes[2].bar(labels, times, color=("#6b68b2", "#6c889b"), width=.5)
    axes[2].bar_label(bars, labels=[f"{value:.2f}" for value in times], padding=6)
    axes[2].set(title="Coding task completion ↓", ylabel="seconds", ylim=(0, max(times) * 1.28))
    for ax in axes:
        ax.grid(axis="x", visible=False)
    return fig


def history(data):
    fig, axes = frame(2, 2, "Earlier profiling: useful leads, not current attribution", "R1 archived llama-bench / Nsight Systems | Qwen IQ3_XXS vs GLM IQ1_S | Separate from R6/R7",
                      "Trace intervals are not independent server repeats. Kernel sums can overlap; do not add bars into a wall-time stack.\n"
                      "Bytes are tensor-header estimates, not DRAM counters. Profiling scripts allowed a concurrent checkpoint downloader.")
    fig.subplots_adjust(left=.13)
    models = data["history"]["models"]
    profile_timings(axes[0], models)
    for index, model in enumerate(models):
        raw = model["tensor_header_estimate"]
        bars = axes[1].bar(MODELS[index], raw["bytes_per_token_gb"], color=COLORS[index], width=.5)
        axes[1].bar_label(bars, fmt="%.3f", padding=5)
        steps = [row for row in model["small_step_benchmark"] if row["n_prompt"]]
        axes[2].plot([r["n_prompt"] for r in steps], [r["avg_ns"] / 1e6 for r in steps], "o-", color=COLORS[index], label=MODELS[index])
        expert = model["derived_routed_expert"]
        values = [100 * expert[key] for key in ("estimated_share_of_type_accounted_bytes", "share_of_summed_weight_kernel_ms")]
        bars = axes[3].bar(np.arange(2) + (index - .5) * .34, values, .3, color=COLORS[index])
        axes[3].bar_label(bars, fmt="%.1f%%", padding=5)
    axes[1].set(title="Estimated weight bytes / decode token", ylabel="GB / token", ylim=(0, 10.5))
    axes[2].set(title="Small-token forward cost (verification proxy)", xlabel="prompt tokens in one llama-bench step", ylabel="step time (ms)", xticks=(1, 2, 4, 8), ylim=(0, 280))
    axes[2].legend(frameon=False, fontsize=9)
    axes[3].set(title="Routed experts: bytes vs kernel-time share", ylabel="share (%)", xticks=(0, 1), xticklabels=("Estimated\nweight bytes", "Summed weight\nkernel durations"), ylim=(0, 55))
    for ax in (axes[0], axes[1], axes[3]):
        ax.grid(axis="x", visible=False)
    return fig


def profile_timings(ax, models):
    metrics = ("wall_ms", "gpu_busy_ms", "weight_ms", "other_ms", "host_gap_ms")
    labels = ("Wall step", "Device busy", "Weight kernels", "Other kernels", "Wall − busy")
    for index, model in enumerate(models):
        values = [model["raw_step_metrics_ms"][metric] for metric in metrics]
        bars = ax.barh(np.arange(5) + (index - .5) * .34, values, .3, color=COLORS[index])
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set(title="Independent timing summaries (not additive)", xlabel="milliseconds", yticks=np.arange(5), yticklabels=labels, xlim=(0, 91))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def options(data):
    fig, axes = frame(1, 2, "Earlier option sweep: completed runs and failures", "R1 | P512 / O256 / C1 | Qwen IQ3 baseline: mmap; GLM IQ1 baseline: actual dio",
                      "Median of valid server states; whiskers: observed min–max, not confidence intervals. Dashed line: baseline.\n"
                      "Seeds varied across restarts. GLM CPU-expert options also changed load mode to mmap; not placement-only effects.\n"
                      "GLM all-CPU experts: 1 valid / 3 planned server states, 2 failed states (which can include multiple attempts).", size=(14, 8.2))
    fig.subplots_adjust(left=.17, wspace=.55, top=.80, bottom=.17)
    variants = ("baseline", "kv-q8", "kv-q4", "threads8", "ubatch128", "no-mmap", "flash-off", "moe-first8", "moe-cache", "moe-cpu", "mtp3")
    labels = ("Baseline", "KV Q8", "KV Q4", "CPU threads 8", "ubatch 128", "No mmap", "Flash Attention off", "First 8 expert layers: CPU", "Expert cache option", "All experts: CPU", "MTP n3")
    for index, model in enumerate(("qwen", "glm")):
        rows = option_rows(data, model, variants)
        values = [number(row["median_of_restart_medians_tps"]) for row in rows]
        bars = axes[index].barh(labels, values, color=COLORS[index], height=.6)
        for pos, (bar, row, value) in enumerate(zip(bars, rows, values)):
            runs = row["restart_e2e_medians_tps"]
            if len(runs) > 1:
                axes[index].errorbar(value, pos, xerr=[[value - min(runs)], [max(runs) - value]], fmt="none", ecolor="#24394c", capsize=3)
            failures = row["status_counts"].get("failed", 0)
            if failures:
                bar.set_hatch("///")
            suffix = f" ({len(runs)}/{len(runs) + failures} valid)" if failures else ""
            axes[index].text(max(runs) + .35, pos, f"{value:.2f}" + suffix, va="center", fontsize=9)
        axes[index].axvline(values[0], color="#536476", linestyle="--", linewidth=1)
        axes[index].set(title=MODELS[index], xlabel="e2e output tok/s", xlim=(0, 28))
        axes[index].invert_yaxis()
        axes[index].grid(axis="y", visible=False)
    return fig


def option_rows(data, model, variants):
    rows = [row for row in data["factors"]["r1_stage_groups"]
            if row["stage"] == f"runs/oneshot/{model}-1-options" and row["workload"]["id"] == "p512-o256-c1"]
    result = []
    for variant in variants:
        selected = [row for row in rows if row["case_id"] == f"{model}-gguf-{variant}"]
        if len(selected) != 1 or not selected[0]["restart_e2e_medians_tps"]:
            raise ValueError(f"Missing or ambiguous historical option: {model}/{variant}")
        result.append(selected[0])
    return result


def generate(data, output):
    validate(data)
    style()
    output.mkdir(parents=True, exist_ok=True)
    figures = (("01-overview", overview), ("02-phases-memory", phases), ("03-coding", coding),
               ("04-draft-quantization", draft), ("05-r7-qwen-stacks", r7),
               ("06-historical-profile", history), ("07-earlier-options", options))
    paths = []
    for stem, draw in figures:
        figure = draw(data)
        for suffix in ("png", "svg"):
            path = output / f"{stem}.{suffix}"
            metadata = {"Software": "thorbench archived analysis"} if suffix == "png" else {"Date": "2026-11-09", "Creator": "thorbench archived analysis"}
            figure.savefig(path, metadata=metadata)
            if suffix == "svg":
                path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
            paths.append(path)
        plt.close(figure)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    paths = generate(read_data(HERE / "data"), args.output)
    print(f"Rendered {len(paths)} files; no model server was run.")


if __name__ == "__main__":
    main()

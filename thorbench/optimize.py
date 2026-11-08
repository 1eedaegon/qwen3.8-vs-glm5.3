"""Bounded Round 3 variants, using the unchanged Round 2 measurement path.

CUTLASS is an experimental candidate. Run the separate exact-image numerical
probe before selecting it; naming this variant does not certify GPU support.
"""
import argparse
import hashlib
import json
import signal
from pathlib import Path

from .refine import SOURCE, measured_config, qwen_cases
from .report import report
from .runner import exclusive_port, no_activity, prepare, run, run_jobs, schedule, write_json
from .runtime import GpuError, MemoryPolicy, ReleaseError

VARIANTS = ("baseline", "cutlass", "full-vocab", "prefetch-off", "cg20",
            "cutlass-mtp3", "cutlass-mtp5", "cutlass-full-vocab", "cutlass-cg20")
BLOCK_KERNEL = "CutlassFp8BlockScaledMMKernel"


def environment(original, updates):
    """Explicit empty strings override defaults baked into the image."""
    retained = [value for value in original if value.split("=", 1)[0] not in updates]
    return retained + [f"{key}={value}" for key, value in updates.items()]


def variant_spec(base, name, cache):
    updates = {}
    if name.startswith("cutlass"):
        disabled = dict(value.split("=", 1) for value in base["env"])["VLLM_DISABLED_KERNELS"]
        if BLOCK_KERNEL not in disabled.split(","):
            raise ValueError("source baseline does not disable block FP8 CUTLASS")
        updates = {"VLLM_DISABLED_KERNELS": ",".join(
            kernel for kernel in disabled.split(",") if kernel != BLOCK_KERNEL)}
    if name in ("full-vocab", "cutlass-full-vocab"):
        updates = {**updates, "VLLM_MTP_DRAFT_VOCAB": ""}
    if name == "prefetch-off":
        updates = {"VLLM_PLE_MMAP_PREFETCH": "0"}
    return {**base, "cache": str(cache), "env": environment(base["env"], updates)}


def variant_case(baseline, name):
    graph = ["-cc.cudagraph_capture_sizes=[1,2,4,5,8,20]"] if name.endswith("cg20") else list(baseline["server_args"])
    mtp = 3 if name == "cutlass-mtp3" else 4
    if name == "cutlass-mtp5":
        mtp, graph = 5, ["--block-size", "48", "-cc.cudagraph_capture_sizes=[1,2,4,6,8]"]
    return {**baseline, "id": f"qwen-round3-{name}", "engine": f"round3-{name}",
            "mtp": mtp, "server_args": graph}


def configuration(source, variants, repeats):
    if not variants or len(set(variants)) != len(variants) or not set(variants) <= set(VARIANTS):
        raise ValueError("select distinct supported variants")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    config = measured_config(source, requests=6, repeats=repeats)
    base = config["engines"]["vllm-nemoclaw"]
    cache = base.get("cache") or Path(config["engine_cache"]) / "vllm-nemoclaw"
    baseline = next(case for case in qwen_cases() if case["id"].endswith("recipe-mtp4-cg5"))
    specs = {f"round3-{name}": variant_spec(base, name, cache) for name in variants}
    cases = [variant_case(baseline, name) for name in variants]
    benchmark = {**config["benchmark"], "optimization_driver_sha256":
                 hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return {**config, "benchmark": benchmark, "engines": specs,
            "limits": {**config["limits"], "max_hours": 3}}, cases


def selected_schedule(config, cases, suite):
    jobs = schedule(config, "full" if suite == "c4" else suite, "*", cases)
    return [job for job in jobs if job[1]["concurrency"] == 4] if suite == "c4" else jobs


def run_selected(config, out, cases, suite, port, resume):
    if suite != "c4":
        return run(config, out, suite=suite, cases=cases, port=port, resume=resume)
    with exclusive_port(port):
        prepare(config, out, suite, "*", resume, cases)
        return run_jobs(config, out, selected_schedule(config, cases, suite), port, False, no_activity)


def completed(config, cases, suite, rows):
    expected = {f"{case['id']}--{shape['id']}--r{repeat + 1}"
                for case, shape, repeat in selected_schedule(config, cases, suite)}
    actual = {row.get("key") for row in rows}
    return (len(rows) == len(expected) and actual == expected and
            all(row["status"] == "ok" and row["summary"]["valid"] for row in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--suite", choices=("screen", "full", "c4"), default="screen")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args(argv)
    config, cases = configuration(args.source, args.variants, args.repeats)
    if not 1024 <= args.port <= 65535:
        parser.error("port must be in 1024..65535")
    args.out.mkdir(parents=True, exist_ok=True)
    probe = args.source.parent / "engine.json"
    if probe.exists() and not (args.out / "manifest.json").exists():
        write_json(args.out / "engine.json", json.loads(probe.read_text()))
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        with MemoryPolicy():
            rows = run_selected(config, args.out, cases, args.suite, args.port,
                                resume=(args.out / "manifest.json").exists())
        return 0 if completed(config, cases, args.suite, rows) else 1
    except KeyboardInterrupt:
        return 130
    except (GpuError, ReleaseError, RuntimeError, ValueError, OSError) as exc:
        write_json(args.out / "error.json", {"error": f"{type(exc).__name__}: {exc}"})
        return 2
    finally:
        signal.signal(signal.SIGTERM, previous)
        if (args.out / "manifest.json").exists():
            report(args.out)


def interrupted(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    raise SystemExit(main())

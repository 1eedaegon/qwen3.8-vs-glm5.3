"""One-shot: GPU gate -> RAM-fitted downloads (background) -> sequential benchmarks -> report.

Stages (one llama-server at a time; memory release verified after every server):
  1. <model>-1-options  : every option variant on the baseline quant (+ MTP draft)
  2. <model>-2-quants   : other RAM-fitting quants at baseline flags
  3. <model>-3-full-*   : long-context and concurrency workloads for baseline + fastest
Downloads run on a background thread in the order stages need them, so stage 1 of
Qwen runs while GLM and alternative quants download. Overlap is flagged per run.
"""
import argparse
import contextlib
import json
import shutil
import signal
import statistics
import sys
from pathlib import Path

from .assets import Downloader, artifact_path, catalog_metadata, choose_candidates, existing_bytes
from .bootstrap import build_server, tiny_gate, verify_gpu
from .config import base_config
from .report import final_report, report
from .runner import exclusive_port, run, write_json
from .runtime import (GpuError, GpuKeepalive, MemoryPolicy, ReleaseError, available_memory, clear_orphans,
                      parse_meminfo, snapshot, unaccounted_bytes, with_recovery)

MODELS = {"qwen": "Qwen3.8-Flash-Next", "glm": "GLM-5.3-Flash"}
# GLM is fully GPU-resident (86-91 GiB); mmap double-buffered it to 1.1 GiB free.
LOAD_MODE = {"glm": "dio"}
UNSUPPORTED = [
    "NVFP4: checkpoints are 123.6 GiB (Qwen) / 190.4 GiB (GLM), larger than Thor's 122 GiB "
    "physical memory; fixed ~4.5-bit format cannot be shrunk to fit",
    "vLLM PLE mmap patch: no SM110 vLLM build on this host; GGUF PLE uses --lazy-mode on",
]


def make_config(model, artifacts, command, baseline, idle_unaccounted=None, drop=True):
    base = base_config()
    return {**base, "runtimes": {"llama": {"command": command}},
            "limits": {**base["limits"], "idle_unaccounted_bytes": idle_unaccounted, "drop_caches": drop},
            "models": {model: {"name": MODELS[model], "baseline_artifact": baseline,
                               "artifacts": dict(artifacts),
                               **({"load_mode": LOAD_MODE[model]} if model in LOAD_MODE else {})}}}


def choose_finalists(records, model):
    scores = {}
    for identifier in sorted({r["case"]["id"] for r in records}):
        group = [r for r in records if r["case"]["id"] == identifier]
        if len(group) == 3 and all(r["status"] == "ok" and r["summary"]["valid"] for r in group):
            scores[identifier] = statistics.median(r["summary"]["e2e_tps_median"] for r in group)
    if not scores:
        return []
    baseline = f"{model}-gguf-baseline"
    winner = max(scores, key=scores.get)
    return list(dict.fromkeys(([baseline] if baseline in scores else []) + [winner]))


def resource_plan(store, out):
    selection_file = out / "selection.json"
    if selection_file.exists():  # Resume keeps the original decision.
        return json.loads(selection_file.read_text())
    catalog_file = out / "catalog.json"
    candidates = json.loads(catalog_file.read_text()) if catalog_file.exists() else catalog_metadata()
    write_json(catalog_file, candidates)
    selected, skipped = choose_candidates(candidates, available_memory(), shutil.disk_usage(store).free,
                                          existing=existing_bytes(store, candidates))
    plan = {"selected": selected, "skipped": skipped, "host": snapshot(), "unsupported": UNSUPPORTED}
    write_json(selection_file, plan)
    for item in selected:
        print(f"Selected {item['model']}/{item['quant']} ({item['role']}): "
              f"{item['bytes'] / 2**30:.2f} GiB", flush=True)
    for item in skipped:
        print(f"Skip {item['model']}/{item['quant']}: {item['reason']}", flush=True)
    return plan


def gather(ctx, model, roles):
    """Wait for this model's downloads; return their (deterministic) paths.

    Paths come from the fixed selection, not from download results, so a resumed
    run fingerprints identically even if a download failed earlier and now
    succeeds (its cases were skipped, and skips are retried on resume).
    Baseline download errors raise; others are recorded.
    """
    paths, errors = {}, {}
    for item in ctx["selected"]:
        if item["model"] != model or item["role"] not in roles:
            continue
        try:
            ctx["downloader"].path(model, item["quant"])
        except Exception as exc:
            if item["role"] == "baseline":
                raise
            errors[item["quant"]] = f"{type(exc).__name__}: {exc}"
        paths[item["quant"]] = artifact_path(ctx["store"], item)
    return paths, errors


def run_stage(config, destination, select, args, downloader, suite="screen"):
    records = run(config, destination, suite=suite, select=select, port=args.port,
                  resume=(destination / "manifest.json").exists(),
                  retry_failed=args.retry_failed, activity=downloader.activity)
    report(destination)
    return records


def options_stage(model, ctx):
    baseline = next((i for i in ctx["selected"] if i["model"] == model and i["role"] == "baseline"), None)
    if baseline is None:
        return {"model": model, "status": "unavailable", "reason": "no quant fits RAM/disk"}
    paths, errors = gather(ctx, model, ("baseline", "mtp"))
    config = make_config(model, paths, ctx["command"], baseline["quant"], ctx["idle"], ctx["drop"])
    destination = ctx["out"] / f"{model}-1-options"
    records = run_stage(config, destination, f"{model}-gguf-*", ctx["args"], ctx["downloader"])
    return {"model": model, "status": "screened", "baseline": baseline["quant"],
            "records": records, "stages": [str(destination)], "download_errors": errors}


def quants_stage(outcome, ctx):
    model = outcome["model"]
    paths, errors = gather(ctx, model, ("baseline", "mtp", "alternative"))
    alternatives = [q for q in paths if q not in (outcome["baseline"], "mtp")]
    merged = {**outcome, "paths": paths, "download_errors": {**outcome["download_errors"], **errors}}
    if not alternatives:
        return merged
    config = make_config(model, paths, ctx["command"], outcome["baseline"], ctx["idle"], ctx["drop"])
    destination = ctx["out"] / f"{model}-2-quants"
    records = run_stage(config, destination, [f"{model}-gguf-{q}" for q in alternatives],
                        ctx["args"], ctx["downloader"])
    return {**merged, "records": outcome["records"] + records,
            "stages": outcome["stages"] + [str(destination)]}


def full_stage(outcome, ctx):
    model = outcome["model"]
    finalists = choose_finalists(outcome["records"], model)
    if not finalists:
        return {**outcome, "status": "failed", "reason": "no option has 3 valid screen repeats"}
    if ctx["args"].skip_full:
        return {**outcome, "status": "measured", "finalists": finalists}
    config = make_config(model, outcome["paths"], ctx["command"], outcome["baseline"], ctx["idle"], ctx["drop"])
    stages, incomplete = list(outcome["stages"]), []
    for case in finalists:  # Continue after failures so every finalist is measured.
        destination = ctx["out"] / f"{model}-3-full-{case}"
        results = run_stage(config, destination, [case], ctx["args"], ctx["downloader"], suite="full")
        stages += [str(destination)]
        incomplete += [f"{r['key']}: {r['status']}" for r in results if r["status"] != "ok"]
    status = "partial" if incomplete else "measured"
    return {**outcome, "status": status, "finalists": finalists, "stages": stages,
            "reason": "; ".join(incomplete[:10])}


def guarded(step, outcome, ctx):
    if outcome["status"] in ("failed", "unavailable"):
        return outcome
    try:
        return with_recovery(lambda: step(outcome, ctx), f"{outcome['model']} {step.__name__}")
    except (ReleaseError, GpuError, KeyboardInterrupt):
        raise  # Never continue with a server, its memory, or a dead GPU.
    except Exception as exc:  # Third failure: record and move on to the next step.
        return {**outcome, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"}


def save_outcomes(out, outcomes):
    write_json(out / "outcomes.json", [{k: v for k, v in o.items() if k != "records"}
                                       for o in outcomes.values()])


def benchmark_all(ctx):
    outcomes = {m: {"model": m, "status": "pending"} for m in MODELS}
    for model in MODELS:
        outcomes = {**outcomes, model: guarded(lambda o, c: options_stage(o["model"], c),
                                               outcomes[model], ctx)}
        save_outcomes(ctx["out"], outcomes)
    for step in (quants_stage, full_stage):
        for model in MODELS:
            outcomes = {**outcomes, model: guarded(step, outcomes[model], ctx)}
            save_outcomes(ctx["out"], outcomes)
    return outcomes


def run_pipeline(args, sudo_ok):
    with contextlib.ExitStack() as stack:
        return run_stages(args, sudo_ok, stack)


def run_stages(args, sudo_ok, stack):
    downloader = plan = None
    with exclusive_port(args.port):
        clear_orphans()  # A SIGKILLed earlier run may have left a server container.
        probe = verify_gpu(args.store, args.out)
        if not sudo_ok:  # Without power/control=on, keep the GPU from autosuspending.
            stack.enter_context(GpuKeepalive(probe, args.out / "gpu-keepalive.log"))
        if not args.smoke_only:
            plan = resource_plan(args.store, args.out)
            downloader = Downloader(args.store, plan["selected"], args.out / "downloads.json").start()
        command = build_server(args.store, args.out)
        tiny_gate(command, args.store, args.out, args.port)
    if args.smoke_only:
        return None, None
    ctx = {"selected": plan["selected"], "downloader": downloader, "command": command,
           "out": args.out, "store": args.store, "args": args,
           # selection.json's snapshot predates every large model in this output dir.
           "idle": unaccounted_bytes(parse_meminfo(plan["host"]["meminfo"])),
           "drop": sudo_ok}
    return benchmark_all(ctx), plan


def pipeline(args):
    args.out, args.store = args.out.resolve(), args.store.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    args.store.mkdir(parents=True, exist_ok=True)
    if not 1024 <= args.port <= 65535:
        raise ValueError("port must be in 1024..65535")
    if args.plan_only:
        resource_plan(args.store, args.out)
        return 0
    # Host policy (GPU autosuspend off, min_free_kbytes) covers setup and downloads
    # too: the GPU also autosuspends while idle during downloads.
    with MemoryPolicy(enabled=not args.no_drop_caches) as policy:
        outcomes, plan = run_pipeline(args, policy.sudo_ok)
    if outcomes is None:
        print(f"GPU kernel and tiny model passed. Results: {args.out}", flush=True)
        return 0
    final_report(args.out, list(outcomes.values()), plan)
    print(f"Done. Report: {args.out / 'report.md'}", flush=True)
    return 0 if all(o["status"] == "measured" for o in outcomes.values()) else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("runs/oneshot"))
    parser.add_argument("--store", type=Path, default=Path.home() / ".cache/thorbench")
    parser.add_argument("--port", type=int, default=18080)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan-only", action="store_true", help="select quants, no GPU/downloads")
    modes.add_argument("--smoke-only", action="store_true", help="GPU probe + tiny model only")
    parser.add_argument("--skip-full", action="store_true", help="screen stages only")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--no-drop-caches", action="store_true",
                        help="skip sudo drop_caches/min_free_kbytes (not recommended on Thor)")
    args = parser.parse_args(argv)

    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:  # Respect nohup.
        signal.signal(signal.SIGHUP, interrupt)  # Terminal closed: clean up servers.
    try:
        return pipeline(args)
    except KeyboardInterrupt:
        print("Interrupted. Rerun the same command to resume.", file=sys.stderr)
        return 130
    except Exception as exc:
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "failure.json", {"type": type(exc).__name__, "reason": str(exc)})
        print(f"One-shot stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

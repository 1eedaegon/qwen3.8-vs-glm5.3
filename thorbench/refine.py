"""Selected second-round benchmarks; preserve checkpoints and original results."""
import argparse
import copy
import json
import signal
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from . import engines, verify
from .assets import artifact_root
from .matrix import experiments
from .metrics import qualify
from .report import load_records, report
from .runner import run, write_json
from .runtime import GpuError, MemoryPolicy, ReleaseError, capture

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "runs/campaign/qwen-radixark-vllm-nemoclaw-steps/manifest.json"
STORE = Path.home() / ".cache/thorbench"
PHASES = ("qwen-screen", "qwen-full", "qwen-mtp5", "gguf", "edge-setup", "edge-qwen",
          "strata-qwen", "strata-glm", "fp4-local", "report")


def measured_config(source, requests=6, repeats=3):
    config = json.loads(Path(source).read_text())["config"]
    command = config["runtimes"]["llama"]["command"]
    return {**config, "runtimes": {"llama": {"command": [sys.executable, *command[1:]]}},
            "limits": {**config["limits"], "max_hours": 12},
            "benchmark": {**config["benchmark"], "fixed_seed": True, "fresh_connections": True,
                          "requests_per_slot": requests, "repeats": repeats}}


def qwen_cases():
    names = ("recipe-mtp0", "recipe", "recipe-mtp4", "recipe-mtp4-cg5")
    options = {k: engines.NEMOCLAW_STEP_STUDY[k] for k in names}
    return engines.engine_cases("vllm-nemoclaw", "qwen", "fp8hybrid", "qwen-radixark", 77, options)


def finalist(records):
    groups = defaultdict(list)
    for row in records:
        if row["workload"]["id"] == "p512-o256-c1":
            groups[row["case"]["id"]].append(row)
    valid = {name: rows for name, rows in groups.items()
             if len({r["repeat"] for r in rows}) >= 3 and
             all(r["status"] == "ok" and r["summary"]["valid"] for r in rows)}
    if not valid:
        raise ValueError("no finalist has three valid independent restarts")
    return max(valid, key=lambda name: statistics.median(r["summary"]["e2e_tps_median"] for r in valid[name]))


def report_rows(out):
    groups = defaultdict(list)
    for path in sorted(Path(out).glob("*/state/*.json")):
        row = json.loads(path.read_text())
        groups[(path.parent.parent.name, row["case"]["id"], row["workload"]["id"])].append(row)
    lines = []
    for (stage, case, shape), rows in sorted(groups.items()):
        ordered = sorted(rows, key=lambda r: r["repeat"])
        good = [r for r in ordered if r["status"] == "ok" and r["summary"]["valid"]]
        speeds = [r["summary"]["e2e_tps_median"] for r in good]
        passed = (len(good) == len(rows) and len({r["repeat"] for r in good}) >= 3 and
                  qualify([r["summary"] for r in good], "e2e", 40))
        median = f"{statistics.median(speeds):.1f}" if speeds else "N/A"
        values = " / ".join(f"{v:.1f}" for v in speeds) or "N/A"
        lines.append(f"| {stage}: {case} | {shape} | {len(good)}/{len(rows)} | {values} | "
                     f"{median} | {'YES' if passed else 'NO'} |")
    return lines


def write_report(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# 두 번째 실험 사이클", "", "새로 실행한 결과만 표시. e2e는 TTFT 포함, 품질 점수 아님.",
             "목표 달성은 서로 다른 3개 이상 재시작이 모두 유효하고 각각 C1 중앙값 ≥40일 때만 인정.", "",
             "| 단계 / 설정 | workload | 유효/기록 | 회차별 e2e | 중앙값 | 목표 달성 |",
             "|---|---|---:|---|---:|---|"] + report_rows(out)
    lines += ["", "## 실패 경로 재시도", ""]
    for path in sorted((out / "verify").glob("*.json")):
        record = json.loads(path.read_text())
        last = record.get("steps", [])[-1:] or [{}]
        status = ("검증 단계 완료" if record.get("ok") else
                  "요청한 부분 검증 완료" if record.get("phase_ok") else "실패")
        lines.append(f"- {record.get('runtime', path.stem)}: "
                     f"{status}; "
                     f"{last[0].get('step', '')}: {last[0].get('detail', '')} ([기록]({path.relative_to(out)}))")
    for path in sorted(out.glob("error-*.json")):
        record = json.loads(path.read_text())
        lines.append(f"- {record['phase']}: {record['reason']}")
    lines += ["", "미기록 항목은 미실행/진행 중이며 성공이나 0 tok/s를 뜻하지 않는다.",
              "각 단계 attempts/에는 실패와 재시도를 포함한 원본 기록이 보존된다."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def benchmark(config, cases, out, name, suite, port):
    active = capture(["docker", "inspect", "--format", "{{.State.Running}}", "thorbench-round2-download"])
    if active.get("output", "").strip() == "true":
        raise RuntimeError("model download is active; performance measurement must wait")
    destination = out / name
    try:
        return run(config, destination, suite=suite, cases=cases, port=port,
                   resume=(destination / "manifest.json").exists())
    finally:
        if (destination / "manifest.json").exists():
            report(destination)
        write_report(out)


def qwen_phase(args):
    config = measured_config(SOURCE, args.requests, args.repeats)
    cases = qwen_cases()
    suite = "screen"
    if args.phase == "qwen-mtp5":
        options = {"recipe-mtp5-block48": {"mtp": 5, "artifact": "fp8hybrid",
            "server_args": ["--block-size", "48", "-cc.cudagraph_capture_sizes=[1,2,4,6,8]"]}}
        cases = engines.engine_cases("vllm-nemoclaw", "qwen", "fp8hybrid", "qwen-radixark", 77, options)
    if args.phase == "qwen-full":
        winner = finalist(load_records(args.out / "qwen-screen"))
        cases = [c for c in cases if c["id"] == winner or c["mtp"] == 0]
        suite = "full"
    destination = args.out / args.phase
    destination.mkdir(parents=True, exist_ok=True)
    probe = json.loads((SOURCE.parent / "engine.json").read_text())
    write_json(destination / "engine.json", probe)
    return benchmark(config, cases, args.out, args.phase, suite, args.port)


def gguf_phase(args):
    records = []
    for model in ("qwen", "glm"):
        source = ROOT / f"runs/oneshot/{model}-1-options/manifest.json"
        config = measured_config(source, args.requests, args.repeats)
        cases = [c for c in experiments(config) if c["id"] == f"{model}-gguf-mtp3"]
        records = records + benchmark(config, cases, args.out, f"{model}-gguf", "screen", args.port)
    return records


def fp4_local_phase(args):
    """Retry the already downloaded indexed checkpoint with the pinned b12x image."""
    source = json.loads((args.out / "fp4-local-source.json").read_text())
    path = str(artifact_root(STORE, source))
    engines.checkpoint_files(path)
    probe = json.loads((ROOT / "runs/campaign/qwen-fp4-local-vllm-b12x/engine.json").read_text())
    image = probe.get("image")
    if not probe.get("ok") or not isinstance(image, str) or not image.startswith("sha256:"):
        raise ValueError("fp4-local requires a verified pinned b12x image")
    config = measured_config(SOURCE, args.requests, args.repeats)
    model = {**config["models"]["qwen"], "baseline_artifact": "fp4-local",
             "artifacts": {"fp4-local": path}}
    spec = {**copy.deepcopy(engines.ENGINES["vllm-b12x"]), "image": image}
    config = {**config, "models": {"qwen": model}, "engines": {"vllm-b12x": spec},
              "engine_store": str(STORE), "engine_cache": str(STORE / "engine-cache")}
    cases = engines.engine_cases("vllm-b12x", "qwen", "fp4-local", "qwen-fp4-local", 70,
                                 {"baseline": {}, "mtp3": {"mtp": 3}})
    destination = args.out / args.phase
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "engine.json", probe)
    return benchmark(config, cases, args.out, args.phase, "screen", args.port)


def retry_phase(args):
    ctx = {"out": args.out, "store": STORE, "port": args.port}
    if getattr(args, "stop_after", None):
        ctx = {**ctx, "stop_after": args.stop_after}
    if args.phase.startswith("edge-"):
        original = measured_config(SOURCE)["models"]["qwen"]["artifacts"]["original"]
        checkpoints = {} if args.phase == "edge-setup" else {"qwen": original}
        if checkpoints:
            engines.checkpoint_files(original)
        return verify.edgellm_ladder(ctx, checkpoints, name=args.phase)
    inspected = capture(["docker", "image", "inspect", "thorbench-probe:cuda13-sm110", "--format", "{{.Id}}"])
    if inspected.get("returncode") != 0:
        raise RuntimeError("the existing CUDA probe image is missing")
    image = inspected["output"].strip()
    fn = verify.strata_qwen_ladder if args.phase == "strata-qwen" else verify.strata_glm_ladder
    return fn(ctx, image)


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/round2-20261107")
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--stop-after", help="Stop a runtime ladder after this verified step")
    args = parser.parse_args(argv)
    if min(args.requests, args.repeats) < 1 or not 1024 <= args.port <= 65535:
        parser.error("positive requests/repeats and a port in 1024..65535 are required")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    previous_handler = signal.signal(signal.SIGTERM, interrupted)
    try:
        if args.phase == "report":
            return 0
        with MemoryPolicy():
            if args.phase.startswith("qwen-"):
                records = qwen_phase(args)
            elif args.phase == "gguf":
                records = gguf_phase(args)
            elif args.phase == "fp4-local":
                records = fp4_local_phase(args)
            else:
                record = retry_phase(args)
                return 0 if record.get("phase_ok", record["ok"]) else 1
        return 0 if records and all(r["status"] == "ok" and r["summary"]["valid"] for r in records) else 1
    except KeyboardInterrupt:
        return 130
    except (GpuError, ReleaseError, RuntimeError, ValueError, OSError) as exc:
        write_json(args.out / f"error-{args.phase}.json", {"phase": args.phase,
                   "reason": f"{type(exc).__name__}: {exc}"})
        print(f"{args.phase}: {exc}", file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        write_report(args.out)


if __name__ == "__main__":
    raise SystemExit(main())

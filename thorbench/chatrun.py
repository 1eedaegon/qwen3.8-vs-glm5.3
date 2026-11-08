"""Fresh-server Round 3 chat replay, retaining raw evidence and release status.

One repeat means one server restart, all 12 quality fixtures, then two rounds of
the five upstream sgbench categories. Optional thinking-off speed adds another
two rounds on the same server. CLI success means execution completed;
quality_passed is reported separately and never inferred from completion.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import signal
import time

from . import engines, optimize, replay, runner, sgbench
from .config import GIB
from .refine import SOURCE
from .runtime import GpuError, MemoryPolicy, ReleaseError

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCRIPT = ROOT / "runs/round3-20261107/upstream-sgbench/sgbench.sh"
CONTEXT = 4096
SHAPE = {"id": "chat-c1-context4096", "concurrency": 1, "context": CONTEXT,
         "input_tokens": None, "output_tokens": None}
NEW_MODULES = ("replay.py", "sgbench.py", "chatrun.py", "optimize.py")
SGBENCH_ROUNDS = 2
SGBENCH_REQUESTS = SGBENCH_ROUNDS * len(sgbench.CATEGORIES)


def identity(source, script, repeats, thinking_off_speed=False):
    return {"context": CONTEXT, "concurrency": 1, "restarts": repeats,
            "quality_cases": len(replay.QUALITY_CASES), "sgbench_rounds_per_restart": SGBENCH_ROUNDS,
            "thinking_off_speed": thinking_off_speed,
            "expected_requests_per_restart": len(replay.QUALITY_CASES) + SGBENCH_REQUESTS * (1 + thinking_off_speed),
            "reasoning_parser": "qwen3", "source_path": str(Path(source).resolve()),
            "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            "script_path": str(Path(script).resolve()),
            "script_sha256": hashlib.sha256(Path(script).read_bytes()).hexdigest(),
            "module_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                              for name in NEW_MODULES},
            "protocol": "quality: thinking off/fixed seed/natural EOS; sgbench: original body defaults",
            "order": "smoke, quality12, sgbench5categories_x2"
                     + (", sgbench_thinking_off5categories_x2" if thinking_off_speed else "")
                     + "; no additional sgbench warmup"}


async def _speed_suite(url, model, config, script, directory, thinking=None):
    name = "sgbench-thinking-off" if thinking is False else "sgbench"
    options = {"thinking": thinking} if thinking is not None else {}
    result = await sgbench.benchmark(url, model, script, repeats=SGBENCH_ROUNDS,
                    timeout=config["limits"]["request_timeout_s"], **options,
                    on_result=lambda data: runner.write_json(directory / f"{name}-progress.json", data))
    runner.write_json(directory / f"{name}.json", result)
    if result.get("source", {}).get("sha256") != config["chat_replay"]["script_sha256"]:
        raise ValueError("sgbench source hash differs from the prepared manifest")
    return result


def _has_text(value):
    return isinstance(value, str) and bool(value.strip())


def _speed_summary(result):
    rows = result["requests"]
    return {"valid": result["summary"]["valid"] and len(rows) == SGBENCH_REQUESTS,
            "requests": len(rows), "expected_requests": SGBENCH_REQUESTS,
            "answer_present_requests": sum(_has_text(row.get("content")) for row in rows),
            "reasoning_only_requests": sum(_has_text(row.get("reasoning")) and not _has_text(row.get("content"))
                                           for row in rows),
            "length_requests": sum(row.get("finish_reason") == "length" for row in rows)}


async def _measure(url, model, config, script, directory):
    timeout = config["limits"]["request_timeout_s"]
    quality = await replay.replay(url, model, seed=config["benchmark"]["seed"], timeout=timeout,
                                 on_result=lambda data: runner.write_json(directory / "replay-progress.json", data))
    runner.write_json(directory / "replay.json", quality)
    performance = await _speed_suite(url, model, config, script, directory)
    suites = {"sgbench": performance}
    if config["chat_replay"]["thinking_off_speed"]:
        extra = await _speed_suite(url, model, config, script, directory, thinking=False)
        suites = {**suites, "sgbench_thinking_off": extra}
    summaries = {name: _speed_summary(result) for name, result in suites.items()}
    measured = quality["summary"]["requests"] + sum(item["requests"] for item in summaries.values())
    expected = config["chat_replay"]["expected_requests_per_restart"]
    valid = quality["summary"]["valid"] and all(item["valid"] for item in summaries.values()) and measured == expected
    return {"replay": quality, **suites,
            "quality_passed": quality["summary"]["quality_passed"],
            "summary": {"valid": valid, "quality_passed": quality["summary"]["quality_passed"],
                        "concurrency": 1, "context": CONTEXT,
                        "expected_requests": expected, "measured_requests": measured,
                        "performance_suites": summaries,
                        "quality_requests": quality["summary"]["requests"],
                        "sgbench_requests": len(performance["requests"])}}


def _launch(config, case, port, directory, repeat, script):
    spec = config["engines"][case["engine"]]
    path = config["models"][case["model"]]["artifacts"][case["artifact"]]
    reason = engines.preflight(case, path, runner.reusable_memory(config), config["limits"]["reserve_gib"])
    if reason:
        return {"status": "skipped", "reason": reason}
    if hashlib.sha256(Path(script).read_bytes()).hexdigest() != config["chat_replay"]["script_sha256"]:
        raise ValueError("sgbench script changed after manifest preparation")
    fraction = engines.memory_fraction(runner.reusable_memory(config), runner.parse_total_memory())
    cache = spec.get("cache") or Path(config["engine_cache"]) / case["engine"]
    command = engines.command(spec, case, path, port, CONTEXT, 1, fraction, config["engine_store"], cache)
    runner.write_json(directory / "launch.json", {"argv": command, "env_overrides": {},
                      "engine_image": spec["image"], "gpu_memory_fraction": fraction,
                      "chat_context": CONTEXT, "chat_concurrency": 1})
    timeout = config["limits"]["request_timeout_s"]
    return runner.execute(config, case, SHAPE, port, directory, repeat, command, {},
                          measure=lambda url: _measure(url, case["model"], config, script, directory),
                          smoke=lambda url: engines.smoke(url, case["model"], spec.get("tokenizer", path), timeout))


def _save(out, directory, record):
    runner.write_json(directory / "result.json", record)
    runner.write_json(out / "state" / f"{record['key']}.json", record)


def _release(config, out, directory, record, before):
    pending = {**record, "execution_complete": False, "finished_at": time.time()}
    save_error, released = None, None
    try:
        _save(out, directory, pending)
    except BaseException as exc:
        save_error = exc
    limits = config["limits"]
    try:
        try:
            runner.settle_memory(config)
        finally:
            released = runner.ensure_released(before, limits["release_tolerance_gib"] * GIB,
                        limits["release_timeout_s"], measure=lambda: runner.reusable_memory(config),
                        held=runner.driver_held_bytes, settle_s=limits.get("release_settle_s", 0))
    except BaseException as exc:
        try:
            _save(out, directory, {**pending, "release": released,
                                   "release_error": f"{type(exc).__name__}: {exc}"})
        except BaseException as write_error:
            exc.add_note(f"also failed to persist release evidence: {write_error}")
        raise
    complete = {**pending, "release": released, "finished_at": time.time(),
                "execution_complete": save_error is None and record["status"] == "ok"
                                      and record.get("summary", {}).get("valid", False)}
    if save_error is not None:
        complete = {**complete, "persistence_error": f"{type(save_error).__name__}: {save_error}"}
    _save(out, directory, complete)
    if save_error is not None:
        raise save_error
    return complete


def _attempt(config, out, case, port, repeat, script):
    key = f"{case['id']}--{SHAPE['id']}--r{repeat + 1}"
    directory = out / "attempts" / f"{time.time_ns()}-{key}"
    directory.mkdir()
    base = {"key": key, "case": case, "workload": SHAPE, "repeat": repeat + 1,
            "directory": str(directory.resolve()), "started_at": time.time()}
    runner.write_json(directory / "started.json", base)
    before, interruption = 0, None
    try:
        if not runner.gpu_healthy():
            raise GpuError("GPU unavailable before chat launch")
        runner.settle_memory(config)
        before = runner.reusable_memory(config)
        result = _launch(config, case, port, directory, repeat, script)
    except (KeyboardInterrupt, SystemExit, asyncio.CancelledError, GpuError) as exc:
        interruption = exc
        result = {"status": "failed" if isinstance(exc, GpuError) else "interrupted",
                  "reason": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:
        result = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    complete = _release(config, out, directory, {**base, **result}, before)
    if interruption is not None:
        raise interruption
    return complete


def _configuration(source, script, variant, repeats, thinking_off_speed=False):
    sgbench.read_prompts(script)  # Reject an unusable fixture before any server activity.
    config, cases = optimize.configuration(source, [variant], 1)
    case = cases[0]
    case = {**case, "id": case["id"] + "-chat",
            "server_args": list(case.get("server_args", [])) + ["--reasoning-parser", "qwen3"]}
    return {**config, "chat_replay": identity(source, script, repeats, thinking_off_speed)}, case


def run_chat(source, out, variant, *, repeats=1, port=18080, sgbench_script=DEFAULT_SCRIPT, thinking_off_speed=False):
    """Run or resume whole chat attempts; release is checked even on interruption."""
    if type(repeats) is not int or repeats < 1 or type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("positive repeats and port in 1024..65535 are required")
    if type(thinking_off_speed) is not bool:
        raise ValueError("thinking_off_speed must be a boolean")
    out, script = Path(out).resolve(), Path(sgbench_script).resolve()
    config, case = _configuration(source, script, variant, repeats, thinking_off_speed)
    with runner.exclusive_port(port):
        runner.prepare(config, out, "chat", "*", (out / "manifest.json").exists(), [case])
        runner.write_json(out / "chat-identity.json", config["chat_replay"])
        started = time.monotonic()
        with MemoryPolicy():
            for repeat in range(repeats):
                key = f"{case['id']}--{SHAPE['id']}--r{repeat + 1}"
                state = out / "state" / f"{key}.json"
                prior = json.loads(state.read_text()) if state.exists() else {}
                if prior.get("execution_complete") and prior.get("release") is not None:
                    continue
                if time.monotonic() - started >= config["limits"]["max_hours"] * 3600:
                    break
                row = _attempt(config, out, case, port, repeat, script)
                if not row["execution_complete"]:
                    break
    return runner.load_states(out)


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=optimize.VARIANTS, required=True)
    parser.add_argument("--repeats", type=int, default=1, help="fresh server restarts; each runs quality12 then sgbench twice")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--sgbench-script", type=Path, default=DEFAULT_SCRIPT)
    parser.add_argument("--thinking-off-speed", action="store_true",
                        help="append 10 sgbench requests with thinking disabled after the default 22 requests")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        rows = run_chat(args.source, args.out, args.variant, repeats=args.repeats,
                        port=args.port, sgbench_script=args.sgbench_script,
                        thinking_off_speed=args.thinking_off_speed)
        complete = len(rows) == args.repeats and all(r["execution_complete"] for r in rows)
        runner.write_json(args.out / "completion.json", {"execution_complete": complete,
                          "quality_passed": complete and all(r.get("quality_passed", False) for r in rows),
                          "expected_restarts": args.repeats, "recorded_restarts": len(rows)})
        return 0 if complete else 1
    except (KeyboardInterrupt, asyncio.CancelledError):
        runner.write_json(args.out / "error.json", {"error": "interrupted; see attempts for release evidence"})
        return 130
    except (GpuError, ReleaseError, RuntimeError, ValueError, OSError) as exc:
        runner.write_json(args.out / "error.json", {"error": f"{type(exc).__name__}: {exc}"})
        return 2
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())

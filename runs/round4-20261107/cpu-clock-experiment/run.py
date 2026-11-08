"""Bounded CPU-minimum-only screen or chat experiment; no import-time action.

Requires an explicitly approved Docker administration path. This artifact never
widens privileges or changes other clock controls. Its child harness owns the
benchmark port lock; do not hold that lock around this driver.
"""
import argparse
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[3]
CPU_SYSFS = Path("/sys/devices/system/cpu/cpufreq")
HELPER = ROOT / "runtime-analysis/cpu_clock.py"
HELPER_SHA256 = "68889ffbd9996c53b9423ef748be4680eae8f02c2b9300c627c0430cc95c5e55"
IMAGE = "sha256:582de206cd5f6cde5d47f6922285c8784c3ba6c154561a1d57a24db786b00498"
SOURCE = ROOT / "runs/round2-20261107/qwen-screen/manifest.json"
OWNER_LABEL = "thorbench.cpu-clock-owner"
VARIANTS = ("baseline", "cutlass", "cutlass-mtp3", "cutlass-mtp5", "cutlass-full-vocab")
WORKLOADS = ("screen", "chat")


class ExperimentError(RuntimeError):
    pass


def _write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _path(path):
    value = str(Path(path).resolve())
    if any(char in value for char in (",", "\n", "\r")):
        raise ValueError("bind paths cannot contain comma or newline")
    return value


def _policies():
    if CPU_SYSFS.is_symlink():
        raise ExperimentError("CPU root symlink refused")
    names = sorted((p.name for p in CPU_SYSFS.iterdir() if re.fullmatch(r"policy(?:0|[1-9][0-9]*)", p.name)),
                   key=lambda name: int(name[6:]))
    if not names:
        raise ExperimentError("no CPU policies found")
    for name in names:
        policy = CPU_SYSFS / name
        minimum = policy / "scaling_min_freq"
        if policy.is_symlink() or minimum.is_symlink():
            raise ExperimentError("CPU policy or attribute symlink refused")
        if not policy.is_dir() or not minimum.is_file():
            raise ExperimentError("CPU policy minimum is unavailable")
    return names


def _docker(plan, action):
    name = f"thorbench-cpu-clock-{plan['owner']}-{action}"
    command = ["docker", "run", "--rm", "--pull=never", "--name", name,
               "--label", f"{OWNER_LABEL}={plan['owner']}", "--runtime=runc", "--network=none",
               "--cpus=1", "--memory=256m", "--memory-swap=256m", "--pids-limit=32",
               "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=0:0",
               "--group-add", str(plan["state_gid"]), "--env", "NVIDIA_VISIBLE_DEVICES=void", "--entrypoint=python3",
               "--mount", f"type=bind,src={plan['helper_copy']},dst=/tool/cpu_clock.py,readonly",
               "--mount", f"type=bind,src={plan['state']},dst=/state",
               "--mount", f"type=bind,src={_path(CPU_SYSFS)},dst=/cpufreq,readonly"]
    for policy in plan["policies"]:
        source = _path(CPU_SYSFS / policy / "scaling_min_freq")
        command = command + ["--mount", f"type=bind,src={source},dst=/cpufreq/{policy}/scaling_min_freq"]
    return command + [IMAGE, "-I", "-S", "/tool/cpu_clock.py", action]


def _profile(variant, workload, repeats):
    if variant not in VARIANTS or workload not in WORKLOADS:
        raise ValueError("unsupported variant or workload")
    if type(repeats) is not int or not 1 <= repeats <= 3:
        raise ValueError("repeats must be an integer in 1..3")
    chat = workload == "chat"
    return {"variant": variant, "workload": workload, "restarts": repeats,
            "measured_requests_per_restart": 32 if chat else 6,
            "quality_tasks_per_restart": 12 if chat else 0,
            "sgbench_rounds_per_suite": 2 if chat else 0, "thinking_off_speed": chat}


def _benchmark_argv(out, source, port, profile):
    chat = profile["workload"] == "chat"
    module = "thorbench.chatrun" if chat else "thorbench.optimize"
    command = [sys.executable, "-m", module, "--source", str(source), "--out", str(out / "benchmark"),
               "--port", str(port), "--variant" if chat else "--variants", profile["variant"]]
    command = command + (["--thinking-off-speed"] if chat else ["--suite", "screen"])
    return command + ["--repeats", str(profile["restarts"])]


def _prepare(out, source, port, *, variant="baseline", workload="screen", repeats=1):
    profile = _profile(variant, workload, repeats)
    out, source = Path(_path(out)), Path(_path(source))
    if _sha(HELPER) != HELPER_SHA256:
        raise ExperimentError("helper source hash mismatch")
    policies = _policies()
    source_hash = _sha(source)
    out.mkdir(mode=0o700)
    state = out / "state"
    state.mkdir(mode=0o700)
    state.chmod(0o770)
    copied = out / "cpu_clock.py"
    shutil.copyfile(HELPER, copied)
    if _sha(copied) != HELPER_SHA256:
        raise ExperimentError("copied helper hash mismatch")
    command = _benchmark_argv(out, source, port, profile)
    plan = {"schema": 1, "created_at": time.time(), "out": str(out), "state": str(state), "port": port,
            "state_gid": state.stat().st_gid, "state_mode": "0770", "owner": uuid.uuid4().hex[:16],
            "policies": policies, "helper_copy": str(copied), "helper_sha256": HELPER_SHA256,
            "driver_sha256": _sha(__file__), "source": str(source), "source_sha256": source_hash,
            "benchmark_argv": command, "benchmark_profile": profile,
            "completion_ok_meaning": "child exit zero and CPU restore verified; quality is reported separately by the child"}
    plan = {**plan, "helper_argv": {action: _docker(plan, action) for action in ("snapshot", "apply", "restore")}}
    _write_json(out / "manifest.json", plan)
    return plan


def _terminate(proc, grace):
    for signum, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signum)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue
    raise ExperimentError("child process did not terminate")


def _process(argv, out, name, *, timeout, grace=5):
    out = Path(out)
    started, proc, error, interrupted_error = time.monotonic(), None, None, None
    with (out / f"{name}.stdout.log").open("wb") as stdout, (out / f"{name}.stderr.log").open("wb") as stderr:
        try:
            proc = subprocess.Popen(argv, cwd=ROOT, stdout=stdout, stderr=stderr, start_new_session=True)
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            error = "timeout"
            _terminate(proc, grace)
        except BaseException as exc:
            interrupted_error, error = exc, f"{type(exc).__name__}: {exc}"
            if proc is not None:
                _terminate(proc, grace)
    result = {"argv": argv, "returncode": proc.returncode if proc else None, "error": error,
              "elapsed_s": time.monotonic() - started}
    try:
        _write_json(out / f"{name}.process.json", result)
    except OSError as exc:
        if interrupted_error is None:
            raise
        interrupted_error.add_note(f"process evidence save failed: {exc}")
    if interrupted_error is not None:
        raise interrupted_error
    return result


def _text(plan, name, stream="stdout"):
    return (Path(plan["out"]) / f"{name}.{stream}.log").read_text(errors="replace")


def _cleanup_helper(plan, action):
    name = f"thorbench-cpu-clock-{plan['owner']}-{action}"
    prefix = f"{action}-cleanup-inspect"
    result = _process(["docker", "inspect", "--format", "{{json .Config.Labels}}", name], plan["out"], prefix, timeout=10)
    if result["returncode"] != 0:
        pattern = rf"(?:error(?: response from daemon)?:\s*)?no such (?:object|container):\s*{re.escape(name)}"
        absent = re.fullmatch(pattern, _text(plan, prefix, "stderr").strip(), flags=re.IGNORECASE) is not None
        if absent and result["error"] is None:
            return
        raise ExperimentError(f"could not verify helper cleanup: {name}")
    labels = json.loads(_text(plan, prefix))
    if not isinstance(labels, dict) or labels.get(OWNER_LABEL) != plan["owner"]:
        raise ExperimentError(f"refusing to remove unowned helper: {name}")
    removed = _process(["docker", "rm", "-f", name], plan["out"], f"{action}-cleanup-remove", timeout=15)
    if removed["returncode"] != 0 or removed["error"]:
        raise ExperimentError(f"helper cleanup failed: {name}")


def _helper(action, plan):
    if _sha(plan["helper_copy"]) != HELPER_SHA256:
        raise ExperimentError("helper copy hash mismatch")
    error, result = None, None
    try:
        result = _process(plan["helper_argv"][action], plan["out"], action, timeout=45)
    except BaseException as exc:
        error = exc
    try:
        _cleanup_helper(plan, action)
    except Exception as exc:
        if error is None:
            error = exc
        else:
            error.add_note(f"helper cleanup also failed: {exc}")
    if error is not None:
        raise error
    response = json.loads(_text(plan, action))
    expected = {"snapshot": "snapshot", "apply": "applied", "restore": "restored"}[action]
    if (result["returncode"] != 0 or result["error"] or not isinstance(response, dict)
            or response.get("ok") is not True or response.get("phase") != expected):
        raise ExperimentError(f"{action} did not pass helper validation: {response}")
    return response


def _preflight(plan):
    for name, label in (("managed", "thorbench.managed=true"), ("clock", OWNER_LABEL)):
        prefix = f"preflight-{name}"
        result = _process(["docker", "ps", "-aq", "--filter", f"label={label}"], plan["out"], prefix, timeout=15)
        if result["returncode"] != 0 or result["error"] or _text(plan, prefix).strip():
            raise ExperimentError(f"preflight requires no existing {name} containers")
    with socket.socket() as connection:
        connection.settimeout(1)
        if connection.connect_ex(("127.0.0.1", plan["port"])) != errno.ECONNREFUSED:
            raise ExperimentError("benchmark port is occupied or cannot be verified free")


def _benchmark(plan, timeout):
    if _sha(plan["source"]) != plan["source_sha256"]:
        raise ExperimentError("benchmark source changed after preparation")
    return _process(plan["benchmark_argv"], plan["out"], "benchmark", timeout=timeout, grace=660)


def run_experiment(out, source=SOURCE, port=18080, *, timeout=2400, variant="baseline", workload="screen", repeats=1):
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("port must be in 1024..65535")
    plan = _prepare(out, source, port, variant=variant, workload=workload, repeats=repeats)
    saved, applied, bench, restored = None, None, None, None
    error, restore_error, interruption = None, None, None
    try:
        _preflight(plan)
        saved = _helper("snapshot", plan)
        applied = _helper("apply", plan)
        bench = _benchmark(plan, timeout)
    except (KeyboardInterrupt, SystemExit) as exc:
        interruption, error = exc, type(exc).__name__
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if saved is not None:
            try:
                restored = _helper("restore", plan)
            except BaseException as exc:
                restore_error = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    interruption = interruption or exc
        success = bool(saved and applied and bench and bench["returncode"] == 0 and not bench["error"]
                       and restored and restored.get("ok") and error is None and restore_error is None)
        result = {"ok": success, "snapshot": saved, "apply": applied, "benchmark": bench,
                  "restore": restored, "error": error, "restore_error": restore_error,
                  "interrupted": interruption is not None, "finished_at": time.time()}
        _write_json(Path(plan["out"]) / "completion.json", result)
    if interruption is not None:
        raise interruption
    return result


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--timeout", type=float, default=2400)
    parser.add_argument("--variant", choices=VARIANTS, default="baseline")
    parser.add_argument("--workload", choices=WORKLOADS, default="screen")
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=1,
                        help="fresh server restarts; chat runs quality12 plus two rounds of each sgbench policy")
    args = parser.parse_args(argv)
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        result = run_experiment(args.out, args.source, args.port, timeout=args.timeout,
                                variant=args.variant, workload=args.workload, repeats=args.repeats)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["ok"] else 1
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, ExperimentError) as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())

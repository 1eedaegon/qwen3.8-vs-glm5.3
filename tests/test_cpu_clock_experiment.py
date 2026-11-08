import importlib.util
import json
from pathlib import Path
import signal
import sys

import pytest


SPEC = importlib.util.spec_from_file_location("cpu_clock_experiment", Path(__file__).parents[1] /
    "runs/round3-20261107/cpu-clock-experiment/run.py")
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)
REAL_HELPER = driver._helper
REAL_PREFLIGHT = driver._preflight
REAL_BENCHMARK = driver._benchmark


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    root = tmp_path / "cpufreq"
    root.mkdir()
    for name in ("policy0", "policy2"):
        policy = root / name
        policy.mkdir()
        (policy / "scaling_min_freq").write_text("972000")
    source = tmp_path / "source.json"
    source.write_text('{"config": {}}')
    monkeypatch.setattr(driver, "CPU_SYSFS", root)
    events = []
    monkeypatch.setattr(driver, "_preflight", lambda plan: events.append("preflight"))
    def helper(action, plan):
        events.append(action)
        return {"ok": True, "phase": {"snapshot": "snapshot", "apply": "applied", "restore": "restored"}[action]}
    monkeypatch.setattr(driver, "_helper", helper)
    monkeypatch.setattr(driver, "_benchmark", lambda plan, timeout: events.append("benchmark") or
                        {"returncode": 0, "error": None})
    return tmp_path / "out", source, events


def invoke(fixture, **kwargs):
    return driver.run_experiment(fixture[0], fixture[1], 18080, **kwargs)


def test_default_one_screen_is_bracketed_by_snapshot_apply_restore(isolated):
    result = invoke(isolated)
    assert isolated[2] == ["preflight", "snapshot", "apply", "benchmark", "restore"]
    assert result["ok"] and result["restore"]["ok"]
    plan = json.loads((isolated[0] / "manifest.json").read_text())
    assert plan["benchmark_argv"][-6:] == ["--variants", "baseline", "--suite", "screen", "--repeats", "1"]
    assert plan["helper_sha256"] == driver.HELPER_SHA256
    assert (isolated[0] / "state").stat().st_mode & 0o777 == 0o770
    assert json.loads((isolated[0] / "completion.json").read_text())["ok"]


def test_docker_argv_has_only_explicit_mounts_and_no_gpu_privileges(isolated):
    invoke(isolated)
    plan = json.loads((isolated[0] / "manifest.json").read_text())
    argv = plan["helper_argv"]["apply"]
    for option in ("--runtime=runc", "--network=none", "--cpus=1", "--memory=256m", "--memory-swap=256m",
                   "--cap-drop=ALL", "--read-only", "--security-opt=no-new-privileges", "--pull=never"):
        assert option in argv
    assert not any(x in argv for x in ("--privileged", "--gpus", "--device", "--cap-add", "--pid=host", "--network=host"))
    mounts = [argv[i + 1] for i, x in enumerate(argv) if x == "--mount"]
    assert len(mounts) == 5
    assert any("dst=/cpufreq,readonly" in x for x in mounts)
    writable = [x for x in mounts if not x.endswith(",readonly")]
    assert len(writable) == 3 and all("/scaling_min_freq" in x or "dst=/state" in x for x in writable)
    assert argv[-5:] == [driver.IMAGE, "-I", "-S", "/tool/cpu_clock.py", "apply"]
    assert argv[argv.index("--env") + 1] == "NVIDIA_VISIBLE_DEVICES=void"


@pytest.mark.parametrize("stage", ["apply", "benchmark"])
def test_failure_after_snapshot_always_restores(isolated, monkeypatch, stage):
    if stage == "apply":
        original = driver._helper
        def fail(action, plan):
            if action == "apply":
                isolated[2].append(action)
                raise driver.ExperimentError("apply failed")
            return original(action, plan)
        monkeypatch.setattr(driver, "_helper", fail)
    else:
        monkeypatch.setattr(driver, "_benchmark", lambda *args: {"returncode": 1, "error": None})
    result = invoke(isolated)
    assert not result["ok"] and isolated[2][-1] == "restore"
    if stage == "apply":
        assert "benchmark" not in isolated[2]


def test_snapshot_failure_does_not_apply_or_run_benchmark(isolated, monkeypatch):
    monkeypatch.setattr(driver, "_helper", lambda *args: (_ for _ in ()).throw(driver.ExperimentError("snapshot failed")))
    result = invoke(isolated)
    assert not result["ok"] and result["restore"] is None
    assert "benchmark" not in isolated[2]


@pytest.mark.parametrize("workload", ["screen", "chat"])
def test_benchmark_interrupt_restores_then_propagates(isolated, monkeypatch, workload):
    monkeypatch.setattr(driver, "_benchmark", lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        invoke(isolated, workload=workload)
    assert isolated[2][-1] == "restore"
    record = json.loads((isolated[0] / "completion.json").read_text())
    assert not record["ok"] and record["interrupted"] and record["restore"]["ok"]


def test_restore_failure_is_never_success(isolated, monkeypatch):
    original = driver._helper
    def fail(action, plan):
        if action == "restore":
            raise driver.ExperimentError("restore mismatch")
        return original(action, plan)
    monkeypatch.setattr(driver, "_helper", fail)
    result = invoke(isolated)
    assert not result["ok"] and "restore mismatch" in result["restore_error"]


def test_existing_output_directory_cannot_be_reused(isolated):
    invoke(isolated)
    events = list(isolated[2])
    with pytest.raises(FileExistsError):
        invoke(isolated)
    assert isolated[2] == events


def test_helper_source_hash_mismatch_prevents_any_container_or_benchmark(isolated, monkeypatch):
    monkeypatch.setattr(driver, "HELPER_SHA256", "bad")
    with pytest.raises(driver.ExperimentError, match="hash"):
        invoke(isolated)
    assert not isolated[2]


def test_host_policy_symlink_is_refused(isolated):
    root = driver.CPU_SYSFS
    minimum = root / "policy0" / "scaling_min_freq"
    minimum.unlink()
    minimum.symlink_to(root / "policy2" / "scaling_min_freq")
    with pytest.raises(driver.ExperimentError, match="symlink"):
        invoke(isolated)
    assert not isolated[2]


def test_command_captures_stdout_stderr_and_nonzero_without_shell(tmp_path):
    argv = [sys.executable, "-c", "import sys; print('raw'); print('diagnostic',file=sys.stderr); sys.exit(3)"]
    result = driver._process(argv, tmp_path, "child", timeout=2, grace=0.1)
    assert result["returncode"] == 3
    assert (tmp_path / "child.stdout.log").read_text().strip() == "raw"
    assert (tmp_path / "child.stderr.log").read_text().strip() == "diagnostic"
    assert json.loads((tmp_path / "child.process.json").read_text())["argv"] == argv


def test_command_timeout_stops_cpu_only_child_and_retains_evidence(tmp_path):
    result = driver._process([sys.executable, "-c", "import time; time.sleep(30)"],
                             tmp_path, "timeout", timeout=0.05, grace=0.1)
    assert result["error"] == "timeout" and result["returncode"] is not None
    assert (tmp_path / "timeout.process.json").exists()


def test_cli_term_is_interruption_and_restores_previous_handler(isolated, monkeypatch):
    monkeypatch.setattr(driver, "run_experiment", lambda *a, **kw: driver.interrupted(signal.SIGTERM, None))
    previous = signal.getsignal(signal.SIGTERM)
    assert driver.main(["--out", str(isolated[0]), "--source", str(isolated[1])]) == 130
    assert signal.getsignal(signal.SIGTERM) == previous


@pytest.mark.parametrize("timeout", [0, -1, float("nan")])
def test_invalid_timeout_fails_before_preparation(isolated, timeout):
    with pytest.raises(ValueError):
        invoke(isolated, timeout=timeout)
    assert not isolated[0].exists() and not isolated[2]


@pytest.mark.parametrize("problem", ["malformed-output", "cleanup-failed"])
def test_apply_success_with_bad_evidence_still_restores(isolated, monkeypatch, problem):
    monkeypatch.setattr(driver, "_helper", REAL_HELPER)
    def process(argv, out, name, **kwargs):
        isolated[2].append(name)
        response = {"ok": True, "phase": {"snapshot": "snapshot", "apply": "applied", "restore": "restored"}[name]}
        text = "malformed" if name == "apply" and problem == "malformed-output" else json.dumps(response)
        (Path(out) / f"{name}.stdout.log").write_text(text)
        return {"returncode": 0, "error": None}
    def cleanup(plan, action):
        if action == "apply" and problem == "cleanup-failed":
            raise driver.ExperimentError("owned helper cleanup failed")
    monkeypatch.setattr(driver, "_process", process)
    monkeypatch.setattr(driver, "_cleanup_helper", cleanup)
    result = invoke(isolated)
    assert not result["ok"] and result["restore"]["ok"]
    assert isolated[2][-2:] == ["apply", "restore"] and "benchmark" not in isolated[2]


def test_benchmark_timeout_finishes_child_cleanup_before_restore(isolated, monkeypatch):
    def benchmark(plan, timeout):
        result = driver._process([sys.executable, "-c", "import time; time.sleep(30)"],
                                 plan["out"], "benchmark", timeout=0.05, grace=0.1)
        assert result["returncode"] is not None
        isolated[2].append("child-cleaned")
        return result
    monkeypatch.setattr(driver, "_benchmark", benchmark)
    result = invoke(isolated)
    assert not result["ok"] and result["benchmark"]["error"] == "timeout"
    assert isolated[2][-2:] == ["child-cleaned", "restore"]


def test_interrupt_during_restore_is_recorded_and_propagated(isolated, monkeypatch):
    original = driver._helper
    def interrupted(action, plan):
        if action == "restore":
            raise KeyboardInterrupt
        return original(action, plan)
    monkeypatch.setattr(driver, "_helper", interrupted)
    with pytest.raises(KeyboardInterrupt):
        invoke(isolated)
    record = json.loads((isolated[0] / "completion.json").read_text())
    assert not record["ok"] and record["interrupted"] and "KeyboardInterrupt" in record["restore_error"]


@pytest.mark.parametrize("foreign", [False, True])
def test_cleanup_only_removes_owned_container(isolated, monkeypatch, foreign):
    plan = driver._prepare(isolated[0], isolated[1], 18080)
    calls = []
    def process(argv, out, name, **kwargs):
        calls.append(argv)
        labels = {driver.OWNER_LABEL: "someone-else" if foreign else plan["owner"]}
        (Path(out) / f"{name}.stdout.log").write_text(json.dumps(labels))
        return {"returncode": 0, "error": None}
    monkeypatch.setattr(driver, "_process", process)
    if foreign:
        with pytest.raises(driver.ExperimentError, match="unowned"):
            driver._cleanup_helper(plan, "apply")
        assert len(calls) == 1
    else:
        driver._cleanup_helper(plan, "apply")
        assert calls[-1][:3] == ["docker", "rm", "-f"]
        assert calls[-1][-1] == f"thorbench-cpu-clock-{plan['owner']}-apply"


@pytest.mark.parametrize("prefix", ["Error: No such object:", "error: no such object:",
                                  "Error response from daemon: No such container:"])
def test_cleanup_accepts_already_removed_owned_name(isolated, monkeypatch, prefix):
    plan = driver._prepare(isolated[0], isolated[1], 18080)
    def process(argv, out, name, **kwargs):
        owned = f"thorbench-cpu-clock-{plan['owner']}-apply"
        (Path(out) / f"{name}.stderr.log").write_text(f"{prefix} {owned}")
        return {"returncode": 1, "error": None}
    monkeypatch.setattr(driver, "_process", process)
    driver._cleanup_helper(plan, "apply")


def test_actual_lowercase_docker_missing_snapshot_is_successful_cleanup(isolated, monkeypatch):
    plan = {**driver._prepare(isolated[0], isolated[1], 18080), "owner": "4a75b985b0e247b3"}
    def process(argv, out, name, **kwargs):
        (Path(out) / f"{name}.stderr.log").write_text(
            "error: no such object: thorbench-cpu-clock-4a75b985b0e247b3-snapshot\n")
        return {"returncode": 1, "error": None}
    monkeypatch.setattr(driver, "_process", process)
    driver._cleanup_helper(plan, "snapshot")


def test_missing_other_container_does_not_prove_owned_helper_is_gone(isolated, monkeypatch):
    plan = driver._prepare(isolated[0], isolated[1], 18080)
    def process(argv, out, name, **kwargs):
        (Path(out) / f"{name}.stderr.log").write_text("Error: No such object: another-container")
        return {"returncode": 1, "error": None}
    monkeypatch.setattr(driver, "_process", process)
    with pytest.raises(driver.ExperimentError, match="could not verify"):
        driver._cleanup_helper(plan, "apply")


def test_helper_copy_change_is_detected_before_container_start(isolated, monkeypatch):
    plan = driver._prepare(isolated[0], isolated[1], 18080)
    Path(plan["helper_copy"]).write_text("modified helper")
    calls = []
    monkeypatch.setattr(driver, "_process", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(driver.ExperimentError, match="hash"):
        REAL_HELPER("apply", plan)
    assert not calls


@pytest.mark.parametrize("problem", [None, "managed", "port"])
def test_preflight_refuses_existing_containers_or_busy_port(isolated, monkeypatch, problem):
    plan = driver._prepare(isolated[0], isolated[1], 18080)
    def process(argv, out, name, **kwargs):
        text = "existing-container" if problem == "managed" else ""
        (Path(out) / f"{name}.stdout.log").write_text(text)
        return {"returncode": 0, "error": None}
    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def settimeout(self, timeout):
            pass
        def connect_ex(self, address):
            return 0 if problem == "port" else driver.errno.ECONNREFUSED
    monkeypatch.setattr(driver, "_process", process)
    monkeypatch.setattr(driver.socket, "socket", Connection)
    if problem:
        with pytest.raises(driver.ExperimentError):
            REAL_PREFLIGHT(plan)
    else:
        REAL_PREFLIGHT(plan)


def test_benchmark_uses_existing_cli_and_rejects_changed_source(isolated, monkeypatch):
    plan = driver._prepare(isolated[0], isolated[1], 18080)
    calls = []
    def process(argv, out, name, **kwargs):
        calls.append((argv, kwargs))
        return {"returncode": 0, "error": None}
    monkeypatch.setattr(driver, "_process", process)
    assert REAL_BENCHMARK(plan, 123)["returncode"] == 0
    assert calls[0][0] == plan["benchmark_argv"] and calls[0][1] == {"timeout": 123, "grace": 660}
    isolated[1].write_text("changed source")
    with pytest.raises(driver.ExperimentError, match="source changed"):
        REAL_BENCHMARK(plan, 123)
    assert len(calls) == 1


def test_process_interrupt_records_evidence_after_child_termination(tmp_path, monkeypatch):
    signals = []
    class Child:
        pid, returncode, waits = 999999, None, 0
        def wait(self, timeout):
            self.waits += 1
            if self.waits == 1:
                raise KeyboardInterrupt
            self.returncode = -2
            return self.returncode
        def poll(self):
            return self.returncode
    monkeypatch.setattr(driver.subprocess, "Popen", lambda *a, **kw: Child())
    monkeypatch.setattr(driver.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    with pytest.raises(KeyboardInterrupt):
        driver._process(["mock-child"], tmp_path, "interrupt", timeout=2, grace=0.1)
    assert signals == [(999999, signal.SIGINT)]
    record = json.loads((tmp_path / "interrupt.process.json").read_text())
    assert record["returncode"] == -2 and "KeyboardInterrupt" in record["error"]


@pytest.mark.parametrize("result,expected", [({"ok": True}, 0), ({"ok": False}, 1)])
def test_cli_completion_exit_codes(isolated, monkeypatch, result, expected):
    monkeypatch.setattr(driver, "run_experiment", lambda *a, **kw: result)
    assert driver.main(["--out", str(isolated[0])]) == expected


@pytest.mark.parametrize("variant", ["baseline", "cutlass", "cutlass-mtp5"])
@pytest.mark.parametrize("workload", ["screen", "chat"])
def test_selected_profile_uses_existing_cli_and_records_restart_contract(isolated, variant, workload):
    result = invoke(isolated, variant=variant, workload=workload, repeats=3)
    plan = json.loads((isolated[0] / "manifest.json").read_text())
    argv = plan["benchmark_argv"]
    assert argv[:3] == [sys.executable, "-m", f"thorbench.{'chatrun' if workload == 'chat' else 'optimize'}"]
    assert argv[argv.index("--repeats") + 1] == "3"
    selector = "--variant" if workload == "chat" else "--variants"
    assert argv[argv.index(selector) + 1] == variant
    assert ("--thinking-off-speed" in argv) == (workload == "chat")
    assert ("--suite" in argv) == (workload == "screen")
    profile = plan["benchmark_profile"]
    assert profile == {"variant": variant, "workload": workload, "restarts": 3,
                       "measured_requests_per_restart": 32 if workload == "chat" else 6,
                       "quality_tasks_per_restart": 12 if workload == "chat" else 0,
                       "sgbench_rounds_per_suite": 2 if workload == "chat" else 0,
                       "thinking_off_speed": workload == "chat"}
    assert "quality" in plan["completion_ok_meaning"]
    assert result["ok"] and isolated[2][-1] == "restore"


@pytest.mark.parametrize("options", [
    {"variant": "unknown"}, {"variant": ["baseline"]}, {"workload": "full"},
    {"repeats": 0}, {"repeats": 4}, {"repeats": True}, {"repeats": 1.0},
])
def test_invalid_profile_is_rejected_before_any_preparation(isolated, options):
    with pytest.raises(ValueError):
        invoke(isolated, **options)
    assert not isolated[0].exists() and not isolated[2]


def test_cli_forwards_explicit_profile_and_preserves_defaults(isolated, monkeypatch):
    calls = []
    monkeypatch.setattr(driver, "run_experiment", lambda *a, **kw: calls.append(kw) or {"ok": True})
    assert driver.main(["--out", str(isolated[0])]) == 0
    assert calls[-1] == {"timeout": 2400, "variant": "baseline", "workload": "screen", "repeats": 1}
    assert driver.main(["--out", str(isolated[0]), "--variant", "cutlass-mtp5", "--workload", "chat",
                        "--repeats", "2"]) == 0
    assert calls[-1] == {"timeout": 2400, "variant": "cutlass-mtp5", "workload": "chat", "repeats": 2}


@pytest.mark.parametrize("option,value", [("--variant", "unknown"), ("--workload", "full"), ("--repeats", "4")])
def test_cli_rejects_unsupported_profile_before_execution(isolated, monkeypatch, option, value):
    calls = []
    monkeypatch.setattr(driver, "run_experiment", lambda *a, **kw: calls.append(kw))
    with pytest.raises(SystemExit) as raised:
        driver.main(["--out", str(isolated[0]), option, value])
    assert raised.value.code == 2 and not calls


def test_chat_nonzero_still_uses_existing_restore_path(isolated, monkeypatch):
    monkeypatch.setattr(driver, "_benchmark", lambda *args: {"returncode": 1, "error": None})
    result = invoke(isolated, workload="chat", variant="cutlass", repeats=2)
    assert not result["ok"] and result["restore"]["ok"]
    assert isolated[2][-1] == "restore"

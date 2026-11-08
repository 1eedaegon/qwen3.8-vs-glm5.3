import sys
from pathlib import Path

import pytest

import thorbench.runtime as runtime
from thorbench.config import base_config
from thorbench.report import report
from thorbench.runner import capability_check, run

FAKE = str(Path(__file__).with_name("fake_server.py"))


def local_config(tmp_path, mode=None):
    weights = tmp_path / "mock.gguf"
    weights.write_bytes(b"GGUF")
    command = [sys.executable, FAKE] + (["--mode", mode] if mode else [])
    config = base_config()
    return {**config,
        "models": {"qwen": {"name": "TEST FIXTURE ONLY", "baseline_artifact": "iq3",
                            "artifacts": {"iq3": str(weights)}}},
        "runtimes": {"llama": {"command": command}},
        "benchmark": {**config["benchmark"], "warmups": 1, "requests_per_slot": 1},
        "limits": {**config["limits"], "cooldown_s": 0, "stop_timeout_s": 1, "release_timeout_s": 5,
                   "release_settle_s": 0}}


def test_three_restarts_release_checked_report_and_resume(tmp_path):
    config = local_config(tmp_path)
    dest = tmp_path / "runs"
    results = run(config, dest, select=["qwen-gguf-baseline"], port=19873)
    assert len(results) == 3 and all(r["status"] == "ok" for r in results)
    assert all("release" in r and r["concurrent_download"] is False for r in results)
    run(config, dest, select=["qwen-gguf-baseline"], port=19873, resume=True)
    assert len(list((dest / "attempts").iterdir())) == 3
    report(dest)
    assert "qwen-gguf-baseline" in (dest / "report.md").read_text()
    assert "concurrent_download" in (dest / "summary.csv").read_text()
    changed = {**config, "benchmark": {**config["benchmark"], "seed": 42}}
    with pytest.raises(ValueError, match="fingerprint"):
        run(changed, dest, select=["qwen-gguf-baseline"], port=19873, resume=True)


@pytest.mark.parametrize("fixed_seed", [False, True])
def test_fixed_seed_controls_measurement_input_across_restarts(tmp_path, monkeypatch, fixed_seed):
    import thorbench.runner as runner
    original, observed = runner.measure_workload, []

    async def measure(url, shape, warmups, count, timeout, seed, source):
        observed.append(seed)
        return await original(url, shape, warmups, count, timeout, seed, source)

    monkeypatch.setattr(runner, "measure_workload", measure)
    config = local_config(tmp_path)
    config = {**config, "benchmark": {**config["benchmark"], "fixed_seed": fixed_seed}}
    results = run(config, tmp_path / "fixed", select="qwen-gguf-baseline", port=19894)
    assert all(r["status"] == "ok" for r in results)
    seed = config["benchmark"]["seed"]
    assert observed == ([seed] * 3 if fixed_seed else [seed, seed + 1, seed + 2])


def test_resume_rejects_changed_explicit_case_settings(tmp_path, monkeypatch):
    import thorbench.runner as runner
    from thorbench.matrix import experiments
    monkeypatch.setattr(runner, "run_jobs", lambda *args: [])
    config = local_config(tmp_path)
    case = next(c for c in experiments(config) if c["id"] == "qwen-gguf-baseline")
    dest = tmp_path / "case-identity"
    run(config, dest, cases=[case], port=19895)
    run(config, dest, cases=[case], port=19895, resume=True)
    changed = {**case, "server_args": ["--timeout", "1200"]}
    with pytest.raises(ValueError, match="fingerprint"):
        run(config, dest, cases=[changed], port=19895, resume=True)


@pytest.mark.parametrize("module", ["engines.py", "runner.py", "config.py"])
def test_resume_rejects_changed_measurement_modules(tmp_path, monkeypatch, module):
    import thorbench.runner as runner
    config, dest = local_config(tmp_path), tmp_path / "source-identity"
    runner.prepare(config, dest, "screen", "*", False)
    original = Path.read_bytes

    def changed(path):
        content = original(path)
        return content + b"\n# changed\n" if path == Path(runner.__file__).parent / module else content

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(ValueError, match="fingerprint"):
        runner.prepare(config, dest, "screen", "*", True)


def test_background_download_overlap_is_flagged(tmp_path):
    states = iter([(True, 1), (False, 2)] * 3)
    results = run(local_config(tmp_path), tmp_path / "overlap", select="qwen-gguf-baseline",
                  port=19876, activity=lambda: next(states))
    assert all(r["concurrent_download"] for r in results)


def test_unreleased_memory_stops_the_run_but_keeps_the_measurement(tmp_path, monkeypatch):
    readings = iter([100 * 2**30] * 2 + [1 * 2**30] * 1000)  # before, preflight, then leak
    monkeypatch.setattr("thorbench.runner.reusable_memory", lambda config: next(readings))
    config = local_config(tmp_path)
    config["limits"]["release_timeout_s"] = 0
    with pytest.raises(runtime.ReleaseError, match="not released"):
        run(config, tmp_path / "leak", select=["qwen-gguf-baseline"], port=19877)
    saved = list((tmp_path / "leak" / "state").iterdir())
    assert len(saved) == 1 and '"status": "ok"' in saved[0].read_text()


def test_driver_cached_gpu_pages_count_as_reusable(tmp_path, monkeypatch):
    gib = 2**30
    def meminfo(available, free, anon=0):
        kib = lambda b: b // 1024
        return (f"MemTotal: {kib(100 * gib)} kB\nMemFree: {kib(free)} kB\n"
                f"MemAvailable: {kib(available)} kB\nCached: {kib(50 * gib)} kB\n"
                f"AnonPages: {kib(anon)} kB\n")
    state = {"text": meminfo(80 * gib, 30 * gib)}  # idle: 20 GiB unaccounted
    marker = tmp_path / "pool_size"
    marker.write_text("1")
    monkeypatch.setattr(runtime, "NVMAP_POOL_PAGES", str(marker))
    monkeypatch.setattr(runtime, "read_text", lambda path: state["text"])
    idle = runtime.unaccounted_bytes(runtime.parse_meminfo(state["text"]))
    assert idle == 20 * gib and runtime.effective_available(idle) == 80 * gib
    state["text"] = meminfo(54 * gib, 4 * gib)  # server exited, driver kept 26 GiB
    assert runtime.effective_available(idle) == 80 * gib
    assert runtime.effective_available(None) == 54 * gib
    state["text"] = meminfo(54 * gib, 4 * gib - 0, anon=26 * gib)  # leaked process: not credited
    assert runtime.effective_available(idle) == 54 * gib
    marker.unlink()  # non-Jetson host: never credit anything
    state["text"] = meminfo(54 * gib, 4 * gib)
    assert runtime.effective_available(idle) == 54 * gib


def test_skip_is_not_final_and_is_retried_when_the_download_lands(tmp_path):
    config = local_config(tmp_path)
    late = tmp_path / "late.gguf"
    config["models"]["qwen"]["artifacts"]["iq3"] = str(late)
    dest = tmp_path / "skip"
    results = run(config, dest, select=["qwen-gguf-baseline"], port=19874)
    assert {r["status"] for r in results} == {"skipped"}
    assert all(r["release"]["baseline_bytes"] == 0 for r in results)  # container check only
    late.write_bytes(b"GGUF")  # e.g. a background download finished after the first run
    results = run(config, dest, select=["qwen-gguf-baseline"], port=19874, resume=True)
    assert {r["status"] for r in results} == {"ok"}


def test_transient_memory_dip_is_rechecked_before_skipping(tmp_path, monkeypatch):
    readings = iter([2**40, 0, 0] + [2**40] * 100)
    monkeypatch.setattr("thorbench.runner.reusable_memory", lambda config: next(readings))
    monkeypatch.setattr("thorbench.runner.MEMORY_RECHECK_S", 0)
    config = local_config(tmp_path)
    config["limits"]["max_runs"] = 1
    results = run(config, tmp_path / "dip", select=["qwen-gguf-baseline"], port=19881)
    assert [r["status"] for r in results] == ["ok"]


def test_failed_stream_is_recorded_and_retryable(tmp_path):
    config = local_config(tmp_path, mode="truncated")
    config["limits"]["max_runs"] = 1
    dest = tmp_path / "failure"
    result = run(config, dest, select=["qwen-gguf-baseline"], port=19875)
    assert result[0]["status"] == "failed" and "incomplete" in result[0]["reason"]
    run(config, dest, select=["qwen-gguf-baseline"], port=19875, resume=True, retry_failed=True)
    assert len(list((dest / "attempts").iterdir())) == 2


def test_capability_missing_flag_and_bad_port(tmp_path):
    assert capability_check(["server", "--foo", "on"], "--bar") == ["--foo"]
    assert capability_check(["server", "--no-foo"], "--foo, --no-foo") == []
    with pytest.raises(ValueError, match="port"):
        run(local_config(tmp_path), tmp_path / "x", port=0)
    with pytest.raises(ValueError, match="no experiment"):
        run(local_config(tmp_path), tmp_path / "y", select=["nope"], port=19879)


def test_release_force_removes_only_owned_leftovers(monkeypatch):
    listings = iter([["abc123"], []])
    calls = []
    monkeypatch.setattr(runtime, "managed_containers", lambda: next(listings))
    monkeypatch.setattr(runtime, "capture", lambda cmd, timeout=10: calls.append(cmd) or {"returncode": 0})
    monkeypatch.setattr(runtime, "available_memory", lambda: 50)
    result = runtime.ensure_released(50, 0, timeout_s=5, poll_s=0)
    assert result["forced_container_removal"] == ["abc123"]
    assert calls == [["docker", "rm", "-f", "abc123"]]


def test_transient_docker_listing_error_keeps_polling(monkeypatch):
    calls = iter([runtime.ReleaseError("daemon busy"), []])
    def listing():
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value
    monkeypatch.setattr(runtime, "managed_containers", listing)
    monkeypatch.setattr(runtime, "available_memory", lambda: 50)
    assert runtime.ensure_released(50, 0, timeout_s=5, poll_s=0)["forced_container_removal"] == []


def test_startup_clears_orphans_from_a_killed_run(monkeypatch):
    listings = iter([["orphan1"], []])
    removed = []
    monkeypatch.setattr(runtime, "managed_containers", lambda: next(listings))
    monkeypatch.setattr(runtime, "capture", lambda cmd, timeout=10: removed.append(cmd) or {"returncode": 0})
    memory = iter([10, 30, 30, 30])
    monkeypatch.setattr(runtime, "available_memory", lambda: next(memory))
    assert runtime.clear_orphans(timeout_s=5, settle_bytes=1, poll_s=0) == ["orphan1"]
    assert removed == [["docker", "rm", "-f", "orphan1"]]


def test_transient_connection_drop_is_retried_on_a_fresh_server(tmp_path, monkeypatch):
    import thorbench.runner as runner
    real, calls = runner.attempt, []
    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return {"status": "failed", "reason": "RemoteProtocolError: Server disconnected"}
        return real(*args, **kwargs)
    monkeypatch.setattr(runner, "attempt", flaky)
    config = local_config(tmp_path)
    config["benchmark"]["repeats"] = 1
    results = run(config, tmp_path / "flaky", select=["qwen-gguf-baseline"], port=19882)
    assert [r["status"] for r in results] == ["ok"] and len(calls) == 2
    assert len(list((tmp_path / "flaky" / "attempts").iterdir())) == 2


def test_failure_left_from_earlier_run_is_rerun_on_resume(tmp_path, monkeypatch):
    import thorbench.runner as runner
    real = runner.attempt
    monkeypatch.setattr(runner, "MAX_ATTEMPTS", 1)
    monkeypatch.setattr(runner, "attempt", lambda *a, **k: {"status": "failed",
                                                            "reason": "RuntimeError: cudaMalloc"})
    config = local_config(tmp_path)
    config["benchmark"]["repeats"] = 1
    dest = tmp_path / "resume"
    assert run(config, dest, select=["qwen-gguf-baseline"], port=19883)[0]["status"] == "failed"
    monkeypatch.setattr(runner, "MAX_ATTEMPTS", 3)
    monkeypatch.setattr(runner, "attempt", real)
    assert run(config, dest, select=["qwen-gguf-baseline"], port=19883, resume=True)[0]["status"] == "ok"


def test_three_failures_with_memory_recovery_then_moves_on(tmp_path, monkeypatch):
    import thorbench.runner as runner
    real, calls, recovered = runner.attempt, [], []
    def fail_baseline(config, case, *args):
        calls.append(case["id"])
        if case["id"] == "qwen-gguf-baseline":
            return {"status": "failed", "reason": "RuntimeError: available memory fell below configured guard"}
        return real(config, case, *args)
    monkeypatch.setattr(runner, "attempt", fail_baseline)
    monkeypatch.setattr(runner, "recover_memory", lambda: recovered.append(1))
    config = local_config(tmp_path)
    config["benchmark"]["repeats"] = 1
    dest = tmp_path / "three"
    results = {r["case"]["id"]: r["status"] for r in
               run(config, dest, select=["qwen-gguf-baseline", "qwen-gguf-kv-q8"], port=19886)}
    assert results == {"qwen-gguf-baseline": "failed", "qwen-gguf-kv-q8": "ok"}
    assert calls.count("qwen-gguf-baseline") == 3 and len(recovered) == 2
    run(config, dest, select=["qwen-gguf-baseline", "qwen-gguf-kv-q8"], port=19886, resume=True)
    assert calls.count("qwen-gguf-baseline") == 3  # Final after three attempts.


def test_step_recovery_retries_three_times_but_never_gpu_errors(monkeypatch):
    recovered, tries = [], []
    monkeypatch.setattr(runtime, "recover_memory", lambda: recovered.append(1))
    def flaky():
        tries.append(1)
        if len(tries) < 3:
            raise RuntimeError("boom")
        return "ok"
    assert runtime.with_recovery(flaky, "step") == "ok" and len(recovered) == 2
    tries.clear()
    with pytest.raises(RuntimeError):
        runtime.with_recovery(lambda: tries.append(1) or (_ for _ in ()).throw(RuntimeError("x")), "s")
    assert len(tries) == 3
    gpu = []
    def dead():
        gpu.append(1)
        raise runtime.GpuError("dead")
    with pytest.raises(runtime.GpuError):
        runtime.with_recovery(dead, "gpu")
    assert len(gpu) == 1


def test_dead_gpu_stops_the_run_instead_of_skipping_everything(tmp_path, monkeypatch):
    import thorbench.runner as runner
    monkeypatch.setattr(runner, "gpu_healthy", lambda: False)
    with pytest.raises(runtime.GpuError, match="reboot"):
        run(local_config(tmp_path), tmp_path / "dead", select=["qwen-gguf-baseline"], port=19884)
    assert not list((tmp_path / "dead" / "state").iterdir())


def test_failing_runtime_probe_is_a_failure_not_a_flag_skip(tmp_path):
    config = local_config(tmp_path)
    config["runtimes"]["llama"]["command"] = [sys.executable, "-c", "raise SystemExit(125)"]
    config["benchmark"]["repeats"] = 1
    result = run(config, tmp_path / "probe", select=["qwen-gguf-baseline"], port=19885)[0]
    assert result["status"] == "failed" and "--help failed" in result["reason"]


def test_settle_memory_evicts_own_files_and_drops_caches(tmp_path, monkeypatch):
    import thorbench.runner as runner
    evicted, dropped = [], []
    monkeypatch.setattr(runner, "evict_files", lambda files: evicted.extend(files))
    monkeypatch.setattr(runner, "drop_caches", lambda: dropped.append(1))
    config = local_config(tmp_path)
    config["limits"]["drop_caches"] = True
    runner.settle_memory(config)
    assert [p.name for p in evicted] == ["mock.gguf"] and dropped == [1]


def test_evict_files_tolerates_missing_paths(tmp_path):
    target = tmp_path / "f.gguf"
    target.write_bytes(b"GGUF")
    runtime.evict_files([target, tmp_path / "missing.gguf"])


def test_memory_policy_disables_gpu_autosuspend_and_restores_everything(tmp_path, monkeypatch):
    power = tmp_path / "control"
    power.write_text("auto\n")
    min_free = tmp_path / "min_free_kbytes"
    min_free.write_text("45390\n")
    calls = []
    class Done:
        returncode, stderr = 0, ""
    def fake_run(cmd, **kw):
        calls.append(cmd[-1])
        if cmd[-1] == str(power):
            power.write_text(kw["input"])
        return Done()
    monkeypatch.setattr(runtime, "drop_caches", lambda: calls.append("drop"))
    monkeypatch.setattr(runtime, "MIN_FREE_PATH", str(min_free))
    monkeypatch.setattr(runtime.subprocess, "run", fake_run)
    probe = lambda: calls.append("drop") or True
    with runtime.MemoryPolicy(min_free_kb=2097152, power_path=str(power), probe=probe):
        assert power.read_text().strip() == "on"
        assert calls == ["drop", str(power), "vm.min_free_kbytes=2097152"]
    assert power.read_text().strip() == "auto"
    assert "vm.min_free_kbytes=45390" in calls
    calls.clear()
    with runtime.MemoryPolicy(enabled=False, power_path=str(power)):
        pass
    assert calls == []


def test_release_waits_until_driver_stops_returning_memory(monkeypatch):
    held = iter([90, 60, 30, 20, 20, 20, 20, 20])
    clock = iter(range(0, 1000, 5))
    monkeypatch.setattr(runtime.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(runtime.time, "sleep", lambda s: None)
    result = runtime.ensure_released(0, 0, timeout_s=500, held=lambda: next(held) * 2**30,
                                     settle_s=10, measure=lambda: 1)
    assert result["driver_held_bytes"] == 20 * 2**30


def test_release_reports_driver_still_releasing_on_timeout(monkeypatch):
    held = iter(range(100, 0, -10))
    monkeypatch.setattr(runtime.time, "sleep", lambda s: None)
    with pytest.raises(runtime.ReleaseError, match="still releasing=True"):
        runtime.ensure_released(0, 0, timeout_s=0, held=lambda: next(held) * 2**30,
                                settle_s=10, measure=lambda: 1)


def test_without_sudo_policy_changes_nothing_and_reports_fallback(tmp_path, monkeypatch):
    power = tmp_path / "control"
    power.write_text("auto\n")
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: pytest.fail("no root commands"))
    with runtime.MemoryPolicy(power_path=str(power), probe=lambda: False) as policy:
        assert policy.sudo_ok is False
    assert power.read_text().strip() == "auto"


def test_keepalive_is_not_a_managed_container(tmp_path):
    argv = runtime.GpuKeepalive("sha256:img", tmp_path / "k.log").argv()
    assert runtime.KEEPALIVE_LABEL in argv and "thorbench.managed=true" not in argv
    assert any(a.endswith("keepalive.cu,dst=/k/keepalive.cu,readonly") for a in argv)


def test_load_mode_override_only_for_fully_gpu_resident_mmap_cases(tmp_path):
    from thorbench.matrix import command_for, experiments
    from thorbench.runner import with_load_mode
    config = local_config(tmp_path)
    config["models"]["qwen"]["load_mode"] = "dio"
    cases = {c["id"]: c for c in experiments(config)}
    def mode(case_id):
        cmd = with_load_mode(command_for(config, cases[case_id], 18080, 1024, 1), config, cases[case_id])
        return cmd[cmd.index("--load-mode") + 1]
    assert mode("qwen-gguf-baseline") == "dio"
    assert mode("qwen-gguf-kv-q8") == "dio"
    assert mode("qwen-gguf-moe-cpu") == "mmap"
    assert mode("qwen-gguf-ple-lazy") == "mmap"
    assert mode("qwen-gguf-no-mmap") == "none"
    del config["models"]["qwen"]["load_mode"]
    assert mode("qwen-gguf-baseline") == "mmap"


def test_interrupted_attempts_do_not_count_toward_the_three(tmp_path):
    import json as _json
    from thorbench.runner import attempts_so_far
    for index, status in enumerate(["interrupted", "failed", "interrupted"]):
        directory = tmp_path / "attempts" / f"{index}-case--w--r1"
        directory.mkdir(parents=True)
        (directory / "result.json").write_text(_json.dumps({"status": status}))
    assert attempts_so_far(tmp_path, "case--w--r1") == 1


def test_fresh_connections_measure_without_keepalive_and_restore_client(tmp_path):
    import thorbench.client as client_module
    from thorbench.factors import attempt_factors
    original = client_module.httpx.AsyncClient
    config = local_config(tmp_path)
    config["benchmark"] = {**config["benchmark"], "repeats": 1, "fresh_connections": True}
    results = run(config, tmp_path / "fresh", select=["qwen-gguf-baseline"], port=19892)
    assert [r["status"] for r in results] == ["ok"]
    assert client_module.httpx.AsyncClient is original
    assert attempt_factors(results[0]["directory"])["http_keepalive"] is False


def test_connection_variants_reach_server_and_client_and_are_recorded(tmp_path):
    from thorbench.factors import attempt_factors
    from thorbench.matrix import experiments
    config = local_config(tmp_path)
    config["benchmark"]["repeats"] = 1
    base = next(c for c in experiments(config) if c["id"] == "qwen-gguf-baseline")
    cases = [{**base, "id": "v-timeout", "server_args": ["--timeout", "7200"], "client_timeout_s": 50},
             {**base, "id": "v-keep", "client_keepalive_s": 600},
             {**base, "id": "v-fresh", "client_fresh": True}]
    results = {r["case"]["id"]: r for r in run(config, tmp_path / "diag", port=19893, cases=cases)}
    assert all(r["status"] == "ok" for r in results.values())
    f = {k: attempt_factors(r["directory"]) for k, r in results.items()}
    assert f["v-timeout"]["server_timeout_s"] == "7200" and f["v-timeout"]["client_timeout_s"] == 50
    assert f["v-keep"]["client_keepalive_s"] == 600 and f["v-keep"]["http_keepalive"] is True
    assert f["v-fresh"]["http_keepalive"] is False

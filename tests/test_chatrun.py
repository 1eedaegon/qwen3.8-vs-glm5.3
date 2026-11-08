import asyncio
import contextlib
import hashlib
import json
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest

from thorbench import chatrun


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    events = []
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    limits = {"max_hours": 3, "reserve_gib": 6, "startup_timeout_s": 20, "stop_timeout_s": 1,
              "min_available_gib": 4, "request_timeout_s": 600, "release_timeout_s": 2,
              "release_tolerance_gib": 4, "release_settle_s": 0, "cooldown_s": 0}
    config = {"runtimes": {"llama": {"command": ["python"]}}, "limits": limits,
              "benchmark": {"seed": 20261104, "warmups": 2},
              "engine_store": str(tmp_path), "engine_cache": str(tmp_path / "cache"),
              "models": {"qwen": {"artifacts": {"fp8hybrid": str(ckpt)}}},
              "engines": {"vllm-nemoclaw": {"image": "sha256:fixture", "kind": "vllm",
                 "env": ["VLLM_DISABLED_KERNELS=CutlassFp8BlockScaledMMKernel"], "args": []}}}
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"config": config}))
    script = tmp_path / "sgbench.sh"
    script.write_text("\n".join(f'{name}_prompts=(\n"{name} prompt"\n)' for name in
                                 ("qa", "code", "json", "math", "longcode")))
    monkeypatch.setattr(chatrun, "MemoryPolicy", contextlib.nullcontext)
    monkeypatch.setattr(chatrun.runner, "exclusive_port", lambda port: contextlib.nullcontext())
    monkeypatch.setattr(chatrun.runner, "snapshot", lambda: {})
    monkeypatch.setattr(chatrun.runner, "gpu_healthy", lambda: True)
    monkeypatch.setattr(chatrun.runner, "settle_memory", lambda c: events.append("settle"))
    monkeypatch.setattr(chatrun.runner, "reusable_memory", lambda c: 120 * 2**30)
    monkeypatch.setattr(chatrun.runner, "parse_total_memory", lambda: 128 * 2**30)
    monkeypatch.setattr(chatrun.runner, "driver_held_bytes", lambda: 0)
    monkeypatch.setattr(chatrun.engines, "preflight", lambda *args: None)
    monkeypatch.setattr(chatrun.runner, "ensure_released", lambda *a, **k: events.append("release") or {"released": True})
    def command(spec, case, path, port, context, concurrency, fraction, store, cache):
        events.append(("command", context, concurrency, fraction, case["server_args"]))
        return ["fake-server"]
    monkeypatch.setattr(chatrun.engines, "command", command)
    class FakeServer:
        def __init__(self, command, env, port, directory, *args):
            self.directory, self.url = directory, f"http://127.0.0.1:{port}"
            self.memory_abort = False
            self.proc = SimpleNamespace(poll=lambda: None)
        def __enter__(self):
            events.append("start")
            (self.directory / "server.log").write_text("fixture server")
            return self
        def __exit__(self, *args):
            events.append("stop")
    monkeypatch.setattr(chatrun.runner, "Server", FakeServer)
    async def smoke(*args, **kwargs):
        events.append("smoke")
        return {"ok": True}
    async def quality(*args, **kwargs):
        events.append("quality")
        result = {"results": [{"text": "전체 한국어 응답"}],
                  "summary": {"valid": True, "quality_passed": True, "requests": 12}}
        kwargs["on_result"](result)
        return result
    async def sgbench(*args, **kwargs):
        events.append(("sgbench", kwargs["repeats"]))
        result = {"requests": [{"response_text": "whole raw response", "content": "answer",
                                "reasoning": None, "finish_reason": "stop"} for _ in range(10)],
                  "summary": {"valid": True},
                  "source": {"sha256": hashlib.sha256(Path(args[2]).read_bytes()).hexdigest()}}
        kwargs["on_result"](result)
        return result
    monkeypatch.setattr(chatrun.engines, "smoke", smoke)
    monkeypatch.setattr(chatrun.replay, "replay", quality)
    monkeypatch.setattr(chatrun.sgbench, "benchmark", sgbench)
    return SimpleNamespace(source=source, script=script, out=tmp_path / "out", events=events)


def invoke(fixture, **kwargs):
    return chatrun.run_chat(fixture.source, fixture.out, "baseline", sgbench_script=fixture.script, **kwargs)


def test_each_repeat_has_fresh_server_ordered_replay_and_release(isolated):
    rows = invoke(isolated, repeats=3)
    assert len(rows) == 3 and all(r["execution_complete"] for r in rows)
    assert isolated.events.count("start") == isolated.events.count("stop") == isolated.events.count("release") == 3
    lifecycle = [e for e in isolated.events if e in ("start", "smoke", "quality", "stop", "release")]
    assert lifecycle == ["start", "smoke", "quality", "stop", "release"] * 3
    assert isolated.events.count(("sgbench", 2)) == 3
    commands = [e for e in isolated.events if isinstance(e, tuple) and e[0] == "command"]
    assert all(e[1:4] == (4096, 1, round(108 / 128, 3)) for e in commands)
    assert all(e[4][-2:] == ["--reasoning-parser", "qwen3"] for e in commands)
    directory = Path(rows[0]["directory"])
    assert json.loads((directory / "replay.json").read_text())["results"][0]["text"] == "전체 한국어 응답"
    assert json.loads((directory / "sgbench-progress.json").read_text())["requests"][0]["response_text"] == "whole raw response"


def test_quality_failure_does_not_become_transport_or_lifecycle_failure(isolated, monkeypatch):
    async def wrong(*args, **kwargs):
        return {"results": [], "summary": {"valid": True, "quality_passed": False, "requests": 12}}
    monkeypatch.setattr(chatrun.replay, "replay", wrong)
    row = invoke(isolated)[0]
    assert row["status"] == "ok" and row["execution_complete"]
    assert row["quality_passed"] is False


@pytest.mark.parametrize("error", [RuntimeError("server failed"), KeyboardInterrupt(), asyncio.CancelledError()])
def test_failure_and_interrupt_preserve_progress_and_release(isolated, monkeypatch, error):
    async def interrupted(*args, **kwargs):
        kwargs["on_result"]({"results": [{"text": "already complete"}], "summary": {"valid": False}})
        raise error
    monkeypatch.setattr(chatrun.replay, "replay", interrupted)
    if isinstance(error, RuntimeError):
        assert invoke(isolated)[0]["status"] == "failed"
    else:
        with pytest.raises(type(error)):
            invoke(isolated)
    attempt = next((isolated.out / "attempts").iterdir())
    saved = json.loads((attempt / "result.json").read_text())
    assert saved["release"] == {"released": True}
    assert saved["execution_complete"] is False
    assert json.loads((attempt / "replay-progress.json").read_text())["results"][0]["text"] == "already complete"
    assert isolated.events[-2:] == ["settle", "release"] and "stop" in isolated.events


def test_release_failure_preserves_measurements_and_stops_restarts(isolated, monkeypatch):
    def fail(*args, **kwargs):
        raise chatrun.ReleaseError("memory not recovered")
    monkeypatch.setattr(chatrun.runner, "ensure_released", fail)
    with pytest.raises(chatrun.ReleaseError):
        invoke(isolated, repeats=3)
    attempt = next((isolated.out / "attempts").iterdir())
    result = json.loads((attempt / "result.json").read_text())
    assert "memory not recovered" in result["release_error"]
    assert not result["execution_complete"] and (attempt / "sgbench.json").exists()
    assert isolated.events.count("start") == 1


def test_result_write_failure_still_closes_and_releases_server(isolated, monkeypatch):
    original = chatrun._save
    calls = 0
    def flaky_save(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("disk write failed")
        return original(*args)
    monkeypatch.setattr(chatrun, "_save", flaky_save)
    with pytest.raises(OSError, match="disk write failed"):
        invoke(isolated)
    assert isolated.events.count("stop") == isolated.events.count("release") == 1


def test_release_check_runs_even_when_post_server_cache_settle_fails(isolated, monkeypatch):
    calls = 0
    def settle(config):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("cache settle failed")
    monkeypatch.setattr(chatrun.runner, "settle_memory", settle)
    with pytest.raises(OSError, match="cache settle failed"):
        invoke(isolated)
    assert isolated.events.count("release") == 1


def test_gpu_unavailable_stops_before_launch_but_records_release(isolated, monkeypatch):
    monkeypatch.setattr(chatrun.runner, "gpu_healthy", lambda: False)
    with pytest.raises(chatrun.GpuError):
        invoke(isolated)
    assert "start" not in isolated.events and isolated.events.count("release") == 1


def test_script_changed_between_prepare_and_launch_is_rejected(isolated, monkeypatch):
    original = chatrun.runner.prepare
    def prepare(*args, **kwargs):
        result = original(*args, **kwargs)
        isolated.script.write_text(isolated.script.read_text() + "\n# race\n")
        return result
    monkeypatch.setattr(chatrun.runner, "prepare", prepare)
    row = invoke(isolated)[0]
    assert row["status"] == "failed" and "changed after" in row["reason"]
    assert "start" not in isolated.events


def test_script_changed_during_quality_is_invalid_after_raw_sgbench_is_saved(isolated, monkeypatch):
    original = chatrun.replay.replay
    async def change_after_quality(*args, **kwargs):
        result = await original(*args, **kwargs)
        isolated.script.write_text(isolated.script.read_text() + "\n# changed while server was running\n")
        return result
    monkeypatch.setattr(chatrun.replay, "replay", change_after_quality)
    row = invoke(isolated)[0]
    assert row["status"] == "failed" and "source hash" in row["reason"]
    assert row["release"] and not row["execution_complete"]
    assert (Path(row["directory"]) / "sgbench.json").exists()


def test_cli_returns_failure_for_incomplete_restart_set(isolated, monkeypatch):
    monkeypatch.setattr(chatrun, "run_chat", lambda *a, **k: [])
    assert chatrun.main(["--source", str(isolated.source), "--out", str(isolated.out),
                         "--variant", "baseline", "--sgbench-script", str(isolated.script)]) == 1


def test_manifest_tracks_context_script_and_all_new_harness_files(isolated):
    invoke(isolated)
    manifest = json.loads((isolated.out / "manifest.json").read_text())
    identity = manifest["config"]["chat_replay"]
    assert manifest["suite"] == "chat" and identity["context"] == 4096 and identity["concurrency"] == 1
    assert set(identity["module_sha256"]) == {"replay.py", "sgbench.py", "chatrun.py", "optimize.py"}
    assert len(identity["script_sha256"]) == 64
    assert json.loads((isolated.out / "chat-identity.json").read_text()) == identity


def test_resume_skips_completed_quality_failure_but_rejects_changed_script(isolated):
    first = invoke(isolated)
    again = invoke(isolated)
    assert first == again and isolated.events.count("start") == 1
    isolated.script.write_text(isolated.script.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="fingerprint"):
        invoke(isolated)
    assert isolated.events.count("start") == 1


def test_resume_rejects_changed_new_module_hash(isolated, monkeypatch):
    invoke(isolated)
    original = chatrun.identity
    monkeypatch.setattr(chatrun, "identity", lambda *a, **k: {**original(*a, **k), "module_sha256": {"changed": "hash"}})
    with pytest.raises(ValueError, match="fingerprint"):
        invoke(isolated)


def test_preflight_skip_never_starts_server_but_checks_release(isolated, monkeypatch):
    monkeypatch.setattr(chatrun.engines, "preflight", lambda *a: "missing artifact")
    row = invoke(isolated)[0]
    assert row["status"] == "skipped" and not row["execution_complete"]
    assert "start" not in isolated.events and isolated.events.count("release") == 1


@pytest.mark.parametrize("kwargs", [{"repeats": 0}, {"repeats": True}, {"port": 80}])
def test_invalid_driver_input_does_not_touch_server(isolated, kwargs):
    with pytest.raises(ValueError):
        invoke(isolated, **kwargs)
    assert not isolated.events


def test_cli_returns_completion_separately_from_quality_and_restores_signal(isolated, monkeypatch):
    before = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(chatrun, "run_chat", lambda *a, **kw: [{"execution_complete": True, "quality_passed": False}])
    args = ["--source", str(isolated.source), "--out", str(isolated.out), "--variant", "baseline",
            "--sgbench-script", str(isolated.script)]
    assert chatrun.main(args) == 0
    assert signal.getsignal(signal.SIGTERM) == before
    assert json.loads((isolated.out / "completion.json").read_text())["quality_passed"] is False


@pytest.mark.parametrize("error,expected", [(KeyboardInterrupt(), 130), (chatrun.ReleaseError("release"), 2),
                                           (ValueError("bad config"), 2)])
def test_cli_records_errors_and_restores_signal(isolated, monkeypatch, error, expected):
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(chatrun, "run_chat", fail)
    before = signal.getsignal(signal.SIGTERM)
    assert chatrun.main(["--source", str(isolated.source), "--out", str(isolated.out),
                         "--variant", "baseline", "--sgbench-script", str(isolated.script)]) == expected
    assert signal.getsignal(signal.SIGTERM) == before
    assert (isolated.out / "error.json").exists()


def test_default_speed_policy_preserves_original_twenty_two_requests(isolated, monkeypatch):
    original, calls = chatrun.sgbench.benchmark, []
    async def observe(*args, **kwargs):
        calls.append(kwargs)
        return await original(*args, **kwargs)
    monkeypatch.setattr(chatrun.sgbench, "benchmark", observe)
    row = invoke(isolated)[0]
    directory = Path(row["directory"])
    assert len(calls) == 1 and "thinking" not in calls[0]
    assert row["summary"]["expected_requests"] == row["summary"]["measured_requests"] == 22
    assert "sgbench_thinking_off" not in row
    assert not (directory / "sgbench-thinking-off.json").exists()
    identity = json.loads((isolated.out / "chat-identity.json").read_text())
    assert identity["thinking_off_speed"] is False


def test_optional_thinking_off_preserves_both_suites_and_separate_counts(isolated, monkeypatch):
    original, calls = chatrun.sgbench.benchmark, []
    async def observe(*args, **kwargs):
        calls.append(kwargs.get("thinking"))
        result = await original(*args, **kwargs)
        if kwargs.get("thinking") is False:
            rows = [{**r, "content": None, "reasoning": "unfinished reasoning", "finish_reason": "length"}
                    for r in result["requests"]]
            result = {**result, "requests": rows}
            kwargs["on_result"](result)
        return result
    monkeypatch.setattr(chatrun.sgbench, "benchmark", observe)
    row = invoke(isolated, thinking_off_speed=True)[0]
    assert calls == [None, False] and isolated.events.count("start") == 1
    assert row["execution_complete"] and row["quality_passed"]
    assert row["summary"]["expected_requests"] == row["summary"]["measured_requests"] == 32
    suites = row["summary"]["performance_suites"]
    assert suites["sgbench"]["answer_present_requests"] == 10
    assert suites["sgbench_thinking_off"]["answer_present_requests"] == 0
    assert suites["sgbench_thinking_off"]["reasoning_only_requests"] == 10
    assert suites["sgbench_thinking_off"]["length_requests"] == 10
    directory = Path(row["directory"])
    for filename in ["sgbench-thinking-off.json", "sgbench-thinking-off-progress.json"]:
        assert json.loads((directory / filename).read_text()) == row["sgbench_thinking_off"]
    assert json.loads((directory / "sgbench.json").read_text()) == row["sgbench"]
    identity = json.loads((isolated.out / "chat-identity.json").read_text())
    assert identity["thinking_off_speed"] and identity["expected_requests_per_restart"] == 32


def test_optional_suite_invalidates_completion_without_changing_quality(isolated, monkeypatch):
    original = chatrun.sgbench.benchmark
    async def invalid(*args, **kwargs):
        result = await original(*args, **kwargs)
        return {**result, "summary": {"valid": False}} if kwargs.get("thinking") is False else result
    monkeypatch.setattr(chatrun.sgbench, "benchmark", invalid)
    row = invoke(isolated, thinking_off_speed=True)[0]
    assert row["status"] == "invalid" and not row["execution_complete"] and row["quality_passed"]
    assert not row["summary"]["performance_suites"]["sgbench_thinking_off"]["valid"]
    assert row["release"]


@pytest.mark.parametrize("error", [RuntimeError("server lost"), asyncio.CancelledError()])
def test_optional_suite_interruption_preserves_prior_data_and_releases(isolated, monkeypatch, error):
    original = chatrun.sgbench.benchmark
    async def interrupt(*args, **kwargs):
        if kwargs.get("thinking") is False:
            kwargs["on_result"]({"requests": [{"response_text": "partial raw"}], "summary": {"valid": False}})
            raise error
        return await original(*args, **kwargs)
    monkeypatch.setattr(chatrun.sgbench, "benchmark", interrupt)
    if isinstance(error, asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            invoke(isolated, thinking_off_speed=True)
    else:
        assert invoke(isolated, thinking_off_speed=True)[0]["status"] == "failed"
    directory = next((isolated.out / "attempts").iterdir())
    assert (directory / "replay.json").exists() and (directory / "sgbench.json").exists()
    assert json.loads((directory / "sgbench-thinking-off-progress.json").read_text())["requests"][0]["response_text"] == "partial raw"
    assert json.loads((directory / "result.json").read_text())["release"]
    assert isolated.events.count("start") == isolated.events.count("stop") == isolated.events.count("release") == 1


def test_optional_suite_source_mismatch_preserves_raw_but_fails(isolated, monkeypatch):
    original = chatrun.sgbench.benchmark
    async def changed(*args, **kwargs):
        result = await original(*args, **kwargs)
        return {**result, "source": {"sha256": "changed"}} if kwargs.get("thinking") is False else result
    monkeypatch.setattr(chatrun.sgbench, "benchmark", changed)
    row = invoke(isolated, thinking_off_speed=True)[0]
    assert row["status"] == "failed" and "source hash" in row["reason"] and row["release"]
    assert (Path(row["directory"]) / "sgbench-thinking-off.json").exists()


def test_optional_suite_flag_change_rejects_resume(isolated):
    invoke(isolated)
    with pytest.raises(ValueError, match="fingerprint"):
        invoke(isolated, thinking_off_speed=True)
    assert isolated.events.count("start") == 1


@pytest.mark.parametrize("value", [0, "false", None])
def test_optional_suite_flag_requires_boolean_before_server_use(isolated, value):
    with pytest.raises(ValueError):
        invoke(isolated, thinking_off_speed=value)
    assert not isolated.events


def test_optional_suite_cli_flag_reaches_driver(isolated, monkeypatch):
    calls = []
    def record(*args, **kwargs):
        calls.append(kwargs)
        return [{"execution_complete": True, "quality_passed": False}]
    monkeypatch.setattr(chatrun, "run_chat", record)
    assert chatrun.main(["--out", str(isolated.out), "--variant", "baseline", "--thinking-off-speed"]) == 0
    assert calls[0]["thinking_off_speed"] is True


def test_missing_requests_cannot_be_complete_even_with_valid_suite_flag(isolated, monkeypatch):
    original = chatrun.sgbench.benchmark
    async def missing(*args, **kwargs):
        result = await original(*args, **kwargs)
        return {**result, "requests": result["requests"][:9]}
    monkeypatch.setattr(chatrun.sgbench, "benchmark", missing)
    row = invoke(isolated, thinking_off_speed=True)[0]
    assert row["summary"]["measured_requests"] == 30
    assert not row["execution_complete"] and row["release"]

"""Round6 service boundaries: CPU mocks only, with all host operations denied."""
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import httpx
import pytest


SPEC = importlib.util.spec_from_file_location("round6_test_serve", Path(__file__).with_name("serve.py"))
serve = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serve)
PIN = "sha256:" + "a" * 64


@pytest.fixture(autouse=True)
def no_host_operations(monkeypatch):
    attempted = []

    def denied(*args, **kwargs):
        attempted.append(True)
        pytest.fail("service tests must not touch processes, network, GPU or host policy")

    for obj, names in (
        (subprocess, ("run", "Popen")), (httpx, ("Client", "AsyncClient")),
        (os, ("sync", "killpg")),
        (serve.frozen.runner, ("check_preflight", "capture", "exclusive_port", "settle_memory",
                              "reusable_memory", "ensure_released", "recover_memory", "snapshot")),
        (serve.frozen.runtime, ("gpu_healthy", "snapshot", "managed_containers", "port_available",
                               "write_root", "read_text", "capture", "drop_caches")),
        (serve.frozen.MemoryPolicy, ("__enter__", "__exit__")),
        (serve.frozen.Server, ("__enter__", "close")),
    ):
        for name in names:
            monkeypatch.setattr(obj, name, denied)
    yield
    assert not attempted, "a forbidden host operation was attempted, even if caught"


@pytest.fixture
def setup(tmp_path):
    target, draft = tmp_path / "target.gguf", tmp_path / "draft.gguf"
    target.write_bytes(b"target-weights")
    draft.write_bytes(b"draft-weights")
    config = {
        "runtimes": {"llama": {"command": [sys.executable, "-m", "thorbench.containers",
                    "--image", PIN, "--store", str(tmp_path)]}},
        "models": {"qwen": {"artifacts": {"iq3": str(target), "mtp": str(draft)}, "load_mode": "dio"}},
        "limits": {"reserve_gib": 6, "min_available_gib": 4, "release_tolerance_gib": 3,
                   "startup_timeout_s": 30, "stop_timeout_s": 5, "release_timeout_s": 30},
        "round6_speculation": {"method": "dflash", "draft_path": str(draft),
                               "draft_sha256": hashlib.sha256(draft.read_bytes()).hexdigest()},
    }
    case = {"id": "qwen-dflash-service", "model": "qwen", "artifact": "iq3", "mtp": 3,
            "spec_method": "dflash", "kv": "f16", "load": "mmap", "lazy": "off",
            "flash": "on", "moe": "gpu", "ubatch": 512, "threads": 14,
            "server_args": ["--jinja", "--reasoning", "off"],
            "reasoning_parser": "template-native", "tool_call_parser": "template-native"}
    return tmp_path, config, case


def inputs(setup, cases=None):
    root, config, case = setup
    config_path, cases_path = root / "config.json", root / "cases.json"
    config_path.write_text(json.dumps(config))
    cases_path.write_text(json.dumps([case] if cases is None else cases))
    return config_path, cases_path


@pytest.mark.parametrize("method,count", [("none", 0), ("mtp", 1), ("dflash", 3)])
def test_real_launch_arguments_preserve_selected_decoder_and_service_limits(setup, monkeypatch, method, count):
    root, config, case = setup
    config["round6_speculation"] = {**config["round6_speculation"], "method": method}
    if method == "none":
        config["round6_speculation"] = {"method": "none"}
    case.update(spec_method=method, mtp=count)
    paths = inputs(setup)
    before = copy.deepcopy((config, case))
    monkeypatch.setattr(serve.frozen.runner, "check_preflight", lambda *_: None)
    # Only the external --help probe is mocked; the frozen launch/argv builder is real.
    expected = serve.frozen.runner.command_for(config, case, 18080, 16384, 1) + case["server_args"]
    help_text = " ".join(arg for arg in expected if arg.startswith("--"))
    monkeypatch.setattr(serve.frozen.runner, "capture", lambda *_args, **_kwargs:
                        {"returncode": 0, "output": help_text})
    with serve.extension():
        prepared, selected = serve.frozen.configuration(*paths)
        plan = serve.frozen.launch(prepared, selected, 18080, root)
    argv = plan["argv"]
    assert argv[:7] == config["runtimes"]["llama"]["command"]
    assert argv[argv.index("--ctx-size") + 1] == "16384"
    assert argv[argv.index("--parallel") + 1] == "1"
    assert argv[argv.index("--load-mode") + 1] == "dio"
    assert argv[-3:] == ["--jinja", "--reasoning", "off"]
    assert plan["env_overrides"] == {"HF_HUB_OFFLINE": "1"} and plan["engine_image"] == PIN
    if method == "none":
        assert not any(serve.stage.is_spec_override(arg) for arg in argv)
    else:
        assert argv.count("--spec-type") == 1
        assert argv[argv.index("--spec-type") + 1] == "draft-" + method
        assert argv[argv.index("--spec-draft-model") + 1] == str(root / "draft.gguf")
        assert argv[argv.index("--spec-draft-n-max") + 1] == str(count)
    assert (config, case) == before


@pytest.mark.parametrize("problem", ["two", "empty", "no-tool", "wrong-tool", "no-jinja", "skip-parser",
                                    "runtime", "reserve", "live", "release", "hash", "override",
                                    "resident", "method"])
def test_bad_configuration_rejected_before_host_activity(setup, problem):
    _, config, case = setup
    if problem == "no-tool": case.pop("tool_call_parser")
    if problem == "wrong-tool": case["tool_call_parser"] = "qwen3_coder"
    if problem == "no-jinja": case["server_args"] = ["--reasoning", "off"]
    if problem == "skip-parser": case["server_args"] += ["--skip-chat-parsing"]
    if problem == "runtime": config["runtimes"]["llama"]["command"][0] = "custom-launcher"
    if problem == "reserve": config["limits"]["reserve_gib"] = 5
    if problem == "live": config["limits"]["min_available_gib"] = 3
    if problem == "release": config["limits"]["release_tolerance_gib"] = 4
    if problem == "hash": config["round6_speculation"]["draft_sha256"] = "0" * 64
    if problem == "override": case["server_args"] += ["--spec-type", "draft-mtp"]
    if problem == "resident": case["resident_gib"] = 1
    if problem == "method": case["spec_method"] = "mtp"
    cases = [] if problem == "empty" else [case, case] if problem == "two" else None
    paths = inputs(setup, cases)
    with serve.extension(), pytest.raises(ValueError):
        serve.frozen.configuration(*paths)


def test_configuration_records_wrapper_and_stage_identity_immutably(setup, monkeypatch):
    paths = inputs(setup)
    before = tuple(path.read_bytes() for path in paths)
    with serve.extension():
        config, _ = serve.frozen.configuration(*paths)
    identity = config["round6_service"]
    assert identity["method"] == "dflash"
    assert identity["source_sha256"] == hashlib.sha256(serve.SOURCE.read_bytes()).hexdigest()
    assert identity["stage_sha256"] == hashlib.sha256(serve.stage.SOURCE.read_bytes()).hexdigest()
    assert tuple(path.read_bytes() for path in paths) == before
    alternate = setup[0] / "different-source.py"
    alternate.write_text("different wrapper identity")
    monkeypatch.setattr(serve, "SOURCE", alternate)
    with serve.extension():
        changed, _ = serve.frozen.configuration(*paths)
    assert changed["round6_service"] != identity


@pytest.mark.parametrize("evaluation", [True, 1, "true", None])
def test_persistent_service_rejects_evaluation_switch(setup, evaluation):
    setup[1]["round6_evaluation"] = evaluation
    paths = inputs(setup)
    with serve.extension(), pytest.raises(ValueError, match="evaluation"):
        serve.frozen.configuration(*paths)


@pytest.mark.parametrize("error", [RuntimeError("failure"), KeyboardInterrupt()])
def test_all_scoped_references_restore_after_failure(monkeypatch, error):
    original = (serve.frozen.configuration, serve.stage.frozen.configuration,
                serve.frozen.runner.command_for, serve.stage.frozen.adapter.measure)

    def failing(_argv):
        assert serve.frozen.configuration is not original[0]
        assert serve.frozen.runner.command_for is not original[2]
        raise error

    monkeypatch.setattr(serve.frozen, "main", failing)
    with pytest.raises(type(error)):
        serve.main(["--help"])
    assert (serve.frozen.configuration, serve.stage.frozen.configuration,
            serve.frozen.runner.command_for, serve.stage.frozen.adapter.measure) == original


def test_original_service_manifest_retains_wrapper_hash_and_native_case(setup, monkeypatch):
    paths = inputs(setup)
    out = setup[0] / "service"
    monkeypatch.setattr(serve.frozen.runner, "exclusive_port", lambda _port: contextlib.nullcontext())
    monkeypatch.setattr(serve.frozen.runtime, "port_available", lambda _port: True)
    monkeypatch.setattr(serve.frozen.runtime, "managed_containers", lambda: [])
    monkeypatch.setattr(serve.frozen.runtime, "gpu_healthy", lambda: True)
    monkeypatch.setattr(serve.frozen.runtime, "snapshot", lambda: {"mock_host": True})
    calls = []

    def lifecycle(config, case, directory, port, initial):
        calls.append((config, case, directory, port, initial))
        return {"returncode": 0, "mocked_lifecycle": True}

    monkeypatch.setattr(serve.frozen, "lifecycle", lifecycle)
    result = serve.run_service(*paths, out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert result == {"returncode": 0, "mocked_lifecycle": True} and len(calls) == 1
    assert manifest["config"]["round6_service"]["source_sha256"] == serve.stage.sha256(serve.SOURCE)
    assert manifest["config"]["round6_speculation"]["method"] == "dflash"
    assert manifest["case"]["tool_call_parser"] == "template-native"
    assert manifest["context"] == 16384 and manifest["concurrency"] == 1


def test_cli_delegates_to_frozen_service_and_restores_references(monkeypatch):
    original = serve.frozen.configuration

    def fake_main(argv):
        assert argv == ["--help"] and serve.frozen.configuration is not original
        return 7

    monkeypatch.setattr(serve.frozen, "main", fake_main)
    assert serve.main(["--help"]) == 7 and serve.frozen.configuration is original

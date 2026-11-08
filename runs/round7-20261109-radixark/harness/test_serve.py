"""Round7 foreground-service contracts using CPU mocks and temporary files only."""
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import httpx
import pytest


SPEC = importlib.util.spec_from_file_location("round7_test_serve", Path(__file__).with_name("serve.py"))
serve = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serve)


@pytest.fixture(autouse=True)
def no_host_operations(monkeypatch):
    attempted = []

    def denied(*args, **kwargs):
        attempted.append(True)
        pytest.fail("service tests must not touch processes, network, GPU, or host policy")

    for obj, names in (
        (subprocess, ("run", "Popen")), (httpx, ("Client", "AsyncClient")),
        (os, ("sync", "killpg")),
        (serve.frozen.runner, ("capture", "exclusive_port", "settle_memory", "reusable_memory",
                               "parse_total_memory", "ensure_released", "recover_memory", "snapshot")),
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
    weights = tmp_path / "weights"
    weights.mkdir()
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (weights / name).write_bytes(b"fixture")
    config = {
        "models": {"qwen": {"artifacts": {"fp4-local": str(weights)}}},
        "engines": {"sglang-r7": {
            "kind": "sglang", "image": serve.evaluation.capacity.PINNED_IMAGE,
            "args": ["--max-total-tokens", "16384", "--max-mamba-cache-size", "4",
                     "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder",
                     "--cuda-graph-backend-prefill", "disabled",
                     "--cuda-graph-backend-decode", "full", "--ple-offload-embedding",
                     "--ple-offload-backend", "pinned", "--chunked-prefill-size", "512"],
            "env": ["HF_HUB_OFFLINE=1", serve.evaluation.ALLOCATOR_ENV],
            "cache": str(tmp_path / "cache"),
        }},
        "engine_store": str(tmp_path), "engine_cache": str(tmp_path / "cache"),
        "limits": {"reserve_gib": 6, "min_available_gib": 4, "release_tolerance_gib": 3,
                   "startup_timeout_s": 30, "stop_timeout_s": 5, "release_timeout_s": 30},
        "round7_sglang_static_fraction": 0.94,
    }
    case = {"id": "qwen-r7-service", "model": "qwen", "artifact": "fp4-local",
            "engine": "sglang-r7", "mtp": 0, "kv": "auto", "resident_gib": 106,
            "reasoning_parser": "qwen3", "tool_call_parser": "qwen3_coder",
            "server_args": ["--random-seed", "20261104"]}
    return tmp_path, config, case


def inputs(setup, cases=None):
    root, config, case = setup
    paths = root / "config.json", root / "cases.json"
    paths[0].write_text(json.dumps(config))
    paths[1].write_text(json.dumps([case] if cases is None else cases))
    return paths


def references():
    return (serve.frozen.configuration, serve.frozen.engines.memory_fraction,
            serve.frozen.engines.command, serve.stage.frozen.configuration,
            serve.stage.frozen.validate_case, serve.stage.frozen.runner.run_jobs)


def test_actual_service_argv_preserves_selected_capacity_launcher_and_each_extra_once(setup, monkeypatch):
    root, config, case = setup
    paths = inputs(setup)
    before = copy.deepcopy((config, case))
    monkeypatch.setattr(serve.frozen.runner, "reusable_memory", lambda _: 120 * 2**30)
    monkeypatch.setattr(serve.frozen.runner, "parse_total_memory", lambda: 123 * 2**30)
    original = references()
    with serve.extension():
        prepared, selected = serve.frozen.configuration(*paths)
        plan = serve.frozen.launch(prepared, selected, 18080, root)
    argv = plan["argv"]
    assert argv[1] == str(serve.stage.LAUNCHER)
    assert plan["gpu_memory_fraction"] == 0.94
    assert plan["engine_image"] == serve.evaluation.capacity.PINNED_IMAGE
    assert plan["env_overrides"] == {}
    for flag, value in (("--context-length", "16384"), ("--max-running-requests", "1"),
                        ("--mem-fraction-static", "0.94"), ("--host", "127.0.0.1"),
                        ("--max-total-tokens", "16384"), ("--max-mamba-cache-size", "4"),
                        ("--reasoning-parser", "qwen3"), ("--tool-call-parser", "qwen3_coder"),
                        ("--cuda-graph-backend-prefill", "disabled"),
                        ("--cuda-graph-backend-decode", "full"), ("--ple-offload-backend", "pinned"),
                        ("--random-seed", "20261104")):
        assert argv.count(flag) == 1 and argv[argv.index(flag) + 1] == value
    assert argv.count("--ple-offload-embedding") == 1
    assert argv.count(serve.evaluation.ALLOCATOR_ENV) == 1
    assert not any(arg.startswith("--speculative") for arg in argv)
    assert (config, case) == before and references() == original


@pytest.mark.parametrize("problem", [
    "empty", "two", "image", "engine", "extra-engine", "mtp", "fraction", "reserve", "live",
    "release", "timeout", "resident", "pool", "mamba", "reasoning", "tool", "parser-plugin",
    "prefill", "decode", "graph-alias", "allocator", "allocator-alias", "duplicate", "host-override",
])
def test_unsafe_or_wrong_configuration_rejected_before_host_activity(setup, problem):
    _, config, case = setup
    spec = config["engines"]["sglang-r7"]
    args = spec["args"]
    if problem == "image": spec["image"] = "sha256:" + "a" * 64
    elif problem == "engine": spec["kind"] = "vllm"
    elif problem == "extra-engine": config["engines"]["another"] = copy.deepcopy(spec)
    elif problem == "mtp": case["mtp"] = 1
    elif problem == "fraction": config["round7_sglang_static_fraction"] = 0.85
    elif problem == "reserve": config["limits"]["reserve_gib"] = 5
    elif problem == "live": config["limits"]["min_available_gib"] = 3
    elif problem == "release": config["limits"]["release_tolerance_gib"] = 4
    elif problem == "timeout": config["limits"]["startup_timeout_s"] = 0
    elif problem == "resident": case["resident_gib"] = -1
    elif problem == "pool": args[args.index("--max-total-tokens") + 1] = "2048"
    elif problem == "mamba": args[args.index("--max-mamba-cache-size") + 1] = "8"
    elif problem == "reasoning": case["reasoning_parser"] = "auto"
    elif problem == "tool": case["tool_call_parser"] = "auto"
    elif problem == "parser-plugin": args += ["--tool-parser-plugin", "/tmp/plugin.py"]
    elif problem == "prefill": args[args.index("--cuda-graph-backend-prefill") + 1] = "full"
    elif problem == "decode": args[args.index("--cuda-graph-backend-decode") + 1] = "disabled"
    elif problem == "graph-alias": args += ["--cuda-graph-conf", "{}"]
    elif problem == "allocator": spec["env"] = ["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"]
    elif problem == "allocator-alias": spec["env"] += ["PYTORCH_ALLOC_CONF=expandable_segments:True"]
    elif problem == "duplicate": case["server_args"] = ["--max-total-tokens", "16384"]
    elif problem == "host-override": args += ["--host", "0.0.0.0"]
    cases = [] if problem == "empty" else [case, case] if problem == "two" else None
    with serve.extension(), pytest.raises(ValueError):
        serve.frozen.configuration(*inputs(setup, cases))


def test_fraction_is_inaccessible_before_successful_validation_and_after_later_failure(setup):
    paths = inputs(setup)
    with serve.extension():
        with pytest.raises(ValueError, match="validated"):
            serve.frozen.engines.memory_fraction(1, 2)
        serve.frozen.configuration(*paths)
        assert serve.frozen.engines.memory_fraction(1, 2) == 0.94
        setup[1]["round7_sglang_static_fraction"] = 0.85
        with pytest.raises(ValueError):
            serve.frozen.configuration(*inputs(setup))
        with pytest.raises(ValueError, match="validated"):
            serve.frozen.engines.memory_fraction(1, 2)


def test_configuration_identity_is_immutable_and_does_not_claim_evaluation(setup):
    paths = inputs(setup)
    before = tuple(path.read_bytes() for path in paths)
    with serve.extension():
        config, _ = serve.frozen.configuration(*paths)
    identity = config["round7_service"]
    for path in (serve.SOURCE, serve.FROZEN_SOURCE, serve.evaluation.SOURCE,
                 serve.evaluation.CAPACITY_SOURCE, serve.stage.SOURCE, serve.stage.LAUNCHER):
        assert identity["source_sha256"][str(path)] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert identity["context"] == 16384 and identity["concurrency"] == 1
    assert identity["static_fraction"] == 0.94 and identity["benchmark_requests"] == 0
    assert "stage_identity" not in config and "coding_agent" not in config
    assert tuple(path.read_bytes() for path in paths) == before


@pytest.mark.parametrize("entrypoint,error", [("main", RuntimeError("failure")),
                                            ("main", KeyboardInterrupt()),
                                            ("run_service", RuntimeError("failure"))])
def test_scoped_references_restore_after_frozen_entrypoint_failure(monkeypatch, entrypoint, error):
    original = references()

    def failing(*args, **kwargs):
        assert references() != original
        raise error

    monkeypatch.setattr(serve.frozen, entrypoint, failing)
    with pytest.raises(type(error)):
        getattr(serve, entrypoint)("sentinel")
    assert references() == original


def test_frozen_manifest_retains_service_identity_and_original_lifecycle_boundary(setup, monkeypatch):
    paths = inputs(setup)
    out = setup[0] / "service"
    monkeypatch.setattr(serve.frozen.runner, "exclusive_port", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(serve.frozen.runtime, "port_available", lambda _: True)
    monkeypatch.setattr(serve.frozen.runtime, "managed_containers", lambda: [])
    monkeypatch.setattr(serve.frozen.runtime, "gpu_healthy", lambda: True)
    monkeypatch.setattr(serve.frozen.runtime, "snapshot", lambda: {"mock_host": True})
    calls = []

    def lifecycle(config, case, directory, port, initial):
        calls.append((config, case, directory, port, initial))
        return {"returncode": 0, "mocked_lifecycle": True}

    monkeypatch.setattr(serve.frozen, "lifecycle", lifecycle)
    original = references()
    result = serve.run_service(*paths, out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert result == {"returncode": 0, "mocked_lifecycle": True} and len(calls) == 1
    assert manifest["config"]["round7_service"]["source_sha256"][str(serve.SOURCE)] == serve.stage.frozen.digest(serve.SOURCE)
    assert manifest["case"]["tool_call_parser"] == "qwen3_coder"
    assert manifest["context"] == 16384 and manifest["concurrency"] == 1
    assert references() == original


def test_cli_delegates_once_and_returns_frozen_exit_code(monkeypatch):
    calls = []
    original = references()

    def fake_main(argv):
        calls.append(argv)
        assert references() != original
        return 130

    monkeypatch.setattr(serve.frozen, "main", fake_main)
    assert serve.main(["--help"]) == 130 and calls == [["--help"]]
    assert references() == original

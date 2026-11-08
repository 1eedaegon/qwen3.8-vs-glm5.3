"""CPU-only tests: no benchmark server, container, or GPU activity is permitted."""
import asyncio
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


SPEC = importlib.util.spec_from_file_location("round6_test_stage", Path(__file__).with_name("stage.py"))
stage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage)


@pytest.fixture(autouse=True)
def no_external_processes(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail("CPU-only extension tests must not start external processes")
    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)


@pytest.fixture
def setup(tmp_path):
    target, draft = tmp_path / "target.gguf", tmp_path / "draft.gguf"
    target.write_bytes(b"target-weights")
    draft.write_bytes(b"draft-weights")
    config = {
        "runtimes": {"llama": {"command": [sys.executable, "-m", "thorbench.containers",
                    "--image", "sha256:" + "a" * 64, "--store", str(tmp_path)]}},
        "models": {"qwen": {"artifacts": {"iq3": str(target), "mtp": str(draft)}}},
        "limits": {"reserve_gib": 6, "min_available_gib": 4, "release_tolerance_gib": 3,
                   "max_hours": 2, "max_runs": 12},
        "round6_speculation": {"method": "dflash", "draft_path": str(draft),
                               "draft_sha256": hashlib.sha256(draft.read_bytes()).hexdigest()},
    }
    case = {"id": "qwen-dflash3", "model": "qwen", "artifact": "iq3", "mtp": 3,
            "spec_method": "dflash", "kv": "f16", "load": "mmap", "lazy": "off",
            "flash": "on", "moe": "gpu", "ubatch": 512, "threads": 14,
            "server_args": [], "reasoning_parser": "template-native"}
    return tmp_path, config, case


def configured(setup, mode="screen"):
    root, config, case = setup
    config_path, cases_path = root / "config.json", root / "cases.json"
    config_path.write_text(json.dumps(config))
    cases_path.write_text(json.dumps([case]))
    with stage.extension():
        return stage.frozen.configuration(config_path, cases_path, mode, 1,
                                           stage.frozen.chatrun.DEFAULT_SCRIPT)


@pytest.mark.parametrize("method,count", [("none", 0), ("mtp", 1), ("dflash", 3), ("dflash", 8)])
def test_method_changes_only_generated_spec_type(setup, method, count):
    _, config, case = setup
    config["round6_speculation"]["method"] = method
    if method == "none":
        config["round6_speculation"].update(draft_path=None, draft_sha256=None)
    case.update(spec_method=method, mtp=count)
    original = stage.frozen.runner.command_for
    before = copy.deepcopy(config), copy.deepcopy(case)
    expected = original(config, case, 18080, 1024, 1)
    with stage.extension():
        actual = stage.frozen.runner.command_for(config, case, 18080, 1024, 1)
    if method == "dflash":
        position = expected.index("--spec-type") + 1
        expected = expected[:position] + ["draft-dflash"] + expected[position + 1:]
    assert actual == expected
    assert (config, case) == before
    assert stage.frozen.runner.command_for is original


def test_draft_is_counted_by_unchanged_preflight(setup):
    _, config, case = setup
    target_bytes = Path(config["models"]["qwen"]["artifacts"]["iq3"]).stat().st_size
    draft_bytes = Path(config["round6_speculation"]["draft_path"]).stat().st_size
    available = 6 * 2**30 + target_bytes
    with stage.extension():
        assert "memory gate" in stage.frozen.runner.preflight(config, case, available)
        assert stage.frozen.runner.preflight(config, case, available + draft_bytes) is None


def test_missing_draft_is_rejected_before_lifecycle(setup):
    Path(setup[1]["round6_speculation"]["draft_path"]).unlink()
    with pytest.raises(ValueError, match="draft"):
        configured(setup)


@pytest.mark.parametrize("problem", ["hash", "path", "method", "mixed", "count-zero", "count-bool",
                                    "count-large", "resident", "engine", "relative", "outside-store"])
def test_invalid_identity_or_bypass_is_rejected(setup, problem):
    root, config, case = setup
    spec = config["round6_speculation"]
    if problem == "hash": spec["draft_sha256"] = "0" * 64
    if problem == "path": spec["draft_path"] = str(root / "different.gguf")
    if problem == "method": spec["method"] = "automatic"
    if problem == "mixed": case["spec_method"] = "mtp"
    if problem == "count-zero": case["mtp"] = 0
    if problem == "count-bool": case["mtp"] = True
    if problem == "count-large": case["mtp"] = 9
    if problem == "resident": case["resident_gib"] = 1
    if problem == "engine": case["engine"] = "vllm"
    if problem == "relative": spec["draft_path"] = "draft.gguf"
    if problem == "outside-store": config["runtimes"]["llama"]["command"][-1] = str(root / "other")
    with pytest.raises(ValueError):
        configured(setup)


@pytest.mark.parametrize("flag", ["--spec-type", "--spec-type=draft-mtp", "--model-draft",
                                 "--spec-default", "--draft-max", "--gpu-layers-draft",
                                 "-md", "-md=other.gguf", "-ngld", "-ctkd", "-hfd"])
@pytest.mark.parametrize("location", ["case", "runtime"])
def test_external_speculation_overrides_are_rejected(setup, flag, location):
    _, config, case = setup
    if location == "case": case["server_args"] = [flag, "bad"]
    else: config["runtimes"]["llama"]["command"] += [flag, "bad"]
    with pytest.raises(ValueError, match="override"):
        configured(setup)


@pytest.mark.parametrize("count", [1, 3])
def test_none_requires_zero_count_and_no_draft_identity(setup, count):
    _, config, case = setup
    config["round6_speculation"]["method"] = "none"
    case.update(spec_method="none", mtp=count)
    with pytest.raises(ValueError):
        configured(setup)
    case["mtp"] = 0
    with pytest.raises(ValueError, match="none"):
        configured(setup)


def test_configuration_fingerprints_extension_and_retains_frozen_protocol(setup, monkeypatch):
    original = copy.deepcopy(setup[1])
    config, cases = configured(setup)
    assert config["benchmark"] == {**stage.frozen.PROTOCOL, "repeats": 1}
    assert config["round6_extension"]["source_sha256"] == stage.sha256(stage.SOURCE)
    assert config["round6_speculation"] == original["round6_speculation"]
    assert setup[1] == original and cases[0]["spec_method"] == "dflash"
    alternate = setup[0] / "changed-extension.py"
    alternate.write_text("changed extension identity")
    monkeypatch.setattr(stage, "SOURCE", alternate)
    changed, _ = configured(setup)
    assert changed["round6_extension"] != config["round6_extension"]


@pytest.mark.parametrize("generated", [["--spec-type", "draft-mtp", "--spec-type", "draft-mtp"],
                                      ["--spec-type"], ["--spec-type", "draft-simple"], []])
def test_unexpected_frozen_command_shape_fails_closed(setup, monkeypatch, generated):
    monkeypatch.setattr(stage.frozen.runner, "command_for", lambda *args: generated)
    with stage.extension(), pytest.raises(ValueError, match="generated"):
        stage.frozen.runner.command_for(setup[1], setup[2], 18080, 1024, 1)


def test_context_restores_both_references_even_on_interrupt():
    original_config, original_command = stage.frozen.configuration, stage.frozen.runner.command_for
    original_measure = stage.frozen.adapter.measure
    with pytest.raises(KeyboardInterrupt), stage.extension():
        assert stage.frozen.configuration is not original_config
        assert stage.frozen.runner.command_for is not original_command
        assert stage.frozen.adapter.measure is not original_measure
        raise KeyboardInterrupt
    assert stage.frozen.configuration is original_config
    assert stage.frozen.runner.command_for is original_command
    assert stage.frozen.adapter.measure is original_measure


def test_cli_delegates_without_own_lifecycle(monkeypatch):
    original = stage.frozen.runner.command_for
    def fake_main(argv):
        assert argv == ["--help"]
        assert stage.frozen.runner.command_for is not original
        return 7
    monkeypatch.setattr(stage.frozen, "main", fake_main)
    assert stage.main(["--help"]) == 7
    assert stage.frozen.runner.command_for is original


@pytest.mark.parametrize("mode", ["screen", "coding"])
def test_custom_evaluation_cannot_change_screen_or_coding(setup, mode):
    _, config, case = setup
    config.update(round6_evaluation=True, stage_identity={"mode": mode})
    with pytest.raises(ValueError, match="chat"):
        stage.configuration(lambda: (config, [case]))


@pytest.mark.parametrize("value", [1, "true", {}, []])
def test_evaluation_switch_requires_boolean(setup, value):
    setup[1]["round6_evaluation"] = value
    with pytest.raises(ValueError, match="boolean"):
        configured(setup)


def test_custom_chat_identity_and_dispatch_are_scoped(setup, monkeypatch):
    _, config, case = setup
    config["round6_evaluation"] = True
    case["server_args"] = ["--jinja"]
    calls = []
    async def measured(url, model, received, script, directory):
        calls.append((url, model, received["round6_evaluation_identity"]))
        return {"summary": {"valid": True, "measured_requests": 18}}
    identity = {"source_sha256": "fixed", "expected_requests": 18}
    monkeypatch.setattr(stage, "load_evaluation", lambda: SimpleNamespace(identity=lambda: identity, measure=measured))
    prepared, _ = configured(setup, "chat")
    assert prepared["round6_evaluation_identity"] == identity
    original = stage.frozen.adapter.measure
    with stage.extension():
        result = asyncio.run(stage.frozen.adapter.measure("http://fake", "qwen", prepared, None, setup[0]))
    assert result["summary"]["measured_requests"] == 18 and len(calls) == 1
    assert stage.frozen.adapter.measure is original


def test_evaluator_source_change_fails_before_requests(setup, monkeypatch):
    async def forbidden(*args):
        pytest.fail("changed evaluator must never send requests")
    monkeypatch.setattr(stage, "load_evaluation", lambda: SimpleNamespace(identity=lambda: {"source": "new"}, measure=forbidden))
    config = {**setup[1], "round6_evaluation": True,
              "stage_identity": {"mode": "chat"}, "round6_evaluation_identity": {"source": "old"}}
    with stage.extension(), pytest.raises(ValueError, match="changed"):
        asyncio.run(stage.frozen.adapter.measure("http://fake", "qwen", config, None, setup[0]))


def test_normal_measurement_including_coding_keeps_original_adapter(monkeypatch):
    calls = []
    async def original(*args):
        calls.append(args)
        return {"coding": "unchanged"}
    monkeypatch.setattr(stage.frozen.adapter, "measure", original)
    with stage.extension():
        result = asyncio.run(stage.frozen.adapter.measure("http://fake", "qwen", {"coding_agent": {}}, None, None))
    assert result == {"coding": "unchanged"} and len(calls) == 1
    assert stage.frozen.adapter.measure is original

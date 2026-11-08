"""CPU-only contracts for the SGLang screen argument bridge."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import httpx
import pytest


SPEC = importlib.util.spec_from_file_location("round7_test_stage", Path(__file__).with_name("stage.py"))
stage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage)
PIN = "sha256:" + "a" * 64


@pytest.fixture(autouse=True)
def no_external_activity(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail("wrapper tests cannot run processes, HTTP, models, or recovery")
    for name in ("Popen", "run"):
        monkeypatch.setattr(subprocess, name, denied)
    monkeypatch.setattr(httpx, "AsyncClient", denied)
    monkeypatch.setattr(stage.frozen.runner, "recover_memory", denied)
    monkeypatch.setattr(stage.frozen.runner, "execute", denied)


@pytest.fixture
def setup():
    spec = {"kind": "sglang", "image": PIN, "env": [],
            "args": ["--attention-backend", "triton"]}
    config = {"engines": {"sg": spec}, "models": {"qwen": {"artifacts": {"nvfp4": "/store/model"}}},
              "limits": {"reserve_gib": 6, "min_available_gib": 4, "release_tolerance_gib": 3,
                         "max_hours": 2, "max_runs": 1}, "engine_store": "/store", "engine_cache": "/cache"}
    case = {"id": "qwen-sg", "model": "qwen", "engine": "sg", "artifact": "nvfp4",
            "kv": "auto", "mtp": 0, "server_args": ["--chunked-prefill-size", "512"]}
    return config, case


def prepared(tmp_path, setup):
    config, case = setup
    source, cases = tmp_path / "config.json", tmp_path / "cases.json"
    source.write_text(json.dumps(config))
    cases.write_text(json.dumps([case]))
    with stage.extension():
        result = stage.frozen.configuration(source, cases, "screen", 1, Path("unused.sh"))
    return result, source, cases


def argv(setup, original=None):
    config, case = setup
    return stage.command(original or stage.engines.command, config["engines"]["sg"], case,
                         "/store/model", 18080, 1024, 1, 0.8, "/store", "/cache")


def test_frozen_rejects_args_but_bridge_retains_them_without_mutation(setup, tmp_path):
    before = copy.deepcopy(setup)
    with pytest.raises(ValueError, match="ignores extra args"):
        stage.frozen.validate_case(*setup, "screen")
    (config, cases), _, _ = prepared(tmp_path, setup)
    assert setup == before
    assert config["engines"] == before[0]["engines"] and cases == [before[1]]
    assert config["benchmark"] == {**stage.frozen.PROTOCOL, "repeats": 1}


def test_validation_copy_changes_only_selected_sglang_args(setup):
    config, case = setup
    config = {**config, "engines": {**config["engines"], "other": {"args": ["keep"]}}}
    observed = []
    stage.validate_case(lambda *a: observed.append(a), config, case, "screen")
    received, selected, mode = observed[0]
    assert received["engines"]["sg"]["args"] == [] and selected["server_args"] == []
    assert received["engines"]["other"] == {"args": ["keep"]}
    assert received["models"] == config["models"] and mode == "screen"
    assert config["engines"]["sg"]["args"] and case["server_args"]


@pytest.mark.parametrize("value", [None, "--bad", ("--bad",), [1], ["bad\0argument"]])
@pytest.mark.parametrize("location", ["spec", "case"])
def test_non_string_lists_and_nul_rejected_before_frozen(setup, value, location):
    config, case = setup
    if location == "spec": config["engines"]["sg"]["args"] = value
    else: case["server_args"] = value
    with pytest.raises(ValueError, match="args"):
        stage.validate_case(lambda *a: pytest.fail("must reject first"), config, case, "screen")


@pytest.mark.parametrize("flag", sorted(stage.frozen.RESERVED))
@pytest.mark.parametrize("form", ["separate", "equals"])
def test_protocol_owned_flags_rejected_in_both_locations(setup, flag, form):
    config, case = setup
    values = [flag, "changed"] if form == "separate" else [flag + "=changed"]
    for location in ("spec", "case"):
        altered = copy.deepcopy((config, case))
        if location == "spec": altered[0]["engines"]["sg"]["args"] = values
        else: altered[1]["server_args"] = values
        with pytest.raises(ValueError, match="protocol"):
            stage.validate_case(stage.frozen.validate_case, *altered, "screen")


@pytest.mark.parametrize("flag", ["--speculative-algorithm", "--speculative-num-steps",
                                  "--speculative-eagle-topk", "--speculative-num-draft-tokens"])
def test_case_owned_speculation_cannot_be_overridden(setup, flag):
    setup[1]["server_args"] = [flag, "2"]
    with pytest.raises(ValueError, match="protocol"):
        argv(setup)


@pytest.mark.parametrize("flag", ["--por=18081", "--context-l", "-p18081", "--speculative-num-d=2"])
def test_protocol_option_abbreviations_cannot_bypass_validation(setup, flag):
    setup[1]["server_args"] = [flag]
    with pytest.raises(ValueError, match="protocol"):
        argv(setup)


@pytest.mark.parametrize("mtp", [0, 2])
def test_real_sglang_command_appends_args_once_and_preserves_baseline(setup, mtp):
    config, case = setup
    case["mtp"] = mtp
    before = copy.deepcopy(setup)
    baseline = stage.engines.command(config["engines"]["sg"], case, "/store/model", 18080,
                                     1024, 1, 0.8, "/store", "/cache")
    actual = argv(setup)
    assert actual == baseline + config["engines"]["sg"]["args"] + case["server_args"]
    assert actual.count("--attention-backend") == actual.count("--chunked-prefill-size") == 1
    assert setup == before


@pytest.mark.parametrize("kind", ["vllm", "shell"])
def test_other_engine_commands_are_delegated_unchanged(setup, kind):
    setup[0]["engines"]["sg"]["kind"] = kind
    expected = ["already", "complete"]
    assert argv(setup, lambda *a: expected) is expected


@pytest.mark.parametrize("mode,kind", [("chat", "sglang"), ("coding", "sglang"), ("screen", "vllm")])
def test_other_validation_is_delegated_without_copying(setup, mode, kind):
    config, case = setup
    config["engines"]["sg"]["kind"] = kind
    calls = []
    stage.validate_case(lambda *a: calls.append(a), config, case, mode)
    assert calls[0][0] is config and calls[0][1] is case and calls[0][2] == mode


@pytest.mark.parametrize("duplicate", ["--trust-remote-code", "--attention-backend=other"])
def test_duplicate_base_or_extra_options_fail_closed(setup, duplicate):
    setup[1]["server_args"] = [duplicate]
    with pytest.raises(ValueError, match="duplicate"):
        argv(setup)


@pytest.mark.parametrize("problem", ["id", "model", "artifact", "mtp", "image", "env", "limits"])
def test_original_validation_and_safeguards_are_still_enforced(setup, tmp_path, problem):
    config, case = setup
    if problem == "id": case["id"] = "../escape"
    if problem == "model": case["model"] = "other"
    if problem == "artifact": case["artifact"] = "missing"
    if problem == "mtp": case["mtp"] = True
    if problem == "image": config["engines"]["sg"]["image"] = "unpinned:latest"
    if problem == "env": config["engines"]["sg"]["env"] = "not-a-list"
    if problem == "limits": config["limits"]["reserve_gib"] = 1
    with pytest.raises(ValueError): prepared(tmp_path, setup)


def test_source_and_protocol_identity_added_without_replacing_frozen_identity(setup, tmp_path, monkeypatch):
    (config, _), source, cases = prepared(tmp_path, setup)
    identity = config["round7_extension"]
    assert identity["source_sha256"] == hashlib.sha256(stage.SOURCE.read_bytes()).hexdigest()
    assert identity["frozen_stage_sha256"] == stage.frozen.digest(stage.FROZEN_SOURCE)
    assert identity["launcher_sha256"] == stage.frozen.digest(stage.LAUNCHER)
    assert identity["screen_protocol"] == stage.frozen.PROTOCOL
    assert config["stage_identity"]["config_sha256"] == stage.frozen.digest(source)
    assert config["stage_identity"]["cases_sha256"] == stage.frozen.digest(cases)
    alternate = tmp_path / "changed.py"
    alternate.write_text("changed source")
    monkeypatch.setattr(stage, "SOURCE", alternate)
    (changed, _), _, _ = prepared(tmp_path, setup)
    assert changed["round7_extension"]["source_sha256"] != identity["source_sha256"]


@pytest.mark.parametrize("interrupt", [False, True])
def test_command_patch_is_confined_to_screen_jobs_and_always_restored(setup, monkeypatch, interrupt):
    original = stage.engines.command
    outer = []
    def jobs(config, *args, **kwargs):
        assert stage.engines.command is not outer[0]
        if interrupt: raise KeyboardInterrupt
        return stage.engines.command(setup[0]["engines"]["sg"], setup[1], "/model", 18080,
                                    1024, 1, 0.8, "/store", "/cache")
    monkeypatch.setattr(stage.frozen.runner, "run_jobs", jobs)
    with stage.extension():
        outer.append(stage.engines.command)
        assert outer[0] is not original
        config = {**setup[0], "stage_identity": {"mode": "screen"}}
        if interrupt:
            with pytest.raises(KeyboardInterrupt): stage.frozen.runner.run_jobs(config)
        else:
            assert stage.frozen.runner.run_jobs(config)[-2:] == setup[1]["server_args"]
        assert stage.engines.command is outer[0]
    assert stage.frozen.runner.run_jobs is jobs
    assert stage.engines.command is original


@pytest.mark.parametrize("mode", ["chat", "coding"])
def test_native_adapter_adds_sglang_arguments_exactly_once(setup, monkeypatch, tmp_path, mode):
    config, case = setup
    script = tmp_path / "script.sh"
    script.write_text("unused")
    config = {**config, "stage_identity": {"mode": mode},
              "chat_replay": {"script_sha256": stage.frozen.digest(script)}}
    case = {**case, "reasoning_parser": None}
    runner = stage.frozen.runner
    monkeypatch.setattr(stage.engines, "preflight", lambda *a: None)
    monkeypatch.setattr(runner, "reusable_memory", lambda *a: 100 * 2**30)
    monkeypatch.setattr(runner, "parse_total_memory", lambda: 128 * 2**30)
    monkeypatch.setattr(runner, "write_json", lambda *a: None)
    monkeypatch.setattr(runner, "execute", lambda *a, **k: a[6])
    with stage.extension():
        actual = stage.frozen.adapter.launch(config, case, 18080, tmp_path, 1, script)
    assert actual.count("--attention-backend") == actual.count("--chunked-prefill-size") == 1
    assert actual[1] == str(stage.LAUNCHER) and "thorbench.containers" not in actual[:3]


def test_non_screen_jobs_do_not_patch_command(setup):
    original = stage.engines.command
    def jobs(config):
        assert stage.engines.command is original
        return 9
    assert stage.run_jobs(jobs, {"stage_identity": {"mode": "coding"}}) == 9


def test_extension_restores_all_references_after_exception():
    original = stage.frozen.configuration, stage.frozen.validate_case, stage.frozen.runner.run_jobs, stage.engines.command
    with pytest.raises(RuntimeError), stage.extension():
        raise RuntimeError("interrupted preparation")
    assert (stage.frozen.configuration, stage.frozen.validate_case, stage.frozen.runner.run_jobs,
            stage.engines.command) == original


def test_sglang_launcher_rewrite_preserves_python_and_arguments(setup):
    config, case = setup
    generated = ["/pinned/python", "-m", "thorbench.containers", "--image", PIN,
                 "--engine", "--", "-m", "sglang.launch_server"]
    before = list(generated)
    actual = stage.launch_command(lambda *a: generated, config["engines"]["sg"], case)
    assert actual == ["/pinned/python", str(stage.LAUNCHER), *generated[3:]]
    assert generated == before


@pytest.mark.parametrize("kind", ["vllm", "shell"])
def test_launcher_rewrite_does_not_touch_other_engines(setup, kind):
    generated = ["unchanged"]
    assert stage.launch_command(lambda *a: generated, {"kind": kind}, setup[1]) is generated


@pytest.mark.parametrize("generated", [[], ["python", "wrong.py"],
    ["python", "-m", "thorbench.containers", "--", "server"],
    ["python", "-m", "thorbench.containers", "--engine", "server"]])
def test_unexpected_container_launcher_layout_is_rejected(setup, generated):
    with pytest.raises(ValueError, match="launcher"):
        stage.launch_command(lambda *a: generated, setup[0]["engines"]["sg"], setup[1])


@pytest.mark.parametrize("code", [0, 1, 2, 130])
def test_cli_preserves_frozen_return_code_and_restores(monkeypatch, code):
    original = stage.frozen.configuration
    def main(argv):
        assert argv == ["--example"] and stage.frozen.configuration is not original
        return code
    monkeypatch.setattr(stage.frozen, "main", main)
    assert stage.main(["--example"]) == code
    assert stage.frozen.configuration is original


def test_real_cli_rejects_reserved_args_before_any_model_activity(setup, tmp_path):
    setup[1]["server_args"] = ["--port=18081"]
    source, cases = tmp_path / "config.json", tmp_path / "cases.json"
    source.write_text(json.dumps(setup[0])); cases.write_text(json.dumps([setup[1]]))
    assert stage.main(["--config", str(source), "--cases", str(cases), "--out", str(tmp_path / "out"),
                       "--mode", "screen"]) == 2

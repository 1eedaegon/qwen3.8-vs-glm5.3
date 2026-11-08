import json
import contextlib
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest

from thorbench import refine


def test_config_uses_fixed_inputs_and_preserves_source(tmp_path):
    source = tmp_path / "manifest.json"
    original = {"models": {}, "limits": {"max_hours": 168},
                "benchmark": {"repeats": 3, "seed": 20261104},
                "runtimes": {"llama": {"command": ["old-python", "-m", "thorbench.containers"]}}}
    source.write_text(json.dumps({"config": original}))
    config = refine.measured_config(source, requests=6, repeats=3)
    assert config["benchmark"]["fixed_seed"] is True
    assert config["benchmark"]["requests_per_slot"] == 6
    assert config["benchmark"]["fresh_connections"] is True
    assert json.loads(source.read_text())["config"] == original


def make_record(case, repeat, speed, status="ok"):
    return {"case": {"id": case}, "repeat": repeat, "status": status,
            "workload": {"id": "p512-o256-c1", "concurrency": 1},
            "summary": {"valid": status == "ok", "concurrency": 1,
                        "e2e_tps_median": speed, "ttft_p50_s": .6}}


def test_finalist_requires_three_valid_independent_restarts():
    rows = [make_record("winner", i, 39+i) for i in (1, 2, 3)]
    rows += [make_record("incomplete", 1, 99)]
    assert refine.finalist(rows) == "winner"
    with pytest.raises(ValueError, match="three"):
        refine.finalist([make_record("duplicate", 1, 99)] * 3)


def test_report_does_not_promote_high_median_over_failed_restart(tmp_path):
    stage = tmp_path / "screen" / "state"
    stage.mkdir(parents=True)
    for i, speed in enumerate([35.1, 43.6, 41.4], 1):
        (stage / f"r{i}.json").write_text(json.dumps(make_record("candidate", i, speed)))
    refine.write_report(tmp_path)
    text = (tmp_path / "report.md").read_text()
    assert "41.4" in text and "35.1 / 43.6 / 41.4" in text
    assert "NO" in text and "YES" not in text


def test_report_preserves_failed_ladder_evidence(tmp_path):
    folder = tmp_path / "verify"
    folder.mkdir()
    (folder / "edge.json").write_text(json.dumps({"runtime": "edge", "ok": False,
        "steps": [{"step": "build", "status": "failed", "detail": "unsupported architecture"}]}))
    refine.write_report(tmp_path)
    assert "unsupported architecture" in (tmp_path / "report.md").read_text()


def test_screen_candidates_are_bounded_to_the_relevant_four():
    cases = refine.qwen_cases()
    assert len(cases) == 4
    assert {c["mtp"] for c in cases} == {0, 3, 4}
    assert any(c.get("server_args") == ["-cc.cudagraph_capture_sizes=[1,2,4,5,8]"] for c in cases)


@pytest.fixture
def isolated_cli(monkeypatch):
    monkeypatch.setattr(refine, "MemoryPolicy", contextlib.nullcontext)
    monkeypatch.setattr(refine, "capture", lambda *a, **kw: pytest.fail("unexpected Docker command"))


@pytest.mark.parametrize("phase", ["qwen-screen", "qwen-full", "qwen-mtp5", "gguf", "fp4-local"])
@pytest.mark.parametrize("status,valid,expected", [("ok", True, 0), ("ok", False, 1), ("failed", False, 1)])
def test_main_dispatches_benchmark_and_reports_failed_results(tmp_path, monkeypatch, isolated_cli,
                                                           phase, status, valid, expected):
    calls = []
    def execute(args):
        calls.append((args.phase, args.requests, args.repeats))
        return [{"status": status, "summary": {"valid": valid}}]
    handler = "qwen_phase" if phase.startswith("qwen-") else "fp4_local_phase" if phase == "fp4-local" else "gguf_phase"
    monkeypatch.setattr(refine, handler, execute)
    assert refine.main(["--phase", phase, "--out", str(tmp_path), "--requests", "2"]) == expected
    assert calls == [(phase, 2, 3)]
    assert (tmp_path / "report.md").exists()


@pytest.mark.parametrize("ok,expected", [(True, 0), (False, 1)])
def test_main_returns_failed_verification_status(tmp_path, monkeypatch, isolated_cli, ok, expected):
    monkeypatch.setattr(refine, "retry_phase", lambda args: {"ok": ok})
    assert refine.main(["--phase", "edge-setup", "--out", str(tmp_path)]) == expected


@pytest.mark.parametrize("error,code", [(KeyboardInterrupt(), 130), (refine.GpuError("GPU lost"), 2),
                                      (refine.ReleaseError("unreleased memory"), 2)])
def test_main_preserves_report_and_error_on_interruption_or_host_failure(tmp_path, monkeypatch,
                                                                      isolated_cli, error, code):
    def fail(args):
        raise error
    monkeypatch.setattr(refine, "qwen_phase", fail)
    assert refine.main(["--phase", "qwen-screen", "--out", str(tmp_path)]) == code
    assert (tmp_path / "report.md").exists()
    if code == 2:
        saved = json.loads((tmp_path / "error-qwen-screen.json").read_text())
        assert str(error) in saved["reason"]
        assert str(error) in (tmp_path / "report.md").read_text()


def test_report_only_does_not_change_host_and_restores_signal_handler(tmp_path, monkeypatch):
    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(refine, "MemoryPolicy", lambda: pytest.fail("report must not change host policy"))
    try:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        assert refine.main(["--phase", "report", "--out", str(tmp_path)]) == 0
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, previous)


@pytest.mark.parametrize("flag,value", [("--requests", "0"), ("--repeats", "-1"), ("--port", "80")])
def test_invalid_cli_limits_fail_before_creating_output(tmp_path, flag, value):
    out = tmp_path / "untouched"
    with pytest.raises(SystemExit) as stopped:
        refine.main(["--phase", "report", "--out", str(out), flag, value])
    assert stopped.value.code == 2
    assert not out.exists()


@pytest.mark.parametrize("resume", [False, True])
def test_benchmark_uses_new_directory_or_matching_resume_and_reports_failures(tmp_path, monkeypatch, resume):
    destination, reports, calls = tmp_path / "candidate", [], []
    if resume:
        destination.mkdir()
        (destination / "manifest.json").write_text("{}")
    monkeypatch.setattr(refine, "capture", lambda *a, **kw: {"returncode": 1, "output": "missing"})
    monkeypatch.setattr(refine, "report", lambda path: reports.append(path))
    def fail(config, out, **kwargs):
        calls.append(kwargs)
        out.mkdir(exist_ok=True)
        (out / "manifest.json").write_text("{}")
        raise RuntimeError("interrupted benchmark")
    monkeypatch.setattr(refine, "run", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        refine.benchmark({}, [{"id": "candidate"}], tmp_path, "candidate", "screen", 18080)
    assert calls[0]["resume"] is resume
    assert reports == [destination]
    assert (tmp_path / "report.md").exists()


def test_active_download_blocks_benchmark_before_server_start(tmp_path, monkeypatch):
    monkeypatch.setattr(refine, "capture", lambda *a, **kw: {"output": "true\n"})
    monkeypatch.setattr(refine, "run", lambda *a, **kw: pytest.fail("benchmark overlaps download"))
    with pytest.raises(RuntimeError, match="download is active"):
        refine.benchmark({}, [], tmp_path, "candidate", "screen", 18080)


@pytest.mark.parametrize("phase,count,suite", [("qwen-screen", 4, "screen"), ("qwen-full", 2, "full"),
                                              ("qwen-mtp5", 1, "screen")])
def test_qwen_phase_selects_correct_candidates_and_preserves_probe(tmp_path, monkeypatch, phase, count, suite):
    source = tmp_path / "source/manifest.json"
    source.parent.mkdir()
    probe = {"ok": True, "image": "sha256:verified"}
    (source.parent / "engine.json").write_text(json.dumps(probe))
    monkeypatch.setattr(refine, "SOURCE", source)
    monkeypatch.setattr(refine, "measured_config", lambda *a: {})
    winner = refine.qwen_cases()[1]["id"]
    monkeypatch.setattr(refine, "load_records", lambda path: [make_record(winner, i, 41) for i in (1, 2, 3)])
    calls = []
    monkeypatch.setattr(refine, "benchmark", lambda *args: calls.append(args) or [])
    args = SimpleNamespace(phase=phase, out=tmp_path / "out", requests=6, repeats=3, port=18080)
    refine.qwen_phase(args)
    selected = calls[0][1]
    assert len(selected) == count and calls[0][4] == suite
    assert json.loads((args.out / phase / "engine.json").read_text()) == probe
    if phase == "qwen-full":
        assert {case["mtp"] for case in selected} == {0, 3}
    if phase == "qwen-mtp5":
        assert selected[0]["mtp"] == 5
        assert selected[0]["server_args"] == ["--block-size", "48", "-cc.cudagraph_capture_sizes=[1,2,4,6,8]"]


def test_gguf_phase_runs_both_existing_models_and_returns_all_outcomes(tmp_path, monkeypatch):
    configs, calls = [], []
    def config(source, *args):
        configs.append(source)
        return {}
    monkeypatch.setattr(refine, "measured_config", config)
    monkeypatch.setattr(refine, "experiments", lambda config: [
        {"id": "qwen-gguf-baseline"}, {"id": "qwen-gguf-mtp3"}, {"id": "glm-gguf-mtp3"}])
    monkeypatch.setattr(refine, "benchmark", lambda *args: calls.append(args) or [{"stage": args[3]}])
    result = refine.gguf_phase(SimpleNamespace(out=tmp_path, requests=6, repeats=3, port=18080))
    assert result == [{"stage": "qwen-gguf"}, {"stage": "glm-gguf"}]
    assert [call[1][0]["id"] for call in calls] == ["qwen-gguf-mtp3", "glm-gguf-mtp3"]
    assert all(call[4] == "screen" for call in calls)


@pytest.mark.parametrize("phase", ["edge-setup", "edge-qwen"])
def test_edge_retry_validates_checkpoint_only_for_model_phase(tmp_path, monkeypatch, phase):
    checks, calls = [], []
    monkeypatch.setattr(refine, "measured_config", lambda *a: {
        "models": {"qwen": {"artifacts": {"original": "/verified/checkpoint"}}}})
    monkeypatch.setattr(refine.engines, "checkpoint_files", lambda path: checks.append(path))
    monkeypatch.setattr(refine.verify, "edgellm_ladder", lambda *a, **kw: calls.append((a, kw)) or {"ok": True})
    assert refine.retry_phase(SimpleNamespace(out=tmp_path, port=18080, phase=phase))["ok"]
    assert checks == (["/verified/checkpoint"] if phase == "edge-qwen" else [])
    assert calls[0][0][1] == ({"qwen": "/verified/checkpoint"} if phase == "edge-qwen" else {})
    assert calls[0][1]["name"] == phase


@pytest.mark.parametrize("phase", ["strata-qwen", "strata-glm"])
def test_strata_retry_uses_resolved_image_and_selected_ladder(tmp_path, monkeypatch, phase):
    monkeypatch.setattr(refine, "capture", lambda *a, **kw: {"returncode": 0, "output": "sha256:actual\n"})
    calls = []
    monkeypatch.setattr(refine.verify, phase.replace("-", "_") + "_ladder",
                        lambda ctx, image: calls.append(image) or {"ok": False})
    assert not refine.retry_phase(SimpleNamespace(out=tmp_path, port=18080, phase=phase))["ok"]
    assert calls == ["sha256:actual"]


def test_missing_probe_image_stops_strata_without_building(tmp_path, monkeypatch):
    monkeypatch.setattr(refine, "capture", lambda *a, **kw: {"returncode": 1})
    with pytest.raises(RuntimeError, match="probe image is missing"):
        refine.retry_phase(SimpleNamespace(out=tmp_path, port=18080, phase="strata-qwen"))


@pytest.fixture
def fp4_phase_inputs(tmp_path, monkeypatch):
    source = tmp_path / "source/manifest.json"
    source.parent.mkdir()
    original = {"models": {"qwen": {"name": "Qwen", "baseline_artifact": "fp8hybrid",
                                    "artifacts": {"fp8hybrid": "/old/checkpoint"}}},
                "limits": {"max_hours": 168, "reserve_gib": 6},
                "benchmark": {"seed": 20261104, "warmups": 2},
                "runtimes": {"llama": {"command": ["old-python", "-m", "thorbench.containers"]}},
                "engines": {"vllm-nemoclaw": {"image": "old-engine"}}}
    source.write_text(json.dumps({"config": original}))
    probe_file = tmp_path / "runs/campaign/qwen-fp4-local-vllm-b12x/engine.json"
    probe_file.parent.mkdir(parents=True)
    probe = {"ok": True, "image": "sha256:" + "a" * 64, "engine": "vllm-b12x", "kernel_ok": True}
    probe_file.write_text(json.dumps(probe))
    out, store = tmp_path / "out", tmp_path / "store"
    out.mkdir()
    model = {"model": "qwen", "quant": "fp4-local", "revision": "b" * 40}
    (out / "fp4-local-source.json").write_text(json.dumps(model))
    root = store / "models/qwen/fp4-local" / model["revision"]
    (root / "tensors").mkdir(parents=True)
    (root / "config.json").write_text("{}")
    (root / "tokenizer.json").write_text("{}")
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "tensors/one.safetensors"}}))
    (root / "tensors/one.safetensors").write_bytes(b"small-test-weight")
    monkeypatch.setattr(refine, "ROOT", tmp_path)
    monkeypatch.setattr(refine, "SOURCE", source)
    monkeypatch.setattr(refine, "STORE", store)
    return SimpleNamespace(out=out, store=store, root=root, source=source, original=original,
                           probe=probe, probe_file=probe_file)


def test_fp4_phase_uses_nested_checkpoint_pinned_engine_and_fresh_config(fp4_phase_inputs, monkeypatch):
    inputs, calls = fp4_phase_inputs, []
    original_engine = json.loads(json.dumps(refine.engines.ENGINES["vllm-b12x"]))
    monkeypatch.setattr(refine, "benchmark", lambda *args: calls.append(args) or [])
    args = SimpleNamespace(phase="fp4-local", out=inputs.out, requests=6, repeats=3, port=18080)

    refine.fp4_local_phase(args)
    refine.fp4_local_phase(args)

    config, cases, out, name, suite, port = calls[0]
    assert (out, name, suite, port) == (inputs.out, "fp4-local", "screen", 18080)
    assert config["models"]["qwen"]["artifacts"] == {"fp4-local": str(inputs.root)}
    assert config["models"]["qwen"]["baseline_artifact"] == "fp4-local"
    assert config["engines"] == {"vllm-b12x": {**original_engine, "image": inputs.probe["image"]}}
    assert config["engine_store"] == str(inputs.store)
    assert config["engine_cache"] == str(inputs.store / "engine-cache")
    assert config["benchmark"]["fixed_seed"] and config["benchmark"]["fresh_connections"]
    assert config["benchmark"]["requests_per_slot"] == 6 and config["benchmark"]["repeats"] == 3
    assert config["limits"]["reserve_gib"] == 6 and config["benchmark"]["warmups"] == 2
    assert {c["id"] for c in cases} == {"qwen-fp4-local-vllm-b12x-baseline", "qwen-fp4-local-vllm-b12x-mtp3"}
    assert {c["mtp"] for c in cases} == {0, 3}
    assert all(c["resident_gib"] == 70 and c["artifact"] == "fp4-local" and c["kv"] == "auto" for c in cases)
    assert json.loads((inputs.out / "fp4-local/engine.json").read_text()) == inputs.probe
    assert json.loads(inputs.source.read_text())["config"] == inputs.original
    assert refine.engines.ENGINES["vllm-b12x"] == original_engine
    assert calls[1][0] == config and calls[1][0] is not config
    assert calls[1][0]["engines"]["vllm-b12x"]["env"] is not config["engines"]["vllm-b12x"]["env"]


def test_fp4_phase_fails_before_measurement_when_checkpoint_missing(fp4_phase_inputs, monkeypatch):
    inputs = fp4_phase_inputs
    (inputs.root / "tensors/one.safetensors").unlink()
    monkeypatch.setattr(refine, "benchmark", lambda *a: pytest.fail("missing model reached measurement"))
    args = SimpleNamespace(phase="fp4-local", out=inputs.out, requests=6, repeats=3, port=18080)
    with pytest.raises(ValueError, match="missing.*shard"):
        refine.fp4_local_phase(args)
    assert not (inputs.out / "fp4-local/engine.json").exists()


def test_fp4_phase_rejects_unverified_image_before_measurement(fp4_phase_inputs, monkeypatch):
    inputs = fp4_phase_inputs
    inputs.probe_file.write_text(json.dumps({"ok": False, "image": "floating-tag"}))
    monkeypatch.setattr(refine, "benchmark", lambda *a: pytest.fail("unverified image reached measurement"))
    args = SimpleNamespace(phase="fp4-local", out=inputs.out, requests=6, repeats=3, port=18080)
    with pytest.raises(ValueError, match="verified.*image"):
        refine.fp4_local_phase(args)

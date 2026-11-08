import copy
import json

import pytest

from thorbench import optimize


@pytest.fixture
def source(tmp_path):
    config = {
        "runtimes": {"llama": {"command": ["python", "-m", "thorbench.containers"]}},
        "limits": {"max_hours": 12, "max_runs": 100},
        "benchmark": {"seed": 20261104},
        "engine_cache": "/cache",
        "engines": {"vllm-nemoclaw": {
            "image": "sha256:pinned", "kind": "vllm", "args": ["--example"],
            "env": ["VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel,CutlassInt8ScaledMMLinearKernel,CutlassFp8BlockScaledMMKernel",
                    "VLLM_MTP_DRAFT_VOCAB=/opt/draft.npy", "VLLM_PLE_MMAP_PREFETCH=1"]}},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"config": config}))
    return path


def test_cutlass_only_removes_block_kernel_from_disabled_list(source):
    before = source.read_text()
    config, cases = optimize.configuration(source, ["baseline", "cutlass"], 3)
    baseline = config["engines"][cases[0]["engine"]]
    cutlass = config["engines"][cases[1]["engine"]]
    baseline_env = dict(value.split("=", 1) for value in baseline["env"])
    cutlass_env = dict(value.split("=", 1) for value in cutlass["env"])
    assert baseline_env["VLLM_DISABLED_KERNELS"].endswith(",CutlassFp8BlockScaledMMKernel")
    assert cutlass_env == {**baseline_env, "VLLM_DISABLED_KERNELS":
                           "CutlassFP8ScaledMMLinearKernel,CutlassInt8ScaledMMLinearKernel"}
    assert baseline["image"] == cutlass["image"] == "sha256:pinned"
    assert cases[0]["server_args"] == cases[1]["server_args"]
    assert source.read_text() == before


def test_full_vocab_explicitly_overrides_image_default_and_preserves_other_flags(source):
    config, cases = optimize.configuration(source, ["full-vocab"], 1)
    spec = config["engines"][cases[0]["engine"]]
    assert "VLLM_MTP_DRAFT_VOCAB=" in spec["env"]
    assert sum(v.startswith("VLLM_MTP_DRAFT_VOCAB=") for v in spec["env"]) == 1
    assert "VLLM_PLE_MMAP_PREFETCH=1" in spec["env"]
    assert cases[0]["mtp"] == 4


def test_prefetch_and_graph_candidates_change_only_the_declared_factor(source):
    config, cases = optimize.configuration(source, ["prefetch-off", "cg20"], 1)
    assert "VLLM_PLE_MMAP_PREFETCH=0" in config["engines"][cases[0]["engine"]]["env"]
    assert cases[1]["server_args"] == ["-cc.cudagraph_capture_sizes=[1,2,4,5,8,20]"]
    assert config["benchmark"]["fixed_seed"]
    assert config["benchmark"]["fresh_connections"]
    assert config["benchmark"]["requests_per_slot"] == 6
    assert config["limits"]["max_hours"] == 3


@pytest.mark.parametrize("variants,repeats", [([], 1), (["unknown"], 1), (["baseline", "baseline"], 1), (["baseline"], 0)])
def test_invalid_selection_rejected_before_execution(source, variants, repeats):
    with pytest.raises(ValueError):
        optimize.configuration(source, variants, repeats)


def test_environment_override_does_not_mutate_input_or_keep_duplicate_keys():
    original = ["A=1", "B=2", "A=old"]
    saved = copy.deepcopy(original)
    assert optimize.environment(original, {"A": "new", "C": ""}) == ["B=2", "A=new", "C="]
    assert original == saved


def test_main_runs_new_configuration_and_reuses_only_matching_manifest(tmp_path, source, monkeypatch):
    import contextlib
    calls = []
    monkeypatch.setattr(optimize, "MemoryPolicy", contextlib.nullcontext)
    monkeypatch.setattr(optimize, "report", lambda out: None)
    monkeypatch.setattr(optimize, "run", lambda *args, **kw: calls.append((args, kw)) or
                        [{"key": f"qwen-round3-baseline--p512-o256-c1--r{i}", "status": "ok",
                          "summary": {"valid": True}} for i in (1, 2, 3)])
    assert optimize.main(["--source", str(source), "--out", str(tmp_path / "out"),
                          "--variants", "baseline", "--repeats", "3"]) == 0
    assert calls[0][1]["resume"] is False
    assert calls[0][0][0]["benchmark"]["repeats"] == 3


def test_main_does_not_call_partial_budget_result_complete(tmp_path, source, monkeypatch):
    import contextlib
    monkeypatch.setattr(optimize, "MemoryPolicy", contextlib.nullcontext)
    monkeypatch.setattr(optimize, "report", lambda out: None)
    monkeypatch.setattr(optimize, "run", lambda *a, **kw: [
        {"key": "qwen-round3-baseline--p512-o256-c1--r1", "status": "ok", "summary": {"valid": True}}])
    assert optimize.main(["--source", str(source), "--out", str(tmp_path / "out"),
                          "--variants", "baseline", "--repeats", "3"]) == 1


def test_main_reports_failed_measurement_without_promoting_it(tmp_path, source, monkeypatch):
    import contextlib
    monkeypatch.setattr(optimize, "MemoryPolicy", contextlib.nullcontext)
    monkeypatch.setattr(optimize, "report", lambda out: None)
    monkeypatch.setattr(optimize, "run", lambda *a, **k: [{"status": "failed"}])
    assert optimize.main(["--source", str(source), "--out", str(tmp_path / "out"),
                          "--variants", "baseline"]) == 1


def test_resume_does_not_overwrite_original_engine_provenance(tmp_path, source, monkeypatch):
    import contextlib
    out = tmp_path / "out"
    out.mkdir()
    (out / "manifest.json").write_text("{}")
    (out / "engine.json").write_text('{"original": true}')
    (source.parent / "engine.json").write_text('{"different": true}')
    monkeypatch.setattr(optimize, "MemoryPolicy", contextlib.nullcontext)
    monkeypatch.setattr(optimize, "report", lambda out: None)
    def mismatched(*args, **kwargs):
        raise ValueError("resume fingerprint mismatch")
    monkeypatch.setattr(optimize, "run", mismatched)
    assert optimize.main(["--source", str(source), "--out", str(out), "--variants", "baseline"]) == 2
    assert json.loads((out / "engine.json").read_text()) == {"original": True}


def test_cutlass_mtp_comparison_preserves_backend_and_exact_graph_sizes(source):
    config, cases = optimize.configuration(source, ["cutlass", "cutlass-mtp3", "cutlass-mtp5"], 1)
    assert [case["mtp"] for case in cases] == [4, 3, 5]
    envs = [config["engines"][case["engine"]]["env"] for case in cases]
    assert envs[0] == envs[1] == envs[2]
    assert cases[0]["server_args"] == cases[1]["server_args"]
    assert cases[2]["server_args"] == ["--block-size", "48", "-cc.cudagraph_capture_sizes=[1,2,4,6,8]"]


def test_cutlass_domain_and_concurrency_candidates_keep_verified_backend(source):
    config, cases = optimize.configuration(source, ["cutlass-full-vocab", "cutlass-cg20"], 1)
    for case in cases:
        env = dict(value.split("=", 1) for value in config["engines"][case["engine"]]["env"])
        assert "CutlassFp8BlockScaledMMKernel" not in env["VLLM_DISABLED_KERNELS"]
        assert "CutlassFP8ScaledMMLinearKernel" in env["VLLM_DISABLED_KERNELS"]
    assert "VLLM_MTP_DRAFT_VOCAB=" in config["engines"][cases[0]["engine"]]["env"]
    assert cases[1]["server_args"] == ["-cc.cudagraph_capture_sizes=[1,2,4,5,8,20]"]


def test_c4_selection_never_includes_c1_and_preserves_all_restarts(source):
    config, cases = optimize.configuration(source, ["cutlass", "cutlass-cg20"], 3)
    jobs = optimize.selected_schedule(config, cases, "c4")
    assert len(jobs) == 12
    assert {shape["concurrency"] for _, shape, _ in jobs} == {4}
    assert {shape["input_tokens"] for _, shape, _ in jobs} == {512, 2048}
    assert {repeat for _, _, repeat in jobs} == {0, 1, 2}


def test_c4_runner_records_actual_suite_and_uses_existing_release_runner(tmp_path, source, monkeypatch):
    import contextlib
    config, cases = optimize.configuration(source, ["cutlass-cg20"], 1)
    calls = []
    monkeypatch.setattr(optimize, "exclusive_port", lambda port: contextlib.nullcontext())
    monkeypatch.setattr(optimize, "prepare", lambda *a, **k: calls.append(("prepare", a, k)))
    monkeypatch.setattr(optimize, "run_jobs", lambda *a: calls.append(("run", a)) or [])
    assert optimize.run_selected(config, tmp_path, cases, "c4", 18080, False) == []
    assert calls[0][1][2] == "c4"
    assert len(calls[1][1][2]) == 2


def test_new_experiment_identity_includes_controller_source_hash(source):
    import hashlib
    from pathlib import Path
    config, _ = optimize.configuration(source, ["baseline"], 1)
    expected = hashlib.sha256(Path(optimize.__file__).read_bytes()).hexdigest()
    assert config["benchmark"]["optimization_driver_sha256"] == expected

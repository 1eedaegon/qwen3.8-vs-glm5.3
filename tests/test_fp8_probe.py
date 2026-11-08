import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "fp8_probe", Path(__file__).parents[1] / "runtime-analysis" / "fp8_probe.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def passing_metrics():
    return {"relative_mean_abs_error": 0.0001, "max_abs_error": 0.001,
            "actual_finite": True, "reference_finite": True, "allclose": True}


def passing_case(shape):
    return {"triton": passing_metrics(), "cutlass": passing_metrics()}


def test_shapes_start_tiny_then_cover_every_observed_weight_and_requested_batch():
    shapes = probe.make_shapes()
    assert shapes[0] == (1, 128, 256)
    assert len(shapes) == len(set(shapes)) == 31
    assert set(shapes[1:]) == {(m, n, k) for m in (1, 4, 5, 8, 20, 512)
                             for n, k in ((16384, 2560), (2560, 6144),
                                          (1280, 2560), (2560, 640), (13312, 2560))}
    assert [s[0] for s in shapes[1:6]] == [1] * 5


@pytest.mark.parametrize("changes", [
    {"relative_mean_abs_error": 0.001}, {"relative_mean_abs_error": float("nan")},
    {"relative_mean_abs_error": float("inf")}, {"relative_mean_abs_error": -0.1},
    {"max_abs_error": float("nan")}, {"allclose": False},
    {"actual_finite": False}, {"reference_finite": False},
])
def test_numeric_gate_rejects_threshold_nonfinite_or_elementwise_failure(changes):
    assert not probe.metrics_pass({**passing_metrics(), **changes})


def test_numeric_gate_accepts_official_relative_error_threshold_and_extra_checks():
    assert probe.metrics_pass(passing_metrics())
    assert probe.RELATIVE_MAE_LIMIT == 0.001
    assert probe.POINTWISE_RTOL == probe.POINTWISE_ATOL == 0.015625


def test_success_runs_all_cases_and_emits_start_before_result():
    events = []
    result = probe.run_probe(passing_case, events.append)
    assert result["ok"] and len(result["cases"]) == 31
    assert [e["event"] for e in events[:2]] == ["case_start", "case_result"]
    assert all(r["status"] == "ok" for r in result["cases"])


@pytest.mark.parametrize("backend", ["triton", "cutlass"])
def test_numerical_failure_stops_before_next_shape(backend):
    calls = []

    def evaluate(shape):
        calls.append(shape)
        return {**passing_case(shape), backend: {**passing_metrics(), "allclose": False}}

    result = probe.run_probe(evaluate, lambda event: None)
    assert not result["ok"] and len(calls) == 1
    assert result["cases"][0]["status"] == "failed"
    assert backend in result["failure"]


def test_runtime_error_is_preserved_and_aborts_without_retry():
    calls = []

    def evaluate(shape):
        calls.append(shape)
        raise RuntimeError("CUDA illegal memory access")

    result = probe.run_probe(evaluate, lambda event: None)
    assert not result["ok"] and len(calls) == 1
    assert "CUDA illegal memory access" in result["failure"]
    assert result["cases"][0]["status"] == "error"


def test_default_cli_is_dry_and_does_not_construct_gpu_runtime(monkeypatch, capsys):
    def forbidden(*args):
        raise AssertionError("GPU runtime was constructed")

    monkeypatch.setattr(probe, "cuda_evaluator", forbidden)
    assert probe.main([]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["event"] == "dry_plan" and len(record["shapes"]) == 31


def test_execute_cli_propagates_failure_exit(monkeypatch, capsys):
    monkeypatch.setattr(probe, "cuda_evaluator", lambda seed: lambda shape: {
        "triton": passing_metrics(), "cutlass": {**passing_metrics(), "allclose": False}})
    assert probe.main(["--execute"]) == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[-1]["event"] == "probe_result" and not lines[-1]["ok"]


def test_helper_hash_rejects_modified_code_before_import(tmp_path):
    path = tmp_path / "helper.py"
    path.write_text("raise RuntimeError('must not run')\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        probe.verify_helper(path)


def test_invalid_seed_fails_before_execution():
    with pytest.raises(SystemExit):
        probe.main(["--seed", "-1"])


def mocked_cuda_runtime(monkeypatch, capability=(11, 0), supported=True):
    """Exercise orchestration without importing Torch or creating GPU tensors."""
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    torch = MagicMock()
    torch.cuda.get_device_capability.return_value = capability
    torch.finfo.return_value.max = 448.0
    ops = MagicMock()
    ops.cutlass_scaled_mm_supports_block_fp8.return_value = supported
    cutlass = MagicMock()
    helper = MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(_custom_ops=ops))
    monkeypatch.setitem(sys.modules,
                        "vllm.model_executor.kernels.linear.scaled_mm.cutlass",
                        SimpleNamespace(cutlass_scaled_mm=cutlass))
    monkeypatch.setattr(probe, "verify_helper", lambda: probe.HELPER_SHA256)
    monkeypatch.setattr(probe.importlib.util, "spec_from_file_location", lambda *args: MagicMock())
    monkeypatch.setattr(probe.importlib.util, "module_from_spec", lambda spec: helper)
    return torch, ops, helper, cutlass


def test_wrong_actual_architecture_aborts_before_native_support_or_tensor_creation(monkeypatch):
    torch, ops, _, cutlass = mocked_cuda_runtime(monkeypatch, capability=(12, 0))
    with pytest.raises(RuntimeError, match="requires actual SM110"):
        probe.cuda_evaluator(1)
    ops.cutlass_scaled_mm_supports_block_fp8.assert_not_called()
    torch.rand.assert_not_called()
    cutlass.assert_not_called()


def test_native_support_rejection_aborts_before_tensor_creation(monkeypatch):
    torch, ops, _, cutlass = mocked_cuda_runtime(monkeypatch, supported=False)
    with pytest.raises(RuntimeError, match="rejects SM110"):
        probe.cuda_evaluator(1)
    ops.cutlass_scaled_mm_supports_block_fp8.assert_called_once_with(110)
    torch.rand.assert_not_called()
    cutlass.assert_not_called()


def test_cuda_orchestration_checks_control_before_candidate_and_synchronizes(monkeypatch):
    torch, _, helper, cutlass = mocked_cuda_runtime(monkeypatch)
    monkeypatch.setattr(probe, "fp32_reference", lambda *args: "reference")
    monkeypatch.setattr(probe, "tensor_metrics", lambda *args: passing_metrics())
    result = probe.cuda_evaluator(17)((5, 128, 256))
    assert result == passing_case(None)
    helper.w8a8_block_matmul.assert_called_once()
    cutlass.assert_called_once()
    assert torch.cuda.synchronize.call_count == 3
    torch.set_float32_matmul_precision.assert_called_once_with("highest")
    assert torch.backends.cuda.matmul.allow_tf32 is False


def test_bad_control_prevents_candidate_gpu_call(monkeypatch):
    torch, _, helper, cutlass = mocked_cuda_runtime(monkeypatch)
    monkeypatch.setattr(probe, "fp32_reference", lambda *args: "reference")
    monkeypatch.setattr(probe, "tensor_metrics", lambda *args: {
        **passing_metrics(), "allclose": False})
    result = probe.cuda_evaluator(17)((5, 128, 256))
    assert result["cutlass"] == {"skipped": "control failed"}
    helper.w8a8_block_matmul.assert_called_once()
    cutlass.assert_not_called()
    assert torch.cuda.synchronize.call_count == 2


def test_execute_initialization_error_is_serialized_and_exits_nonzero(monkeypatch, capsys):
    def fail(seed):
        raise RuntimeError("native support check failed")

    monkeypatch.setattr(probe, "cuda_evaluator", fail)
    assert probe.main(["--execute"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["cases"] == []
    assert result["failure"] == "RuntimeError: native support check failed"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_metrics_serialize_as_null(value):
    assert probe._finite_number(value) is None

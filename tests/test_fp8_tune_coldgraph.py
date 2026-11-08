import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest


SPEC = importlib.util.spec_from_file_location(
    "fp8_tune_coldgraph", Path(__file__).parents[1] / "runtime-analysis" / "fp8_tune_coldgraph.py")
cold = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cold)


def traced_runtime(monkeypatch, milliseconds=0.012):
    trace = []
    torch, scratch = MagicMock(), MagicMock()
    events = [MagicMock(), MagicMock()]
    events[0].record.side_effect = lambda: trace.append("start")
    events[1].record.side_effect = lambda: trace.append("end")
    events[0].elapsed_time.side_effect = lambda end: trace.append("elapsed") or milliseconds
    torch.cuda.Event.side_effect = events
    torch.cuda.synchronize.side_effect = lambda: trace.append("sync")
    torch.cuda.CUDAGraph.return_value.replay.side_effect = lambda: trace.append("replay")
    torch.cuda.graph.return_value.__enter__.side_effect = lambda: trace.append("capture_begin")
    torch.cuda.graph.return_value.__exit__.side_effect = lambda *a: trace.append("capture_end")
    scratch.zero_.side_effect = lambda: trace.append("flush")
    output = object()
    call = MagicMock(side_effect=lambda: trace.append("kernel") or output)
    monkeypatch.setattr(cold.base, "check_deadline", lambda deadline: None)
    return torch, scratch, call, output, events, trace


def test_capture_orders_flush_external_start_single_kernel_and_external_end(monkeypatch):
    torch, scratch, call, output, events, trace = traced_runtime(monkeypatch)
    timer = cold.ColdGraphTimer(torch, call, scratch, 1)
    captured = trace[trace.index("capture_begin") + 1:trace.index("capture_end")]
    assert captured == ["flush", "start", "kernel", "end"]
    assert torch.cuda.Event.call_args_list == [
        (((), {"enable_timing": True, "external": True})),
        (((), {"enable_timing": True, "external": True}))]
    assert timer.call is call and timer.scratch is scratch and timer.output is output


def test_sample_replays_once_then_device_sync_before_reading_current_event_times(monkeypatch):
    torch, scratch, call, _, events, trace = traced_runtime(monkeypatch)
    timer = cold.ColdGraphTimer(torch, call, scratch, 1)
    before = len(trace)
    assert timer.sample() == pytest.approx(12.0)
    assert trace[before:] == ["replay", "sync", "elapsed"]
    assert events[0].record.call_count == events[1].record.call_count == 1
    before = len(trace)
    assert timer.sample() == pytest.approx(12.0)
    assert trace[before:] == ["replay", "sync", "elapsed"]


def test_hot_one_call_control_omits_flush_but_keeps_the_same_event_method(monkeypatch):
    torch, scratch, call, _, _, trace = traced_runtime(monkeypatch)
    cold.ColdGraphTimer(torch, call, scratch, 1, evict=False)
    assert "flush" not in trace
    captured = trace[trace.index("capture_begin") + 1:trace.index("capture_end")]
    assert captured == ["start", "kernel", "end"]


@pytest.mark.parametrize("milliseconds", [0, -1, float("nan"), float("inf")])
def test_invalid_event_duration_aborts_without_eager_fallback(monkeypatch, milliseconds):
    torch, scratch, call, _, _, _ = traced_runtime(monkeypatch, milliseconds)
    timer = cold.ColdGraphTimer(torch, call, scratch, 1)
    with pytest.raises(ValueError):
        timer.sample()


def test_event_capture_error_propagates_without_retry(monkeypatch):
    torch, scratch, call, _, events, _ = traced_runtime(monkeypatch)
    events[0].record.side_effect = RuntimeError("external event capture unsupported")
    with pytest.raises(RuntimeError, match="external event capture"):
        cold.ColdGraphTimer(torch, call, scratch, 1)
    assert torch.cuda.CUDAGraph.call_count == 1


def test_source_pin_rejects_changed_original_before_import(tmp_path):
    path = tmp_path / "fp8_tune.py"
    path.write_text("raise RuntimeError('must not execute')\n")
    with pytest.raises(ValueError, match="original tuner source hash"):
        cold.load_base(path)


def test_event_sources_require_the_pinned_python_and_native_header(tmp_path):
    path = tmp_path / "Event.h"
    path.write_text("wrong")
    with pytest.raises(ValueError, match="event source hash"):
        cold.verify_event_sources({path: "0" * 64})


def test_search_space_and_numerical_selection_gates_are_inherited_unchanged():
    assert len(cold.base.configuration_grid()) == 19
    assert len(cold.base.tuning_shapes()) == 10
    assert cold.base.MIN_SPEEDUP == 1.05 and cold.base.MIN_WINS == 4
    assert cold.base.probe.RELATIVE_MAE_LIMIT == 0.001
    assert cold.base.probe.POINTWISE_RTOL == cold.base.probe.POINTWISE_ATOL == 0.015625


def test_cold_confirmation_captures_each_finalist_once_and_rotates_five_rounds(monkeypatch):
    backend = object.__new__(cold.ColdGraphBackend)
    backend.torch, backend.scratch = object(), object()
    created, sampled = [], []
    def timer(torch, call, scratch, deadline):
        created.append(call)
        def sample():
            sampled.append(call)
            return 80 if call == "c00" else 100
        return type("Timer", (), {"sample": staticmethod(sample)})()
    monkeypatch.setattr(cold, "ColdGraphTimer", timer)
    hot_rounds = tuple({"default": 100, "cutlass": 90, "c00": 80} for _ in range(5))
    result = backend.confirm_cold({k: k for k in ("default", "cutlass", "c00")}, hot_rounds, 1)
    assert created == ["default", "cutlass", "c00"]
    assert len(sampled) == 15 and sampled[:6] == ["default", "cutlass", "c00", "cutlass", "c00", "default"]
    assert cold.base.choose_winner(result)["id"] == "c00"


def test_default_cli_remains_dry_and_identifies_the_new_method(monkeypatch, capsys):
    monkeypatch.setattr(cold, "ColdGraphBackend", lambda *a: pytest.fail("GPU runtime"))
    assert cold.main([]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["event"] == "dry_plan"
    assert result["method"] == "cold_graph_external_events_v1"
    assert result["base_tuner_sha256"] == cold.BASE_HASH


def test_full_execution_requires_absent_output_before_constructing_runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(cold, "ColdGraphBackend", lambda *a: pytest.fail("GPU runtime"))
    with pytest.raises(SystemExit):
        cold.main(["--execute"])
    with pytest.raises(SystemExit):
        cold.main(["--execute", "--output-dir", str(tmp_path)])


def passing_metrics():
    return {"relative_mean_abs_error": 0.0, "max_abs_error": 0.0,
            "actual_finite": True, "reference_finite": True, "allclose": True}


def sanity_backend(monkeypatch):
    backend = object.__new__(cold.ColdGraphBackend)
    backend.torch, backend.scratch, backend.emit = MagicMock(), object(), MagicMock()
    monkeypatch.setattr(backend, "prepare", lambda *a: ("reference", {"default": lambda: "actual"}))
    monkeypatch.setattr(cold.base.probe, "tensor_metrics", lambda *a: passing_metrics())
    return backend


def test_tiny_sanity_checks_replayed_outputs_and_three_samples_in_each_mode(monkeypatch):
    backend = sanity_backend(monkeypatch)
    modes, samples = [], []
    def timer(torch, call, scratch, deadline, *, evict):
        modes.append(evict)
        def sample():
            samples.append(evict)
            return 12.0
        return type("Timer", (), {"sample": staticmethod(sample), "output": "captured"})()
    monkeypatch.setattr(cold, "ColdGraphTimer", timer)
    result = backend.run_sanity(100)
    assert result["shape_mnk"] == (1, 128, 256)
    assert modes == [False, True] and samples == [False] * 3 + [True] * 3
    assert result["modes"]["cold_graph"]["correctness"] == passing_metrics()
    backend.emit.assert_called_once()


def test_tiny_initial_numerical_failure_aborts_before_capture(monkeypatch):
    backend = sanity_backend(monkeypatch)
    monkeypatch.setattr(cold.base.probe, "tensor_metrics", lambda *a: {"actual_finite": False})
    monkeypatch.setattr(cold, "ColdGraphTimer", lambda *a, **kw: pytest.fail("must not capture"))
    with pytest.raises(RuntimeError, match="before capture"):
        backend.run_sanity(100)


def test_tiny_replayed_output_failure_aborts_before_search(monkeypatch):
    backend = sanity_backend(monkeypatch)
    metrics = iter((passing_metrics(), {"actual_finite": False}))
    monkeypatch.setattr(cold.base.probe, "tensor_metrics", lambda *a: next(metrics))
    monkeypatch.setattr(cold, "ColdGraphTimer", lambda *a, **kw: type("Timer", (), {
        "sample": staticmethod(lambda: 12), "output": "wrong"})())
    with pytest.raises(RuntimeError, match="after hot_one_call replay"):
        backend.run_sanity(100)


def test_verify_event_sources_returns_actual_hashes_for_matching_input(tmp_path):
    import hashlib
    path = tmp_path / "header"
    path.write_text("known source")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert cold.verify_event_sources({path: digest}) == {str(path): digest}


def test_event_source_mismatch_aborts_before_inherited_gpu_initialization(monkeypatch):
    def fail():
        raise ValueError("event source hash changed")
    monkeypatch.setattr(cold, "verify_event_sources", fail)
    monkeypatch.setattr(cold.base.CudaBackend, "__init__", lambda *a: pytest.fail("GPU init"))
    with pytest.raises(ValueError, match="event source hash"):
        cold.ColdGraphBackend(1, lambda e: None)


def test_constructor_reuses_original_native_and_architecture_checks(monkeypatch):
    calls = []
    monkeypatch.setattr(cold, "verify_event_sources", lambda: calls.append("source"))
    monkeypatch.setattr(cold.base.CudaBackend, "__init__", lambda *a: calls.append("base_init"))
    cold.ColdGraphBackend(1, lambda e: None)
    assert calls == ["source", "base_init"]


def test_sanity_only_executes_no_search_or_export(monkeypatch, capsys):
    backend = MagicMock()
    backend.run_sanity.return_value = {"passed": True}
    monkeypatch.setattr(cold, "ColdGraphBackend", lambda *a: backend)
    monkeypatch.setattr(cold.base, "run_tuning", lambda *a, **kw: pytest.fail("search"))
    monkeypatch.setattr(cold.base, "write_overlay", lambda *a: pytest.fail("export"))
    assert cold.main(["--execute", "--sanity-only"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["sanity_only"] and result["ok"] and result["records"] == []


def test_full_execution_runs_sanity_first_and_exports_only_after_complete_validation(monkeypatch, tmp_path, capsys):
    trace = []
    class Backend:
        def __init__(self, *args):
            pass
        def run_sanity(self, deadline):
            trace.append("sanity")
            return {"passed": True}
        def __call__(self, shape, deadline):
            assert trace[0] == "sanity"
            trace.append("shape")
            rounds = tuple({"default": 100, "cutlass": 90, "c00": 80} for _ in range(5))
            return {"shape_mnk": shape, "confirmation_rounds": rounds, "cold_confirmation_rounds": rounds}
    monkeypatch.setattr(cold, "ColdGraphBackend", Backend)
    target = tmp_path / "overlay"
    assert cold.main(["--execute", "--output-dir", str(target)]) == 0
    assert trace == ["sanity"] + ["shape"] * 10
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["ok"] and result["method"] == cold.METHOD
    assert len(list((target / "configs").glob("*.json"))) == 5


def test_failed_sanity_keeps_failure_and_prevents_export(monkeypatch, tmp_path, capsys):
    backend = MagicMock()
    backend.run_sanity.side_effect = RuntimeError("invalid event timing")
    monkeypatch.setattr(cold, "ColdGraphBackend", lambda *a: backend)
    target = tmp_path / "overlay"
    assert cold.main(["--execute", "--output-dir", str(target)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"] and "invalid event timing" in result["failure"]
    assert not target.exists()


@pytest.mark.parametrize("args", [["--max-seconds", "0"], ["--max-seconds", "1321"],
                                  ["--seed", "-1"], ["--sanity-only", "--output-dir", "x"]])
def test_invalid_cli_fails_before_gpu_initialization(monkeypatch, args):
    monkeypatch.setattr(cold, "ColdGraphBackend", lambda *a: pytest.fail("GPU init"))
    with pytest.raises(SystemExit):
        cold.main(args)


def test_no_hot_winner_captures_only_default_and_cutlass(monkeypatch):
    backend = object.__new__(cold.ColdGraphBackend)
    backend.torch, backend.scratch = object(), object()
    created = []
    def timer(torch, call, scratch, deadline):
        created.append(call)
        return type("Timer", (), {"sample": staticmethod(lambda: 100)})()
    monkeypatch.setattr(cold, "ColdGraphTimer", timer)
    hot = tuple({"default": 100, "cutlass": 90, "c00": 100} for _ in range(5))
    result = backend.confirm_cold({"default": "default", "cutlass": "cutlass"}, hot, 1)
    assert created == ["default", "cutlass"] and len(result) == 5


def test_expired_deadline_does_not_capture_or_replay(monkeypatch):
    torch, scratch, call, _, _, _ = traced_runtime(monkeypatch)
    def expired(deadline):
        raise TimeoutError("expired")
    monkeypatch.setattr(cold.base, "check_deadline", expired)
    with pytest.raises(TimeoutError):
        cold.ColdGraphTimer(torch, call, scratch, 1)
    call.assert_not_called()
    torch.cuda.CUDAGraph.assert_not_called()


def test_each_replay_reads_a_fresh_elapsed_value_instead_of_caching_it(monkeypatch):
    torch, scratch, call, _, events, _ = traced_runtime(monkeypatch)
    timer = cold.ColdGraphTimer(torch, call, scratch, 1)
    events[0].elapsed_time.side_effect = (0.012, 0.014, 0.016)
    assert [timer.sample() for _ in range(3)] == pytest.approx([12, 14, 16])
    assert events[0].elapsed_time.call_count == 3


def test_search_failure_preserves_partial_evidence_and_original_source_without_export(monkeypatch, tmp_path, capsys):
    import hashlib
    before = hashlib.sha256(cold.BASE_PATH.read_bytes()).hexdigest()
    backend = MagicMock()
    backend.run_sanity.return_value = {"passed": True}
    monkeypatch.setattr(cold, "ColdGraphBackend", lambda *a: backend)
    partial = {"ok": False, "records": ({"shape_mnk": (1, 16384, 2560)},), "failure": "CUDA error"}
    monkeypatch.setattr(cold.base, "run_tuning", lambda *a, **kw: partial)
    monkeypatch.setattr(cold.base, "write_overlay", lambda *a: pytest.fail("must not export"))
    target = tmp_path / "overlay"
    assert cold.main(["--execute", "--output-dir", str(target)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"] and result["failure"] == "CUDA error" and len(result["records"]) == 1
    assert not target.exists() and hashlib.sha256(cold.BASE_PATH.read_bytes()).hexdigest() == before

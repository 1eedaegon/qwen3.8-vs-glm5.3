import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "fp8_tune", Path(__file__).parents[1] / "runtime-analysis" / "fp8_tune.py")
tune = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tune)


def rounds(candidate=80.0):
    return tuple({"default": 100.0, "cutlass": 110.0, "c00": candidate} for _ in range(5))


def record(shape, confirmation=None):
    return {"shape_mnk": shape, "confirmation_rounds": confirmation or rounds(),
            "cold_confirmation_rounds": confirmation or rounds()}


def complete_report():
    return {"ok": True, "records": tuple(record(s) for s in tune.tuning_shapes())}


def test_grid_is_bounded_unique_and_respects_scale_group_math():
    grid = tune.configuration_grid()
    assert len(grid) == 19 and grid["default"] == tune.probe.DEFAULT_CONFIG
    assert len({json.dumps(c, sort_keys=True) for c in grid.values()}) == 19
    assert all(128 % c["BLOCK_SIZE_K"] == 0 for c in grid.values())
    assert {c["BLOCK_SIZE_M"] for c in grid.values()} == {16, 32, 64}
    assert {c["num_warps"] for c in grid.values()} == {4}


def test_shapes_cover_only_actual_five_weights_at_m1_and_m5():
    assert tune.tuning_shapes() == tuple((m, n, k) for m in (1, 5)
                                        for n, k in tune.probe.WEIGHT_SHAPES)


def test_timing_divides_by_actual_calls_and_replays_without_hidden_factor():
    assert tune.microseconds(9.6, 32, 3) == pytest.approx(100.0)


@pytest.mark.parametrize("elapsed,calls,replays", [(0, 32, 3), (float("nan"), 32, 3),
                                                  (1, 0, 3), (1, 32, 0)])
def test_invalid_timing_is_not_a_fast_winner(elapsed, calls, replays):
    with pytest.raises(ValueError):
        tune.microseconds(elapsed, calls, replays)


def test_winner_requires_five_percent_and_four_of_five_paired_wins():
    assert tune.choose_winner(rounds())["id"] == "c00"
    assert tune.choose_winner(rounds(96))["id"] == "default"
    inconsistent = tuple({"default": 100, "cutlass": 105, "c00": v}
                         for v in (50, 50, 50, 120, 120))
    assert tune.choose_winner(inconsistent)["id"] == "default"


@pytest.mark.parametrize("bad", [(), rounds()[:4], rounds(float("inf")),
                                 tuple({"default": 100, "c00": 80} for _ in range(5))])
def test_invalid_confirmation_cannot_select_or_export(bad):
    with pytest.raises(ValueError):
        tune.choose_winner(bad)


def test_run_stops_on_first_runtime_failure_and_preserves_progress():
    calls = []
    def evaluate(shape, deadline):
        calls.append(shape)
        if len(calls) == 2:
            raise RuntimeError("CUDA failure")
        return record(shape)
    events = []
    result = tune.run_tuning(evaluate, events.append, clock=lambda: 0)
    assert not result["ok"] and len(calls) == 2 and len(result["records"]) == 1
    assert "CUDA failure" in result["failure"]
    assert events[0]["event"] == "shape_start"


def test_deadline_exhaustion_stops_without_starting_a_gpu_case():
    times = iter((0, tune.MAX_SECONDS + 1))
    result = tune.run_tuning(lambda *a: pytest.fail("GPU must not run"), lambda e: None,
                             clock=lambda: next(times))
    assert not result["ok"] and result["records"] == ()
    assert "TimeoutError" in result["failure"]


def test_complete_run_keeps_ten_ordered_records():
    result = tune.run_tuning(lambda shape, deadline: record(shape), lambda e: None, clock=lambda: 0)
    assert result["ok"] and len(result["records"]) == 10


def test_nearest_guards_preserve_default_for_every_other_positive_batch():
    payloads = tune.overlay_payloads(complete_report())
    assert len(payloads) == 5
    for payload in payloads.values():
        numeric = {int(k): v for k, v in payload.items()}
        for m in range(1, 8193):
            selected = numeric[min(numeric, key=lambda key: abs(key - m))]
            expected = tune.configuration_grid()["c00"] if m in (1, 5) else tune.probe.DEFAULT_CONFIG
            assert selected == expected


@pytest.mark.parametrize("report", [{"ok": False, "records": ()},
                                    {"ok": True, "records": ()}])
def test_incomplete_run_cannot_export(report):
    with pytest.raises(ValueError):
        tune.overlay_payloads(report)


def test_overlay_exports_only_json_into_exact_package_path_and_preserves_existing(tmp_path):
    target = tmp_path / "overlay"
    tune.write_overlay(target, complete_report())
    assert len(list((target / "configs").glob("*.json"))) == 5
    dockerfile = (target / "Dockerfile").read_text()
    assert tune.BASE_TAG in dockerfile and tune.CONFIG_PATH in dockerfile
    assert "RUN " not in dockerfile and "COPY " in dockerfile
    assert tune.IMAGE_ID in (target / "BUILD.md").read_text()
    assert json.loads((target / "report.json").read_text())["ok"]
    with pytest.raises(FileExistsError):
        tune.write_overlay(target, complete_report())


def test_dry_cli_never_constructs_gpu_backend(monkeypatch, capsys):
    monkeypatch.setattr(tune, "CudaBackend", lambda *a: pytest.fail("GPU import"))
    assert tune.main([]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["event"] == "dry_plan" and len(plan["configurations"]) == 19


def test_execute_requires_output_and_rejects_over_budget_before_runtime(monkeypatch):
    monkeypatch.setattr(tune, "CudaBackend", lambda *a: pytest.fail("GPU import"))
    for args in (["--execute"], ["--execute", "--output-dir", "x", "--max-seconds", "1321"]):
        with pytest.raises(SystemExit):
            tune.main(args)


def test_hot_winner_is_not_exported_when_cold_validation_regresses():
    row = {**record(tune.tuning_shapes()[0]), "cold_confirmation_rounds": rounds(120)}
    assert tune.validated_selection(row)["id"] == "default"


def test_cold_validation_cannot_substitute_an_unconfirmed_candidate():
    cold = tuple({"default": 100, "cutlass": 110, "c01": 70} for _ in range(5))
    row = {**record(tune.tuning_shapes()[0]), "cold_confirmation_rounds": cold}
    with pytest.raises(ValueError):
        tune.validated_selection(row)


def test_graph_timer_counts_capture_calls_and_normalizes_replays(monkeypatch):
    from unittest.mock import MagicMock
    torch, call = MagicMock(), MagicMock()
    start, end = MagicMock(), MagicMock()
    start.elapsed_time.return_value = 9.6
    torch.cuda.Event.side_effect = (start, end)
    monkeypatch.setattr(tune, "check_deadline", lambda deadline: None)
    timer = tune.GraphTimer(torch, call, 1)
    assert call.call_count == 3 + tune.GRAPH_CALLS
    assert timer.sample() == pytest.approx(100.0)
    assert timer.graph.replay.call_count == 1 + tune.REPLAYS
    end.synchronize.assert_called_once()


def test_cold_eviction_and_sync_occur_before_start_event(monkeypatch):
    from unittest.mock import MagicMock
    backend = object.__new__(tune.CudaBackend)
    backend.torch, backend.scratch = MagicMock(), MagicMock()
    trace = []
    start, end = MagicMock(), MagicMock()
    start.elapsed_time.return_value = 0.1
    start.record.side_effect = lambda: trace.append("start")
    end.record.side_effect = lambda: trace.append("end")
    backend.torch.cuda.Event.side_effect = (start, end)
    backend.scratch.zero_.side_effect = lambda: trace.append("evict")
    backend.torch.cuda.synchronize.side_effect = lambda: trace.append("sync")
    monkeypatch.setattr(tune, "check_deadline", lambda deadline: None)
    latency = backend.cold_sample(lambda: trace.append("kernel"), 1)
    assert latency == pytest.approx(100)
    assert trace == ["evict", "sync", "start", "kernel", "end"]


def test_full_shape_orchestration_confirms_only_hot_winner_and_keeps_raw_samples(monkeypatch):
    from types import SimpleNamespace
    backend = object.__new__(tune.CudaBackend)
    backend.seed, backend.emit = 42, lambda e: None
    calls = {key: key for key in (*tune.configuration_grid(), "cutlass")}
    monkeypatch.setattr(backend, "prepare", lambda *a: ("oracle", calls))
    times = {key: (80 if key == "c00" else 100) for key in calls}
    monkeypatch.setattr(backend, "checked_timer", lambda key, *a: (
        SimpleNamespace(sample=lambda: times[key]), {"checked": True}))
    cold_calls = []
    def cold(call, deadline):
        cold_calls.append(call)
        return times[call]
    monkeypatch.setattr(backend, "cold_sample", cold)
    result = backend(tune.tuning_shapes()[0], 100)
    assert len(result["screen"]) == 20
    assert all(len(v["samples_us"]) == 3 for v in result["screen"].values())
    assert len(result["confirmation_rounds"]) == 5
    assert len(cold_calls) == 15 and set(cold_calls) == {"default", "cutlass", "c00"}
    assert tune.validated_selection(result)["id"] == "c00"


def test_no_hot_winner_checks_only_default_and_cutlass_in_cold_rounds(monkeypatch):
    backend = object.__new__(tune.CudaBackend)
    seen = []
    def sample(call, deadline):
        seen.append(call)
        return 100
    monkeypatch.setattr(backend, "cold_sample", sample)
    cold = backend.confirm_cold({"default": "default", "cutlass": "cutlass"}, rounds(100), 1)
    assert len(seen) == 10 and set(seen) == {"default", "cutlass"}
    row = {"confirmation_rounds": rounds(100), "cold_confirmation_rounds": cold}
    assert tune.validated_selection(row)["id"] == "default"


def test_numerical_failure_stops_before_graph_creation(monkeypatch):
    from unittest.mock import MagicMock
    backend = object.__new__(tune.CudaBackend)
    backend.torch, backend.emit = MagicMock(), MagicMock()
    monkeypatch.setattr(tune, "check_deadline", lambda deadline: None)
    monkeypatch.setattr(tune.probe, "tensor_metrics", lambda *a: {"actual_finite": False})
    monkeypatch.setattr(tune, "GraphTimer", lambda *a: pytest.fail("must not time bad output"))
    with pytest.raises(RuntimeError, match="numerical gate failed"):
        backend.checked_timer("c00", lambda: "bad", "oracle", 1)
    backend.emit.assert_called_once()


def test_valid_output_creates_timer_only_after_synchronization_and_gate(monkeypatch):
    from unittest.mock import MagicMock
    backend = object.__new__(tune.CudaBackend)
    backend.torch, backend.emit = MagicMock(), MagicMock()
    monkeypatch.setattr(tune, "check_deadline", lambda deadline: None)
    metrics = {"relative_mean_abs_error": 0, "max_abs_error": 0,
               "actual_finite": True, "reference_finite": True, "allclose": True}
    monkeypatch.setattr(tune.probe, "tensor_metrics", lambda *a: metrics)
    def timer(*args):
        backend.torch.cuda.synchronize.assert_called_once()
        return "timer"
    monkeypatch.setattr(tune, "GraphTimer", timer)
    assert backend.checked_timer("default", lambda: "out", "oracle", 1) == ("timer", metrics)


def test_execute_success_exports_and_returns_zero_without_real_gpu(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tune, "CudaBackend", lambda *a: lambda shape, deadline: record(shape))
    target = tmp_path / "overlay"
    assert tune.main(["--execute", "--output-dir", str(target)]) == 0
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["ok"] and result["image_id"] == tune.IMAGE_ID
    assert target.joinpath("Dockerfile").exists()


def test_execute_initialization_failure_returns_nonzero_without_overlay(monkeypatch, tmp_path, capsys):
    def fail(*args):
        raise RuntimeError("unsupported native comparator")
    monkeypatch.setattr(tune, "CudaBackend", fail)
    target = tmp_path / "overlay"
    assert tune.main(["--execute", "--output-dir", str(target)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"] and "unsupported" in result["failure"] and not target.exists()


def test_deadline_after_case_discards_unfinished_validation():
    times = iter((0, 0, tune.MAX_SECONDS + 1))
    result = tune.run_tuning(lambda shape, deadline: record(shape), lambda e: None,
                             clock=lambda: next(times))
    assert not result["ok"] and not result["records"]


def test_graph_warmup_and_capture_are_outside_the_event_interval(monkeypatch):
    from unittest.mock import MagicMock
    torch = MagicMock()
    trace = []
    torch.cuda.CUDAGraph.return_value.replay.side_effect = lambda: trace.append("replay")
    start, end = MagicMock(), MagicMock()
    start.record.side_effect = lambda: trace.append("start")
    end.record.side_effect = lambda: trace.append("end")
    start.elapsed_time.return_value = 1.0
    torch.cuda.Event.side_effect = (start, end)
    monkeypatch.setattr(tune, "check_deadline", lambda deadline: None)
    timer = tune.GraphTimer(torch, lambda: trace.append("call"), 1)
    assert "start" not in trace
    timer.sample()
    interval = trace[trace.index("start"):trace.index("end") + 1]
    assert interval == ["start", "replay", "replay", "replay", "end"]
    assert trace[:trace.index("start")].count("call") == 3 + tune.GRAPH_CALLS


@pytest.mark.parametrize("capability,supported,match", [((12, 0), True, "actual SM110"),
                                                       ((11, 0), False, "native CUTLASS")])
def test_native_guard_fails_before_scratch_allocation(monkeypatch, capability, supported, match):
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    torch, ops = MagicMock(), MagicMock()
    torch.cuda.get_device_capability.return_value = capability
    ops.cutlass_scaled_mm_supports_block_fp8.return_value = supported
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(_custom_ops=ops))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.kernels.linear.scaled_mm.cutlass",
                        SimpleNamespace(cutlass_scaled_mm=MagicMock()))
    monkeypatch.setattr(tune.probe, "verify_helper", lambda: tune.probe.HELPER_SHA256)
    with pytest.raises(RuntimeError, match=match):
        tune.CudaBackend(1, lambda e: None)
    torch.empty.assert_not_called()
    torch.rand.assert_not_called()


def test_unknown_candidate_cannot_be_exported():
    bad = tuple({"default": 100, "cutlass": 100, "arbitrary": 1} for _ in range(5))
    with pytest.raises(ValueError, match="unknown candidate"):
        tune.choose_winner(bad)

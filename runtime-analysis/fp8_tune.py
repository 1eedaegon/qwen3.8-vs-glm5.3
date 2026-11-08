"""Bounded FP8 Triton screening; default is CPU-only, execution is explicit."""
import argparse
import functools
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import time


PROBE_PATH = Path(__file__).with_name("fp8_probe.py")
PROBE_HASH = "546ea294058ebd55688cd21a7991c35668be0ceb318e4c2b7e0183f7e36fb6d0"
if hashlib.sha256(PROBE_PATH.read_bytes()).hexdigest() != PROBE_HASH:
    raise ValueError("reviewed FP8 probe source hash changed")
_spec = importlib.util.spec_from_file_location("fp8_probe_reuse", PROBE_PATH)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)
IMAGE_ID = "sha256:582de206cd5f6cde5d47f6922285c8784c3ba6c154561a1d57a24db786b00498"
BASE_TAG = "nemoclaw-thor/qwen38-flash-next-vllm:sm110-fast-v3"
CONFIG_PATH = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/configs/"
MAX_SECONDS = 1320
GRAPH_CALLS, REPLAYS = 32, 3
MIN_SPEEDUP, MIN_WINS = 1.05, 4
EVICTION_BYTES = 256 * 1024 * 1024


def configuration_grid():
    variants = ({"BLOCK_SIZE_M": m, "BLOCK_SIZE_N": n, "BLOCK_SIZE_K": k,
                 "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 2}
                for m, n, k in itertools.product((16, 32, 64), (64, 128, 256), (64, 128)))
    return {"default": dict(probe.DEFAULT_CONFIG),
            **{f"c{i:02d}": config for i, config in enumerate(variants)}}


def tuning_shapes():
    return tuple((m, n, k) for m in (1, 5) for n, k in probe.WEIGHT_SHAPES)


def microseconds(elapsed_ms, calls=GRAPH_CALLS, replays=REPLAYS):
    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0 or calls <= 0 or replays <= 0:
        raise ValueError("positive finite time and actual call counts required")
    return elapsed_ms * 1000 / (calls * replays)


def check_deadline(deadline, clock=time.monotonic):
    if clock() >= deadline:
        raise TimeoutError("bounded tuning deadline exhausted")


def choose_winner(rounds):
    if len(rounds) != 5 or not all({"default", "cutlass"} <= set(r) for r in rounds):
        raise ValueError("five complete confirmation rounds required")
    keys = set(rounds[0])
    if any(set(r) != keys or any(not isinstance(v, (int, float)) or not math.isfinite(v)
                               or v <= 0 for v in r.values()) for r in rounds):
        raise ValueError("confirmation timings must be positive, finite and aligned")
    candidates = ()
    for key in sorted(keys - {"default", "cutlass"}):
        if key not in configuration_grid():
            raise ValueError("unknown candidate configuration")
        speedup = statistics.median(r["default"] / r[key] for r in rounds)
        wins = sum(r[key] < r["default"] for r in rounds)
        if speedup >= MIN_SPEEDUP and wins >= MIN_WINS:
            candidates = (*candidates, {"id": key, "median_paired_speedup": speedup, "paired_wins": wins})
    return max(candidates, key=lambda c: c["median_paired_speedup"], default={
        "id": "default", "median_paired_speedup": 1.0, "paired_wins": 0})


def validated_selection(record):
    hot = choose_winner(record["confirmation_rounds"])
    cold_rounds = record["cold_confirmation_rounds"]
    expected = {"default", "cutlass", hot["id"]}
    if any(set(r) != expected for r in cold_rounds):
        raise ValueError("cold confirmation must check exactly the hot winner and comparators")
    cold = choose_winner(cold_rounds)
    return {"id": cold["id"], "hot": hot, "cold": cold}


def run_tuning(evaluate, emit, clock=time.monotonic, max_seconds=MAX_SECONDS, deadline=None):
    deadline = clock() + max_seconds if deadline is None else deadline
    records = ()
    try:
        for shape in tuning_shapes():
            check_deadline(deadline, clock)
            emit({"event": "shape_start", "shape_mnk": shape})
            record = evaluate(shape, deadline)
            check_deadline(deadline, clock)
            selection = validated_selection(record)
            records = (*records, {**record, "selection": selection})
            emit({"event": "shape_result", **records[-1]})
    except Exception as exc:
        return {"ok": False, "records": records, "failure": f"{type(exc).__name__}: {exc}"}
    return {"ok": True, "records": records, "failure": None}


def overlay_payloads(report):
    records = report.get("records", ())
    if report.get("ok") is not True or tuple(tuple(r["shape_mnk"]) for r in records) != tuning_shapes():
        raise ValueError("only a complete ordered ten-shape run may export")
    grid = configuration_grid()
    choices = {tuple(r["shape_mnk"]): grid[validated_selection(r)["id"]]
               for r in records}
    return {f"N={n},K={k},device_name=NVIDIA_Thor,dtype=fp8_w8a8,block_shape=[128,128].json": {
        "1": choices[(1, n, k)], "2": dict(probe.DEFAULT_CONFIG), "4": dict(probe.DEFAULT_CONFIG),
        "5": choices[(5, n, k)], "6": dict(probe.DEFAULT_CONFIG)} for n, k in probe.WEIGHT_SHAPES}


def write_overlay(path, report):
    payloads = overlay_payloads(report)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    (path / "configs").mkdir()
    for name, payload in payloads.items():
        (path / "configs" / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    (path / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (path / "Dockerfile").write_text(f"FROM {BASE_TAG}\nCOPY " + json.dumps(["configs/", CONFIG_PATH]) + "\n")
    (path / "BUILD.md").write_text(
        f"Before building, require `docker image inspect {BASE_TAG} --format '{{{{.Id}}}}'` "
        f"to equal `{IMAGE_ID}`. This is a local image ID, not a registry manifest digest.\n"
        "Build only after that check, using `docker build --pull=false -t thorbench-fp8-tuned .`. "
        "Record the new image ID, start a fresh server, and verify config-load logs. "
        "Set VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel,CutlassInt8ScaledMMLinearKernel,"
        "CutlassFp8BlockScaledMMKernel so the Triton block FP8 kernel remains selected. "
        "Roll back by using the original image "
        "with a fresh server. No image is built or deployed by this script.\n")


class GraphTimer:
    """GPU events around an explicitly counted graph; no JIT/allocation timing."""
    def __init__(self, torch, call, deadline):
        self.torch, self.deadline = torch, deadline
        check_deadline(deadline)
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            for _ in range(GRAPH_CALLS):
                call()
        self.graph.replay()
        torch.cuda.synchronize()

    def sample(self):
        check_deadline(self.deadline)
        start, end = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(REPLAYS):
            self.graph.replay()
        end.record()
        end.synchronize()
        check_deadline(self.deadline)
        return microseconds(start.elapsed_time(end))


class CudaBackend:
    def __init__(self, seed, emit):
        probe.verify_helper()
        import torch
        from vllm import _custom_ops as ops
        from vllm.model_executor.kernels.linear.scaled_mm.cutlass import cutlass_scaled_mm

        if torch.cuda.get_device_capability(0) != (11, 0):
            raise RuntimeError("tuning requires actual SM110")
        if not ops.cutlass_scaled_mm_supports_block_fp8(110):
            raise RuntimeError("native CUTLASS block FP8 support required for comparator")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        spec = importlib.util.spec_from_file_location("pinned_fp8_tune_helper", probe.HELPER)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        self.torch, self.helper, self.cutlass = torch, helper, cutlass_scaled_mm
        self.seed, self.emit = seed, emit
        self.scratch = torch.empty(EVICTION_BYTES, dtype=torch.uint8, device="cuda")

    def prepare(self, shape, deadline):
        check_deadline(deadline)
        torch, (m, n, k) = self.torch, shape
        torch.manual_seed(self.seed)
        fp8 = torch.float8_e4m3fn
        bound = torch.finfo(fp8).max
        a = ((torch.rand((m, k), dtype=torch.float32, device="cuda") - 0.5) * (2 * bound)).to(fp8)
        b = ((torch.rand((n, k), dtype=torch.float32, device="cuda") - 0.5) * (2 * bound)).to(fp8)
        a_scale = (0.001 + torch.rand((k // 128, m), dtype=torch.float32, device="cuda") * 0.009).T
        b_scale = 0.001 + torch.rand((n // 128, k // 128), dtype=torch.float32, device="cuda") * 0.009
        reference = probe.fp32_reference(torch, a, b, a_scale, b_scale)
        calls = {key: functools.partial(self.helper.w8a8_block_matmul,
                 a, b, a_scale, b_scale, [128, 128], config, torch.bfloat16)
                 for key, config in configuration_grid().items()}
        return reference, {**calls, "cutlass": functools.partial(
            self.cutlass, a, b, a_scale, b_scale, [128, 128], torch.bfloat16)}

    def checked_timer(self, key, call, reference, deadline):
        check_deadline(deadline)
        actual = call()
        self.torch.cuda.synchronize()
        metrics = probe.tensor_metrics(self.torch, actual, reference)
        self.emit({"event": "candidate_correctness", "candidate": key, "metrics": metrics})
        if not probe.metrics_pass(metrics):
            raise RuntimeError(f"numerical gate failed: {key}")
        return GraphTimer(self.torch, call, deadline), metrics

    def cold_sample(self, call, deadline):
        check_deadline(deadline)
        self.scratch.zero_()
        self.torch.cuda.synchronize()  # Eviction is outside the measured interval.
        start, end = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        call()
        end.record()
        end.synchronize()
        check_deadline(deadline)
        return microseconds(start.elapsed_time(end), calls=1, replays=1)

    def confirm_cold(self, calls, hot_rounds, deadline):
        winner = choose_winner(hot_rounds)["id"]
        order = ["default", "cutlass"] + ([winner] if winner != "default" else [])
        rounds = ()
        for turn in range(5):
            rotated = order[turn % len(order):] + order[:turn % len(order)]
            rounds = (*rounds, {key: self.cold_sample(calls[key], deadline) for key in rotated})
        return rounds

    def __call__(self, shape, deadline):
        reference, calls = self.prepare(shape, deadline)
        shuffled = random.Random(self.seed + sum(shape)).sample(list(configuration_grid())[1:], 18)
        timers, screen = {}, {}
        for key in ["default", "cutlass", *shuffled]:
            timer, metrics = self.checked_timer(key, calls[key], reference, deadline)
            samples = tuple(timer.sample() for _ in range(3))
            timers, screen = {**timers, key: timer}, {**screen, key: {"samples_us": samples,
                "median_us": statistics.median(samples), "correctness": metrics}}
            self.emit({"event": "candidate_screen", "shape_mnk": shape, "candidate": key, **screen[key]})
        finalists = sorted(shuffled, key=lambda key: screen[key]["median_us"])[:2]
        order, rounds = ["default", "cutlass", *finalists], ()
        for turn in range(5):
            rotated = order[turn % len(order):] + order[:turn % len(order)]
            rounds = (*rounds, {key: timers[key].sample() for key in rotated})
        return {"shape_mnk": shape, "screen": screen, "confirmation_rounds": rounds,
                "cold_confirmation_rounds": self.confirm_cold(calls, rounds, deadline)}


def provenance(seed):
    return {"image_id": IMAGE_ID, "base_tag": BASE_TAG, "probe_sha256": PROBE_HASH,
            "tuner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "helper_sha256": probe.HELPER_SHA256, "seed": seed,
            "configurations": configuration_grid(), "graph_calls": GRAPH_CALLS, "replays": REPLAYS,
            "timing": "Hot graph CUDA events / actual graph calls; cold eager events / one call",
            "cold_eviction_bytes": EVICTION_BYTES, "eviction_in_timed_interval": False,
            "cold_limit": "Eager event interval may include host launch spacing; not a model prediction.",
            "selection": {"min_median_paired_speedup": MIN_SPEEDUP, "min_wins_out_of_5": MIN_WINS},
            "scope": "Synthetic kernel screen; model quality and end-to-end speed unverified."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-seconds", type=int, default=MAX_SECONDS)
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args(argv)
    if not 0 < args.max_seconds <= MAX_SECONDS or args.seed < 0:
        parser.error("positive budget <=1320 seconds and nonnegative seed required")
    if args.execute and (args.output_dir is None or args.output_dir.exists()):
        parser.error("execution requires a new, absent --output-dir")
    metadata = provenance(args.seed)
    if not args.execute:
        probe.emit_json({"event": "dry_plan", "shapes": tuning_shapes(), **metadata})
        return 0
    start = time.monotonic()
    try:
        backend = CudaBackend(args.seed, probe.emit_json)
        result = run_tuning(backend, probe.emit_json, deadline=start + args.max_seconds)
        result = {**metadata, **result, "elapsed_s": time.monotonic() - start}
        if result["ok"]:
            write_overlay(args.output_dir, result)
    except Exception as exc:
        result = {**metadata, "ok": False, "failure": f"{type(exc).__name__}: {exc}"}
    probe.emit_json({"event": "tuning_result", **result})
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

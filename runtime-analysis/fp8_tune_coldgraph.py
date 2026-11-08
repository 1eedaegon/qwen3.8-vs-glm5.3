"""Separate cold-graph timing method; original tuner, results and gates stay pinned."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import time


BASE_PATH = Path(__file__).with_name("fp8_tune.py")
BASE_HASH = "979e1eaa91825dc7094b22445951a3fd04cf0a7770a74f798973c4e0e4aab456"
METHOD = "cold_graph_external_events_v1"
EVENT_SOURCE_HASHES = {
    Path("/usr/local/lib/python3.12/dist-packages/torch/cuda/streams.py"):
        "28d90fd68be59e8dd9a30d230e7df6f61a4b020e6e2da9fa89839691a1cfced5",
    Path("/usr/local/lib/python3.12/dist-packages/torch/include/c10/cuda/CUDAEvent.h"):
        "8aeea318896012df36f32ab2f0f6aca79a8c4a8ae2b58044c90ba61f2587ebfe",
}


def load_base(path=BASE_PATH):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("original tuner source hash changed")
    spec = importlib.util.spec_from_file_location("fp8_tune_preserved", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_base()


def verify_event_sources(expected=EVENT_SOURCE_HASHES):
    actual = {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in expected}
    if actual != {str(path): digest for path, digest in expected.items()}:
        raise ValueError("pinned Torch event source hash changed")
    return actual


class ColdGraphTimer:
    """One graph call timed between external record nodes, after an optional flush."""
    def __init__(self, torch, call, scratch, deadline, *, evict=True):
        self.torch, self.call, self.scratch, self.deadline = torch, call, scratch, deadline
        base.check_deadline(deadline)
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        self.start = torch.cuda.Event(enable_timing=True, external=True)
        self.end = torch.cuda.Event(enable_timing=True, external=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            if evict:
                scratch.zero_()
            self.start.record()
            self.output = call()
            self.end.record()
        self.graph.replay()
        torch.cuda.synchronize()
        base.check_deadline(deadline)

    def sample(self):
        base.check_deadline(self.deadline)
        self.graph.replay()
        self.torch.cuda.synchronize()  # Wait for THIS replay, not an older event record.
        base.check_deadline(self.deadline)
        return base.microseconds(self.start.elapsed_time(self.end), calls=1, replays=1)


class ColdGraphBackend(base.CudaBackend):
    def __init__(self, seed, emit):
        verify_event_sources()  # Check installed API source before CUDA initialization.
        super().__init__(seed, emit)

    def confirm_cold(self, calls, hot_rounds, deadline):
        winner = base.choose_winner(hot_rounds)["id"]
        order = ["default", "cutlass"] + ([winner] if winner != "default" else [])
        timers = {key: ColdGraphTimer(self.torch, calls[key], self.scratch, deadline) for key in order}
        rounds = ()
        for turn in range(5):
            rotated = order[turn % len(order):] + order[:turn % len(order)]
            rounds = (*rounds, {key: timers[key].sample() for key in rotated})
        return rounds

    def run_sanity(self, deadline):
        shape = (1, 128, 256)
        reference, calls = self.prepare(shape, deadline)
        call = calls["default"]
        actual = call()
        self.torch.cuda.synchronize()
        metrics = base.probe.tensor_metrics(self.torch, actual, reference)
        if not base.probe.metrics_pass(metrics):
            raise RuntimeError("tiny sanity numerical gate failed before capture")
        modes = {}
        for name, evict in (("hot_one_call", False), ("cold_graph", True)):
            timer = ColdGraphTimer(self.torch, call, self.scratch, deadline, evict=evict)
            samples = tuple(timer.sample() for _ in range(3))
            captured_metrics = base.probe.tensor_metrics(self.torch, timer.output, reference)
            if not base.probe.metrics_pass(captured_metrics):
                raise RuntimeError(f"tiny sanity numerical gate failed after {name} replay")
            modes = {**modes, name: {"samples_us": samples, "correctness": captured_metrics}}
        record = {"shape_mnk": shape, "initial_correctness": metrics, "modes": modes}
        self.emit({"event": "coldgraph_sanity", **record})
        return record


def provenance(seed):
    return {**base.provenance(seed), "method": METHOD, "base_tuner_sha256": BASE_HASH,
            "coldgraph_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "event_source_hashes": {str(path): digest for path, digest in EVENT_SOURCE_HASHES.items()},
            "timing": "Hot multi-call graph; cold one-call graph between external timing-event nodes",
            "cold_calls_per_sample": 1, "cold_event_external": True,
            "cold_limit": "Eviction attempt; event-node overhead/resolution remain; no e2e prediction.",
            "method_change": "Host eager launch/allocation gaps excluded; original thresholds unchanged."}


def execute(args, emit):
    metadata = provenance(args.seed)
    start = time.monotonic()
    deadline = start + args.max_seconds
    result, sanity = {"ok": False, "records": (), "failure": None}, None
    try:
        backend = ColdGraphBackend(args.seed, emit)
        sanity = backend.run_sanity(deadline)
        if args.sanity_only:
            result = {"ok": True, "records": (), "failure": None, "sanity_only": True}
        else:
            result = base.run_tuning(backend, emit, deadline=deadline)
        result = {**metadata, **result, "sanity": sanity, "elapsed_s": time.monotonic() - start}
        if result["ok"] and not args.sanity_only:
            base.write_overlay(args.output_dir, result)
    except Exception as exc:
        result = {**metadata, **result, "ok": False, "sanity": sanity,
                  "elapsed_s": time.monotonic() - start, "failure": f"{type(exc).__name__}: {exc}"}
    emit({"event": "tuning_result", **result})
    return 0 if result["ok"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-seconds", type=int, default=1300)
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args(argv)
    if not 0 < args.max_seconds <= base.MAX_SECONDS or args.seed < 0:
        parser.error("positive budget <=1320 seconds and nonnegative seed required")
    if args.execute and not args.sanity_only and (args.output_dir is None or args.output_dir.exists()):
        parser.error("full execution requires a new, absent --output-dir")
    if args.sanity_only and args.output_dir is not None:
        parser.error("sanity-only does not export an overlay")
    if not args.execute:
        base.probe.emit_json({"event": "dry_plan", "shapes": base.tuning_shapes(), **provenance(args.seed)})
        return 0
    return execute(args, base.probe.emit_json)


if __name__ == "__main__":
    raise SystemExit(main())

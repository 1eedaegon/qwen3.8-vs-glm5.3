"""Serve the pinned Round7 native profile through the unchanged Round5 lifecycle."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path


SOURCE = Path(__file__).resolve()
FROZEN_SOURCE = SOURCE.parents[2] / "round5-20261108-independent/harness/serve.py"
_eval_spec = importlib.util.spec_from_file_location("round7_service_contract", SOURCE.with_name("eval_capacity_stage.py"))
evaluation = importlib.util.module_from_spec(_eval_spec)
_eval_spec.loader.exec_module(evaluation)
stage = evaluation.capacity.stage
_serve_spec = importlib.util.spec_from_file_location("round7_frozen_serve", FROZEN_SOURCE)
frozen = importlib.util.module_from_spec(_serve_spec)
_serve_spec.loader.exec_module(frozen)


def identity(fraction):
    sources = (SOURCE, FROZEN_SOURCE, evaluation.SOURCE, evaluation.CAPACITY_SOURCE,
               stage.SOURCE, stage.LAUNCHER)
    return {"schema_version": 1,
            "source_sha256": {str(path): stage.frozen.digest(path) for path in sources},
            "image": evaluation.capacity.PINNED_IMAGE,
            "context": frozen.CONTEXT, "concurrency": frozen.CONCURRENCY,
            "static_fraction": fraction, "benchmark_requests": 0,
            "allocator_env": evaluation.ALLOCATOR_ENV,
            "cuda_graph": {"prefill": "disabled", "decode": "full"},
            "scope": "native coding configuration validation only; no evaluation requests run",
            "lifecycle": "unchanged Round5 foreground service"}


@contextmanager
def extension():
    original_configuration = frozen.configuration
    original_fraction = frozen.engines.memory_fraction
    fraction = None

    def configuration(*args, **kwargs):
        nonlocal fraction
        fraction = None
        config, case = original_configuration(*args, **kwargs)
        # Select the coding capacity contract without recording a benchmark run.
        contract = {**config, "stage_identity": {"mode": "coding"}}
        fraction = evaluation.validate(contract, [case])
        return {**config, "round7_service": identity(fraction)}, case

    def memory_fraction(*args, **kwargs):
        if fraction is None:
            raise ValueError("service fraction requires a validated SGLang configuration")
        return fraction

    try:
        frozen.configuration = configuration
        frozen.engines.memory_fraction = memory_fraction
        # Frozen serve.launch already appends the validated SGLang extras once.
        # This extension only replaces its container launcher with the memlock wrapper.
        with stage.extension():
            yield
    finally:
        frozen.configuration = original_configuration
        frozen.engines.memory_fraction = original_fraction


def run_service(*args, **kwargs):
    with extension():
        return frozen.run_service(*args, **kwargs)


def main(argv=None):
    with extension():
        return frozen.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())

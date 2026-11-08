"""Serve one Round6 decoder through the unchanged Round5 service lifecycle."""
from contextlib import contextmanager
from functools import partial
import importlib.util
from pathlib import Path


SOURCE = Path(__file__).resolve()
FROZEN_SOURCE = SOURCE.parents[2] / "round5-20261108-independent/harness/serve.py"
_stage_spec = importlib.util.spec_from_file_location("round6_service_stage", SOURCE.with_name("stage.py"))
stage = importlib.util.module_from_spec(_stage_spec)
_stage_spec.loader.exec_module(stage)
_serve_spec = importlib.util.spec_from_file_location("round6_frozen_serve", FROZEN_SOURCE)
frozen = importlib.util.module_from_spec(_serve_spec)
_serve_spec.loader.exec_module(frozen)


def configuration(original, *args, **kwargs):
    config, case = original(*args, **kwargs)
    stage.validate_case(config, case)
    stage.validate_draft(config, [case])
    if config.get("round6_evaluation", False) is not False:
        raise ValueError("foreground service requires round6_evaluation=false; no evaluation requests run")
    identity = {"schema_version": 1, "source_path": str(SOURCE),
                "source_sha256": stage.sha256(SOURCE), "stage_path": str(stage.SOURCE),
                "stage_sha256": stage.sha256(stage.SOURCE),
                "method": stage.speculation(config)["method"],
                "lifecycle": "unchanged Round5 foreground service"}
    return {**config, "round6_service": identity}, case


@contextmanager
def extension():
    original_configuration = frozen.configuration
    try:
        frozen.configuration = partial(configuration, original_configuration)
        with stage.extension():
            yield
    finally:
        frozen.configuration = original_configuration


def run_service(*args, **kwargs):
    with extension():
        return frozen.run_service(*args, **kwargs)


def main(argv=None):
    with extension():
        return frozen.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())

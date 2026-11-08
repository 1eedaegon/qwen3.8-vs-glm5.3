"""Forward SGLang screen options through the unchanged Round5 lifecycle."""
from contextlib import contextmanager
from functools import partial
import importlib.util
from pathlib import Path

from thorbench import engines


SOURCE = Path(__file__).resolve()
LAUNCHER = SOURCE.with_name("launcher.py")
FROZEN_SOURCE = SOURCE.parents[2] / "round5-20261108-independent/harness/stage.py"
_spec = importlib.util.spec_from_file_location("round7_frozen_stage", FROZEN_SOURCE)
frozen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frozen)
SPECULATION_FLAGS = frozenset(("--speculative-algorithm", "--speculative-num-steps",
                               "--speculative-eagle-topk", "--speculative-num-draft-tokens"))


def option(argument):
    if argument.startswith("--") or (argument.startswith("-") and argument[1:2].isalpha()):
        return argument.split("=", 1)[0]
    return None


def protocol_option(flag):
    owned = frozen.RESERVED | SPECULATION_FLAGS
    if flag.startswith("--"):
        return any(key.startswith(flag) for key in owned if key.startswith("--"))
    return any(flag.startswith(key) for key in owned if not key.startswith("--"))


def extra_arguments(spec, case):
    declared, selected = spec.get("args", []), case.get("server_args", [])
    if not frozen.strings(declared) or not frozen.strings(selected):
        raise ValueError("SGLang args must be lists of strings without NUL")
    arguments = declared + selected
    flags = [flag for arg in arguments if (flag := option(arg)) is not None]
    if any(protocol_option(flag) for flag in flags):
        raise ValueError("protocol-owned SGLang launch override")
    if len(flags) != len(set(flags)):
        raise ValueError("duplicate SGLang extra option")
    return arguments


def validate_case(original, config, case, mode):
    spec = config.get("engines", {}).get(case.get("engine"), {}) if isinstance(case, dict) else {}
    if mode != "screen" or spec.get("kind") != "sglang":
        return original(config, case, mode)
    extra_arguments(spec, case)
    validation = {**config, "engines": {**config["engines"], case["engine"]: {**spec, "args": []}}}
    return original(validation, {**case, "server_args": []}, mode)


def configuration(original, *args, **kwargs):
    config, cases = original(*args, **kwargs)
    identity = {"schema_version": 1, "source_path": str(SOURCE),
                "source_sha256": frozen.digest(SOURCE), "frozen_stage_path": str(FROZEN_SOURCE),
                "frozen_stage_sha256": frozen.digest(FROZEN_SOURCE),
                "launcher_path": str(LAUNCHER), "launcher_sha256": frozen.digest(LAUNCHER),
                "screen_protocol": dict(frozen.PROTOCOL),
                "scope": "SGLang memlock launcher; extra args only in screen; native adapter unchanged"}
    return {**config, "round7_extension": identity}, cases


def command(original, spec, case, *args, **kwargs):
    if spec.get("kind") != "sglang":
        return original(spec, case, *args, **kwargs)
    extra = extra_arguments(spec, case)
    generated = original(spec, case, *args, **kwargs)
    existing = {option(arg) for arg in generated}
    if any(option(arg) in existing for arg in extra if option(arg) is not None):
        raise ValueError("duplicate option in generated SGLang command")
    return generated + extra


def launch_command(original, spec, case, *args, **kwargs):
    generated = original(spec, case, *args, **kwargs)
    if spec.get("kind") != "sglang":
        return generated
    if (generated[1:3] != ["-m", "thorbench.containers"] or "--" not in generated
            or generated[3:generated.index("--")].count("--engine") != 1):
        raise ValueError("unexpected frozen SGLang launcher layout")
    return [generated[0], str(LAUNCHER), *generated[3:]]


def run_jobs(original, config, *args, **kwargs):
    if config.get("stage_identity", {}).get("mode") != "screen":
        return original(config, *args, **kwargs)
    original_command = engines.command
    try:
        engines.command = partial(command, original_command)
        return original(config, *args, **kwargs)
    finally:
        engines.command = original_command


@contextmanager
def extension():
    original_configuration = frozen.configuration
    original_validation = frozen.validate_case
    original_jobs = frozen.runner.run_jobs
    original_command = engines.command
    try:
        frozen.configuration = partial(configuration, original_configuration)
        frozen.validate_case = partial(validate_case, original_validation)
        frozen.runner.run_jobs = partial(run_jobs, original_jobs)
        engines.command = partial(launch_command, original_command)
        yield
    finally:
        frozen.configuration = original_configuration
        frozen.validate_case = original_validation
        frozen.runner.run_jobs = original_jobs
        engines.command = original_command


def main(argv=None):
    with extension():
        return frozen.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())

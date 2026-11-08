"""Compare one pinned speculative method through the unchanged Round5 lifecycle."""
from contextlib import contextmanager
from functools import partial
import hashlib
import importlib.util
from pathlib import Path
import re


SOURCE = Path(__file__).resolve()
FROZEN_SOURCE = SOURCE.parents[2] / "round5-20261108-independent/harness/stage.py"
_spec = importlib.util.spec_from_file_location("round6_frozen_stage", FROZEN_SOURCE)
frozen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frozen)

METHODS = frozenset(("none", "mtp", "dflash"))
DRAFT_ALIASES = frozenset(("-md", "-ngld", "-ctkd", "-ctvd", "-hfd", "-hfrd", "-td",
                           "-tbd", "-Cd", "-Crd", "-Cbd", "-devd", "-otd", "-cmoed", "-ncmoed"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def speculation(config):
    spec = config.get("round6_speculation")
    if not isinstance(spec, dict) or spec.get("method") not in METHODS:
        raise ValueError("round6_speculation requires method none, mtp, or dflash")
    return spec


def is_spec_override(argument):
    flag = argument.split("=", 1)[0]
    return flag.startswith("--spec") or (flag.startswith("-") and "draft" in flag) or flag in DRAFT_ALIASES


def validate_case(config, case):
    method = speculation(config)["method"]
    if "engine" in case or "resident_gib" in case:
        raise ValueError("Round6 disallows engine and resident_gib preflight overrides")
    if case.get("spec_method") != method:
        raise ValueError("all cases must match the single configured speculative method")
    count = case.get("mtp")
    if type(count) is not int or (count != 0 if method == "none" else not 1 <= count <= 8):
        raise ValueError("none requires mtp=0; mtp/dflash require an integer draft count in 1..8")
    runtime = config["runtimes"]["llama"]["command"]
    arguments = runtime + case.get("server_args", [])
    if any(is_spec_override(arg) for arg in arguments):
        raise ValueError("external speculation/draft option override is forbidden")


def validate_draft(config, cases):
    spec = speculation(config)
    if spec["method"] == "none":
        if spec.get("draft_path") is not None or spec.get("draft_sha256") is not None:
            raise ValueError("none must not declare a draft identity")
        return
    path, expected = spec.get("draft_path"), spec.get("draft_sha256")
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise ValueError("draft_path must be an absolute GGUF file path")
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError("draft_sha256 must be a lowercase SHA256 digest")
    draft = Path(path)
    if not draft.is_file() or draft.suffix.lower() != ".gguf":
        raise ValueError("draft GGUF file is missing")
    runtime = config["runtimes"]["llama"]["command"]
    if runtime.count("--store") != 1 or runtime.index("--store") + 1 >= len(runtime):
        raise ValueError("runtime needs one explicit mounted --store")
    store = Path(runtime[runtime.index("--store") + 1]).resolve()
    if not draft.resolve().is_relative_to(store):
        raise ValueError("draft must reside inside the mounted model store")
    for case in cases:
        selected = config["models"][case["model"]]["artifacts"].get("mtp")
        if not isinstance(selected, str) or Path(selected).resolve() != draft.resolve():
            raise ValueError("draft_path must match the preflight/command artifacts.mtp file")
    if len(frozen.runner.artifact_files(draft)) != 1:
        raise ValueError("one SHA256 identity requires a single-file draft GGUF")
    if sha256(draft) != expected:
        raise ValueError("draft SHA256 mismatch")


def configuration(original, *args, **kwargs):
    config, cases = original(*args, **kwargs)
    for case in cases:
        validate_case(config, case)
    validate_draft(config, cases)
    evaluation = config.get("round6_evaluation", False)
    if type(evaluation) is not bool:
        raise ValueError("round6_evaluation must be boolean")
    if evaluation and config["stage_identity"]["mode"] != "chat":
        raise ValueError("round6_evaluation is supported only in chat mode")
    extra = {"round6_evaluation_identity": load_evaluation().identity()} if evaluation else {}
    identity = {"schema_version": 1, "source_path": str(SOURCE), "source_sha256": sha256(SOURCE),
                "method": speculation(config)["method"], "lifecycle": "unchanged Round5 stage/adapter"}
    return {**config, "round6_extension": identity, **extra}, cases


def load_evaluation():
    spec = importlib.util.spec_from_file_location("round6_evaluation", SOURCE.with_name("evaluation.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def measure(original, url, model, config, script, directory):
    if not config.get("round6_evaluation", False):
        return await original(url, model, config, script, directory)
    evaluation = load_evaluation()
    if evaluation.identity() != config.get("round6_evaluation_identity"):
        raise ValueError("Round6 evaluator source or corpus changed after preparation")
    return await evaluation.measure(url, model, config, script, directory)


def command_for(original, config, case, port, context, concurrency):
    validate_case(config, case)
    command = original(config, case, port, context, concurrency)
    method = speculation(config)["method"]
    if method == "none":
        if any(is_spec_override(arg) for arg in command):
            raise ValueError("unexpected generated speculation options for none")
        return command
    if command.count("--spec-type") != 1:
        raise ValueError("expected one generated --spec-type option")
    position = command.index("--spec-type") + 1
    if position >= len(command) or command[position] != "draft-mtp":
        raise ValueError("unexpected generated speculative method")
    if method == "dflash":
        return command[:position] + ["draft-dflash"] + command[position + 1:]
    return command


@contextmanager
def extension():
    original_configuration = frozen.configuration
    original_command = frozen.runner.command_for
    original_measure = frozen.adapter.measure
    try:
        frozen.configuration = partial(configuration, original_configuration)
        frozen.runner.command_for = partial(command_for, original_command)
        frozen.adapter.measure = partial(measure, original_measure)
        yield
    finally:
        frozen.configuration = original_configuration
        frozen.runner.command_for = original_command
        frozen.adapter.measure = original_measure


def main(argv=None):
    with extension():
        return frozen.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())

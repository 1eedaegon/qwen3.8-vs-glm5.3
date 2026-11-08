"""No containers are launched: validate only generated argv and delegation."""
import copy
import importlib.util
from pathlib import Path
import subprocess

import pytest


SPEC = importlib.util.spec_from_file_location("round7_test_launcher", Path(__file__).with_name("launcher.py"))
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


@pytest.fixture(autouse=True)
def deny_processes(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail("launcher tests must not start a process or container")
    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)


@pytest.mark.parametrize("entrypoint", [None, "python3"])
def test_memlock_inserted_before_entrypoint_and_image_without_other_changes(tmp_path, entrypoint):
    args = ["-m", "sglang.launch_server", "--model-path", "/store/model"]
    before = copy.deepcopy(args)
    original = launcher.containers.docker_argv
    baseline = original("sha256:abc", "thorbench-test", tmp_path, args, entrypoint, (), None, True)
    actual = launcher.docker_argv(original, "sha256:abc", "thorbench-test", tmp_path,
                                  args, entrypoint, engine=True)
    assert actual == baseline[:2] + ["--ulimit", "memlock=-1"] + baseline[2:]
    assert actual.index("--ulimit") < actual.index("sha256:abc")
    if entrypoint: assert actual.index("--ulimit") < actual.index("--entrypoint")
    assert args == before and "--label" in actual and "--rm" in actual


def test_non_engine_command_is_returned_unchanged():
    sentinel = ["unmodified"]
    assert launcher.docker_argv(lambda *a: sentinel, "image", "name", "/store", []) is sentinel


@pytest.mark.parametrize("generated", [
    ["podman", "run", "image"], ["docker", "run", "different"],
    ["docker", "run", "--ulimit", "memlock=4096", "image"],
    ["docker", "run", "--ulimit=memlock=4096", "image"],
])
def test_unexpected_launcher_shape_or_existing_ulimit_fails_closed(generated):
    with pytest.raises(ValueError):
        launcher.docker_argv(lambda *a: generated, "image", "name", "/store", [], engine=True)


def test_server_arguments_are_not_misclassified_as_docker_options():
    args = ["--ulimit", "value"]
    generated = ["docker", "run", "image", *args]
    assert launcher.docker_argv(lambda *a: generated, "image", "name", "/store", args,
                                engine=True) == generated[:2] + ["--ulimit", "memlock=-1"] + generated[2:]


@pytest.mark.parametrize("interrupt", [False, True])
def test_extension_restores_argv_and_preserves_owned_lifecycle(interrupt):
    original = launcher.containers.docker_argv
    lifecycle = launcher.containers.launch, launcher.containers.remove_owned, launcher.containers.main
    try:
        with launcher.extension():
            assert launcher.containers.docker_argv is not original
            assert (launcher.containers.launch, launcher.containers.remove_owned,
                    launcher.containers.main) == lifecycle
            if interrupt: raise KeyboardInterrupt
    except KeyboardInterrupt:
        assert interrupt
    assert launcher.containers.docker_argv is original


@pytest.mark.parametrize("code", [0, 1, 130])
def test_main_delegates_and_preserves_return_code(monkeypatch, code):
    original = launcher.containers.docker_argv
    def main(argv):
        assert argv == ["--example"] and launcher.containers.docker_argv is not original
        return code
    monkeypatch.setattr(launcher.containers, "main", main)
    assert launcher.main(["--example"]) == code
    assert launcher.containers.docker_argv is original


@pytest.mark.parametrize("engine", [False, True])
def test_frozen_cli_engine_flag_reaches_argv_without_launching(tmp_path, monkeypatch, engine):
    observed = []
    def launch(image, store, args, entrypoint, env, cache, enabled):
        observed.append(launcher.containers.docker_argv(image, "thorbench-test", store, args,
                                                        entrypoint, env, cache, enabled))
        return 0
    monkeypatch.setattr(launcher.containers, "launch", launch)
    monkeypatch.setattr(launcher.containers.signal, "signal", lambda *a: None)
    argv = ["--image", "image", "--store", str(tmp_path), "--entrypoint", "python3"]
    if engine: argv += ["--engine"]
    assert launcher.main(argv + ["--", "-m", "sglang.launch_server"]) == 0
    assert ("memlock=-1" in observed[0]) is engine
    assert observed[0][-3:] == ["image", "-m", "sglang.launch_server"]

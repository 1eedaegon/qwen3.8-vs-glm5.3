"""Verification bootstrap regressions; fake commands never install or build anything."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from thorbench import verify


@pytest.fixture
def bootstrap_shell(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    state = tmp_path / "ready"
    calls = tmp_path / "calls.jsonl"
    fake = bindir / "fake"
    fake.write_text(f"#!{sys.executable}\n" + '''
import json, os, pathlib, sys
name = pathlib.Path(sys.argv[0]).name
args = sys.argv[1:]
state = pathlib.Path(os.environ["VERIFY_TEST_READY"])
with open(os.environ["VERIFY_TEST_CALLS"], "a") as log:
    log.write(json.dumps([name, *args]) + "\\n")
if name == "apt-get":
    if args[0] == "install":
        state.touch()
elif name == "python3":
    if args[0] == "-c":
        sys.exit(0 if state.exists() else 1)
    if args[:2] == ["-m", "venv"]:
        assert state.exists()
        assert "--system-site-packages" in args
        target = pathlib.Path(args[-1]) / "bin"
        target.mkdir(parents=True, exist_ok=True)
        (target / "python").unlink(missing_ok=True)
        (target / "python").symlink_to(os.environ["VERIFY_TEST_FAKE"])
        (target / "trtedge").symlink_to(os.environ["VERIFY_TEST_FAKE"])
elif name == "python":
    assert args[:2] == ["-m", "pip"]
elif name in ("cmake", "setup.sh"):
    assert state.exists(), "Python dependencies must exist in this container"
''')
    fake.chmod(0o755)
    for name in ("python3", "apt-get", "cmake"):
        (bindir / name).symlink_to(fake)
    env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
           "VERIFY_TEST_READY": str(state), "VERIFY_TEST_CALLS": str(calls),
           "VERIFY_TEST_FAKE": str(fake)}

    def run(script):
        result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return [json.loads(line) for line in calls.read_text().splitlines()]

    return run, state, fake


@pytest.mark.parametrize("ready", [False, True])
def test_python_bootstrap_installs_only_missing_container_dependencies(bootstrap_shell, ready):
    run, state, _ = bootstrap_shell
    if ready:
        state.touch()

    calls = run(verify.with_python("python3 -c 'import ensurepip, venv'"))

    installations = [c for c in calls if c[:2] == ["apt-get", "install"]]
    assert len(installations) == (0 if ready else 1)
    assert state.exists()


def test_edge_install_repairs_partial_venv_and_uses_module_pip(tmp_path, bootstrap_shell):
    run, _, fake = bootstrap_shell
    venv = tmp_path / "partial environment"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").symlink_to(fake)

    calls = run(verify.edge_install_script(str(venv)))

    assert any(c[:3] == ["python3", "-m", "venv"] for c in calls)
    assert any(c[:4] == ["python", "-m", "pip", "install"] for c in calls)
    assert calls[-1] == ["trtedge", "--version"]


def test_strata_steps_bootstrap_each_container_and_keep_ggml_patch(tmp_path, monkeypatch, bootstrap_shell):
    run, state, fake = bootstrap_shell
    captured = {}
    monkeypatch.setattr(verify, "run_ladder", lambda out, name, steps: captured.update({name: steps}))
    ctx = {"store": tmp_path, "out": tmp_path, "port": 18080}
    verify.strata_qwen_ladder(ctx, "test-image")
    verify.strata_glm_ladder(ctx, "test-image")
    src = tmp_path / "src"
    src.mkdir()
    (src / "setup.sh").symlink_to(fake)

    for name, step in (("strata-qwen", "self-check"), ("strata-qwen", "build-and-prepare"),
                       ("strata-glm", "build-sm110")):
        state.unlink(missing_ok=True)  # Each real step starts a fresh container.
        argv = next(row[1] for row in captured[name] if row[0] == step)
        script = argv[-1].replace("/root/.cache/src", str(src))
        run(script)
        assert state.exists()
        assert "STRATA_GGML_PATCH=OFF" not in script
    glm = next(row[1][-1] for row in captured["strata-glm"] if row[0] == "build-sm110")
    assert "-DPython3_EXECUTABLE=" in glm


def test_glm_ladder_uses_pinned_frontend_cli_and_private_python(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(verify, "run_ladder", lambda out, name, steps: captured.extend(steps))
    verify.strata_glm_ladder({"store": tmp_path, "out": tmp_path}, "test-image")
    scripts = {step: argv[-1] for step, argv, _, _ in captured}

    assert "-m venv" in scripts["download-reap50-q23"]
    assert "/bin/python -m pip install" in scripts["download-reap50-q23"]
    assert "tools/glm_generate.py" in scripts["decode-run"]
    assert "--tokens 256" in scripts["decode-run"]
    assert "--n-predict" not in scripts["decode-run"]
    assert next(required for step, _, _, required in captured if step == "decode-help") == "usage: strata-glm-decode"


@pytest.mark.parametrize("status", [1, 2])
def test_glm_help_accepts_documented_usage_exit_only(tmp_path, monkeypatch, status):
    captured = []
    monkeypatch.setattr(verify, "run_ladder", lambda out, name, steps: captured.extend(steps))
    verify.strata_glm_ladder({"store": tmp_path, "out": tmp_path}, "test-image")
    binary = tmp_path / "build-glm/strata-glm-decode"
    binary.parent.mkdir()
    binary.write_text(f"#!/bin/sh\nprintf 'usage: strata-glm-decode model ids\\n'\nexit {status}\n")
    binary.chmod(0o755)
    script = next(argv[-1] for step, argv, _, _ in captured if step == "decode-help")
    # The dependency bootstrap is covered separately; run only the CLI probe.
    script = script.split("fi\n", 1)[-1].replace("/root/.cache/src", str(tmp_path))
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert (result.returncode == 0) == (status == 2)


def test_self_reported_speed_reads_decode_counter_not_prefill():
    record = {"steps": [{"log_tail": "PREFILL trial=0 tokens=100 tok_s=300\n"
                                       "DECODE steps=255 ms=10000 tok_s=25.5\n"}]}
    assert verify.self_reported_speed(record) == 25.5


def test_ladder_stops_before_download_and_resumes_remaining_steps(tmp_path, monkeypatch):
    calls = []

    def fake(argv, log, timeout):
        calls.append(argv[0])
        Path(log).write_text("passed")

    monkeypatch.setattr(verify, "logged_command", fake)
    steps = [("check", ["check"], 1, None), ("download", ["download"], 1, None)]

    partial = verify.run_ladder(tmp_path, "bounded", steps, stop_after="check")

    assert calls == ["check"]
    assert partial["phase_ok"] and not partial["ok"] and not partial["complete"]
    assert partial["reached"] == "check"
    complete = verify.run_ladder(tmp_path, "bounded", steps)
    assert calls == ["check", "download"]
    assert complete["ok"] and complete["complete"]


def test_ladder_rejects_unknown_stop_before_running_anything(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "logged_command", lambda *a, **k: pytest.fail("must not execute"))
    with pytest.raises(ValueError, match="stop_after"):
        verify.run_ladder(tmp_path, "bad", [("check", ["check"], 1, None)], stop_after="typo")
    assert not (tmp_path / "verify").exists()


@pytest.mark.parametrize("runtime,stop_after", [("qwen", "dry-run"), ("glm", "decode-help")])
def test_strata_context_stop_after_bounds_actual_commands(tmp_path, monkeypatch, runtime, stop_after):
    calls = []

    def fake(argv, log, timeout):
        calls.append(argv)
        Path(log).write_text(verify.STRATA_QWEN[1] + verify.STRATA_GLM[1] + "usage: strata-glm-decode")

    monkeypatch.setattr(verify, "logged_command", fake)
    ctx = {"store": tmp_path, "out": tmp_path, "port": 18080, "stop_after": stop_after}
    result = getattr(verify, f"strata_{runtime}_ladder")(ctx, "test-image")

    assert result["phase_ok"] and result["reached"] == stop_after
    assert all("hf_hub_download" not in argv[-1] for argv in calls)
    if runtime == "qwen":
        assert all("--no-start" not in argv[-1] for argv in calls)


@pytest.mark.parametrize("enough", [False, True])
def test_qwen_model_disk_gate_reserves_whole_pack_and_margin(monkeypatch, enough):
    needed = 128_784_901_767 + 20 * 2**30
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=needed if enough else needed - 1))
    code = verify.strata_qwen_disk_code()
    if enough:
        exec(code, {})
    else:
        with pytest.raises(RuntimeError, match="disk"):
            exec(code, {})


@pytest.mark.parametrize("size,free", [(100, 100 + 20 * 2**30), (100, 99 + 20 * 2**30), (None, 2**40)])
def test_glm_download_checks_metadata_and_disk_before_fetch(monkeypatch, size, free):
    downloaded = []
    repo, filename = verify.STRATA_GLM_MODEL
    info = SimpleNamespace(sha="fixed-revision", siblings=[SimpleNamespace(rfilename=filename, size=size)])
    api = SimpleNamespace(model_info=lambda *a, **k: info)
    hub = SimpleNamespace(HfApi=lambda: api, hf_hub_download=lambda *a, **k: downloaded.append((a, k)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=free))

    if size is None or free < size + 20 * 2**30:
        with pytest.raises(RuntimeError):
            exec(verify.strata_glm_download_code(), {})
        assert downloaded == []
    else:
        exec(verify.strata_glm_download_code(), {})
        assert downloaded == [((repo, filename), {"revision": "fixed-revision", "local_dir": "/root/.cache/models"})]


def test_qwen_disk_gate_precedes_model_preparation(tmp_path, monkeypatch):
    steps = []
    monkeypatch.setattr(verify, "run_ladder", lambda out, name, values: steps.extend(values))
    verify.strata_qwen_ladder({"store": tmp_path, "out": tmp_path, "port": 18080}, "test-image")
    script = next(argv[-1] for name, argv, _, _ in steps if name == "build-and-prepare")
    assert script.index("DISK_GATE_OK") < script.index("./setup.sh")

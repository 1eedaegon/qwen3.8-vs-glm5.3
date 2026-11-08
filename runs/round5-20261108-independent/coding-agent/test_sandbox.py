"""Fake process contracts only; no Docker daemon is contacted."""
import asyncio
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_coding_agent import IMAGE
from round5_coding_agent import sandbox


def test_docker_argv_has_one_task_only_readonly_mount_and_cpu_limits(tmp_path):
    args = sandbox.docker_argv(IMAGE, "thorbench-coding-" + "a" * 32, tmp_path)
    for flag in ("--read-only", "--cap-drop=ALL", "--network=none", "--runtime=runc",
                 "--security-opt=no-new-privileges", "--pull=never", "--memory=256m",
                 "--memory-swap=256m", "--cpus=1", "--pids-limit=64", "--user=65534:65534"):
        assert flag in args
    assert args.count("--mount") == 1
    assert "readonly" in args[args.index("--mount") + 1]
    assert "NVIDIA_VISIBLE_DEVICES=void" in args
    assert not any(x in " ".join(args) for x in ("docker.sock", "--privileged", "--gpus", "--device"))
    assert args[-5:] == [IMAGE, "-I", "-S", "-B", "-"]


@pytest.mark.parametrize("image", ["python:latest", "--privileged", "x@sha256:bad", "sha256:" + "a" * 63])
def test_unpinned_image_rejected(image, tmp_path):
    with pytest.raises(ValueError):
        sandbox.docker_argv(image, "thorbench-coding-" + "a" * 32, tmp_path)


def test_container_public_test_report_and_cleanup(monkeypatch, tmp_path):
    calls = []
    async def fake(argv, text="", timeout=20):
        calls.append((argv, text, timeout))
        if argv[1] == "run":
            return {"returncode": 0, "stdout": 'THORBENCH_TEST_RESULT={"passed":true,"tests_run":2}\n',
                    "stderr": "", "elapsed_s": 0.1, "timed_out": False}
        if argv[1] == "inspect":
            return {"returncode": 0, "stdout": argv[-1].removeprefix("thorbench-coding-"), "stderr": ""}
        return {"returncode": 0, "stdout": "", "stderr": ""}
    monkeypatch.setattr(sandbox, "process", fake)
    result = asyncio.run(sandbox.DockerSandbox(IMAGE).run(tmp_path, "class Tests(unittest.TestCase):\n pass\n", 2))
    assert result["execution_complete"] and result["passed"]
    assert [x[0][1] for x in calls] == ["run", "inspect", "rm"]
    assert "unittest.TextTestRunner" in calls[0][1]


@pytest.mark.parametrize("out", ["", 'THORBENCH_TEST_RESULT={"passed":true,"tests_run":0}',
                                 'THORBENCH_TEST_RESULT={"passed":true,"tests_run":2}\nTHORBENCH_TEST_RESULT={}'])
def test_exit_zero_without_exact_test_report_is_not_success(monkeypatch, tmp_path, out):
    async def fake(argv, text="", timeout=20):
        if argv[1] == "inspect":
            return {"returncode": 1, "stdout": "", "stderr": "error: no such object: " + argv[-1]}
        return {"returncode": 0, "stdout": out, "stderr": "", "timed_out": False}
    monkeypatch.setattr(sandbox, "process", fake)
    result = asyncio.run(sandbox.DockerSandbox(IMAGE).run(tmp_path, "", 2))
    assert not result["execution_complete"] and not result["passed"]


def test_test_failure_is_complete_but_not_passed(monkeypatch, tmp_path):
    async def fake(argv, text="", timeout=20):
        if argv[1] == "inspect":
            return {"returncode": 1, "stdout": "", "stderr": "Error: No such container: " + argv[-1]}
        return {"returncode": 1, "stdout": 'THORBENCH_TEST_RESULT={"passed":false,"tests_run":2}',
                "stderr": "test failed", "timed_out": False}
    monkeypatch.setattr(sandbox, "process", fake)
    result = asyncio.run(sandbox.DockerSandbox(IMAGE).run(tmp_path, "", 2))
    assert result["execution_complete"] and not result["passed"]


def test_foreign_cleanup_label_fails_closed(monkeypatch, tmp_path):
    calls = []
    async def fake(argv, text="", timeout=20):
        calls.append(argv)
        return {"returncode": 0, "stdout": "foreign", "stderr": ""}
    monkeypatch.setattr(sandbox, "process", fake)
    with pytest.raises(RuntimeError, match="ownership"):
        asyncio.run(sandbox.DockerSandbox(IMAGE).run(tmp_path, "", 2))
    assert not any(x[1] == "rm" for x in calls)


def test_container_timeout_and_cancel_always_cleanup(monkeypatch, tmp_path):
    calls = []
    async def fake(argv, text="", timeout=20):
        calls.append(argv)
        if argv[1] == "run":
            raise asyncio.CancelledError()
        return {"returncode": 1, "stdout": "", "stderr": "Error: No such object: " + argv[-1]}
    monkeypatch.setattr(sandbox, "process", fake)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(sandbox.DockerSandbox(IMAGE).run(tmp_path, "", 2))
    assert [x[1] for x in calls] == ["run", "inspect"]


def test_cleanup_process_exception_becomes_fatal_cleanup_error(monkeypatch, tmp_path):
    async def fake(argv, text="", timeout=20):
        if argv[1] == "inspect":
            raise OSError("daemon command unavailable")
        return {"returncode": 0, "stdout": "", "stderr": ""}
    monkeypatch.setattr(sandbox, "process", fake)
    with pytest.raises(sandbox.CleanupError):
        asyncio.run(sandbox.DockerSandbox(IMAGE).run(tmp_path, "", 2))


class Writer:
    def __init__(self): self.data = b""
    def write(self, data): self.data += data
    async def drain(self): pass
    def close(self): pass


class FakeProcess:
    def __init__(self, *, hang=False, cancel=False):
        self.stdin = Writer()
        self.stdout, self.stderr = asyncio.StreamReader(), asyncio.StreamReader()
        self.stdout.feed_data(b"x" * 40000); self.stdout.feed_eof()
        self.stderr.feed_data(b"error"); self.stderr.feed_eof()
        self.returncode = None
        self.hang, self.cancel = hang, cancel
        self.killed = False
    async def wait(self):
        if self.killed: return self.returncode
        if self.cancel: raise asyncio.CancelledError()
        if self.hang: await asyncio.Future()
        self.returncode = 0
        return 0
    def kill(self):
        self.killed = True; self.returncode = -9


@pytest.mark.parametrize("hang", [False, True])
def test_process_bounds_output_and_kills_timeout(monkeypatch, hang):
    async def check():
        proc = FakeProcess(hang=hang)
        async def fake(*argv, **kwargs):
            assert argv == ("docker", "fake")
            return proc
        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake)
        result = await sandbox.process(["docker", "fake"], "input", timeout=0.01)
        assert len(result["stdout"]) == sandbox.MAX_OUTPUT
        assert result["output_truncated"]
        assert result["timed_out"] is hang
        assert proc.killed is hang
        assert proc.stdin.data == b"input"
    asyncio.run(check())


def test_process_cancel_kills_cli_and_drains_pipes(monkeypatch):
    async def check():
        proc = FakeProcess(cancel=True)
        async def fake(*args, **kwargs): return proc
        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake)
        with pytest.raises(asyncio.CancelledError):
            await sandbox.process(["docker", "fake"])
        assert proc.killed
    asyncio.run(check())


def test_symlink_mount_rejected(tmp_path):
    link = tmp_path / "linked"; link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        sandbox.docker_argv(IMAGE, "thorbench-coding-" + "a" * 32, link)


def test_generated_syntax_or_import_failure_is_test_failure_not_infrastructure():
    raw = {"returncode": 1, "stdout": 'THORBENCH_TEST_RESULT={"passed":false,"tests_run":0,"load_error":"SyntaxError: invalid code"}',
           "stderr": "", "timed_out": False}
    result = sandbox.parse_report(raw, 5)
    assert result["execution_complete"] and not result["passed"]
    assert result["load_error"] == "SyntaxError: invalid code"
    assert "except Exception as exc" in sandbox.test_program("import stats")


@pytest.mark.parametrize("mode", ["inspect-error", "rm-error"])
def test_cleanup_errors_never_widen_permissions(monkeypatch, mode):
    calls = []
    name = "thorbench-coding-" + "c" * 32
    async def fake(argv, text="", timeout=20):
        calls.append(argv)
        if argv[1] == "inspect" and mode == "rm-error":
            return {"returncode":0,"stdout":"c" * 32,"stderr":""}
        return {"returncode":1,"stdout":"","stderr":"permission denied"}
    monkeypatch.setattr(sandbox, "process", fake)
    with pytest.raises(sandbox.CleanupError):
        asyncio.run(sandbox.cleanup(name))
    assert all("sudo" not in a and "--privileged" not in a for a in calls)

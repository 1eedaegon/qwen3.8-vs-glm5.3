"""Offline smoke-driver tests; conftest blocks real process/network calls."""
import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("coding_smoke", HERE / "sandbox_smoke.py")
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)
IMAGE = "sha256:" + "a" * 64


class FakeSandbox:
    calls = []
    fail_at = None

    def __init__(self, image):
        assert image == IMAGE

    async def run(self, root, tests, expected):
        position = len(type(self).calls)
        type(self).calls.append((root, tests, expected))
        if type(self).fail_at == position:
            raise smoke.sandbox.CleanupError("release unconfirmed")
        initial = root.name == "initial"
        return {"execution_complete":True,"passed":not initial,"tests_run":expected,
                "stdout": 'SANDBOX_METADATA={"python":"3.13.12","uid":65534}\n' if position == 0 else "",
                "stderr":"","argv":["docker","fake"],"returncode":1 if initial else 0}


@pytest.fixture
def fake_dependencies(monkeypatch):
    FakeSandbox.calls, FakeSandbox.fail_at = [], None
    async def inspect(argv, text="", timeout=20):
        assert argv[:3] == ["docker", "image", "inspect"]
        return {"returncode":0,"stdout":json.dumps({"Id":IMAGE,"Architecture":"arm64","Os":"linux",
                "RepoDigests":[],"Volumes":None,"User":"root","Entrypoint":["entrypoint.sh"]}),"stderr":""}
    monkeypatch.setattr(smoke.sandbox, "process", inspect)
    monkeypatch.setattr(smoke.sandbox, "DockerSandbox", FakeSandbox)


def test_smoke_runs_isolation_and_all_three_negative_positive_controls(tmp_path, fake_dependencies):
    result = asyncio.run(smoke.run(IMAGE, tmp_path / "smoke"))
    assert result["ok"] and result["completed_checks"] == 10
    assert len(FakeSandbox.calls) == 10
    assert sum(not x["expected_pass"] for x in result["checks"]) == 3
    assert sum(x["expected_pass"] for x in result["checks"]) == 7
    assert result["sandbox_metadata"]["uid"] == 65534
    assert len(list((tmp_path / "smoke").glob("check-*.json"))) == 10
    assert result["source_unchanged"]
    assert all("hidden_tests.py" not in {x.name for x in p.iterdir()} for p,_,_ in FakeSandbox.calls)


def test_cleanup_failure_stops_and_retains_partial_evidence(tmp_path, fake_dependencies):
    FakeSandbox.fail_at = 2
    result = asyncio.run(smoke.run(IMAGE, tmp_path / "smoke"))
    assert not result["ok"]
    assert len(FakeSandbox.calls) == 3
    assert result["completed_checks"] == 2
    assert "CleanupError" in result["error"]
    assert json.loads((tmp_path / "smoke/completion.json").read_text())["ok"] is False


def test_wrong_negative_control_fails_without_continuing(tmp_path, fake_dependencies, monkeypatch):
    class Wrong(FakeSandbox):
        async def run(self, root, tests, expected):
            result = await super().run(root,tests,expected)
            return {**result,"passed":True}
    monkeypatch.setattr(smoke.sandbox,"DockerSandbox",Wrong)
    result = asyncio.run(smoke.run(IMAGE,tmp_path / "smoke"))
    assert not result["ok"]
    assert result["completed_checks"] == 1
    assert "unexpected test outcome" in result["error"]


def test_image_volumes_are_rejected_before_containers(tmp_path, fake_dependencies, monkeypatch):
    async def bad(*args,**kwargs):
        return {"returncode":0,"stdout":json.dumps({"Id":IMAGE,"Os":"linux","Architecture":"arm64","Volumes":{"/data":{}},"RepoDigests":[]}),"stderr":""}
    monkeypatch.setattr(smoke.sandbox,"process",bad)
    result=asyncio.run(smoke.run(IMAGE,tmp_path/"smoke"))
    assert not result["ok"] and not FakeSandbox.calls
    assert "volume" in result["error"]


def test_existing_output_and_source_mismatch_rejected_before_commands(tmp_path, monkeypatch):
    (tmp_path/"exists").mkdir()
    with pytest.raises(FileExistsError): asyncio.run(smoke.run(IMAGE,tmp_path/"exists"))
    def changed(): raise ValueError("frozen source mismatch")
    monkeypatch.setattr(smoke,"verify_sources",changed)
    with pytest.raises(ValueError): asyncio.run(smoke.run(IMAGE,tmp_path/"new"))
    assert not (tmp_path/"new").exists()


def test_cancel_preserves_incomplete_status_and_propagates(tmp_path, fake_dependencies, monkeypatch):
    class Cancel(FakeSandbox):
        async def run(self,*args): raise asyncio.CancelledError()
    monkeypatch.setattr(smoke.sandbox,"DockerSandbox",Cancel)
    with pytest.raises(asyncio.CancelledError): asyncio.run(smoke.run(IMAGE,tmp_path/"smoke"))
    assert not json.loads((tmp_path/"smoke/completion.json").read_text())["ok"]


def test_docker_missing_optional_config_keys_uses_index_template(tmp_path, fake_dependencies, monkeypatch):
    async def compatible(argv, text="", timeout=20):
        template=argv[argv.index("--format") + 1]
        if any(field in template for field in (".Config.Volumes", ".Config.User", ".Config.Entrypoint")):
            return {"returncode":1,"stdout":"","stderr":'template parsing error: map has no entry for key "Volumes"'}
        assert 'index .Config "Volumes"' in template
        return {"returncode":0,"stdout":json.dumps({"Id":IMAGE,"Architecture":"arm64","Os":"linux"}),"stderr":""}
    monkeypatch.setattr(smoke.sandbox,"process",compatible)
    result=asyncio.run(smoke.run(IMAGE,tmp_path/"smoke"))
    assert result["ok"] and len(FakeSandbox.calls)==10


def test_initial_import_error_is_not_valid_negative_control(tmp_path, fake_dependencies, monkeypatch):
    class ImportFailure(FakeSandbox):
        async def run(self, root, tests, expected):
            result=await super().run(root,tests,expected)
            if root.name=="initial":
                return {**result,"tests_run":0,"load_error":"ImportError: wrong module"}
            return result
    monkeypatch.setattr(smoke.sandbox,"DockerSandbox",ImportFailure)
    result=asyncio.run(smoke.run(IMAGE,tmp_path/"smoke"))
    assert not result["ok"] and result["completed_checks"]==1
    assert len(FakeSandbox.calls)==2

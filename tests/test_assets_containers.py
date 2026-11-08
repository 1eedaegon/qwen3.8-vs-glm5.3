import os
import stat
from types import SimpleNamespace

import pytest

from thorbench.assets import CATALOG, catalog_metadata
from thorbench.containers import remove_owned


def sibling(name, size=10):
    return SimpleNamespace(rfilename=name, size=size, lfs=SimpleNamespace(sha256="0" * 64))


class FakeApi:
    def __init__(self, missing=None):
        self.calls, self.missing = [], missing

    def model_info(self, repo, files_metadata):
        self.calls.append(repo)
        files = [sibling("README.md")]
        for model in CATALOG.values():
            if repo == model["repo"]:
                files += [sibling(f"{folder}/{folder}-0000{i}-of-00002.gguf")
                          for _, folder in model["quants"] for i in (1, 2) if folder != self.missing]
            if repo == model["mtp"][0]:
                files += [sibling(model["mtp"][1], 3)]
        return SimpleNamespace(id=repo, sha="b" * 40, siblings=files)


def test_catalog_maps_each_quant_folder_and_mtp_draft_once_per_repo():
    api = FakeApi()
    candidates = catalog_metadata(api)
    assert len(api.calls) == len(set(api.calls))
    for model, entry in CATALOG.items():
        quants = [c for c in candidates if c["model"] == model and c["quant"] != "mtp"]
        assert [c["quant"] for c in quants] == [q for q, _ in entry["quants"]]
        assert all(len(c["files"]) == 2 and c["bytes"] == 20 for c in quants)
        draft = next(c for c in candidates if c["model"] == model and c["quant"] == "mtp")
        assert draft["repo"] == entry["mtp"][0] and draft["bytes"] == 3


def test_catalog_rejects_missing_quant_folder():
    with pytest.raises(ValueError, match="incomplete"):
        catalog_metadata(FakeApi(missing="UD-IQ1_S"))


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    log = tmp_path / "docker.log"
    script = tmp_path / "docker"
    script.write_text(f"""#!/bin/sh
echo "$@" >> {log}
if [ "$1" = inspect ]; then
  case "$4" in owned) echo true ;; foreign) echo "" ;; *) exit 1 ;; esac
fi
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    return log


def test_cleanup_removes_owned_and_refuses_foreign_containers(fake_docker):
    remove_owned("owned")
    assert "rm -f owned" in fake_docker.read_text()
    with pytest.raises(RuntimeError, match="unowned"):
        remove_owned("foreign")
    assert "rm -f foreign" not in fake_docker.read_text()
    remove_owned("gone")  # Already removed by --rm: nothing to do.

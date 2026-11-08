import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from thorbench.assets import (Downloader, choose_candidates, download_candidate, file_metadata,
                              safe_path)
from thorbench.containers import clean_environment, docker_argv
from thorbench.oneshot import choose_finalists, guarded, make_config, main
from thorbench.report import final_report
from thorbench.runtime import ReleaseError

GIB = 2**30


def candidate(model, quant, gib):
    return {"model": model, "quant": quant, "repo": "owner/model", "revision": "a" * 40,
            "files": [{"path": f"{quant}/model.gguf", "size": int(gib * GIB), "sha256": None}],
            "bytes": int(gib * GIB)}


THOR = [candidate("qwen", "iq3", 76.33), candidate("qwen", "q2", 73.45),
        candidate("qwen", "iq4", 87.25), candidate("qwen", "q4", 103.69),
        candidate("qwen", "mtp", 3.85),
        candidate("glm", "iq1", 86.69), candidate("glm", "iq1m", 90.88),
        candidate("glm", "iq2", 94.85), candidate("glm", "mtp", 4.61)]


def test_selection_fits_thor_ram_and_orders_downloads_for_stages():
    chosen, skipped = choose_candidates(THOR, int(99.3 * GIB), 511 * GIB)
    order = [(c["model"], c["quant"], c["role"]) for c in chosen]
    assert order[:4] == [("qwen", "iq3", "baseline"), ("qwen", "mtp", "mtp"),
                         ("glm", "iq1", "baseline"), ("glm", "mtp", "mtp")]
    assert {(m, q) for m, q, r in order[4:]} == {("qwen", "q2"), ("qwen", "iq4"), ("glm", "iq1m")}
    assert {(c["model"], c["quant"]) for c in skipped} == {("qwen", "q4"), ("glm", "iq2")}


def test_selection_respects_disk_and_reports_unfit_model():
    chosen, skipped = choose_candidates(THOR, int(99.3 * GIB), 200 * GIB)
    assert sum(c["bytes"] for c in chosen) + 20 * GIB <= 200 * GIB
    assert any("disk" in c["reason"] for c in skipped)
    chosen, skipped = choose_candidates(THOR, 50 * GIB, 511 * GIB)
    assert chosen == [] and all("memory" in c["reason"] for c in skipped)


def test_untrusted_download_paths_cannot_escape(tmp_path):
    for value in ("../escape", "/absolute", "ok/../../escape"):
        with pytest.raises(ValueError):
            safe_path(tmp_path, value)


def small(tmp_path):
    return {**candidate("qwen", "iq3", 0), "bytes": 4,
            "files": [{"path": "q4/model.gguf", "size": 4, "sha256": None}]}


def writer(content):
    def fetch(**kwargs):
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return str(path)
    return fetch


def test_verified_download_is_reused(tmp_path):
    path = download_candidate(small(tmp_path), tmp_path, fetch=writer(b"GGUF"), disk_reserve=0)
    assert Path(path).read_bytes() == b"GGUF"
    again = download_candidate(small(tmp_path), tmp_path, disk_reserve=0,
                               fetch=lambda **kw: pytest.fail("redownload"))
    assert again == path


def test_download_retries_network_errors_then_succeeds(tmp_path):
    calls = []
    def flaky(**kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("reset")
        return writer(b"GGUF")(**kwargs)
    download_candidate(small(tmp_path), tmp_path, fetch=flaky, disk_reserve=0, wait=lambda n: None)
    assert len(calls) == 3


def test_corrupt_download_is_deleted_and_fails_after_bounded_retries(tmp_path):
    with pytest.raises(RuntimeError, match="size mismatch"):
        download_candidate(small(tmp_path), tmp_path, fetch=writer(b"bad"), disk_reserve=0,
                           attempts=2, wait=lambda n: None)
    assert not list(tmp_path.rglob("model.gguf"))


def test_hub_lfs_metadata_object_and_dict_forms():
    sha = "f" * 64
    obj = SimpleNamespace(rfilename="a.gguf", size=1, lfs=SimpleNamespace(sha256=sha))
    raw = SimpleNamespace(rfilename="a.gguf", size=1, lfs={"sha256": sha})
    assert file_metadata(obj)["sha256"] == file_metadata(raw)["sha256"] == sha


def test_background_downloader_order_status_and_errors(tmp_path):
    items = [candidate("qwen", "iq3", 0), candidate("glm", "iq1", 0)]
    gate, order = threading.Event(), []
    def download(item, store):
        order.append(item["quant"])
        if item["quant"] == "iq1":
            raise RuntimeError("hub down")
        gate.wait(5)
        return f"/store/{item['quant']}"
    downloader = Downloader(tmp_path, items, tmp_path / "downloads.json", download=download).start()
    assert downloader.activity()[0] in (True, False)
    gate.set()
    assert downloader.path("qwen", "iq3") == "/store/iq3"
    with pytest.raises(RuntimeError, match="hub down"):
        downloader.path("glm", "iq1")
    downloader.thread.join(5)
    status = json.loads((tmp_path / "downloads.json").read_text())
    assert order == ["iq3", "iq1"] and status["qwen/iq3"] == "verified"
    assert status["glm/iq1"].startswith("failed")
    assert downloader.activity() == (False, 4)


def test_container_argv_is_scoped_and_does_not_forward_nix_driver_paths(tmp_path):
    cmd = docker_argv("sha256:abc", "thorbench-test", tmp_path, ["--help"])
    assert "--runtime=nvidia" in cmd and "--network=host" in cmd
    assert "--privileged" not in cmd and "thorbench.managed=true" in cmd
    env = clean_environment({"PATH": "/bin", "LD_LIBRARY_PATH": "/nix/cuda", "CUDA_HOME": "/nix/cuda"})
    assert env == {"PATH": "/bin"}


def record(case, repeat, speed, status="ok"):
    return {"case": {"id": case}, "repeat": repeat, "status": status,
            "workload": {"concurrency": 1}, "summary": {"valid": True, "e2e_tps_median": speed}}


def test_finalists_need_three_valid_repeats_and_span_stages():
    records = [record("qwen-gguf-baseline", i, 20) for i in range(3)]
    records += [record("qwen-gguf-q2", i, 30) for i in range(3)]
    records += [record("qwen-gguf-mtp3", 0, 100)]
    records += [record("qwen-gguf-kv-q8", i, 90, "ok" if i else "failed") for i in range(3)]
    assert choose_finalists(records, "qwen") == ["qwen-gguf-baseline", "qwen-gguf-q2"]
    assert choose_finalists([], "qwen") == []


def test_config_uses_selected_baseline(tmp_path):
    config = make_config("glm", {"iq1": str(tmp_path / "m.gguf")}, ["/bin/server"], "iq1")
    assert config["models"]["glm"]["baseline_artifact"] == "iq1"
    assert config["limits"]["reserve_gib"] < 8 and config["limits"]["max_runs"] >= 1000


def test_stage_errors_isolate_model_but_release_errors_stop_everything():
    def boom(outcome, ctx):
        raise ValueError("bad")
    assert guarded(boom, {"model": "glm", "status": "screened"}, {})["status"] == "failed"
    assert guarded(boom, {"model": "glm", "status": "failed"}, {})["status"] == "failed"
    def leak(outcome, ctx):
        raise ReleaseError("leak")
    with pytest.raises(ReleaseError):
        guarded(leak, {"model": "glm", "status": "screened"}, {})


def test_final_report_lists_ranking_and_unrun_items(tmp_path):
    outcomes = [{"model": "qwen", "status": "measured", "baseline": "iq3",
                 "finalists": ["qwen-gguf-baseline"], "stages": [str(tmp_path / "s")],
                 "records": [record("qwen-gguf-baseline", i, 41) for i in range(3)],
                 "download_errors": {"q2": "RuntimeError: x"}},
                {"model": "glm", "status": "unavailable", "reason": "no quant fits RAM/disk"}]
    final_report(tmp_path, outcomes, {"unsupported": ["NVFP4: too large"],
                                      "skipped": [{"model": "glm", "quant": "iq2", "reason": "memory"}]})
    text = (tmp_path / "report.md").read_text()
    assert "41.0 tok/s" in text and "NVFP4" in text and "glm/iq2" in text and "q2" in text


def test_invalid_port_writes_failure(tmp_path):
    assert main(["--out", str(tmp_path / "o"), "--store", str(tmp_path / "s"), "--port", "1"]) == 2
    assert "port" in json.loads((tmp_path / "o" / "failure.json").read_text())["reason"]


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_downloader_never_leaves_a_caller_blocked(tmp_path):
    def dies(item, store):
        raise SystemExit("worker killed")  # not an Exception: escapes _one
    downloader = Downloader(tmp_path, [candidate("qwen", "iq3", 0), candidate("glm", "iq1", 0)],
                            tmp_path / "downloads.json", download=dies).start()
    downloader.thread.join(5)
    for model, quant in (("qwen", "iq3"), ("glm", "iq1")):
        with pytest.raises(RuntimeError, match="worker stopped"):
            downloader.path(model, quant)


def test_status_write_failure_does_not_kill_downloads(tmp_path):
    downloader = Downloader(tmp_path, [candidate("qwen", "iq3", 0)], tmp_path / "missing" / "d.json",
                            download=lambda item, store: "/ok")
    downloader.thread.start()  # skip start()'s first write into the missing directory
    assert downloader.path("qwen", "iq3") == "/ok"


def test_resumed_partial_counts_toward_disk_check(tmp_path):
    from thorbench.assets import artifact_root, partial_bytes
    item = small(tmp_path)
    root = artifact_root(tmp_path, item)
    partial = root / ".cache/huggingface/download/q4/model.gguf.abc123.incomplete"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"GG")
    assert partial_bytes(root, "q4/model.gguf") == 2
    assert partial_bytes(root, "other/x.gguf") == 0

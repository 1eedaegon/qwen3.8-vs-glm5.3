"""End-to-end stage flow with the protocol fixture server (not performance evidence)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import thorbench.oneshot as oneshot
from thorbench.assets import artifact_path
from thorbench.config import base_config

FAKE = str(Path(__file__).with_name("fake_server.py"))


def fast_config():
    config = base_config()
    return {**config,
            "limits": {**config["limits"], "cooldown_s": 0, "stop_timeout_s": 1, "release_timeout_s": 5,
                       "release_settle_s": 0},
            "benchmark": {**config["benchmark"], "warmups": 1, "requests_per_slot": 1}}


class FakeDownloader:
    def __init__(self, failing):
        self.failing = failing
        self.activity = lambda: (False, 0)

    def path(self, model, quant):
        if quant in self.failing:
            raise RuntimeError(f"download failed: {model}/{quant}")


def item(quant, role):
    return {"model": "qwen", "quant": quant, "role": role, "repo": "o/r", "revision": "c" * 40,
            "files": [{"path": f"{quant}/m.gguf", "size": 4, "sha256": None}], "bytes": 4}


def test_options_quants_full_stages_run_sequentially(tmp_path, monkeypatch):
    monkeypatch.setattr(oneshot, "base_config", fast_config)
    store = tmp_path / "store"
    selected = [item("iq3", "baseline"), item("mtp", "mtp"), item("q2", "alternative"),
                item("iq4", "alternative")]
    for entry in selected[:3]:  # iq4 "fails to download": no file on disk.
        path = Path(artifact_path(store, entry))
        path.parent.mkdir(parents=True)
        path.write_bytes(b"GGUF")
    ctx = {"selected": selected, "downloader": FakeDownloader({"iq4"}), "store": store,
           "command": [sys.executable, FAKE], "out": tmp_path / "out", "idle": None, "drop": True,
           "args": SimpleNamespace(port=19880, retry_failed=False, skip_full=False)}
    outcomes = oneshot.benchmark_all(ctx)
    qwen = outcomes["qwen"]
    assert qwen["status"] == "measured", qwen.get("reason")
    assert outcomes["glm"]["status"] == "unavailable"
    assert "iq4" in qwen["download_errors"]
    names = [Path(s).name for s in qwen["stages"]]
    assert names[:2] == ["qwen-1-options", "qwen-2-quants"]
    assert all(n.startswith("qwen-3-full-") for n in names[2:]) and len(names) >= 3
    screened = {r["case"]["id"]: r["status"] for r in qwen["records"]}
    assert {"qwen-gguf-mtp3", "qwen-gguf-ple-lazy", "qwen-gguf-q2", "qwen-gguf-moe-cpu"} <= set(screened)
    assert screened["qwen-gguf-iq4"] == "skipped"  # retried automatically on resume
    assert all("release" in r for r in qwen["records"])
    assert (ctx["out"] / "outcomes.json").is_file()

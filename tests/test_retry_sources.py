"""Indexed FP4-Local downloads retain nested shards and the selected revision."""
import json
from types import SimpleNamespace

import pytest

from thorbench import campaign


def source_fixture(tmp_path, weight_map, extra=()):
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}))
    names = ["config.json", "tokenizer.json", "model.safetensors.index.json",
             "chat_template.jinja", "README.md", "unused.safetensors", *extra]
    siblings = [SimpleNamespace(rfilename=name, size=10, lfs=None) for name in names]
    calls = []

    def info(repo, **kwargs):
        calls.append(("info", kwargs))
        return SimpleNamespace(id=repo, sha="a" * 40, siblings=siblings)

    def fetch(**kwargs):
        calls.append(("fetch", kwargs))
        return str(index)

    return SimpleNamespace(model_info=info), fetch, calls


def test_fp4_source_downloads_only_indexed_shards_and_root_metadata(tmp_path):
    shards = ["tensors/model-01.safetensors", "tensors/model-02.safetensors"]
    api, fetch, calls = source_fixture(tmp_path, {"a": shards[0], "b": shards[1], "c": shards[0]},
                                       [*shards, "alternative/model.safetensors"])

    result = campaign.fp4_local_source(api, revision="a" * 40, fetch_index=fetch)

    assert {f["path"] for f in result["files"]} == {
        "config.json", "tokenizer.json", "model.safetensors.index.json", "chat_template.jinja", *shards}
    assert result["bytes"] == 60 and result["revision"] == "a" * 40
    assert calls[0] == ("info", {"files_metadata": True, "revision": "a" * 40})
    assert calls[1] == ("fetch", {"repo_id": campaign.QWEN_FP4_LOCAL,
                                   "filename": "model.safetensors.index.json", "revision": "a" * 40})


@pytest.mark.parametrize("path", ["../outside.safetensors", "/outside.safetensors",
                                  "tensors/../../outside.safetensors", "tensors\\outside.safetensors",
                                  "tensors//model.safetensors", "./model.safetensors",
                                  "file.bin", "", None, ["model.safetensors"]])
def test_fp4_source_rejects_unsafe_or_invalid_index_paths(tmp_path, path):
    api, fetch, _ = source_fixture(tmp_path, {"weight": path})
    with pytest.raises(ValueError, match="shard path"):
        campaign.fp4_local_source(api, fetch_index=fetch)


@pytest.mark.parametrize("weight_map", [{}, [], None, {"": "tensors/model.safetensors"}])
def test_fp4_source_requires_nonempty_tensor_mapping(tmp_path, weight_map):
    api, fetch, _ = source_fixture(tmp_path, weight_map)
    with pytest.raises(ValueError, match="weight_map"):
        campaign.fp4_local_source(api, fetch_index=fetch)


def test_fp4_source_rejects_missing_indexed_shards(tmp_path):
    api, fetch, _ = source_fixture(tmp_path, {"a": "tensors/missing.safetensors"})
    with pytest.raises(ValueError, match="missing.*tensors/missing"):
        campaign.fp4_local_source(api, fetch_index=fetch)


def test_fp4_source_rejects_missing_index_before_fetching(tmp_path):
    api, fetch, calls = source_fixture(tmp_path, {"a": "tensors/model.safetensors"})
    original_info = api.model_info

    def without_index(*args, **kwargs):
        info = original_info(*args, **kwargs)
        return SimpleNamespace(id=info.id, sha=info.sha,
                               siblings=[s for s in info.siblings if not s.rfilename.endswith("index.json")])

    api = SimpleNamespace(model_info=without_index)
    with pytest.raises(ValueError, match="missing.*index"):
        campaign.fp4_local_source(api, fetch_index=fetch)
    assert len(calls) == 1


def test_fp4_source_resolves_default_api_once_and_pins_index(tmp_path, monkeypatch):
    import huggingface_hub

    api, fetch, calls = source_fixture(tmp_path, {"a": "tensors/model.safetensors"},
                                       ["tensors/model.safetensors"])
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)

    result = campaign.fp4_local_source()

    assert result["revision"] == "a" * 40
    assert calls[0][1]["revision"] is None
    assert calls[1][1]["revision"] == result["revision"]


def test_fp4_source_rejects_unsafe_root_metadata(tmp_path):
    api, fetch, _ = source_fixture(tmp_path, {"a": "model.safetensors"},
                                   ["model.safetensors", "unsafe\\config.json"])
    with pytest.raises(ValueError, match="shard path"):
        campaign.fp4_local_source(api, fetch_index=fetch)

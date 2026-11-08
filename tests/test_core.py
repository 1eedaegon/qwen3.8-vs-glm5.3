import os

import pytest

from thorbench.config import base_config
from thorbench.matrix import artifact_files, command_for, experiments, preflight, workloads
from thorbench.metrics import qualify, summarize


def model_config(tmp_path, artifacts=("iq3",), mtp=False):
    paths = {}
    for name in artifacts + (("mtp",) if mtp else ()):
        path = tmp_path / f"{name}.gguf"
        path.write_bytes(b"GGUF")
        paths[name] = str(path)
    return {**base_config(), "models": {"qwen": {"name": "fixture", "baseline_artifact": artifacts[0],
                                                 "artifacts": paths}}}


def test_matrix_covers_requested_axes_and_only_llama(tmp_path):
    cases = experiments(model_config(tmp_path, ("iq3", "q2"), mtp=True))
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))
    for label in ("no-mmap", "ple-lazy", "kv-q8", "kv-q4", "moe-cpu", "moe-cache", "mtp3", "q2"):
        assert any(label in i for i in ids)
    assert not any("nvfp4" in i for i in ids)
    assert all(c["threads"] in (8, os.cpu_count()) for c in cases)


def test_mtp_case_only_with_draft_and_draft_fully_on_gpu(tmp_path):
    assert not any("mtp" in c["id"] for c in experiments(model_config(tmp_path)))
    config = model_config(tmp_path, mtp=True)
    case = next(c for c in experiments(config) if c["id"] == "qwen-gguf-mtp3")
    cmd = command_for(config, case, 18080, 1024, 1)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert cmd[cmd.index("--spec-draft-ngl") + 1] == "999"


def test_command_pins_fit_off_and_per_slot_context(tmp_path):
    config = model_config(tmp_path)
    case = next(c for c in experiments(config) if c["id"] == "qwen-gguf-moe-cache")
    cmd = command_for(config, case, port=18765, context=4096, concurrency=4)
    assert cmd[cmd.index("--fit") + 1] == "off"
    assert cmd[cmd.index("--ctx-size") + 1] == "16384"
    assert "--moe-cache-mib" in cmd and "--cpu-moe" in cmd
    assert len(workloads("full")) == 6


def test_split_gguf_requires_all_shards(tmp_path):
    first = tmp_path / "a-00001-of-00002.gguf"
    first.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="shard"):
        artifact_files(str(first))
    (tmp_path / "a-00002-of-00002.gguf").write_bytes(b"GGUF")
    assert len(artifact_files(str(first))) == 2


def test_preflight_memory_gate_missing_files_and_executable(tmp_path):
    config = model_config(tmp_path)
    config["runtimes"]["llama"]["command"] = ["/bin/sh"]
    baseline = experiments(config)[0]
    assert "memory gate" in preflight(config, baseline, 1)
    assert preflight(config, baseline, 2**40) is None
    config["models"]["qwen"]["artifacts"]["iq3"] = str(tmp_path / "missing.gguf")
    assert "missing" in preflight(config, baseline, 2**40)
    config = model_config(tmp_path)
    config["runtimes"]["llama"]["command"] = ["/missing/program"]
    assert "executable" in preflight(config, baseline, 2**40)


def row(n=256, elapsed=8.0, server=42.0):
    return {"output_tokens": n, "elapsed_s": elapsed, "ttft_s": 1.0,
            "server_decode_tps": server, "decode_estimate_tps": 36.0,
            "prompt_tokens": 512, "chunk_gaps_s": [0.02, 0.03]}


def test_metrics_keep_aggregate_distinct_and_reject_short_output():
    result = summarize([row(), row()], wall_s=8, expected_tokens=256)
    assert result["aggregate_tps"] == 64
    assert result["e2e_tps_median"] == 32
    assert result["valid"]
    assert not summarize([row(2)], 8, 256)["valid"]


def test_target_requires_repeats_concurrency_one_and_exact_metric():
    result = {**summarize([row()], 8, 256), "concurrency": 1}
    assert not qualify([result] * 3, "e2e", 40)
    assert qualify([result] * 3, "server_decode", 40)
    assert not qualify([result] * 2, "server_decode", 40)
    assert not qualify([{**result, "concurrency": 4}] * 3, "server_decode", 40)
    assert not qualify([{**result, "server_decode_tps_median": None}] * 3, "server_decode", 40)


def test_placement_reads_offload_and_flash_attention_fallback():
    from thorbench.matrix import placement
    log = ("load_tensors: offloaded 7/7 layers to GPU\n"
           "W resolve_fused_ops: layer 0 is assigned to device CUDA0 but "
           "Flash Attention is assigned to device CPU (usually due to missing support)\n")
    assert placement(log) == {"gpu_layers": "7/7", "fa_on_cpu": True}
    assert placement("nothing") == {"gpu_layers": None, "fa_on_cpu": False}

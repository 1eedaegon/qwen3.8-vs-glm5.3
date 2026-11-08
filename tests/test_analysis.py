import pytest
import struct

from thorbench import analysis


def write_gguf(path, tensors, meta):
    def s(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, value in meta.items():
        out += s(key) + (struct.pack("<I", 8) + s(value) if isinstance(value, str) else struct.pack("<II", 4, value))
    for name, dims, kind in tensors:
        out += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", kind, 0)
    path.write_bytes(out)


def test_gguf_bytes_per_token_counts_dense_and_routed_share(tmp_path):
    f = tmp_path / "m.gguf"
    write_gguf(f, [("blk.0.attn_q.weight", [2**20, 512], 1), ("blk.0.ffn_up_exps.weight", [2**20, 512, 4], 1),
                   ("token_embd.weight", [256, 100], 1), ("blk.1.nextn.eh_proj.weight", [256, 2], 1)],
               {"general.architecture": "x", "x.expert_count": 4, "x.expert_used_count": 1})
    r = analysis.gguf_model([f])
    assert r["arch"] == "x" and r["experts_used"] == 1
    dense, experts = 2**29 * 2, 2**31 * 2  # header only: sizes need no data
    assert r["bytes_per_token_gb"] == round((dense + experts / 4) / 1e9, 3)
    assert set(r["by_class_gib"]) == {"dense", "experts", "embed", "mtp"}


def test_classes_and_acceptance_and_fits():
    assert analysis.classify("per_layer_token_embd.weight") == "ple"
    assert analysis.classify("model.layers.3.mlp.experts.7.up_proj.weight") == "experts"
    assert analysis.classify("model.visual.blocks.0.w") == "vision"
    assert analysis.acceptance("x #mean acc len = 3.13, y") == 3.13
    assert analysis.acceptance("Mean acceptance length: 3.0\nMean acceptance length: 4.0") == 3.5
    assert analysis.acceptance("") is None
    pooled = ("Accepted: 6 tokens, Drafted: 9 tokens, Per-position acceptance rate: 1.0, 0.5, 0.5, x\n"
              "Accepted: 0 tokens, Drafted: 3 tokens, Per-position acceptance rate: 0.0, 0.0, 0.0, x")
    assert analysis.acceptance(pooled) == 2.5
    a, b, r2 = analysis.linear_fit([(1, 3), (2, 5), (3, 7)])
    assert (round(a, 6), round(b, 6), round(r2, 6)) == (1, 2, 1)
    assert analysis.mtp_step_cost(3.0, 30.0, 20.0) == 2.0
    assert analysis.mtp_step_cost(None, 1, 1) is None
    assert analysis.roofline(4.0, 240) == 60.0
    t = analysis.tegra("RAM 1/2MB CPU [10%@1,30%@1] VDD_GPU 20000mW/1mW\nCPU [20%@1,20%@1] VDD_GPU 30000mW/1mW")
    assert t["cpu_util_avg_pct"] == 20 and t["gpu_power_w_p90"] == 30.0


def test_safetensors_header(tmp_path):
    import json
    header = json.dumps({"a.weight": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
                         "__metadata__": {}}).encode()
    f = tmp_path / "m.safetensors"
    f.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 12)
    assert analysis.safetensors_tensors(f) == [("a.weight", [2, 3], "BF16", 12)]


def test_vllm_launch_is_wrapped_in_nsys_without_changing_engine_args():
    from thorbench import engines, profile_vllm
    case = {"model": "qwen", "engine": "vllm-nemoclaw", "artifact": "fp8hybrid", "kv": "auto", "mtp": 3}
    argv = engines.command(engines.ENGINES["vllm-nemoclaw"], case, "/m", 1, 1024, 1, .85, "/s", "/c")
    wrapped = profile_vllm.wrap(argv, "/s/nsys", "/root/.cache/x")
    split = wrapped.index("--")
    assert wrapped[wrapped.index("--entrypoint") + 1] == "/s/nsys"
    assert wrapped[split + 1] == "profile" and "--capture-range=cudaProfilerApi" in wrapped
    tail = wrapped[wrapped.index("vllm", split):]
    assert tail[1:-2] == argv[argv.index("--") + 1:]  # Engine args unchanged.
    assert tail[-2:] == ["--profiler-config", '{"profiler": "cuda"}']
    assert argv[:argv.index("--entrypoint")] == wrapped[:wrapped.index("--entrypoint")]  # Same env/mounts.


def write_trace(path, rows):
    head = "Start (ns),Duration (ns),CorrId,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,Reg/Trd,StcSMem (MB),DymSMem (MB)," \
           "Bytes (MB),Throughput (MB/s),SrcMemKd,DstMemKd,Device,Ctx,GreenCtx,Strm,Name\n"
    path.write_text(head + "".join(f'{s},{d},1,,,,,,,,,,0,0,,,dev,1,,7,"{n}"\n' for s, d, n in rows))


def test_token_summary_splits_at_readback_and_separates_weight_kernels(tmp_path):
    d2h = "[CUDA memcpy Device-to-Host]"
    rows = [(0, 1, d2h)]
    for step in range(3):
        base = step * 10**6 + 10
        rows += [(base, 500_000, "void mul_mat_vec_q<(ggml_type)14, (int)1>(const void *)"),
                 (base + 600_000, 100_000, "quantize_q8_1(const float *)"), (base + 900_000, 1, d2h)]
    f = tmp_path / "k.csv"
    write_trace(f, rows)
    r = analysis.token_summary(f, "x")
    assert r["steps"] == 3 and r["modal_kernels"] == 2
    assert (r["weight_ms"], r["other_ms"], r["gpu_busy_ms"], r["wall_ms"]) == (0.5, 0.1, 0.6, 1.0)
    assert r["top"][0][0] == "void mul_mat_vec_q<(ggml_type)14, (int)1>"


def test_ncu_breakdown_groups_kernels(tmp_path):
    f = tmp_path / "n.csv"
    f.write_text('==PROF== noise\n"ID","Kernel Name","Metric Name","Metric Value"\n'
                 '"1","mul_mat_vec_q_moe<1>","gpu__time_duration.sum","2000"\n'
                 '"2","rms_norm_f32","gpu__time_duration.sum","5,000"\n')
    k = analysis.ncu_kernels(f)
    assert k == [("mul_mat_vec_q_moe<1>", 2000.0), ("rms_norm_f32", 5000.0)]
    b = analysis.kernel_breakdown(k, 1)
    assert b["kernels_per_step"] == 2 and b["kernels_under_10us_per_step"] == 2
    assert set(b["by_group"]) == {"moe-weights", "norm/elementwise"}


def test_profile_case_runs_one_wrapped_server_and_exports(tmp_path, monkeypatch):
    from thorbench import profile_vllm
    calls = []

    class FakeServer:
        def __init__(self, command, env, port, directory, **kw):
            calls.append(("server", command))
            self.url, self.proc = "http://x", type("P", (), {"poll": lambda self: 0})()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    async def fake_requests(url, model, path, seed):
        return {"output_tokens": 256, "elapsed_s": 7.0, "ttft_s": .6}
    monkeypatch.setattr(profile_vllm, "Server", FakeServer)
    monkeypatch.setattr(profile_vllm, "requests", fake_requests)
    monkeypatch.setattr(profile_vllm, "nsys_tree", lambda store: "/s/nsys")
    monkeypatch.setattr(profile_vllm, "recover_memory", lambda: None)
    monkeypatch.setattr(profile_vllm, "gpu_healthy", lambda: True)
    monkeypatch.setattr(profile_vllm, "available_memory", lambda: 200 * 2**30)
    def fake_export(folder, label):
        for suffix in ("kern.csv", "api.csv"):
            (folder / f"{label}.{suffix}").write_text("x")
    monkeypatch.setattr(profile_vllm, "export", fake_export)

    class ReportingServer(FakeServer):
        def __init__(self, command, env, port, directory, **kw):
            super().__init__(command, env, port, directory, **kw)
            report = command[command.index("-o") + 1].replace("/root/.cache/", "")
            (tmp_path / "store" / "engine-cache" / "vllm-nemoclaw-profile" / f"{report}.nsys-rep").write_text("r")
    monkeypatch.setattr(profile_vllm, "Server", ReportingServer)
    ctx = {"out": tmp_path / "campaign", "store": tmp_path / "store"}
    result = profile_vllm.nemoclaw_profiles(ctx, {"fp8hybrid": "/m/f", "original": "/m/o"})
    assert [r["case"]["mtp"] for r in result.values()] == [0, 3, 3]
    assert len(calls) == 3 and all("--capture-range=cudaProfilerApi" in c for _, c in calls)
    again = profile_vllm.nemoclaw_profiles(ctx, {"fp8hybrid": "/m/f", "original": "/m/o"})  # Resumable.
    assert len(calls) == 3 and again["recipe"]["profiled_request"]["ttft_s"] == .6
    assert not list((tmp_path / "campaign").glob("**/*.nsys-rep"))  # Reports stay out of the project tree.
    monkeypatch.setattr(profile_vllm, "available_memory", lambda: 10 * 2**30)
    (tmp_path / "analysis" / "vllm" / "nemoclaw-recipe.json").unlink()
    salvaged = profile_vllm.nemoclaw_profiles(ctx, {"fp8hybrid": "/m/f", "original": "/m/o"})  # Report reused.
    assert len(calls) == 3 and salvaged["recipe"]["profiled_request"] is None
    (tmp_path / "analysis" / "vllm" / "nemoclaw-recipe.json").unlink()
    (tmp_path / "store" / "engine-cache" / "vllm-nemoclaw-profile" / "nemoclaw-recipe.nsys-rep").unlink()
    with pytest.raises(RuntimeError, match="memory gate"):
        profile_vllm.nemoclaw_profiles(ctx, {"fp8hybrid": "/m/f", "original": "/m/o"})


def test_llama_profile_variants_override_flags_and_resume(tmp_path, monkeypatch):
    from thorbench import profile_llama
    a = profile_llama.argv("/s", "/o", "/m.gguf", "none", ["-fa", "0"], "x")
    script = a[-1]
    assert " -fa 0" in script and script.count("-fa") == 1 and "-lm none" in script
    assert a[a.index("--entrypoint") + 1] == "bash" and "thorbench.managed=true" in a
    ran = []
    monkeypatch.setattr(profile_llama, "recover_memory", lambda: None)
    monkeypatch.setattr(profile_llama, "gpu_healthy", lambda: True)
    monkeypatch.setattr(profile_llama, "available_memory", lambda: 200 * 2**30)

    def fake_run(cmd, stdout, stderr, check, timeout):
        label = cmd[-1].split("-o /out/")[1].split()[0]
        out = tmp_path / "analysis" / "llama"
        (out / f"{label}.bench.jsonl").write_text('{"avg_ts": 20.0}\n')
        write_trace(out / f"{label}.kern.csv", [(0, 1, "[CUDA memcpy Device-to-Host]"), (10, 5000, "k(int)"),
                                                (10**6, 1, "[CUDA memcpy Device-to-Host]"),
                                                (10**6 + 10, 5000, "k(int)"), (2 * 10**6, 1, "[CUDA memcpy Device-to-Host]")])
        ran.append(label)
    monkeypatch.setattr(profile_llama.subprocess, "run", fake_run)
    model = tmp_path / "m.gguf"
    model.write_text("x")
    monkeypatch.setattr("thorbench.assets.artifact_path", lambda store, item: str(model))
    ctx = {"out": tmp_path / "campaign", "store": tmp_path, "catalog": {k: {} for k in
           [("qwen", "iq3"), ("glm", "iq1")]}}
    r = profile_llama.llama_profiles(ctx)
    assert set(r) == set(profile_llama.VARIANTS) and r["glm-iq1-fa0"]["bench_tps"] == 20.0
    assert len(ran) == len(profile_llama.VARIANTS)
    profile_llama.llama_profiles(ctx)
    assert len(ran) == len(profile_llama.VARIANTS)  # Resumed from summaries.


def test_case_server_args_reach_vllm_command():
    from thorbench import engines
    case = {"model": "qwen", "engine": "vllm-nemoclaw", **engines.NEMOCLAW_CUDAGRAPH["recipe-mtp4-cg5"], "kv": "auto"}
    argv = engines.command(engines.ENGINES["vllm-nemoclaw"], case, "/m", 1, 1024, 1, .85, "/s", "/c")
    assert "-cc.cudagraph_capture_sizes=[1,2,4,5,8]" in argv
    assert '"num_speculative_tokens": 4' in " ".join(argv)


def test_spec_steps_separate_step_cost_from_acceptance():
    row = {"output_tokens": 257, "decode_estimate_tps": 40.0,
           "spec_counters": {"num_drafts_total": 64.0, "num_accepted_tokens_total": 192.0}}
    r = analysis.spec_steps(row)
    assert r == {"steps": 64.0, "accept_len": 4.0, "step_ms": 100.0, "decode_tps": 40.0}
    assert analysis.spec_steps({"output_tokens": 5, "decode_estimate_tps": 1}) is None

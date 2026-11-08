import json
import sys
from pathlib import Path

import pytest

import thorbench.engines as engines
from thorbench.config import base_config
from thorbench.factors import attempt_factors
from thorbench.runner import run

FAKE = str(Path(__file__).with_name("fake_server.py"))


def checkpoint(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    root = tmp_path / "ckpt"
    root.mkdir()
    vocab = {f"w{i}": i for i in range(4000)} | {"[UNK]": 4000}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(root / "tokenizer.json"))
    (root / "config.json").write_text("{}")
    (root / "model-1.safetensors").write_bytes(b"x" * 16)
    return root


def test_cases_commands_and_memory_fraction(tmp_path):
    cases = engines.engine_cases("vllm", "glm", "reap", "glm-reap", 95)
    assert [c["id"] for c in cases] == ["glm-reap-vllm-baseline", "glm-reap-vllm-kv-fp8", "glm-reap-vllm-mtp3"]
    vllm = engines.command(engines.ENGINES["vllm"], cases[2], "/m", 18080, 1024, 1, 0.7, "/s", "/c")
    assert "--engine" in vllm and vllm[vllm.index("--entrypoint") + 1] == "vllm"
    assert json.loads(vllm[vllm.index("--speculative-config") + 1])["num_speculative_tokens"] == 3
    sg = engines.command(engines.ENGINES["sglang"], {**cases[1], "engine": "sglang"}, "/m", 1, 2, 1, .5, "/s", "/c")
    assert "sglang.launch_server" in sg and sg[sg.index("--kv-cache-dtype") + 1] == "fp8_e4m3"
    b12x = engines.command(engines.ENGINES["vllm-b12x"], cases[0], "/m", 1, 2, 1, .5, "/s", "/c")
    assert "VLLM_PLE_TABLE_MEMORY=disk" in b12x and "CUTE_DSL_ARCH=sm_110a" in b12x
    gib = 2**30
    assert engines.memory_fraction(116 * gib, 123 * gib) == round(104 / 123, 3)
    assert engines.memory_fraction(20 * gib, 123 * gib) == 0.3
    assert engines.memory_fraction(200 * gib, 123 * gib) == 0.85


def test_preflight_checks_checkpoint_and_memory(tmp_path):
    root = checkpoint(tmp_path)
    case = {"resident_gib": 95}
    assert engines.preflight(case, str(root), 200 * 2**30, 6) is None
    assert "memory gate" in engines.preflight(case, str(root), 50 * 2**30, 6)
    assert "missing" in engines.preflight(case, str(tmp_path), 200 * 2**30, 6)


def test_checkpoint_index_finds_nested_shards_and_counts_each_once(tmp_path):
    root = checkpoint(tmp_path)
    (root / "tensors").mkdir()
    first, second = root / "tensors/a.safetensors", root / "tensors/b.safetensors"
    first.write_bytes(b"a" * 32)
    second.write_bytes(b"b" * 64)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "layer.a": "tensors/a.safetensors", "layer.b": "tensors/b.safetensors",
        "layer.c": "tensors/a.safetensors"}}))
    assert engines.checkpoint_files(root) == [first, second]
    assert "memory gate" in engines.preflight({}, root, 95, 0)
    assert engines.preflight({}, root, 96, 0) is None


@pytest.mark.parametrize("index", ["broken json", "{}", '{"weight_map":{}}',
                                  '{"weight_map":{"x":null}}', '{"weight_map":{"x":1}}'])
def test_invalid_checkpoint_index_does_not_fall_back_to_unrelated_flat_weights(tmp_path, index):
    root = checkpoint(tmp_path)
    (root / "model.safetensors.index.json").write_text(index)
    with pytest.raises(ValueError, match="index"):
        engines.checkpoint_files(root)


@pytest.mark.parametrize("relative", ["../escape.safetensors", "/escape.safetensors",
                                     "tensors/../escape.safetensors", "weights.bin"])
def test_checkpoint_index_rejects_unsafe_shard_names(tmp_path, relative):
    root = checkpoint(tmp_path)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": relative}}))
    with pytest.raises(ValueError, match="unsafe"):
        engines.checkpoint_files(root)


def test_checkpoint_index_requires_every_referenced_shard(tmp_path):
    root = checkpoint(tmp_path)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "x": "model-1.safetensors", "y": "tensors/missing.safetensors"}}))
    assert "missing" in engines.preflight({}, root, 200 * 2**30, 0)


def test_checkpoint_allows_hf_snapshot_blob_links_but_rejects_other_targets(tmp_path):
    repo = tmp_path / "models--fixture"
    root, blobs = repo / "snapshots/revision", repo / "blobs"
    root.mkdir(parents=True)
    blobs.mkdir()
    (root / "config.json").write_text("{}")
    (root / "tokenizer.json").write_text("{}")
    blob, shard = blobs / "verified-hash", root / "model.safetensors"
    blob.write_bytes(b"weights")
    shard.symlink_to("../../blobs/verified-hash")
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": shard.name}}))
    assert engines.checkpoint_files(root) == [shard]
    shard.unlink()
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"outside")
    shard.symlink_to(outside)
    with pytest.raises(ValueError, match="unsafe"):
        engines.checkpoint_files(root)


@pytest.mark.parametrize("fixed_seed", [False, True])
def test_engine_run_end_to_end_with_fake_server_records_factors(tmp_path, monkeypatch, fixed_seed):
    root = checkpoint(tmp_path)
    monkeypatch.setattr(engines, "command", lambda spec, case, path, port, *a: [sys.executable, FAKE, "--port", str(port)])
    observed, policies, original = [], [], engines.measure_workload

    async def measure(*args, **kwargs):
        observed.append(args[7])
        policies.append(kwargs.get("fresh_connections", False))
        return await original(*args, **kwargs)

    monkeypatch.setattr(engines, "measure_workload", measure)
    config = base_config()
    config = {**config, "models": {"glm": {"name": "fixture", "baseline_artifact": "reap", "artifacts": {"reap": str(root)}}},
              "runtimes": {"llama": {"command": [sys.executable]}},
              "engines": {"vllm": {**engines.ENGINES["vllm"], "image": "sha256:abc"}},
              "engine_store": str(tmp_path), "engine_cache": str(tmp_path / "cache"),
              "benchmark": {**config["benchmark"], "warmups": 1, "requests_per_slot": 1, "repeats": 2,
                            "fixed_seed": fixed_seed, "fresh_connections": fixed_seed},
              "limits": {**config["limits"], "cooldown_s": 0, "stop_timeout_s": 1, "release_timeout_s": 5,
                         "release_settle_s": 0}}
    dest = tmp_path / "stage"
    dest.mkdir()
    (dest / "engine.json").write_text(json.dumps({"engine": "vllm", "ok": True, "arch_list": ["sm_110"],
                                                  "vllm": "0.x", "tag": "t"}))
    cases = engines.engine_cases("vllm", "glm", "reap", "glm-reap", 1)
    results = run(config, dest, select=["glm-reap-vllm-baseline"], port=19891, cases=cases)
    assert [r["status"] for r in results] == ["ok", "ok"]
    seed = config["benchmark"]["seed"]
    assert observed == ([seed, seed] if fixed_seed else [seed, seed + 1])
    assert policies == [fixed_seed, fixed_seed]
    assert results[0]["summary"]["requests"] == 1 and results[0]["summary"]["valid"]
    factors = attempt_factors(results[0]["directory"])
    assert factors["engine_probe_ok"] is True and factors["engine_sm110_kernels"] is True
    assert factors["image"].startswith("sha256:abc") and factors["gpu_mem_util"] is not None


@pytest.mark.parametrize("fresh", [False, True])
def test_engine_connection_policy_controls_actual_http_connection_reuse(monkeypatch, fresh):
    import asyncio
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    peers = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *args):
            pass
        def do_GET(self):
            peers.append(("GET", self.client_address))
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            peers.append(("POST", self.client_address))
            payload = (b'data: {"choices":[{"text":"test"}]}\n\n'
                       b'data: {"usage":{"prompt_tokens":32,"completion_tokens":16}}\n\n'
                       b'data: [DONE]\n\n')
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    monkeypatch.setattr(engines, "tokenizer", lambda path: None)
    monkeypatch.setattr(engines, "token_prompt", lambda *args: [1] * 32)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = asyncio.run(engines.measure_workload(f"http://127.0.0.1:{server.server_port}", "q", "/m",
            {"input_tokens": 32, "output_tokens": 16, "concurrency": 1}, 1, 2, 5, 42, fresh_connections=fresh))
        assert result["summary"]["valid"] and result["summary"]["requests"] == 2
        assert [method for method, address in peers] == ["POST", "GET", "POST", "GET", "POST"]
        # The completion stream can close its connection at [DONE]; the metrics
        # GET immediately before each measured POST exposes actual pool reuse.
        assert all((peers[i][1] != peers[i + 1][1]) == fresh for i in (1, 3))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_every_vllm_engine_disables_sm110_crashing_kernels_and_nemoclaw_matches_recipe():
    for name, spec in engines.ENGINES.items():
        if spec["kind"] == "vllm":
            assert any(v.startswith("VLLM_DISABLED_KERNELS=") and "CutlassFp8BlockScaledMMKernel" in v
                       for v in spec["env"]), name
    cases = {c["id"]: c for c in engines.engine_cases("vllm-nemoclaw", "qwen", "fp8hybrid", "qwen-radixark", 77)}
    recipe = cases["qwen-radixark-vllm-nemoclaw-recipe"]
    cmd = engines.command(engines.ENGINES["vllm-nemoclaw"], recipe, "/m/hybrid", 18080, 1024, 1, 0.8, "/s", "/c")
    assert "VLLM_FP8_HYBRID=1" in cmd and "VLLM_PLE_MMAP=1" in cmd and "--moe-backend" in cmd
    assert json.loads(cmd[cmd.index("--speculative-config") + 1])["num_speculative_tokens"] == 3
    original = engines.command(engines.ENGINES["vllm-nemoclaw"], cases["qwen-radixark-vllm-nemoclaw-original-mtp3"],
                               "/m/orig", 1, 2, 1, .5, "/s", "/c")
    assert "VLLM_FP8_HYBRID=1" not in original


def test_shell_runtime_command_and_chat_measurement(tmp_path, monkeypatch):
    root = checkpoint(tmp_path)
    spec = {"image": "img", "kind": "shell", "serve": "run --port {port} --model {path}", "env": []}
    cmd = engines.command(spec, {"model": "qwen"}, "/m", 18999, 1024, 1, .5, "/s", "/c")
    assert cmd[-2:] == ["-lc", "run --port 18999 --model /m"]
    import asyncio, socket, subprocess, time as _time
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([sys.executable, FAKE, "--port", str(port), "--mode", "chat"])
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=.1).close()
                break
            except OSError:
                _time.sleep(.05)
        result = asyncio.run(engines.measure_workload(f"http://127.0.0.1:{port}", "qwen", str(root),
                             {"input_tokens": 32, "output_tokens": 16, "concurrency": 1}, 1, 2, 5, 1, api="chat"))
        assert result["summary"]["valid"] and result["requests"][0]["chat_api"]
    finally:
        proc.terminate()
        proc.wait()


def test_spec_counters_are_attached_per_sequential_request():
    import asyncio
    import httpx
    from thorbench import engines
    state = {"drafts": 0}

    def handler(request):
        if request.url.path == "/metrics":
            body = (f'vllm:spec_decode_num_drafts_total{{model="q"}} {state["drafts"]}\n'
                    f'vllm:spec_decode_num_accepted_tokens_total{{model="q"}} {state["drafts"] * 2}\n'
                    '# HELP x\nvllm:other_total 5\n')
            return httpx.Response(200, text=body)
        return httpx.Response(404)

    async def request():
        state["drafts"] += 7
        return {"output_tokens": 15}

    async def main():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://x") as client:
            row = await engines.with_spec(client, request())
            assert row["spec_counters"] == {"num_drafts_total": 7.0, "num_accepted_tokens_total": 14.0}
            assert await engines.spec_counters(client) == {"vllm:spec_decode_num_drafts_total": 7.0,
                                                           "vllm:spec_decode_num_accepted_tokens_total": 14.0}

        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)),
                                     base_url="http://x") as client:
            assert await engines.with_spec(client, request()) == {"output_tokens": 15}
    asyncio.run(main())


def test_output_hash_covers_text_beyond_the_saved_sample():
    import asyncio
    import hashlib
    import httpx
    output = "x" * 512 + "untruncated suffix"
    payload = (f'data: {json.dumps({"choices": [{"text": output}]})}\n\n'
               'data: {"usage":{"prompt_tokens":32,"completion_tokens":16}}\n\n'
               'data: [DONE]\n\n')

    async def main():
        transport = httpx.MockTransport(lambda request: httpx.Response(200, text=payload))
        async with httpx.AsyncClient(transport=transport, base_url="http://fixture") as client:
            row = await engines.generate(client, "qwen", [1] * 32, 16, 3)
        assert row["text_sample"] == output[:512]
        assert row["text_sha256"] == hashlib.sha256(output.encode()).hexdigest()

    asyncio.run(main())


@pytest.mark.parametrize("engine_api", [False, True])
def test_warmup_uses_requested_concurrency_and_is_not_measured(monkeypatch, engine_api):
    import asyncio
    import thorbench.client as client_module
    module = engines if engine_api else client_module
    waves, pending = [], []

    async def generate(*args, **kwargs):
        pending.append(1)
        await asyncio.sleep(0)
        if pending:
            waves.append(len(pending))
            pending.clear()
        return {"prompt_tokens": 32, "output_tokens": 16}

    async def prompt(*args):
        return [1] * 32

    monkeypatch.setattr(module, "generate", generate)
    monkeypatch.setattr(module, "summarize", lambda rows, wall, expected: {"valid": True, "requests": len(rows)})
    shape = {"input_tokens": 32, "output_tokens": 16, "concurrency": 4}
    if engine_api:
        monkeypatch.setattr(engines, "tokenizer", lambda path: None)
        monkeypatch.setattr(engines, "token_prompt", lambda *args: [1] * 32)
        result = asyncio.run(engines.measure_workload("http://fixture", "qwen", "/fixture", shape, 2, 1, 5, 42))
    else:
        monkeypatch.setattr(client_module, "token_prompt", prompt)
        result = asyncio.run(client_module.measure_workload("http://fixture", shape, 2, 1, 5, 42))
    assert waves == [4, 4, 4]
    assert result["summary"]["requests"] == 4

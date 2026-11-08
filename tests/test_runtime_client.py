import asyncio
import os
import socket
import sys
from pathlib import Path

import httpx
import pytest

from thorbench.client import generate, token_prompt, measure_workload
from thorbench.runtime import Server, available_memory, port_available, snapshot

FAKE = str(Path(__file__).with_name("fake_server.py"))


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def server(tmp_path, mode="normal"):
    port = free_port()
    return Server([sys.executable, FAKE, "--port", str(port), "--mode", mode],
                  {}, port, tmp_path, startup_timeout=5, stop_timeout=1,
                  min_available_bytes=0)


def test_owned_server_readiness_teardown_and_port_collision(tmp_path):
    process = server(tmp_path)
    with process:
        assert process.proc.poll() is None
        assert not port_available(process.port)
        pid = process.proc.pid
    assert process.proc.poll() is not None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert port_available(process.port)


def test_server_exits_early_and_low_memory_fail_cleanly(tmp_path):
    broken = Server([sys.executable, "-c", "raise SystemExit(3)"], {},
                    free_port(), tmp_path, startup_timeout=3, stop_timeout=1)
    with pytest.raises(RuntimeError, match="exited"):
        with broken:
            pass
    low = server(tmp_path)
    low.min_available_bytes = 10**20
    with pytest.raises(RuntimeError, match="memory"):
        with low:
            pass
    assert low.proc.poll() is not None


def test_streaming_counts_real_usage_and_has_separate_timings(tmp_path):
    with server(tmp_path) as process:
        async def run():
            async with httpx.AsyncClient(base_url=process.url, trust_env=False) as client:
                ids = await token_prompt(client, 64, "abc")
                assert len(ids) == 64
                result = await generate(client, ids, 256, 3)
                assert result["output_tokens"] == 256
                assert result["ttft_s"] > 0
                assert result["server_decode_tps"] == 100
                assert len(result["chunk_gaps_s"]) == 1
        asyncio.run(run())


@pytest.mark.parametrize("mode", ["no-usage", "truncated"])
def test_incomplete_protocol_never_becomes_benchmark_success(tmp_path, mode):
    with server(tmp_path, mode) as process:
        async def run():
            async with httpx.AsyncClient(base_url=process.url, trust_env=False) as client:
                with pytest.raises(ValueError):
                    await generate(client, [1] * 20, 256, 3)
        asyncio.run(run())


def test_measure_concurrency_and_detects_short_generation(tmp_path):
    with server(tmp_path, "short") as process:
        result = asyncio.run(measure_workload(process.url,
            {"input_tokens": 64, "output_tokens": 256, "concurrency": 2},
            warmups=1, requests_per_slot=2, timeout=3, seed=4))
        assert result["summary"]["requests"] == 4
        assert not result["summary"]["valid"]


def test_snapshot_records_memory_and_machine():
    assert available_memory() > 0
    info = snapshot()
    assert "platform" in info and "meminfo" in info


def test_busy_port_does_not_kill_existing_server(tmp_path):
    with server(tmp_path / "owner") as owner:
        other = Server(owner.command, {}, owner.port, tmp_path / "other")
        with pytest.raises(RuntimeError, match="occupied"):
            with other:
                pass
        assert owner.proc.poll() is None


def test_timeout_escalates_for_sigterm_ignoring_process(tmp_path):
    command = [sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"]
    process = Server(command, {}, free_port(), tmp_path, startup_timeout=.25, stop_timeout=.1)
    with pytest.raises(TimeoutError, match="readiness"):
        with process:
            pass
    assert process.proc.returncode == -9


@pytest.mark.parametrize("tokens", [["wrong"], [1]])
def test_tokenizer_never_falls_back_to_word_count(tokens):
    async def run():
        transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"tokens": tokens}))
        async with httpx.AsyncClient(transport=transport, base_url="http://local") as client:
            with pytest.raises(ValueError):
                await token_prompt(client, 64, "seed")
    asyncio.run(run())


def test_sse_error_and_truncated_event():
    from thorbench.client import events
    async def run():
        for body in ('data: {"error":"failed"}\n\n', 'data: {"content":"cut"}'):
            with pytest.raises(ValueError):
                _ = [e async for e in events(httpx.Response(200, text=body))]
    asyncio.run(run())

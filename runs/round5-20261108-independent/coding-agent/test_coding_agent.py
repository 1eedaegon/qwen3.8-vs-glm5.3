"""CPU-only unit/fake integration tests; never starts Docker or a model."""
import asyncio
import importlib.util
import json
from pathlib import Path
import sys

import httpx
import pytest

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("round5_coding_agent", HERE / "coding_agent/__init__.py",
                                            submodule_search_locations=[str(HERE / "coding_agent")])
agent = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = agent
spec.loader.exec_module(agent)
from round5_coding_agent import fixtures, safety, evaluator

IMAGE = "sha256:" + "a" * 64


class FakeSandbox:
    calls = []

    def __init__(self, image):
        self.image = image

    async def run(self, root, tests, expected):
        self.calls.append((root, tests, expected))
        return {"execution_complete": True, "passed": True, "tests_run": expected,
                "returncode": 0, "stdout": "mock", "stderr": "", "elapsed_s": 0.01}


def response(content="done", calls=None, finish=None, usage=None):
    message = {"role": "assistant", "content": content}
    if calls is not None:
        message["tool_calls"] = calls
    return {"choices": [{"message": message, "finish_reason": finish or ("tool_calls" if calls else "stop")}],
            "usage": usage or {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40}}


def call(name="run_tests", arguments="{}", ident="call1"):
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": arguments}}


def run_eval(tmp_path, handler, **kwargs):
    return asyncio.run(agent.benchmark("http://127.0.0.1:18080", "qwen", out=tmp_path / "out",
                                      sandbox_image=IMAGE, transport=httpx.MockTransport(handler),
                                      sandbox_factory=FakeSandbox, **kwargs))


def test_three_frozen_fixtures_have_distinct_tasks_and_hidden_checks():
    assert len(fixtures.TASKS) == 3
    assert len({x["id"] for x in fixtures.TASKS}) == 3
    assert all(x["public_tests"] and x["hidden_tests"] and x["editable"] for x in fixtures.TASKS)
    assert "한국" in json.dumps(fixtures.TASKS, ensure_ascii=False)


def test_native_tool_loop_preserves_raw_and_counts_separate_quality(tmp_path):
    bodies = []
    def handler(request):
        body = json.loads(request.content); bodies.append(body)
        source = next(name for name in ("stats.py", "text_utils.py", "pricing.py") if name in body["messages"][1]["content"])
        calls = [call("read_file", json.dumps({"path": source}), "read"),
                 call("write_file", json.dumps({"path": source, "content": "# mock only\n"}), "write"), call()]
        data = response(calls=calls) if len(body["messages"]) == 2 else response()
        return httpx.Response(200, json=data)
    result = run_eval(tmp_path, handler)
    assert result["summary"]["execution_complete"]
    assert result["summary"]["quality_passed"]
    assert result["summary"]["model_requests"] == 6
    assert result["summary"]["completion_tokens"] == 60
    assert all(b["temperature"] == 0 and b["seed"] == 20261104 and b["stream"] is False for b in bodies)
    assert all(b["chat_template_kwargs"] == {"enable_thinking": False} and b["ignore_eos"] is False for b in bodies)
    assert all("hidden" not in b["messages"][1]["content"] for b in bodies)
    assert len(list((tmp_path / "out").glob("*/turn-*.json"))) == 6
    assert (tmp_path / "out/completion.json").is_file()


def test_assistant_json_text_is_not_salvaged_as_tool_calls(tmp_path):
    result = run_eval(tmp_path, lambda _: httpx.Response(200, json=response(json.dumps(call()))))
    assert result["summary"]["execution_complete"]
    assert not result["summary"]["quality_passed"]
    assert all(x["tool_call_count"] == 0 and x["failure_kind"] == "no_tool_calls" for x in result["tasks"])


@pytest.mark.parametrize("bad", ["../secret", "/etc/passwd", "stats.py/../stats.py", "x\\y", "hidden_tests.py", "public_tests.py"])
def test_workspace_rejects_non_allowlisted_writes(tmp_path, bad):
    ws = safety.Workspace(tmp_path / "task", fixtures.TASKS[0])
    with pytest.raises(ValueError):
        ws.write(bad, "evil")


def test_workspace_rejects_symlink_fifo_and_oversized_payload(tmp_path):
    ws = safety.Workspace(tmp_path / "task", fixtures.TASKS[0])
    source = ws.root / "stats.py"
    source.unlink(); source.symlink_to(tmp_path / "outside")
    with pytest.raises((OSError, ValueError)):
        ws.write("stats.py", "evil")
    source.unlink()
    import os
    os.mkfifo(source)
    with pytest.raises((OSError, ValueError)):
        ws.read("stats.py")
    source.unlink(); source.write_text("safe")
    with pytest.raises(ValueError):
        ws.write("stats.py", "x" * 20000)


def test_workspace_safe_read_write_and_fresh_only(tmp_path):
    ws = safety.Workspace(tmp_path / "task", fixtures.TASKS[0])
    ws.write("stats.py", "value = 2\n")
    assert ws.read("stats.py") == "value = 2\n"
    assert set(ws.hashes()) == {"stats.py"}
    with pytest.raises(FileExistsError):
        safety.Workspace(tmp_path / "task", fixtures.TASKS[0])


@pytest.mark.parametrize("url", ["https://evil.example", "http://127.0.0.1.evil:80", "http://user@localhost:80", "http://127.0.0.1:80/x", "file:///tmp/a"])
def test_nonlocal_endpoint_rejected_before_output_or_api(tmp_path, url):
    with pytest.raises(ValueError):
        asyncio.run(agent.benchmark(url, "q", out=tmp_path / "out", sandbox_image=IMAGE))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("data", [
    {"error": {"message": "failure"}},
    response(calls=[call(arguments="[]")]),
    response(calls=[call(name="bash")]),
    response(calls=[call(), call(ident="call1")]),
    response(usage={"prompt_tokens": 1, "completion_tokens": 2049, "total_tokens": 2050}),
    response(usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": float("nan")}),
    response(finish="garbage"),
])
def test_protocol_failures_are_bounded_and_saved(tmp_path, data):
    result = run_eval(tmp_path, lambda _: httpx.Response(200, content=json.dumps(data)))
    assert not result["summary"]["execution_complete"]
    assert not result["summary"]["quality_passed"]
    assert result["summary"]["model_requests"] == 3
    assert len(list((tmp_path / "out").glob("*/turn-*.json"))) == 3
    json.dumps(result, allow_nan=False)


def test_token_and_turn_caps_finish_with_separate_incomplete_status(tmp_path):
    result = run_eval(tmp_path, lambda _: httpx.Response(200, json=response(calls=[call()])), max_turns=2)
    assert result["summary"]["model_requests"] == 6
    assert not result["summary"]["quality_passed"]
    assert all(x["failure_kind"] == "turn_limit" for x in result["tasks"])


def test_length_finish_is_incomplete_even_if_tests_pass(tmp_path):
    result = run_eval(tmp_path, lambda _: httpx.Response(200, json=response(finish="length")))
    assert all(x["failure_kind"] == "length" for x in result["tasks"])
    assert not result["summary"]["quality_passed"]


def test_timeout_and_cancellation_propagation(tmp_path):
    def timeout(_):
        raise httpx.ReadTimeout("mock")
    result = run_eval(tmp_path, timeout)
    assert not result["summary"]["execution_complete"]
    def cancel(_):
        raise asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(agent.benchmark("http://127.0.0.1:18080", "q", out=tmp_path / "cancel",
                    sandbox_image=IMAGE, transport=httpx.MockTransport(cancel), sandbox_factory=FakeSandbox))
    assert json.loads((tmp_path / "cancel/completion.json").read_text())["summary"]["interrupted"]


def test_output_reuse_rejected_before_api(tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        run_eval(tmp_path, lambda _: pytest.fail("unexpected API"))


def test_read_only_tool_use_does_not_satisfy_coding_workflow(tmp_path):
    def handler(request):
        body = json.loads(request.content)
        source = next(name for name in ("stats.py", "text_utils.py", "pricing.py") if name in body["messages"][1]["content"])
        return httpx.Response(200, json=response(calls=[call("read_file", json.dumps({"path": source}))])
                              if len(body["messages"]) == 2 else response())
    result = run_eval(tmp_path, handler)
    assert result["summary"]["execution_complete"]
    assert not result["summary"]["quality_passed"]
    assert all(t["failure_kind"] == "tool_workflow" for t in result["tasks"])


def test_cleanup_failure_aborts_suite_before_next_model_task(tmp_path):
    from round5_coding_agent.sandbox import CleanupError
    class Broken(FakeSandbox):
        async def run(self, *args):
            raise CleanupError("owned container still exists")
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=response(calls=[call()]))
    result = asyncio.run(agent.benchmark("http://127.0.0.1:18080", "q", out=tmp_path / "out",
              sandbox_image=IMAGE, transport=httpx.MockTransport(handler), sandbox_factory=Broken))
    assert len(calls) == 1
    assert len(result["tasks"]) == 1
    assert result["tasks"][0]["failure_kind"] == "cleanup_error"
    assert not result["summary"]["execution_complete"]


@pytest.mark.parametrize("timeout", [True, False, float("nan"), float("inf"), 0, -1, "120"])
def test_invalid_timeout_rejected_before_side_effects(tmp_path, timeout):
    with pytest.raises(ValueError):
        run_eval(tmp_path, lambda _: pytest.fail("API"), timeout=timeout)
    assert not (tmp_path / "out").exists()


def test_context_exhaustion_preserves_history_and_stops_before_extra_request(tmp_path):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=response(calls=[call()], usage={"prompt_tokens":16300,"completion_tokens":10,"total_tokens":16310}))
    result = run_eval(tmp_path, handler)
    assert len(calls) == 3
    assert all(t["failure_kind"] == "context_exhaustion" for t in result["tasks"])
    assert result["identity"]["context"] == 16384


def test_total_completion_budget_stops_after_four_full_caps(tmp_path):
    result = run_eval(tmp_path, lambda _: httpx.Response(200, json=response(calls=[call()], usage={
        "prompt_tokens":100,"completion_tokens":2048,"total_tokens":2148})))
    assert result["summary"]["model_requests"] == 12
    assert result["summary"]["completion_tokens"] == 3 * 8192
    assert all(t["failure_kind"] == "token_limit" for t in result["tasks"])


def test_oversized_response_saves_bounded_partial_raw(tmp_path):
    result = run_eval(tmp_path, lambda _: httpx.Response(200, content='x' * 140000))
    assert not result["summary"]["execution_complete"]
    wire = json.loads(next((tmp_path / "out").glob("*/turn-*.json")).read_text())
    assert wire["response_truncated"]
    assert len(wire["response_text"]) == evaluator.MAX_RESPONSE_BYTES


def test_invalid_tool_path_is_feedback_and_never_host_write(tmp_path):
    async def check():
        task = fixtures.TASKS[0]
        ws = safety.Workspace(tmp_path / "task", task)
        result = await evaluator.tool_result({"name":"write_file","arguments":{"path":"../outside","content":"oops"}},
                                            ws, task, FakeSandbox(IMAGE))
        assert not result["ok"] and not (tmp_path / "outside").exists()
    asyncio.run(check())


def test_duplicate_json_keys_and_thinking_policy_are_rejected(tmp_path):
    with pytest.raises(ValueError): evaluator.strict_json('{"a":1,"a":2}')
    value = response(); value["choices"][0]["message"]["reasoning_content"] = "unexpected thinking"
    result = run_eval(tmp_path, lambda _: httpx.Response(200, json=value))
    assert all(t["failure_kind"] == "thinking_policy" for t in result["tasks"])


def test_cli_success_failure_and_interrupt_restore_signal(monkeypatch, tmp_path):
    args = ["--url","http://127.0.0.1:18080","--model","q","--out",str(tmp_path / "out"),"--sandbox-image",IMAGE]
    async def success(*args, **kwargs): return {"summary":{"execution_complete":True}}
    monkeypatch.setattr(evaluator, "benchmark", success)
    assert evaluator.main(args) == 0
    async def failure(*args, **kwargs): return {"summary":{"execution_complete":False}}
    monkeypatch.setattr(evaluator, "benchmark", failure)
    assert evaluator.main(args) == 1
    async def interrupted(*args, **kwargs): raise KeyboardInterrupt()
    monkeypatch.setattr(evaluator, "benchmark", interrupted)
    assert evaluator.main(args) == 130
    with pytest.raises(KeyboardInterrupt): evaluator.interrupted(None, None)

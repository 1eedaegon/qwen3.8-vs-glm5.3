import asyncio
import hashlib
import json

import httpx
import pytest

from thorbench import sgbench


@pytest.fixture
def script(tmp_path):
    path = tmp_path / "sgbench.sh"
    pools = ("qa", "code", "json", "math", "longcode")
    path.write_text("\n".join(f'{name}_prompts=(\n  "first {name}"\n  "unused {name}"\n)'
                              for name in pools))
    return path


def reply(content="answer", reasoning=None, finish="stop", completion=7):
    return {"choices": [{"message": {"content": content, "reasoning_content": reasoning},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": 11, "completion_tokens": completion, "total_tokens": 18}}


def test_original_c1_payload_order_and_all_ten_responses_are_preserved(script):
    seen = []

    async def handler(request):
        seen.append(json.loads(request.content))
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json=reply())

    result = asyncio.run(sgbench.benchmark("http://localhost:18080", "qwen", script,
                                          transport=httpx.MockTransport(handler)))
    expected = [(name, cap) for name, cap in zip(
        ("qa", "code", "json", "math", "longcode"), (256, 512, 1024, 64, 2048))] * 2
    assert seen == [{"model": "qwen", "messages": [{"role": "user", "content": f"first {name}"}],
                     "max_tokens": cap, "temperature": 0.0} for name, cap in expected]
    assert result["summary"]["valid"]
    assert result["summary"]["expected_requests"] == result["summary"]["valid_requests"] == 10
    assert result["source"]["sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()
    assert all(row["response_json"] == reply() and row["content"] == "answer"
               and row["finish_reason"] == "stop" for row in result["requests"])
    assert all(row["elapsed_s"] > 0 for row in result["requests"])
    expected_rate = 70 / sum(row["elapsed_s"] for row in result["requests"])
    assert result["summary"]["aggregate_tps"] == pytest.approx(expected_rate)
    assert result["metadata"]["fresh_connections"] is True
    assert "full precision" in result["metadata"]["timing_difference"]


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_reasoning_only_output_is_valid_and_v1_base_is_not_duplicated(script, finish):
    async def handler(request):
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json=reply(content=None, reasoning="thinking", finish=finish))

    result = asyncio.run(sgbench.benchmark("http://localhost:18080/v1/", "qwen", script,
                                          repeats=1, transport=httpx.MockTransport(handler)))
    assert result["summary"]["valid"]
    assert result["requests"][0]["reasoning"] == "thinking"
    assert result["requests"][0]["content"] is None


def test_reasoning_alias_survives_null_reasoning_content(script):
    original = reply(content=None)
    choice = original["choices"][0]
    response = {**original, "choices": [{**choice, "message": {
        **choice["message"], "reasoning": "thinking in alternate field"}}]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=response))
    result = asyncio.run(sgbench.benchmark("http://localhost:18080", "qwen", script,
                                          repeats=1, transport=transport))
    assert result["summary"]["valid"]
    assert result["requests"][0]["reasoning"] == "thinking in alternate field"


@pytest.mark.parametrize("response", [
    httpx.Response(500, json={"error": "failed"}),
    httpx.Response(200, text="not json"),
    httpx.Response(200, json=reply(finish=None)),
    httpx.Response(200, json=reply(completion=0)),
    httpx.Response(200, json=reply(completion=True)),
    httpx.Response(200, json=reply(content="", reasoning=None)),
    httpx.Response(200, json={"usage": {"prompt_tokens": 11, "completion_tokens": 7}}),
])
def test_one_bad_response_invalidates_entire_result_without_hiding_raw_body(script, response):
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        return response if calls == 1 else httpx.Response(200, json=reply())

    result = asyncio.run(sgbench.benchmark("http://localhost:18080", "qwen", script,
                                          repeats=1, transport=httpx.MockTransport(handler)))
    assert not result["summary"]["valid"]
    assert result["summary"]["aggregate_tps"] is None
    assert result["summary"]["valid_requests"] == 4
    assert result["requests"][0]["response_text"] == response.text
    assert result["requests"][0]["error"]
    if isinstance(response.json() if response.headers.get("content-type") == "application/json" else None, dict):
        assert result["requests"][0]["usage"] == response.json().get("usage")
    assert calls == 5


def test_transport_failure_is_recorded_without_retry_and_other_requests_continue(script):
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("deadline", request=request)
        return httpx.Response(200, json=reply())

    result = asyncio.run(sgbench.benchmark("http://localhost:18080", "qwen", script,
                                          repeats=1, transport=httpx.MockTransport(handler)))
    assert calls == 5
    assert not result["summary"]["valid"]
    assert "ReadTimeout" in result["requests"][0]["error"]
    assert result["requests"][0]["response_json"] is None


def test_progress_snapshots_preserve_completed_responses_before_interruption(script):
    snapshots = []
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=reply())

    def save(snapshot):
        snapshots.append(snapshot)
        if len(snapshot["requests"]) == 2:
            raise RuntimeError("interrupted after saving")

    with pytest.raises(RuntimeError, match="interrupted after saving"):
        asyncio.run(sgbench.benchmark("http://localhost:18080", "qwen", script,
                    on_result=save, transport=httpx.MockTransport(handler)))
    assert len(calls) == 2
    assert [len(snapshot["requests"]) for snapshot in snapshots] == [1, 2]
    assert all(not snapshot["summary"]["valid"] for snapshot in snapshots)
    assert snapshots[-1]["requests"][-1]["response_json"] == reply()


def test_shell_metacharacters_are_only_prompt_data(script, tmp_path):
    marker = tmp_path / "must-not-exist"
    text = script.read_text().replace('"first qa"', f'"$(touch {marker}) `touch {marker}`"')
    script.write_text(text)
    prompts = sgbench.read_prompts(script)
    assert prompts[0]["prompt"] == f"$(touch {marker}) `touch {marker}`"
    assert not marker.exists()


def test_missing_prompt_pool_fails_before_http(script):
    script.write_text(script.read_text().replace("qa_prompts", "absent_prompts"))
    with pytest.raises(ValueError, match="qa_prompts"):
        asyncio.run(sgbench.benchmark("http://localhost:18080", "qwen", script,
                                      transport=httpx.MockTransport(lambda request: httpx.Response(500))))


def test_nonfinite_json_is_rejected_with_original_text_kept(script):
    body = '{"choices": [], "unsafe": NaN}'
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    result = asyncio.run(sgbench.benchmark("http://localhost:18080", "qwen", script,
                                          repeats=1, transport=transport))
    assert not result["summary"]["valid"]
    assert result["requests"][0]["response_text"] == body
    assert result["requests"][0]["response_json"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("kwargs", [{"repeats": 0}, {"repeats": True}, {"timeout": 0}, {"timeout": True},
                                    {"timeout": float("inf")}])
def test_invalid_budget_fails_before_http(script, kwargs):
    with pytest.raises(ValueError):
        asyncio.run(sgbench.benchmark("http://localhost:18080", "qwen", script,
                    transport=httpx.MockTransport(lambda request: httpx.Response(500)), **kwargs))


@pytest.mark.parametrize("thinking,policy,suffix", [(None, "upstream-default", ""),
                                                   (False, "explicit-off", "-thinking-off"),
                                                   (True, "explicit-on", "-thinking-on")])
def test_thinking_only_changes_template_override_and_labels_every_snapshot(script, thinking, policy, suffix):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply()))
    snapshots = ()

    def save(snapshot):
        nonlocal snapshots
        snapshots = (*snapshots, snapshot)

    result = asyncio.run(sgbench.benchmark("http://localhost:18080", "qwen", script,
                         repeats=1, thinking=thinking, transport=transport, on_result=save))
    assert len(snapshots) == 5
    for document in (*snapshots, result):
        assert document["benchmark"] == "sgbench-c1-python" + suffix
        assert document["metadata"]["thinking"] is thinking
        assert document["metadata"]["thinking_policy"] == policy
        for row in document["requests"]:
            original = {"model": "qwen", "messages": [{"role": "user", "content": row["prompt"]}],
                        "max_tokens": row["max_tokens"], "temperature": 0.0}
            expected = original if thinking is None else {
                **original, "chat_template_kwargs": {"enable_thinking": thinking}}
            assert row["request_payload"] == expected
    assert result["summary"]["valid"]
    assert result["metadata"]["semantic_quality_checked"] is False


@pytest.mark.parametrize("thinking", [0, 1, 0.0, "false", {}, []])
def test_invalid_thinking_override_is_rejected_before_http(script, thinking):
    transport = httpx.MockTransport(lambda request: pytest.fail("invalid input must not send HTTP"))
    with pytest.raises(ValueError, match="thinking"):
        asyncio.run(sgbench.benchmark("http://localhost:18080", "qwen", script,
                                     thinking=thinking, transport=transport))

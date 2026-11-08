import asyncio
import json

import httpx
import pytest

from thorbench.replay import QUALITY_CASES, ReplayCase, check_answer, replay, request_chat


def stream_response(text, *, usage=None, finish="stop", reasoning="", done=True):
    payloads = [{"choices": [{"delta": {"reasoning_content": reasoning}}]},
                {"choices": [{"delta": {"content": text[:2]}}]},
                {"choices": [{"delta": {"content": text[2:]}, "finish_reason": finish}]},
                {"choices": [], "usage": usage if usage is not None else
                 {"prompt_tokens": 23, "completion_tokens": 12, "total_tokens": 35}}]
    content = "".join("data: " + json.dumps(p, ensure_ascii=False) + "\n\n" for p in payloads)
    return httpx.Response(200, text=content + ("data: [DONE]\n\n" if done else ""))


def run_with(handler, **kwargs):
    return asyncio.run(replay("http://fixture/v1", "qwen", transport=httpx.MockTransport(handler), **kwargs))


def test_quality_corpus_has_frozen_prompts_expected_answers_and_partitions():
    assert len(QUALITY_CASES) == 12
    assert len({c.id for c in QUALITY_CASES}) == 12
    assert {c.category for c in QUALITY_CASES} == {"korean", "code", "json", "retrieval"}
    assert sum(c.partition == "public" for c in QUALITY_CASES) == 8
    assert all(c.prompt and c.expected and c.max_tokens in (256, 512) for c in QUALITY_CASES)
    for case in QUALITY_CASES:
        answer = "def normalize_name(text):\n    return text.strip().lower()" if case.checker == "ast_contract" else case.expected
        assert check_answer(case, answer)["passed"], case.id


@pytest.mark.parametrize("answer", ['{"name":"민수","age":true,"city":"서울"}',
                                   '{"name":"민수","age":29,"age":29,"city":"서울"}',
                                   '{"name":"민수","age":NaN,"city":"서울"}',
                                   '```json\n{"name":"민수","age":29,"city":"서울"}\n```'])
def test_json_check_rejects_wrong_types_duplicates_nonfinite_and_fences(answer):
    case = next(c for c in QUALITY_CASES if c.id == "J1")
    assert not check_answer(case, answer)["passed"]


def test_json_key_order_is_irrelevant_and_extra_fields_fail():
    case = next(c for c in QUALITY_CASES if c.id == "J1")
    assert check_answer(case, '{"city":"서울","age":29,"name":"민수"}')["passed"]
    assert not check_answer(case, '{"city":"서울","age":29,"name":"민수","extra":0}')["passed"]


def test_exact_answer_rejects_hallucination_and_preserves_line_order():
    missing = next(c for c in QUALITY_CASES if c.id == "R2")
    assert check_answer(missing, "자료 없음\n")["passed"]
    assert not check_answer(missing, "자료 없음. 주차 요금은 1000원입니다.")["passed"]
    ordered = next(c for c in QUALITY_CASES if c.id == "K1")
    assert not check_answer(ordered, "백업\n확인\n수정\n검증")["passed"]


def test_code_contract_accepts_only_the_declared_static_function_without_execution(tmp_path):
    case = next(c for c in QUALITY_CASES if c.id == "C3")
    assert check_answer(case, '```python\ndef normalize_name(text: str) -> str:\n    """Normalize."""\n    return text.strip().lower()\n```')["passed"]
    marker = tmp_path / "executed"
    unsafe = f'def normalize_name(text):\n    open({str(marker)!r}, "w").write("ran")\n    return text.strip().lower()'
    assert not check_answer(case, unsafe)["passed"]
    assert not marker.exists()
    for text in ["not Python !!!", "def normalize_name(text):\n    return text.lower()",
                 "import os\ndef normalize_name(text):\n    return text.strip().lower()",
                 "def normalize_name(text=print('bad')):\n    return text.strip().lower()",
                 "@decorator\ndef normalize_name(text):\n    return text.strip().lower()",
                 "def normalize_name(text: evil()):\n    return text.strip().lower()"]:
        assert not check_answer(case, text)["passed"]


def test_replay_retains_complete_response_usage_fixture_and_nonthinking_policy():
    case = QUALITY_CASES[0]
    captured = []

    def handler(request):
        captured.append((str(request.url), json.loads(request.content)))
        return stream_response(case.expected, reasoning="")

    result = run_with(handler, cases=(case,))
    row = result["results"][0]
    assert captured[0][0] == "http://fixture/v1/chat/completions"
    body = captured[0][1]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["seed"] == 20261104 and body["temperature"] == 0 and body["ignore_eos"] is False
    assert body["stream_options"] == {"include_usage": True}
    assert body["messages"] == [{"role": "user", "content": case.prompt}]
    assert row["text"] == case.expected and row["reasoning"] == ""
    assert row["usage"]["completion_tokens"] == 12 and row["finish_reason"] == "stop"
    assert row["fixture"]["expected"] == case.expected and row["fixture"]["prompt"] == case.prompt
    assert len(row["text_sha256"]) == len(result["corpus_sha256"]) == 64
    assert row["elapsed_s"] > 0 and 0 <= row["ttft_s"] <= row["elapsed_s"]
    assert result["summary"]["quality_passed"]


def test_replay_uses_root_url_and_full_output_hash_independent_of_chunks():
    case = QUALITY_CASES[0]
    payload = {"choices": [{"delta": {"content": case.expected}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 23, "completion_tokens": 12}}
    one_chunk = "data: " + json.dumps(payload) + "\n\ndata: [DONE]\n\n"
    async def execute():
        return await replay("http://fixture", "qwen", cases=(case,),
                            transport=httpx.MockTransport(lambda request: httpx.Response(200, text=one_chunk)))
    result = asyncio.run(execute())
    first = run_with(lambda r: stream_response(case.expected), cases=(case,))
    assert first["results"][0]["text_sha256"] == result["results"][0]["text_sha256"]
    assert first["corpus_sha256"] == result["corpus_sha256"]


@pytest.mark.parametrize("usage", [{}, {"prompt_tokens": 3}, {"prompt_tokens": 3, "completion_tokens": 0},
                                    {"prompt_tokens": True, "completion_tokens": 4}])
def test_missing_authoritative_usage_is_transport_invalid(usage):
    case = QUALITY_CASES[0]
    result = run_with(lambda r: stream_response(case.expected, usage=usage), cases=(case,))
    assert result["results"][0]["status"] == "error"
    assert not result["summary"]["valid"]


@pytest.mark.parametrize("finish,done,reasoning", [("length", True, ""), (None, True, ""),
                                                 ("stop", False, ""), ("stop", True, "hidden thought")])
def test_truncation_missing_finish_or_unexpected_reasoning_cannot_pass(finish, done, reasoning):
    case = QUALITY_CASES[0]
    result = run_with(lambda r: stream_response(case.expected, finish=finish, done=done, reasoning=reasoning), cases=(case,))
    assert not result["summary"]["quality_passed"]
    row = result["results"][0]
    assert row["text"] == case.expected
    assert row["reasoning"] == reasoning


def test_http_failure_is_recorded_and_next_case_continues():
    cases = QUALITY_CASES[:2]
    responses = iter([httpx.Response(503, text="unavailable"), stream_response(cases[1].expected)])
    result = run_with(lambda r: next(responses), cases=cases)
    assert [r["status"] for r in result["results"]] == ["error", "ok"]
    assert result["summary"]["errors"] == 1 and result["summary"]["passed"] == 1
    assert not result["summary"]["quality_passed"]


def test_wrong_answer_is_model_failure_not_transport_error():
    result = run_with(lambda r: stream_response("wrong"), cases=QUALITY_CASES[:1])
    assert result["results"][0]["status"] == "ok"
    assert result["summary"]["valid"] and result["summary"]["failed"] == 1
    assert result["summary"]["errors"] == 0


def test_observation_case_retains_data_without_claiming_quality():
    case = ReplayCase("speed", "chat", "Explain TCP.", "observe", "", 256)
    result = run_with(lambda r: stream_response("TCP explanation"), cases=(case,))
    assert result["results"][0]["judgment"]["passed"] is None
    assert result["summary"]["ungraded"] == 1
    assert not result["summary"]["quality_passed"]


@pytest.mark.parametrize("kwargs", [{"cases": ()}, {"seed": True}, {"timeout": 0},
                                    {"timeout": float("nan")}, {"cases": (QUALITY_CASES[0], QUALITY_CASES[0])}])
def test_invalid_replay_inputs_fail_before_network(kwargs):
    with pytest.raises(ValueError):
        run_with(lambda r: pytest.fail("network must not run"), **kwargs)


def test_cancellation_propagates_instead_of_becoming_model_failure():
    def handler(request):
        raise asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        run_with(handler, cases=QUALITY_CASES[:1])


def test_public_request_chat_preserves_upstream_policy_and_reasoning():
    body = {"model": "qwen", "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 64, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    seen = []
    def handler(request):
        seen.append(json.loads(request.content))
        return stream_response("Answer", reasoning="Reason", finish="length")
    async def execute():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await request_chat(client, "http://fixture/v1/chat/completions", body, 10)
    row = asyncio.run(execute())
    assert seen == [body]
    assert "seed" not in seen[0] and "chat_template_kwargs" not in seen[0]
    assert row["status"] == "ok" and row["reasoning"] == "Reason" and row["finish_reason"] == "length"


@pytest.mark.parametrize("case", [ReplayCase("x", "json", "prompt", "json", "bad json"),
                                 ReplayCase("x", "code", "prompt", "ast_contract", "broken!"),
                                 ReplayCase("x", "code", "prompt", "unknown", "x"),
                                 ReplayCase("x", "code", 123, "exact", "x")])
def test_bad_fixture_is_harness_error_before_any_request(case):
    with pytest.raises(ValueError):
        run_with(lambda r: pytest.fail("network must not run"), cases=(case,))


def test_timeout_is_transport_error_and_does_not_pass_quality():
    def handler(request):
        raise httpx.ReadTimeout("fixture timeout", request=request)
    result = run_with(handler, cases=QUALITY_CASES[:1])
    assert result["summary"]["errors"] == 1
    assert "ReadTimeout" in result["results"][0]["error"]


@pytest.mark.parametrize("event", [{"choices": "wrong"}, {"choices": [{"delta": 123}]},
                                  {"choices": [{"delta": {"content": ["bad"]}}]},
                                  {"choices": [], "usage": []}])
def test_malformed_server_events_are_reported_without_crashing_replay(event):
    def handler(request):
        return httpx.Response(200, text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")
    result = run_with(handler, cases=QUALITY_CASES[:1])
    assert result["summary"]["errors"] == 1


def test_replay_disables_environment_proxy_lookup(monkeypatch):
    original = httpx.AsyncClient
    def client(**kwargs):
        assert kwargs.get("trust_env") is False
        return original(**kwargs)
    monkeypatch.setattr(httpx, "AsyncClient", client)
    result = run_with(lambda r: stream_response(QUALITY_CASES[0].expected), cases=QUALITY_CASES[:1])
    assert result["summary"]["quality_passed"]


def test_http_200_stream_error_is_transport_failure():
    def handler(request):
        return httpx.Response(200, text='data: {"error":{"message":"engine failure"}}\n\n')
    row = run_with(handler, cases=QUALITY_CASES[:1])["results"][0]
    assert row["status"] == "error" and "engine failure" in row["error"]


def test_deadline_timeout_is_recorded_without_swallowing_task_cancellation():
    async def handler(request):
        await asyncio.sleep(0.1)
        return stream_response("late")
    row = run_with(handler, cases=QUALITY_CASES[:1], timeout=0.001)["results"][0]
    assert row["status"] == "error" and "TimeoutError" in row["error"]


def test_full_corpus_mock_replay_passes_and_preserves_complete_long_observation():
    answers = {c.prompt: c.expected for c in QUALITY_CASES}
    result = run_with(lambda r: stream_response(answers[json.loads(r.content)["messages"][0]["content"]]))
    assert result["summary"] == {"requests": 12, "passed": 12, "failed": 0,
                                 "errors": 0, "ungraded": 0, "valid": True, "quality_passed": True,
                                 "answer_failures": 0, "incomplete": 0, "policy_failures": 0}
    case = ReplayCase("long", "chat", "long answer", "observe", "", 1024)
    answer = "가나다" * 400 + "끝"
    row = run_with(lambda r: stream_response(answer), cases=(case,))["results"][0]
    assert row["text"] == answer and len(row["text"]) > 512


def test_progress_preserves_completed_rows_before_cancellation():
    snapshots = []
    calls = 0
    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise asyncio.CancelledError
        return stream_response(QUALITY_CASES[0].expected)
    with pytest.raises(asyncio.CancelledError):
        run_with(handler, cases=QUALITY_CASES[:2], on_result=snapshots.append)
    assert len(snapshots) == 1 and len(snapshots[0]["results"]) == 1
    assert snapshots[0]["results"][0]["text"] == QUALITY_CASES[0].expected
    assert not snapshots[0]["summary"]["quality_passed"]


def test_over_cap_authoritative_usage_invalidates_request():
    case = QUALITY_CASES[0]
    result = run_with(lambda r: stream_response(case.expected, usage={"prompt_tokens": 23,
                       "completion_tokens": case.max_tokens + 1}), cases=(case,))
    assert result["summary"]["errors"] == 1 and not result["summary"]["quality_passed"]


def test_nonfinite_extra_usage_is_protocol_error_and_result_stays_json_safe():
    case = QUALITY_CASES[0]
    usage = {"prompt_tokens": 23, "completion_tokens": 12, "total_tokens": float("nan")}
    result = run_with(lambda r: stream_response(case.expected, usage=usage), cases=(case,))
    assert result["summary"]["errors"] == 1
    assert result["results"][0]["text"] == case.expected
    json.dumps(result, allow_nan=False)


def test_completion_policy_and_wrong_answer_have_distinct_counts():
    rows = iter([stream_response("correct but capped", finish="length"),
                 stream_response("content", reasoning="unexpected"), stream_response("wrong")])
    result = run_with(lambda r: next(rows), cases=QUALITY_CASES[:3])
    assert result["summary"]["failed"] == 3
    assert result["summary"]["incomplete"] == result["summary"]["policy_failures"] == result["summary"]["answer_failures"] == 1


def test_generic_function_type_parameters_are_outside_ast_contract():
    case = next(c for c in QUALITY_CASES if c.id == "C3")
    answer = "def normalize_name[T: dangerous()](text):\n    return text.strip().lower()"
    assert not check_answer(case, answer)["passed"]

"""CPU/HTTP-mock regression tests; generated text must never execute."""
import asyncio
from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import httpx
import pytest


SPEC = importlib.util.spec_from_file_location("round6_test_evaluation", Path(__file__).with_name("evaluation.py"))
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


@pytest.fixture(autouse=True)
def mocked_external_operations_only(monkeypatch):
    original = httpx.AsyncClient

    def guarded_client(*args, **kwargs):
        assert isinstance(kwargs.get("transport"), httpx.MockTransport), "real HTTP is forbidden"
        assert kwargs.get("trust_env") is False
        return original(*args, **kwargs)

    def denied(*args, **kwargs):
        pytest.fail("evaluation tests must not start processes")

    monkeypatch.setattr(httpx, "AsyncClient", guarded_client)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(subprocess, "Popen", denied)


def configuration():
    return {"round6_evaluation": True, "round6_evaluation_identity": evaluation.identity(),
            "benchmark": {"seed": 20261104}, "limits": {"request_timeout_s": 120}}


def stream(text, *, finish="stop", reasoning="", usage=True, done=True):
    events = [{"choices": [{"delta": {"content": text, "reasoning_content": reasoning},
                            "finish_reason": finish}]}]
    if usage:
        events = events + [{"choices": [], "usage": {"prompt_tokens": 80, "completion_tokens": 12}}]
    body = "".join("data: " + json.dumps(event, ensure_ascii=False) + "\n\n" for event in events)
    return httpx.Response(200, text=body + ("data: [DONE]\n\n" if done else ""))


def answer_for(prompt):
    case = next(case for case in (*evaluation.replay.QUALITY_CASES, *evaluation.WORKLOAD_CASES)
                if case.prompt == prompt)
    return case.expected if case.checker != "observe" else "Observed generated text."


def execute(directory, handler=None, config=None):
    if handler is None:
        handler = lambda request: stream(answer_for(json.loads(request.content)["messages"][0]["content"]))
    return asyncio.run(evaluation.measure("http://fixture/v1", "qwen", config or configuration(),
                       "unused-sgbench-script", directory, transport=httpx.MockTransport(handler)))


def test_identity_pins_six_balanced_fixtures_and_frozen_source():
    cases = evaluation.WORKLOAD_CASES
    assert len(cases) == len({case.id for case in cases}) == 6
    assert {category: sum(case.category == category for case in cases)
            for category in ("code", "extract", "story")} == {"code": 2, "extract": 2, "story": 2}
    assert all(case.max_tokens in (256, 512) for case in cases)
    assert sum(case.checker == "observe" for case in cases) == 4
    assert all(evaluation.replay.check_answer(case, case.expected)["passed"]
               for case in cases if case.checker != "observe")
    identity = evaluation.identity()
    assert identity["expected_requests"] == 18
    assert identity["quality_cases"] == 12 and identity["workload_cases"] == 6
    canonical = json.dumps([asdict(case) for case in cases], ensure_ascii=False,
                           sort_keys=True, allow_nan=False, separators=(",", ":"))
    assert identity["corpus_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()
    assert identity["source_sha256"] == hashlib.sha256(Path(evaluation.__file__).read_bytes()).hexdigest()
    assert identity["frozen_replay_sha256"] == hashlib.sha256(Path(evaluation.replay.__file__).read_bytes()).hexdigest()
    assert identity == evaluation.identity()


def test_eighteen_requests_keep_exact_policy_raw_results_and_separate_artifacts(tmp_path):
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append((str(request.url), body))
        return stream(answer_for(body["messages"][0]["content"]))

    result = execute(tmp_path, handler)
    cases = (*evaluation.replay.QUALITY_CASES, *evaluation.WORKLOAD_CASES)
    assert len(seen) == 18
    for (url, body), case in zip(seen, cases, strict=True):
        assert url == "http://fixture/v1/chat/completions"
        assert body == {"model": "qwen", "messages": [{"role": "user", "content": case.prompt}],
                        "max_tokens": case.max_tokens, "temperature": 0, "seed": 20261104,
                        "ignore_eos": False, "chat_template_kwargs": {"enable_thinking": False},
                        "stream": True, "stream_options": {"include_usage": True}}
    assert result["summary"]["valid"] and result["quality_passed"]
    assert result["summary"]["measured_requests"] == result["summary"]["expected_requests"] == 18
    assert result["summary"]["context"] == 4096 and result["summary"]["concurrency"] == 1
    assert result["workload_assessment"]["ungraded_requests"] == 4
    assert result["workload_assessment"]["extraction_passed"]
    assert result["workload6"]["summary"]["quality_passed"] is False
    assert json.loads((tmp_path / "replay.json").read_text()) == result["replay"]
    assert json.loads((tmp_path / "workload6.json").read_text()) == result["workload6"]
    assert json.loads((tmp_path / "workload6-progress.json").read_text()) == result["workload6"]
    assert not list(tmp_path.glob("sgbench*"))
    for row in (*result["replay"]["results"], *result["workload6"]["results"]):
        assert row["usage"] == {"prompt_tokens": 80, "completion_tokens": 12}
        assert row["elapsed_s"] > 0 and 0 <= row["ttft_s"] <= row["elapsed_s"]
        assert row["text_sha256"] == hashlib.sha256(row["text"].encode()).hexdigest()


def test_observed_code_is_never_executed_or_claimed_correct(tmp_path):
    marker = tmp_path / "must-not-exist"
    text = f"open({str(marker)!r}, 'w').write('executed')\n" + "ungraded text " * 100
    prompt = evaluation.WORKLOAD_CASES[0].prompt
    result = execute(tmp_path, lambda request: stream(text if json.loads(request.content)["messages"][0]["content"] == prompt
                                                    else answer_for(json.loads(request.content)["messages"][0]["content"])))
    row = result["workload6"]["results"][0]
    assert row["text"] == text and len(row["text"]) > 512
    assert row["judgment"]["passed"] is None and not marker.exists()
    assert result["quality_passed"]  # Contract checks passed; observed code is still ungraded.


@pytest.mark.parametrize("options,field", [({"finish": "length"}, "length_requests"),
                                          ({"reasoning": "thought"}, "reasoning_requests"),
                                          ({"text": " "}, "empty_body_requests"),
                                          ({"text": "<think>text</think>answer"}, "think_marker_requests"),
                                          ({"finish": "tool_calls"}, "non_stop_requests")])
def test_observation_policy_violations_are_visible_without_transport_failure(tmp_path, options, field):
    prompt = evaluation.WORKLOAD_CASES[0].prompt

    def handler(request):
        content = json.loads(request.content)["messages"][0]["content"]
        return stream(**{"text": answer_for(content), **(options if content == prompt else {})})

    result = execute(tmp_path, handler)
    assert result["summary"]["valid"] and not result["quality_passed"]
    assert result["workload_assessment"][field] == 1
    assert not result["workload_assessment"]["policy_passed"]
    assert result["workload6"]["results"][0]["judgment"]["passed"] is None


@pytest.mark.parametrize("broken", ["http", "usage", "incomplete", "empty", "malformed"])
def test_bad_wire_responses_are_retained_and_invalidate_execution(tmp_path, broken):
    prompt = evaluation.WORKLOAD_CASES[0].prompt

    def handler(request):
        content = json.loads(request.content)["messages"][0]["content"]
        if content != prompt:
            return stream(answer_for(content))
        return {"http": httpx.Response(503, text="offline"), "usage": stream("answer", usage=False),
                "incomplete": stream("answer", done=False), "empty": stream(""),
                "malformed": httpx.Response(200, text='data: {"choices":"bad"}\n\ndata: [DONE]\n\n')}[broken]

    result = execute(tmp_path, handler)
    assert result["summary"]["measured_requests"] == 18 and not result["summary"]["valid"]
    assert result["workload6"]["results"][0]["status"] == "error"
    assert result["workload6"]["results"][0]["error"] and not result["quality_passed"]
    assert result["workload_assessment"]["transport_errors"] == 1


@pytest.mark.parametrize("which", ["quality", "extract"])
def test_wrong_answers_are_completed_evaluations_with_failed_quality(tmp_path, which):
    case = evaluation.replay.QUALITY_CASES[0] if which == "quality" else evaluation.WORKLOAD_CASES[2]
    result = execute(tmp_path, lambda request: stream("wrong" if json.loads(request.content)["messages"][0]["content"] == case.prompt
                                                    else answer_for(json.loads(request.content)["messages"][0]["content"])))
    assert result["summary"]["valid"] and not result["quality_passed"]
    assert result["summary"]["quality12_passed"] is (which != "quality")
    assert result["workload_assessment"]["extraction_passed"] is (which != "extract")


@pytest.mark.parametrize("change", [{"round6_evaluation": False}, {"round6_evaluation_identity": {}},
                                    {"benchmark": {"seed": True}}, {"benchmark": {"seed": 7}}])
def test_changed_identity_or_policy_rejected_before_network(tmp_path, change):
    with pytest.raises(ValueError):
        execute(tmp_path, lambda request: pytest.fail("request before input check"), {**configuration(), **change})
    assert not list(tmp_path.iterdir())


def test_modified_fixture_rejects_prepared_identity(tmp_path, monkeypatch):
    config = configuration()
    monkeypatch.setattr(evaluation, "WORKLOAD_CASES", (replace(evaluation.WORKLOAD_CASES[0], prompt="changed"),
                                                      *evaluation.WORKLOAD_CASES[1:]))
    with pytest.raises(ValueError, match="identity"):
        execute(tmp_path, lambda request: pytest.fail("request after fixture drift"), config)


def test_existing_result_is_preserved_before_network(tmp_path):
    destination = tmp_path / "workload6.json"
    destination.write_text("original evidence")
    with pytest.raises(ValueError, match="exists"):
        execute(tmp_path, lambda request: pytest.fail("request before overwrite check"))
    assert destination.read_text() == "original evidence"


def test_cancellation_keeps_completed_quality_and_workload_progress(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 15:
            raise asyncio.CancelledError
        return stream(answer_for(json.loads(request.content)["messages"][0]["content"]))

    with pytest.raises(asyncio.CancelledError):
        execute(tmp_path, handler)
    assert json.loads((tmp_path / "replay.json").read_text())["summary"]["requests"] == 12
    assert json.loads((tmp_path / "workload6-progress.json").read_text())["summary"]["requests"] == 2
    assert not (tmp_path / "workload6.json").exists()


def test_persistence_error_propagates_and_stops_requests(tmp_path, monkeypatch):
    calls = []

    def cannot_write(*args):
        raise OSError("disk full")

    monkeypatch.setattr(evaluation.runner, "write_json", cannot_write)
    with pytest.raises(OSError, match="disk full"):
        execute(tmp_path, lambda request: (calls.append(request), stream(answer_for(json.loads(request.content)["messages"][0]["content"])))[1])
    assert len(calls) == 1


def test_incorrect_result_ids_or_count_cannot_produce_complete_summary(tmp_path, monkeypatch):
    original = evaluation.replay.replay

    async def incomplete(*args, **kwargs):
        result = await original(*args, **kwargs)
        return {**result, "results": result["results"][:-1]}

    monkeypatch.setattr(evaluation.replay, "replay", incomplete)
    result = execute(tmp_path)
    assert not result["summary"]["valid"] and not result["quality_passed"]
    assert result["summary"]["measured_requests"] == 16

"""Small deterministic chat replay; no model lifecycle or generated-code execution.

Reuses thorbench.client.events and the upstream flash-next-gdn-ab.py recording
pattern. Provenance and limits: docs/ROUND3-PLAN-DRAFT.md. AST contracts check
only a declared syntax tree; they are not a general code-correctness evaluator.
"""
import ast
import asyncio
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import time

import httpx

from .client import events


@dataclass(frozen=True)
class ReplayCase:
    id: str
    category: str
    prompt: str
    checker: str
    expected: str
    max_tokens: int = 256
    partition: str = "public"


QUALITY_CASES = (
    ReplayCase("K1", "korean", "다음 동작을 같은 순서로 한 줄에 하나씩만 출력하세요. "
               "번호나 설명을 붙이지 마세요: 확인 → 백업 → 수정 → 검증",
               "exact", "확인\n백업\n수정\n검증"),
    ReplayCase("K2", "korean", "사과 3개, 배 2개를 샀고 사과 1개를 먹었습니다. "
               "남은 수를 '사과 N개, 배 N개' 형식의 한 줄로만 출력하세요.",
               "exact", "사과 2개, 배 2개"),
    ReplayCase("C1", "code", "다음 Python 코드에서 out의 최종 값을 JSON 배열로만 쓰세요.\n"
               "xs = [3, 1, 3, 2, 1]\nout = []\nfor x in xs:\n"
               "    if x not in out:\n        out.append(x)", "json", "[3,1,2]"),
    ReplayCase("C2", "code", "다음 Python 표현식의 값을 JSON 배열로만 쓰세요.\n"
               "[x for x in [-2, -1, 0, 1, 2] if x % 2 == 0]", "json", "[-2,0,2]"),
    ReplayCase("J1", "json", "민수는 29세이고 도시는 서울입니다. name, age, city만 있는 "
               "JSON 객체로 출력하세요. age는 정수이며 코드 블록이나 설명은 쓰지 마세요.",
               "json", '{"name":"민수","age":29,"city":"서울"}'),
    ReplayCase("J2", "json", '다음 배열을 score 내림차순, 동점이면 id 오름차순으로 정렬하세요. '
               '값을 그대로 보존한 JSON 배열만 출력하세요.\n'
               '[{"id":"b","score":3},{"id":"a","score":8},{"id":"c","score":8}]',
               "json", '[{"id":"a","score":8},{"id":"c","score":8},{"id":"b","score":3}]'),
    ReplayCase("R1", "retrieval", "자료: [A] 전시 시작은 14:00입니다. [B] 출입구는 동문입니다. "
               "[C] 운영자는 서진입니다. 출입구를 묻습니다. 자료에서만 답하고 "
               "answer와 source 두 키의 JSON만 출력하세요. source는 문서 ID 한 글자입니다.",
               "json", '{"answer":"동문","source":"B"}'),
    ReplayCase("R2", "retrieval", "자료: [A] 전시 시작은 14:00입니다. [B] 출입구는 동문입니다. "
               "[C] 운영자는 서진입니다. 주차 요금은 얼마입니까? 자료에 없는 정보는 "
               "추측하지 말고 정확히 '자료 없음'만 출력하세요.", "exact", "자료 없음"),
    ReplayCase("K3", "korean", "다음 동작만 역순으로 한 줄에 하나씩 출력하세요. "
               "번호나 설명을 붙이지 마세요: 시작, 측정, 종료", "exact", "종료\n측정\n시작",
               partition="holdout"),
    ReplayCase("C3", "code", "Python 함수 normalize_name(text)를 작성하세요. 입력은 문자열입니다. "
               "본문은 text.strip().lower()를 반환하는 return 문 하나만 사용하세요. "
               "이 함수 외의 코드나 설명은 쓰지 마세요.", "ast_contract",
               'def normalize_name(text):\n    return text.strip().lower()', 512, "holdout"),
    ReplayCase("J3", "json", "요청 4건 중 완료는 a, c이고 대기는 b, d입니다. "
               "done과 pending 두 키에 해당 ID의 배열을 담은 JSON 객체만 출력하세요. "
               "배열은 알파벳 오름차순입니다.", "json", '{"done":["a","c"],"pending":["b","d"]}',
               partition="holdout"),
    ReplayCase("R3", "retrieval", "자료: [A] 버전 1: 문서 소유자는 지수입니다. "
               "[B] 버전 2: 문서 소유자는 도윤입니다. 최신 버전의 소유자를 묻습니다. "
               "answer와 source 두 키의 JSON만 출력하세요. source는 문서 ID 한 글자입니다.",
               "json", '{"answer":"도윤","source":"B"}', partition="holdout"),
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _unique_object(pairs):
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def _json_value(text):
    value = json.loads(text, object_pairs_hook=_unique_object)
    return _canonical(value)  # Reject nonfinite numbers and preserve JSON type distinctions.


def _function_contract(text):
    source = text.strip()
    if source.startswith("```"):
        lines = source.splitlines()
        if lines[0] not in ("```", "```python") or lines[-1] != "```":
            raise ValueError("invalid Python code fence")
        source = "\n".join(lines[1:-1])
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("expected exactly one function")
    fn = tree.body[0]
    args = fn.args
    if (fn.decorator_list or getattr(fn, "type_params", []) or args.defaults or args.kw_defaults
            or args.kwonlyargs or args.posonlyargs):
        raise ValueError("decorators or defaults are outside the contract")
    if args.vararg or args.kwarg:
        raise ValueError("variadic arguments are outside the contract")
    annotations = [a.annotation for a in args.args] + [fn.returns]
    if any(a is not None and not (isinstance(a, ast.Name) and a.id == "str") for a in annotations):
        raise ValueError("only optional str annotations are accepted")
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        if isinstance(body[0].value.value, str):
            body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        raise ValueError("expected only the declared return expression")
    return fn.name, tuple(a.arg for a in args.args), ast.dump(body[0], include_attributes=False)


def check_answer(case, text):
    """Return a deterministic judgment without executing model-provided code."""
    if case.checker == "observe":
        return {"passed": None, "scope": "ungraded", "reason": "observation only"}
    try:
        if case.checker == "exact":
            passed = text.strip().replace("\r\n", "\n") == case.expected
        elif case.checker == "json":
            passed = _json_value(text) == _json_value(case.expected)
        elif case.checker == "ast_contract":
            passed = _function_contract(text) == _function_contract(case.expected)
        else:
            raise ValueError("unknown checker")
    except (ValueError, SyntaxError, TypeError, RecursionError) as exc:
        return {"passed": False, "scope": case.checker, "reason": f"{type(exc).__name__}: {exc}"}
    return {"passed": passed, "scope": case.checker,
            "reason": "matched declared fixture" if passed else "answer differs from declared fixture"}


def _validate_inputs(url, model, cases, seed, timeout):
    endpoint = httpx.URL(url)
    if endpoint.scheme not in ("http", "https") or not endpoint.host or endpoint.query or endpoint.fragment:
        raise ValueError("an HTTP base URL without query or fragment is required")
    if not isinstance(model, str) or not model.strip() or type(seed) is not int:
        raise ValueError("nonempty model and integer seed are required")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("positive finite timeout is required")
    if not cases or any(not isinstance(c, ReplayCase) for c in cases):
        raise ValueError("at least one ReplayCase is required")
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("case IDs must be unique")
    for case in cases:
        if any(not isinstance(value, str) or not value for value in (case.id, case.category, case.prompt)):
            raise ValueError("case ID, category and prompt must be nonempty strings")
        if type(case.max_tokens) is not int or case.max_tokens <= 0:
            raise ValueError("case ID, prompt and positive token cap are required")
        if case.checker not in ("exact", "json", "ast_contract", "observe"):
            raise ValueError("unknown case checker")
        if not isinstance(case.expected, str):
            raise ValueError("case expected answer must be a string")
        if case.checker != "observe" and not check_answer(case, case.expected)["passed"]:
            raise ValueError(f"invalid expected fixture for {case.id}")
    base = url.rstrip("/")
    return base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")


def _body(model, case, seed):
    return {"model": model, "messages": [{"role": "user", "content": case.prompt}],
            "max_tokens": case.max_tokens, "temperature": 0, "seed": seed, "ignore_eos": False,
            "chat_template_kwargs": {"enable_thinking": False}, "stream": True,
            "stream_options": {"include_usage": True}}


def _update_stream(state, event, elapsed):
    if not isinstance(event, dict):
        raise ValueError("stream event must be an object")
    _canonical(event)  # Reject nonfinite metadata before retaining it in JSON evidence.
    choices = event.get("choices") or []
    if not isinstance(choices, list) or any(not isinstance(c, dict) for c in choices):
        raise ValueError("invalid stream choices")
    choice = choices[0] if choices else {}
    delta = choice.get("delta") or {}
    if not isinstance(delta, dict):
        raise ValueError("invalid stream delta")
    text = delta.get("content") or ""
    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
    if not isinstance(text, str) or not isinstance(reasoning, str):
        raise ValueError("text and reasoning chunks must be strings")
    return {**state, "text": state["text"] + text, "reasoning": state["reasoning"] + reasoning,
            "usage": event.get("usage") if event.get("usage") is not None else state["usage"],
            "finish_reason": choice.get("finish_reason") or state["finish_reason"],
            "ttft_s": elapsed if text and state["ttft_s"] is None else state["ttft_s"],
            "first_delta_s": elapsed if (text or reasoning) and state["first_delta_s"] is None else state["first_delta_s"]}


def _wire_error(state, cap):
    usage = state["usage"]
    if not state["stream_complete"] or not state["finish_reason"]:
        return "stream incomplete or finish_reason missing"
    if not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] <= 0
                                        for k in ("prompt_tokens", "completion_tokens")):
        return "missing/invalid authoritative token usage"
    if not state["text"] and not state["reasoning"]:
        return "empty generation"
    if type(cap) is int and usage["completion_tokens"] > cap:
        return "completion token usage exceeds requested cap"
    return None


async def request_chat(client, endpoint, body, timeout):
    """Collect one streaming chat response; preserve the caller's decoding policy.

    The supplied body must request streaming and authoritative usage. A natural
    EOS is not required here: length-capped upstream benchmarks remain valid
    observations. Quality replay applies its own completion and policy gate.
    """
    started = time.perf_counter()
    state = {"text": "", "reasoning": "", "usage": {}, "finish_reason": None,
             "ttft_s": None, "first_delta_s": None, "stream_complete": False}
    error = None
    try:
        async with asyncio.timeout(timeout):
            async with client.stream("POST", endpoint, json=body) as response:
                response.raise_for_status()
                async for event in events(response):
                    if event is None:
                        state = {**state, "stream_complete": True}
                        break
                    state = _update_stream(state, event, time.perf_counter() - started)
        error = _wire_error(state, body.get("max_tokens"))
    except (httpx.HTTPError, TimeoutError, ValueError, TypeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started
    tokens = state["usage"].get("completion_tokens") if isinstance(state["usage"], dict) else None
    return {**state, "elapsed_s": elapsed, "status": "error" if error else "ok", "error": error,
            "text_sha256": hashlib.sha256(state["text"].encode()).hexdigest(),
            "e2e_tps": tokens / elapsed if not error else None}


def _judge_response(case, row):
    if row["status"] != "ok":
        return {"passed": False, "scope": "transport", "reason": row["error"]}
    if case.checker == "observe":
        return check_answer(case, row["text"])
    if row["finish_reason"] != "stop":
        return {"passed": False, "scope": "completion", "reason": "response did not finish naturally"}
    if row["reasoning"]:
        return {"passed": False, "scope": "policy", "reason": "reasoning emitted despite thinking disabled"}
    return check_answer(case, row["text"])


def _summary(rows, expected):
    passed = sum(r["judgment"]["passed"] is True for r in rows)
    failed = sum(r["status"] == "ok" and r["judgment"]["passed"] is False for r in rows)
    errors = sum(r["status"] == "error" for r in rows)
    ungraded = sum(r["judgment"]["passed"] is None for r in rows)
    scopes = [r["judgment"]["scope"] for r in rows if r["judgment"]["passed"] is False]
    return {"requests": len(rows), "passed": passed, "failed": failed, "errors": errors,
            "ungraded": ungraded, "valid": errors == 0 and len(rows) == expected,
            "incomplete": scopes.count("completion"), "policy_failures": scopes.count("policy"),
            "answer_failures": sum(scope in ("exact", "json", "ast_contract") for scope in scopes),
            "quality_passed": passed > 0 and passed == expected}


async def replay(url, model, *, cases=QUALITY_CASES, seed=20261104, timeout=120.0,
                 transport=None, on_result=None):
    """Replay immutable fixtures against an existing server; return JSON-safe data.

    ttft_s is time to first content, first_delta_s includes reasoning. This client
    always makes fresh connections, preserves full output, and never manages a
    server. transport is an optional httpx test transport; cancellation propagates.
    """
    cases = tuple(cases)
    endpoint = _validate_inputs(url, model, cases, seed, timeout)
    fixtures = [asdict(c) for c in cases]
    metadata = {"schema": "thorbench.replay.v1", "model": model, "endpoint": endpoint, "seed": seed,
                "policy": {"thinking": False, "temperature": 0, "ignore_eos": False, "fresh_connections": True},
                "corpus_sha256": hashlib.sha256(_canonical(fixtures).encode()).hexdigest(),
                "expected_requests": len(cases),
                "scope": "Small declared answer fixtures; AST contract is static only, not general code quality."}
    rows = []
    async with httpx.AsyncClient(transport=transport, timeout=timeout, trust_env=False,
                                limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for case in cases:
            row = await request_chat(client, endpoint, _body(model, case, seed), timeout)
            rows = rows + [{**row, "id": case.id, "fixture": asdict(case), "seed": seed,
                           "judgment": _judge_response(case, row)}]
            if on_result is not None:
                on_result({**metadata, "results": rows, "summary": _summary(rows, len(cases))})
    return {**metadata, "results": rows, "summary": _summary(rows, len(cases))}

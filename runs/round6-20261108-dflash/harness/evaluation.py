"""Round6 chat18: frozen quality12 and six separately reported workload cases.

Reuses thorbench.replay without changing its requests, timings or raw records.
Observed code/story text is never executed and receives no correctness score.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from thorbench import replay, runner


SEED = 20261104
WORKLOAD_CASES = (
    replay.ReplayCase("W-C1", "code",
        "Implement Python LRUCache(capacity) using collections.OrderedDict. Accept only positive integer "
        "capacity and reject bool. get(key, default=None) returns the value or default and updates recency "
        "when present. put(key, value) updates existing values and evicts the least recently used item "
        "when capacity is exceeded. Output only the class and necessary import, without examples.",
        "observe", "", 512),
    replay.ReplayCase("W-C2", "code",
        "Python 함수 merge_intervals(intervals)를 구현하세요. 닫힌 정수 구간들을 정렬하고 겹치거나 "
        "경계가 같은 구간을 병합하세요. 빈 입력을 허용하고 start>end이면 ValueError를 발생시키세요. "
        "원본 입력을 수정하지 마세요. 함수와 필요한 import만 출력하세요.", "observe", "", 512),
    replay.ReplayCase("W-E1", "extract",
        "Records: [A] task=alpha owner=Mina status=ready; [B] task=beta owner=Joon status=blocked; "
        "[C] task=gamma owner=Ari status=ready; [D] task=delta owner=Sol status=done. "
        "Output only a JSON object with one key ready containing the ready task names in alphabetical order.",
        "json", '{"ready":["alpha","gamma"]}', 256),
    replay.ReplayCase("W-E2", "extract",
        "자료: [A] 09:00 서비스 aurora 버전1 담당 지수; [B] 10:00 서비스 aurora 버전2 담당 도윤; "
        "[C] 11:00 서비스 bora 버전7 담당 민수; [D] 08:30 서비스 aurora 버전0 담당 서진. "
        "aurora의 최신 기록을 version, owner, source만 있는 JSON 객체로 출력하세요. "
        "version은 정수, source는 문서 ID 한 글자입니다. 설명은 쓰지 마세요.",
        "json", '{"version":2,"owner":"도윤","source":"B"}', 256),
    replay.ReplayCase("W-S1", "story",
        "Write a complete short story in eight sentences about a librarian and a repair technician "
        "discovering a letter inside a book during a rainy-night power outage in a library. "
        "Output only the story, without a title or explanation.", "observe", "", 512),
    replay.ReplayCase("W-S2", "story",
        "작은 섬의 관측소에서 연구원과 우편배달부가 잘못 배달된 지도를 돌려주는 완결된 짧은 "
        "이야기를 여덟 문장으로 쓰세요. 제목이나 설명 없이 이야기 본문만 출력하세요.",
        "observe", "", 512),
)


def _corpus_hash(cases):
    encoded = json.dumps([asdict(case) for case in cases], ensure_ascii=False, sort_keys=True,
                         allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def identity():
    return {"schema": "thorbench.round6.chat18.v1", "context": 4096, "concurrency": 1,
            "quality_cases": 12, "workload_cases": 6, "expected_requests": 18,
            "corpus_sha256": _corpus_hash(WORKLOAD_CASES),
            "quality_corpus_sha256": _corpus_hash(replay.QUALITY_CASES),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "frozen_replay_sha256": hashlib.sha256(Path(replay.__file__).read_bytes()).hexdigest(),
            "policy": {"seed": SEED, "temperature": 0, "thinking": False, "ignore_eos": False,
                       "fresh_connections": True, "additional_warmups": 0,
                       "order": "quality12 then workload6", "generated_code_execution": False}}


def _validate(config, directory):
    if config.get("round6_evaluation") is not True:
        raise ValueError("explicit round6_evaluation=true is required")
    if config.get("round6_evaluation_identity") != identity():
        raise ValueError("Round6 evaluation identity changed after preparation")
    seed = config.get("benchmark", {}).get("seed")
    if type(seed) is not int or seed != SEED:
        raise ValueError("Round6 evaluation requires fixed seed 20261104")
    if not directory.is_dir():
        raise ValueError("evaluation attempt directory must already exist")
    names = ("replay.json", "replay-progress.json", "workload6.json", "workload6-progress.json")
    if any((directory / name).exists() for name in names):
        raise ValueError("evaluation evidence already exists; use a new attempt directory")


def _complete(result, cases):
    rows, summary = result.get("results", []), result.get("summary", {})
    return (len(rows) == len(cases) and summary.get("requests") == len(cases)
            and summary.get("valid") is True
            and [row.get("id") for row in rows] == [case.id for case in cases]
            and all(row.get("status") == "ok" for row in rows))


def _workload_assessment(result):
    rows = result["results"]
    counts = {
        "transport_errors": sum(row["status"] != "ok" for row in rows),
        "length_requests": sum(row["finish_reason"] == "length" for row in rows),
        "non_stop_requests": sum(row["finish_reason"] != "stop" for row in rows),
        "reasoning_requests": sum(bool(row["reasoning"]) for row in rows),
        "empty_body_requests": sum(not row["text"].strip() for row in rows),
        "think_marker_requests": sum(any(tag in row["text"].lower() for tag in ("<think>", "</think>"))
                                     for row in rows),
    }
    extraction = [row for row in rows if row["id"] in ("W-E1", "W-E2")]
    passed = sum(row["judgment"]["passed"] is True for row in extraction)
    return {**counts, "expected_requests": 6, "measured_requests": len(rows),
            "policy_passed": len(rows) == 6 and not any(counts.values()),
            "expected_extraction_requests": 2, "extraction_requests": len(extraction),
            "extraction_passed_requests": passed, "extraction_passed": len(extraction) == passed == 2,
            "ungraded_requests": sum(row["fixture"]["checker"] == "observe" for row in rows),
            "scope": "Only extraction answers are graded; code/story are ungraded observations."}


def _result(quality, workload):
    valid = _complete(quality, replay.QUALITY_CASES) and _complete(workload, WORKLOAD_CASES)
    assessment = _workload_assessment(workload)
    quality12 = _complete(quality, replay.QUALITY_CASES) and quality["summary"]["quality_passed"]
    passed = valid and quality12 and assessment["extraction_passed"] and assessment["policy_passed"]
    return {"replay": quality, "workload6": workload, "workload_assessment": assessment,
            "quality_passed": passed,
            "summary": {"valid": valid, "quality_passed": passed, "quality12_passed": quality12,
                        "extraction_passed": assessment["extraction_passed"],
                        "workload_policy_passed": assessment["policy_passed"],
                        "context": 4096, "concurrency": 1, "expected_requests": 18,
                        "measured_requests": len(quality["results"]) + len(workload["results"]),
                        "quality_requests": len(quality["results"]),
                        "workload_requests": len(workload["results"]),
                        "scope": "quality12 + extraction2 + workload policy; code/story correctness ungraded"}}


async def measure(url, model, config, script, directory, *, transport=None):
    """Adapter-compatible callback; script is unused because this is not sgbench."""
    directory = Path(directory)
    _validate(config, directory)
    options = {"seed": SEED, "timeout": config["limits"]["request_timeout_s"], "transport": transport}
    quality = await replay.replay(url, model, cases=replay.QUALITY_CASES, **options,
        on_result=lambda result: runner.write_json(directory / "replay-progress.json", result))
    runner.write_json(directory / "replay.json", quality)
    workload = await replay.replay(url, model, cases=WORKLOAD_CASES, **options,
        on_result=lambda result: runner.write_json(directory / "workload6-progress.json", result))
    runner.write_json(directory / "workload6.json", workload)
    return _result(quality, workload)

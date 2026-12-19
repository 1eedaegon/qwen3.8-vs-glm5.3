import asyncio
from dataclasses import asdict, replace
import json
import time

import pytest

from thorbench.validation.matrix import cases
from thorbench.validation.traces import builtin_trace
from thorbench.validation.workloads import Options, run_case, BudgetExhausted


@pytest.fixture
def fake_requests(monkeypatch):
    from thorbench.validation import workloads as w
    requests = []
    async def tokens(client, count, salt):
        return [1]*count
    async def stream(client, route, body, timeout):
        requests.append(body)
        start = time.perf_counter()
        return {'valid': True, 'content': '답변', 'reasoning': '',
                'usage': {'prompt_tokens': len(body.get('prompt', [1]*3000)),
                          'completion_tokens': body['max_tokens']},
                'cached_tokens': 0, 'finish_reason': 'length', 'output_sha256': 'hash',
                'elapsed_s': 1, 'ttft_generation_s': .1, 'ttft_content_s': .1,
                'max_generation_gap_s': .05,
                'events': [(start-1, {'choices': [{'text': 'a'}]}),
                           (start+100, {'choices': [{'text': 'b'}]})]}
    monkeypatch.setattr(w, 'prompt_tokens', tokens)
    monkeypatch.setattr(w, 'stream_request', stream)
    return requests


@pytest.mark.parametrize('family', ['mixed', 'mtp', 'prefix', 'stability'])
def test_each_workload_preserves_raw_evidence_and_validates_usage(tmp_path, fake_requests, family):
    case = next(c for c in cases() if c.family == family)
    case = replace(case, arrival_s=.001)
    options = Options(samples=1, soak_seconds=.001)
    result = asyncio.run(run_case(None, asdict(case), builtin_trace(), tmp_path, options))
    assert result['valid'] and result['id'] == case.id
    assert result['waves'] and list(tmp_path.glob('*.json'))
    assert fake_requests and all('cache_salt' in body for body in fake_requests)
    assert all(r['valid'] for r in result['waves'])
    if family == 'prefix':
        assert result['waves'][-1]['stage'] == 'generated-followup'
        assert fake_requests[-1]['messages'][-2] == {'role': 'assistant', 'content': '답변'}


def test_warmups_are_excluded_from_measured_waves(tmp_path, fake_requests):
    case = next(c for c in cases() if c.family == 'mtp')
    result = asyncio.run(run_case(None, asdict(case), builtin_trace(), tmp_path, Options(samples=3)))
    assert len(fake_requests) == 4
    assert len(result['waves']) == 3


def test_budget_expiry_does_not_send_request(tmp_path, fake_requests):
    case = asdict(cases()[0])
    options = Options(deadline=time.monotonic()-1)
    with pytest.raises(BudgetExhausted):
        asyncio.run(run_case(None, case, builtin_trace(), tmp_path, options))
    assert not fake_requests


def test_missing_overlap_is_invalid_not_a_speed_win(tmp_path, fake_requests, monkeypatch):
    from thorbench.validation import workloads as w
    monkeypatch.setattr(w, 'overlaps', lambda *_: False)
    case = asdict(replace(cases()[0], arrival_s=.001))
    result = asyncio.run(run_case(None, case, builtin_trace(), tmp_path, Options(samples=1)))
    assert not result['valid']


def test_failed_stream_is_saved_and_case_is_invalid(tmp_path, monkeypatch):
    from thorbench.validation import workloads as w
    async def fail(*args):
        return {'valid': False, 'error': 'HTTP503', 'events': []}
    monkeypatch.setattr(w, 'stream_request', fail)
    case = asdict(next(c for c in cases() if c.family == 'mtp'))
    result = asyncio.run(run_case(None, case, builtin_trace(), tmp_path, Options(samples=1)))
    assert not result['valid']
    assert any(json.loads(p.read_text()).get('error') == 'HTTP503' for p in tmp_path.glob('*.json'))


def test_cancelled_request_records_interruption_and_propagates(tmp_path, monkeypatch):
    from thorbench.validation import workloads as w
    async def pending(*args):
        await asyncio.sleep(60)
    monkeypatch.setattr(w, 'stream_request', pending)
    async def scenario():
        task = asyncio.create_task(w.request(None, {'messages': []}, tmp_path/'cancelled.json', Options()))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(scenario())
    record = json.loads((tmp_path/'cancelled.json').read_text())
    assert not record['valid'] and record['cancelled']


def test_soak_throughput_includes_time_between_waves():
    from thorbench.validation.workloads import case_summary
    case = asdict(next(c for c in cases() if c.family == 'stability'))
    waves = [{'valid': True, 'wall_s': 1, 'output_tokens': 50,
              'ttft_s': [.1], 'max_gap_s': .05}]
    result = case_summary(case, waves, 10, 20, 'synthetic')
    assert result['aggregate_tps'] == 5


def test_missing_cache_usage_is_invalid_instead_of_assumed_cache_miss(tmp_path, monkeypatch):
    from thorbench.validation import workloads as w
    async def stream(*args):
        return {'valid': True, 'usage': {'prompt_tokens': 512, 'completion_tokens': 256}}
    monkeypatch.setattr(w, 'stream_request', stream)
    result = asyncio.run(w.request(None, {'messages': []}, tmp_path/'request.json', Options()))
    assert not result['valid']

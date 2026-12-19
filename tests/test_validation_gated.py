import asyncio
import json

import httpx
import pytest

from thorbench.validation.gated import observed_request, wait_generating
from thorbench.validation.workloads import Options
from test_validation_http import server


class Stream(httpx.AsyncByteStream):
    def __init__(self, text=True, pause=0):
        self.text, self.pause = text, pause

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        if self.text:
            yield b'data: {"choices":[{"text":"hello"}]}\n\n'
        await asyncio.sleep(self.pause)
        yield b'data: {"choices":[{"text":"world","finish_reason":"length"}],"usage":{"prompt_tokens":2,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}}\n\n'
        yield b'data: [DONE]\n\n'


def test_stream_signals_real_generation_and_saves_valid_evidence(tmp_path):
    async def scenario():
        ready = asyncio.Event()
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200,stream=Stream())),base_url='http://test') as client:
            result = await observed_request(client, {'prompt':[1,2],'max_tokens':2},tmp_path/'r.json',Options(),ready)
        assert ready.is_set() and result['valid']
        assert len(result['events'])==3
    asyncio.run(scenario())
    assert json.loads((tmp_path/'r.json').read_text())['usage']['completion_tokens']==2


def test_role_only_event_does_not_open_gate_and_cancellation_keeps_partial_events(tmp_path):
    async def scenario():
        ready=asyncio.Event()
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200,stream=Stream(False,60))),base_url='http://test') as client:
            task=asyncio.create_task(observed_request(client,{'prompt':[1,2],'max_tokens':2},tmp_path/'r.json',Options(),ready))
            await asyncio.sleep(.02)
            assert not ready.is_set()
            task.cancel()
            with pytest.raises(asyncio.CancelledError): await task
    asyncio.run(scenario())
    saved=json.loads((tmp_path/'r.json').read_text())
    assert saved['cancelled'] and len(saved['events'])==1


@pytest.mark.parametrize('status,output',[(503,2),(200,3)])
def test_http_and_token_failures_are_invalid(tmp_path,status,output):
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(status,stream=Stream())),base_url='http://test') as client:
            result=await observed_request(client,{'prompt':[1,2],'max_tokens':output},tmp_path/'r.json',Options())
        assert not result['valid']
    asyncio.run(scenario())


def test_gate_waits_for_every_stream_and_rejects_finished_streams():
    async def scenario():
        events=[asyncio.Event(),asyncio.Event()]
        tasks=[asyncio.create_task(asyncio.sleep(60)) for _ in events]
        try:
            with pytest.raises(TimeoutError): await wait_generating(tasks,events,.01)
            for event in events:event.set()
            await wait_generating(tasks,events,1)
            tasks[0].cancel()
            await asyncio.gather(tasks[0],return_exceptions=True)
            with pytest.raises(RuntimeError): await wait_generating(tasks,events,1)
        finally:
            for task in tasks:task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
    asyncio.run(scenario())


def test_followup_real_http_preserves_generation_relative_arrival(tmp_path, server):
    from thorbench.validation.gated_campaign import measure, specification
    group = specification()['groups'][0]
    case = {**group['cases'][0], 'arrival_s': .03}
    result = asyncio.run(measure(server, {'cases': [case]}, tmp_path, Options(samples=2)))
    assert result[0]['valid'] and len(result[0]['waves']) == 2
    for wave in result[0]['waves']:
        assert wave['overlap_verified'] and wave['generation_relative_delay_s'] >= .03
    assert (tmp_path/'cases'/case['id']/'warmup.json').exists()


def test_followup_plan_preserves_lengths_and_reverses_order():
    from thorbench.validation.gated_campaign import specification
    spec = specification()
    assert len(spec['groups']) == 6
    assert sum(len(g['cases']) for g in spec['groups']) == 18
    assert [g['recipe'] for g in spec['groups'][:4]] == ['m3-b8192','m3-b4096','m3-b4096','m3-b8192']
    assert all({c['input_tokens'] for c in g['cases']} == {8192,32768,131072} for g in spec['groups'])


def test_invalid_warmup_stops_measured_work(tmp_path, monkeypatch):
    from thorbench.validation import gated as g
    from thorbench.validation.gated_campaign import specification
    calls = []
    async def invalid(*args):
        calls.append(args)
        return {'valid': False, 'wall_s': 1, 'output_tokens': 0, 'ttft_s': [], 'max_gap_s': None}
    monkeypatch.setattr(g, 'wave', invalid)
    row = asyncio.run(g.run_case(None,specification()['groups'][0]['cases'][0],tmp_path,Options()))
    assert not row['valid'] and len(calls)==1


@pytest.mark.parametrize('memory_abort',[False,True])
def test_followup_backend_cleanup_and_failure(tmp_path, monkeypatch, memory_abort):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from thorbench.validation import gated_campaign as g
    life=tmp_path/'life.json';life.write_text('{}')
    monkeypatch.setattr(g,'LIFECYCLE',life)
    monkeypatch.setattr(g,'launch_group',lambda _: {'name':'thor-aligned-test'})
    @contextmanager
    def managed(spec,config,directory,active):
        directory.mkdir()
        yield SimpleNamespace(url='http://test')
        (directory/'completion.json').write_text(json.dumps({'memory_abort':memory_abort,'shutdown_complete':True}))
    monkeypatch.setattr(g,'managed_server',managed)
    monkeypatch.setattr(g,'verify_loader',lambda *_:None)
    async def measure(*_):return []
    monkeypatch.setattr(g,'measure',measure)
    backend=g.GatedBackend({})
    if memory_abort:
        with pytest.raises(RuntimeError):backend.attempt({},tmp_path,Options())
    else:
        assert backend.attempt({},tmp_path,Options())['cases']==[]


def test_followup_report_identifies_different_protocol(tmp_path,monkeypatch):
    from thorbench.validation import gated_campaign as g
    (tmp_path/'report').mkdir();(tmp_path/'report/README.md').write_text('report')
    monkeypatch.setattr(g,'generate',lambda _: {'successful_condition_runs':18})
    g.report(tmp_path)
    assert 'GENERATION-RELATIVE' in (tmp_path/'report/README.md').read_text()
    assert json.loads((tmp_path/'report/summary.json').read_text())['protocol']=='generation-relative-v1'

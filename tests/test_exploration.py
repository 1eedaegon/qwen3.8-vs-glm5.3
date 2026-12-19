import asyncio
import json
from unittest.mock import Mock

import pytest

from thorbench import exploration as exp
from thorbench import exploration_campaign as campaign


def test_profiles_change_only_explicit_factors(monkeypatch):
    original = {'argv': ['docker', '-e', 'VLLM_PLE_DISK_CACHE_GB=0.5',
        '--max-num-batched-tokens', '8192', '--speculative-config',
        '{"method":"mtp","num_speculative_tokens":3}'], 'variant': 'r8b-mtp3'}
    monkeypatch.setattr(campaign, 'plan', Mock(return_value=original))
    for name, k, batch, ple in campaign.VARIANTS:
        result = campaign.launch(name, k, batch, ple)
        args = result['argv']
        assert json.loads(args[args.index('--speculative-config')+1])['num_speculative_tokens'] == k
        assert args[args.index('--max-num-batched-tokens')+1] == str(batch)
        assert f'VLLM_PLE_DISK_CACHE_GB={ple}' in args
    assert original['argv'][2] == 'VLLM_PLE_DISK_CACHE_GB=0.5'
    assert original['argv'][4] == '8192'


@pytest.mark.parametrize('values', [('bad/name',3,8192,0.5), ('test',5,8192,0.5),
                                   ('test',3,100,0.5), ('test',3,8192,8)])
def test_unbounded_profile_is_rejected(values):
    with pytest.raises(ValueError):
        campaign.launch(*values)


def test_timing_overlap_requires_existing_generation():
    row = {'events': [(2, {'choices':[{'text':'a'}]}),
                      (4, {'choices':[{'text':'b'}]})]}
    assert exp.overlaps(row, 3)
    assert not exp.overlaps(row, 1)
    assert not exp.overlaps(row, 5)
    assert not exp.overlaps({'events':[]}, 3)


def test_failed_or_wrong_length_response_is_not_ranked():
    good = {'valid':True, 'usage':{'prompt_tokens':512,'completion_tokens':256}}
    assert exp.valid_tokens(good, 512, 256)
    assert not exp.valid_tokens(good, 513, 256)
    assert not exp.valid_tokens({'valid':False}, 512, 256)
    with pytest.raises(RuntimeError):
        exp.require_valid({'valid':False, 'error':'OOM'})


def test_fixture_stabilizes_prefix_without_reordering_messages():
    stable = exp.messages('0000')
    volatile = exp.messages('0001')
    assert [m['role'] for m in stable] == ['system','user']
    assert stable[1:] == volatile[1:]
    assert stable[0]['content'].replace('0000','0001',1) == volatile[0]['content']


def test_stream_cache_salt_preserved_and_invalid_result_saved(tmp_path, monkeypatch):
    async def request(client, route, body, timeout):
        assert body['cache_salt'] == 'isolation'
        return {'valid':False, 'error':'failed'}
    monkeypatch.setattr(exp, 'stream_request', request)
    with pytest.raises(RuntimeError):
        asyncio.run(exp.measured(None, '/v1/completions', {'cache_salt':'isolation'},
                                 tmp_path/'failed.json'))
    assert json.loads((tmp_path/'failed.json').read_text())['error'] == 'failed'


def test_comfy_service_restored_after_exception(tmp_path, monkeypatch):
    calls = []
    def command(argv, **kwargs):
        calls.append(argv)
        return 'active\n' if 'is-active' in argv else ''
    monkeypatch.setattr(campaign, 'command', command)
    monkeypatch.setattr(campaign, 'prepare_comfy', lambda: None)
    with pytest.raises(RuntimeError):
        with campaign.pause_comfy(tmp_path):
            raise RuntimeError('benchmark failure')
    assert ['systemctl','--user','start','thor-comfyui-local.service'] in calls
    assert json.loads((tmp_path/'comfy-restored.json').read_text())['start_requested']


def test_workloads_record_lengths_cache_isolation_and_overlap(tmp_path, monkeypatch):
    import time
    bodies = []
    async def tokens(client, count, salt):
        return [1]*count
    async def request(client, route, body, timeout):
        bodies.append(body)
        now = time.perf_counter()
        return {'valid':True, 'content':'버퍼 수명을 확인하세요.', 'usage':{
            'prompt_tokens':len(body.get('prompt', [1]*4096)), 'completion_tokens':body['max_tokens']},
            'cached_tokens':0, 'finish_reason':'length', 'output_sha256':'sha',
            'ttft_generation_s':0.1, 'ttft_content_s':0.1, 'elapsed_s':1,
            'max_generation_gap_s':0.05, 'events':[
                (now-1, {'choices':[{'text':'a'}]}), (now+100, {'choices':[{'text':'b'}]})]}
    sleep = asyncio.sleep
    async def yield_now(seconds):
        await sleep(0)
    monkeypatch.setattr(exp, 'prompt_tokens', tokens)
    monkeypatch.setattr(exp, 'stream_request', request)
    monkeypatch.setattr(exp.asyncio, 'sleep', yield_now)
    result = asyncio.run(exp.workloads('http://local', tmp_path))
    assert result['prefix_requests'] == 18 and result['mixed_valid']
    assert set(result['concurrency_tps']) == {'1','2','4'}
    waves = json.loads((tmp_path/'concurrency-summary.json').read_text())['waves']
    assert len(waves) == 12 and sum(row['warmup'] for row in waves) == 3
    assert all('cache_salt' in body for body in bodies)
    for mode in ('stable','volatile'):
        subset = [b for b in bodies if b['cache_salt'] == f'prefix-0-{mode}']
        assert len(subset) == 3
        assert (subset[0]['messages'] == subset[1]['messages']) == (mode == 'stable')
        assert subset[2]['messages'][2]['role'] == 'assistant'


def test_concurrency_wrong_usage_stops_after_saving(tmp_path, monkeypatch):
    async def tokens(*args):
        return [1]*512
    async def measured(*args):
        return {'valid':True,'usage':{'prompt_tokens':512,'completion_tokens':1},
                'ttft_generation_s':1}
    monkeypatch.setattr(exp, 'prompt_tokens', tokens)
    monkeypatch.setattr(exp, 'measured', measured)
    with pytest.raises(RuntimeError, match='token count'):
        asyncio.run(exp.concurrency(None, tmp_path))
    assert not json.loads((tmp_path/'concurrency-summary.json').read_text())['waves'][0]['valid']


def test_campaign_run_records_and_restores_with_existing_lifecycle(tmp_path, monkeypatch):
    from contextlib import contextmanager
    model = tmp_path/'model'
    model.mkdir()
    (model/'model.safetensors.index.json').write_text('{}')
    (model/'config.json').write_text('{"language_model_only":true}')
    monkeypatch.setattr(campaign, 'MODEL', model)
    order = []
    @contextmanager
    def pause(out):
        order.append('pause')
        try:
            yield
        finally:
            order.append('restore')
    monkeypatch.setattr(campaign, 'pause_comfy', pause)
    monkeypatch.setattr(campaign, 'pause_chat', pause)
    monkeypatch.setattr(campaign, 'attempt', lambda spec, *_: {'name':spec[0],'status':'ok'})
    out = tmp_path/'run'
    campaign.run(out)
    assert order == ['pause','pause','restore','restore']
    assert json.loads((out/'finished.json').read_text())['all_requested_attempted']
    assert len(json.loads((out/'campaign.json').read_text())['attempts']) == 7


def test_attempt_failure_requires_verified_cleanup(tmp_path, monkeypatch):
    from contextlib import contextmanager
    monkeypatch.setattr(campaign, 'launch', lambda *args: {})
    @contextmanager
    def server(plan, config, directory, active):
        directory.mkdir(exist_ok=True)
        (directory/'completion.json').write_text('{"shutdown_complete":true}')
        raise RuntimeError('unsupported configuration')
        yield
    monkeypatch.setattr(campaign, 'managed_server', server)
    row = campaign.attempt(campaign.VARIANTS[0], {}, tmp_path)
    assert row['status'] == 'failed'


def test_measure_validates_before_extended_workloads(tmp_path, monkeypatch):
    calls = []
    async def sanity(*args):
        calls.append('sanity')
    async def metrics(*args):
        calls.append('metrics')
    async def fixed(*args, **kwargs):
        return {'summary':{'valid':True}}
    async def workloads(*args):
        calls.append('workloads')
        return {'valid':True}
    for name, method in [('sanity',sanity),('metrics',metrics),('fixed',fixed),('workloads',workloads)]:
        monkeypatch.setattr(campaign, name, method)
    assert asyncio.run(campaign.measure('http://local', tmp_path)) == {'valid':True}
    assert calls == ['sanity','metrics','metrics','workloads','metrics']

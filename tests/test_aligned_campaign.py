import json
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from thorbench import aligned_campaign as campaign


def test_failed_startup_is_recorded_and_safely_skipped(tmp_path, monkeypatch):
    @contextmanager
    def server(plan, config, directory, active):
        directory.mkdir()
        (directory/'completion.json').write_text(json.dumps({'shutdown_complete': True}))
        raise RuntimeError('startup failed')
        yield
    monkeypatch.setattr(campaign, 'managed_server', server)
    monkeypatch.setattr(campaign, 'plan', lambda *args, **kwargs: {})
    result = campaign.attempt('r8b-off', 1, tmp_path, {}, False)
    assert result['status'] == 'failed' and result['cleanup_ok']


def test_cleanup_failure_stops_campaign(tmp_path, monkeypatch):
    @contextmanager
    def server(plan, config, directory, active):
        directory.mkdir()
        (directory/'completion.json').write_text(json.dumps({'shutdown_complete': False}))
        raise RuntimeError('release failed')
        yield
    monkeypatch.setattr(campaign, 'managed_server', server)
    monkeypatch.setattr(campaign, 'plan', lambda *args, **kwargs: {})
    with pytest.raises(RuntimeError, match='release failed'):
        campaign.attempt('r8b-off', 1, tmp_path, {}, False)


def test_restore_prior_services_even_if_campaign_fails(tmp_path, monkeypatch):
    command = Mock(return_value='active\n')
    monkeypatch.setattr(campaign, 'command', command)
    monkeypatch.setattr(campaign, 'prepare_comfy', lambda: None)
    with pytest.raises(ValueError):
        with campaign.pause_chat(tmp_path):
            raise ValueError('test')
    assert command.call_args.args[0] == ['systemctl', '--user', 'start', 'thor-qwen.service', 'thor-qwen-chat.service']
    assert json.loads((tmp_path/'services-restored.json').read_text())['start_requested']


def test_budget_stops_before_additional_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, 'attempt', Mock(return_value={'status': 'ok', 'variant': 'sglang-off'}))
    clock = Mock(side_effect=[0, 1, 10000])
    monkeypatch.setattr(campaign.time, 'monotonic', clock)
    result = campaign.run(tmp_path, {}, ['sglang-off'], budget_s=100)
    assert campaign.attempt.call_count == 1
    assert result['budget_exhausted']


def test_measure_runs_default_and_off_for_each_public_concurrency(tmp_path, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock
    monkeypatch.setattr(campaign, 'metrics', AsyncMock())
    monkeypatch.setattr(campaign, 'sanity', AsyncMock())
    monkeypatch.setattr(campaign, 'fixed', AsyncMock(return_value={'summary': {'valid': True}}))
    monkeypatch.setattr(campaign, 'chat_probes', AsyncMock())
    monkeypatch.setattr(campaign, 'prepare_comfy', lambda: None)
    public = AsyncMock(return_value={'summary': {'valid': True}})
    monkeypatch.setattr(campaign, 'forum', public)
    history = AsyncMock()
    monkeypatch.setattr(campaign, 'history', history)
    asyncio.run(campaign.measure('http://local', tmp_path, True))
    assert [(c.kwargs['concurrency'], c.kwargs['thinking']) for c in public.call_args_list] == [
        (1, None), (1, False), (2, None), (2, False), (4, None), (4, False)]
    history.assert_awaited_once()


def test_successful_attempt_and_three_restart_schedule(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    @contextmanager
    def server(plan, config, directory, active):
        yield Mock(url='http://local')
    monkeypatch.setattr(campaign, 'managed_server', server)
    monkeypatch.setattr(campaign, 'plan', lambda *args, **kwargs: {})
    monkeypatch.setattr(campaign, 'measure', AsyncMock())
    monkeypatch.setattr(campaign, 'verify_loader', Mock())
    result = campaign.run(tmp_path, {}, ['r8b-off'])
    assert [row['restart'] for row in result['attempts']] == [1, 2, 3]
    assert all(row['status'] == 'ok' for row in result['attempts'])


def test_failed_variant_is_not_retried_without_a_new_hypothesis(tmp_path, monkeypatch):
    attempt = Mock(return_value={'status': 'failed', 'cleanup_ok': True})
    monkeypatch.setattr(campaign, 'attempt', attempt)
    campaign.run(tmp_path, {}, ['r8b-off'])
    assert attempt.call_count == 1


def test_long_capacity_does_not_run_on_insufficient_evidence_or_budget(tmp_path):
    campaign.long_history(tmp_path, {}, {'attempts': []}, 4000)
    assert json.loads((tmp_path/'long-history-status.json').read_text())['status'] == 'not-run'


def test_long_capacity_selects_repeated_fixed_token_winner(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    for n, rate in enumerate((40, 41, 39), 1):
        directory = tmp_path/f'r8b-mtp3-r{n}'
        directory.mkdir()
        (directory/'fixed.json').write_text(json.dumps({'summary': {'e2e_tps': rate}}))
    @contextmanager
    def server(*args):
        yield Mock(url='http://local')
    monkeypatch.setattr(campaign, 'managed_server', server)
    plan = Mock(return_value={})
    monkeypatch.setattr(campaign, 'plan', plan)
    history = AsyncMock()
    monkeypatch.setattr(campaign, 'history', history)
    monkeypatch.setattr(campaign, 'verify_loader', Mock())
    result = {'attempts': [{'variant': 'r8b-mtp3', 'status': 'ok'} for _ in range(3)]}
    campaign.long_history(tmp_path, {}, result, 4000)
    assert plan.call_args.kwargs['context'] == 262144
    assert history.call_args.args[2] == [2048, 8192, 32768, 131072]


def test_cli_runs_campaign_and_requests_prior_chat_restore(tmp_path, monkeypatch):
    from contextlib import nullcontext
    model = tmp_path/'model'
    model.mkdir()
    (model/'model.safetensors.index.json').write_text('{}')
    (model/'config.json').write_text('{"language_model_only": true}')
    monkeypatch.setattr(campaign, 'MODEL', model)
    monkeypatch.setattr(campaign, 'pause_chat', lambda out, **kwargs: nullcontext())
    monkeypatch.setattr(campaign.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(campaign, 'run', lambda *args: {'attempts': [{'status': 'ok'}]})
    monkeypatch.setattr(campaign, 'long_history', Mock())
    assert campaign.main(['--out', str(tmp_path/'run'), '--variants', 'r8b-off']) == 0


def test_chat_is_not_reloaded_when_benchmark_cleanup_failed(tmp_path, monkeypatch):
    command = Mock(return_value='active\n')
    monkeypatch.setattr(campaign, 'command', command)
    monkeypatch.setattr(campaign, 'prepare_comfy', lambda: None)
    with pytest.raises(RuntimeError, match='cleanup'):
        with campaign.pause_chat(tmp_path):
            (tmp_path/'active-plan.json').write_text(json.dumps({'name': 'thor-aligned-r8b-off-r1'}))
            directory = tmp_path/'r8b-off-r1'
            directory.mkdir()
            (directory/'completion.json').write_text(json.dumps({'shutdown_complete': False}))
    assert not any(call.args[0][2] == 'start' for call in command.call_args_list)
    assert not json.loads((tmp_path/'services-restored.json').read_text())['start_requested']


@pytest.mark.parametrize('variant,log', [('sglang-off','[language_model_only] Qwen4 load_weights: skipped 499 visual weights'), ('r8b-mtp3',"Using 'FLASHINFER_CUTEDSL' NvFp4 MoE backend")])
def test_loaded_backend_must_match_claimed_recipe(tmp_path, variant, log):
    (tmp_path/'server.log').write_text('unconfirmed backend')
    with pytest.raises(RuntimeError, match='loader'):
        campaign.verify_loader(variant, tmp_path)
    (tmp_path/'server.log').write_text(log)
    campaign.verify_loader(variant, tmp_path)
    assert json.loads((tmp_path/'loader-evidence.json').read_text())['verified']


def test_resume_preserves_original_chat_restore_intent(tmp_path, monkeypatch):
    source = tmp_path/'previous.json'
    source.write_text(json.dumps({'active':['thor-qwen.service','thor-qwen-chat.service']}))
    command = Mock(return_value='inactive\n')
    monkeypatch.setattr(campaign, 'command', command)
    monkeypatch.setattr(campaign, 'prepare_comfy', lambda: None)
    with campaign.pause_chat(tmp_path, restore_from=source):
        pass
    assert command.call_args.args[0] == ['systemctl','--user','start','thor-qwen.service','thor-qwen-chat.service']

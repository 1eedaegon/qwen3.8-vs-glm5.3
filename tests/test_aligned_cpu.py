import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from thorbench import aligned_cpu as cpu


def test_helper_image_adapter_preserves_sandbox_and_audited_commands():
    source = {'helper_argv': {action: ['docker', '--read-only', '--cap-drop=ALL',
                'old-image', '-I', '-S', action] for action in ('snapshot', 'apply', 'restore')},
              'benchmark_argv': ['must-not-run']}
    result = cpu.adapt_helper(source, 'old-image')
    assert source['helper_argv']['apply'][3] == 'old-image'
    assert result['helper_argv']['apply'] == ['docker', '--read-only', '--cap-drop=ALL',
                                           cpu.VLLM, '-I', '-S', 'apply']
    assert result['benchmark_argv'] == []
    with pytest.raises(ValueError):
        cpu.adapt_helper(source, 'missing')


def test_measurement_rejects_cache_hits_or_missing_accounting(tmp_path, monkeypatch):
    fixed = AsyncMock(return_value={'summary': {'valid': True}, 'warmups': [],
                                   'requests': [{'cached_tokens': 1}]})
    monkeypatch.setattr(cpu, 'fixed', fixed)
    with pytest.raises(RuntimeError, match='cache'):
        asyncio.run(cpu.phase('http://local', tmp_path, 'baseline'))
    fixed.return_value['requests'] = [{'cached_tokens': None}]
    with pytest.raises(RuntimeError, match='cache'):
        asyncio.run(cpu.phase('http://local', tmp_path, 'baseline'))


def test_cpu_trial_restores_even_if_apply_fails(tmp_path, monkeypatch):
    actions = []
    def helper(action, plan):
        actions.append(action)
        if action == 'apply':
            raise RuntimeError('partial apply failed')
        return {'ok': True}
    monkeypatch.setattr(cpu, 'phase', AsyncMock())
    driver = Mock(_helper=helper)
    with pytest.raises(RuntimeError, match='partial apply'):
        cpu.compare('http://local', tmp_path, driver, {})
    assert actions == ['apply', 'restore']


def test_cpu_trial_restores_before_last_baseline(tmp_path, monkeypatch):
    order = []
    async def phase(url, out, name):
        order.append(name)
        return {'summary': {'e2e_tps': 10}, 'requests': []}
    driver = Mock(_helper=lambda action, plan: order.append(action))
    monkeypatch.setattr(cpu, 'phase', phase)
    result = cpu.compare('http://local', tmp_path, driver, {})
    assert order == ['prime', 'baseline', 'apply', 'boosted', 'restore', 'restored']
    assert result['cpu_restore_verified']


def test_failed_restore_prevents_later_measurement(tmp_path, monkeypatch):
    def helper(action, plan):
        if action == 'restore':
            raise RuntimeError('restore failed')
    phase = AsyncMock()
    monkeypatch.setattr(cpu, 'phase', phase)
    with pytest.raises(RuntimeError, match='restore failed'):
        cpu.compare('http://local', tmp_path, Mock(_helper=helper), {})
    assert [call.args[2] for call in phase.call_args_list] == ['prime', 'baseline', 'boosted']


def test_valid_phase_uses_separate_cache_namespace(tmp_path, monkeypatch):
    result = {'summary': {'valid': True}, 'warmups': [{'cached_tokens': 0}],
              'requests': [{'cached_tokens': 0}]}
    fixed = AsyncMock(return_value=result)
    monkeypatch.setattr(cpu, 'fixed', fixed)
    assert asyncio.run(cpu.phase('http://local', tmp_path, 'boosted')) == result
    assert fixed.call_args.kwargs['cache_salt'] == 'aligned-cpu-boosted'


def test_helper_preflight_and_snapshot_precede_any_frequency_change(tmp_path, monkeypatch):
    import stat
    (tmp_path/'cpu-clock').mkdir()
    copied = tmp_path/'cpu-clock/cpu_clock.py'
    copied.write_text('# audited helper copy')
    copied.chmod(0o600)
    driver = Mock(IMAGE='old')
    driver._prepare.return_value = {'helper_argv': {name: ['old', name]
                                  for name in ('snapshot', 'apply', 'restore')},
                                  'helper_copy': str(copied)}
    monkeypatch.setattr(cpu, 'load_driver', lambda: driver)
    returned, helper = cpu.prepare_driver(tmp_path, tmp_path/'source.json')
    assert returned is driver
    assert stat.S_IMODE(copied.stat().st_mode) == 0o640
    assert copied.read_text() == '# audited helper copy'
    driver._preflight.assert_called_once_with(helper)
    driver._helper.assert_called_once_with('snapshot', helper)


def test_audited_driver_import_has_no_host_side_effects(tmp_path, monkeypatch):
    driver = cpu.load_driver()
    assert driver.HELPER_SHA256 == '68889ffbd9996c53b9423ef748be4680eae8f02c2b9300c627c0430cc95c5e55'
    monkeypatch.setattr(cpu, 'ROOT', tmp_path)
    source = tmp_path/'runs/round3-20261107/cpu-clock-experiment/run.py'
    source.parent.mkdir(parents=True)
    source.write_text('raise AssertionError("must not be imported")')
    with pytest.raises(RuntimeError, match='hash mismatch'):
        cpu.load_driver()


def test_cpu_cli_reuses_guarded_server_and_service_restoration(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import json
    order = []
    @contextmanager
    def pause(out):
        order.append('pause')
        yield
        order.append('restore-services')
    @contextmanager
    def server(launch, config, directory, active):
        order.append('server-ready')
        yield Mock(url='http://local')
        order.append('server-release')
    source = tmp_path/'source.json'
    source.write_text(json.dumps({'limits': {}}))
    monkeypatch.setattr(cpu, 'pause_chat', pause)
    monkeypatch.setattr(cpu, 'managed_server', server)
    monkeypatch.setattr(cpu, 'prepare_driver', lambda *args: (Mock(), {}))
    monkeypatch.setattr(cpu, 'plan', lambda *args: {})
    monkeypatch.setattr(cpu, 'verify_loader', lambda *args: order.append('verified'))
    monkeypatch.setattr(cpu, 'compare', lambda *args: order.append('measure'))
    monkeypatch.setattr(cpu.signal, 'signal', lambda *args: None)
    assert cpu.main(['--out', str(tmp_path/'trial'), '--variant', 'r8b-mtp3',
                     '--source', str(source)]) == 0
    assert order == ['pause', 'server-ready', 'verified', 'measure', 'server-release', 'restore-services']

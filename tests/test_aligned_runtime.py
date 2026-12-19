import json
from unittest.mock import Mock

import pytest

from thorbench import aligned_runtime as runtime


def test_cleanup_requires_campaign_image_and_exact_model(monkeypatch):
    plan = {'name': 'thor-aligned-one', 'image_id': 'sha256:abc', 'model': '/model', 'model_flag': '--model'}
    record = {'Id': 'container-id', 'Name': '/thor-aligned-one', 'Image': 'sha256:abc',
              'Config': {'Labels': {'thorbench.campaign': runtime.CAMPAIGN}, 'Cmd': ['--model', '/model']}}
    command = Mock(return_value=json.dumps([record]))
    monkeypatch.setattr(runtime, 'command', command)
    assert runtime.cleanup_one(plan)
    assert command.call_args.args[0] == ['docker', 'stop', '--time', '30', 'container-id']
    for changed in ({'Image': 'other'}, {'Name': '/other'},
                    {'Config': {'Labels': {}, 'Cmd': ['--model', '/model']}},
                    {'Config': {'Labels': {'thorbench.campaign': runtime.CAMPAIGN}, 'Cmd': ['--model', '/other']}}):
        command.reset_mock()
        command.return_value = json.dumps([{**record, **changed}])
        with pytest.raises(RuntimeError, match='identity'):
            runtime.cleanup_one(plan)
        assert command.call_count == 1


def test_missing_container_is_idempotent_but_docker_failure_is_not(monkeypatch):
    import subprocess
    plan = {'name': 'thor-aligned-one'}
    missing = subprocess.CalledProcessError(1, ['docker'], stderr='Error: No such object: thor-aligned-one')
    monkeypatch.setattr(runtime, 'command', Mock(side_effect=missing))
    assert runtime.cleanup_one(plan) is False
    monkeypatch.setattr(runtime, 'command', Mock(side_effect=subprocess.CalledProcessError(1, ['docker'], stderr='daemon unavailable')))
    with pytest.raises(subprocess.CalledProcessError):
        runtime.cleanup_one(plan)


def test_plan_rejects_unowned_name_before_container_inspection(monkeypatch):
    command = Mock()
    monkeypatch.setattr(runtime, 'command', command)
    with pytest.raises(ValueError):
        runtime.cleanup_one({'name': 'unrelated'})
    command.assert_not_called()


def test_cleanup_continues_after_process_close_failure(tmp_path, monkeypatch):
    server = Mock(memory_abort=False)
    server.close.side_effect = RuntimeError('cannot close')
    cleanup, recover = Mock(), Mock(return_value={'ok': True})
    monkeypatch.setattr(runtime, 'cleanup_one', cleanup)
    monkeypatch.setattr(runtime, 'recover', recover)
    with pytest.raises(RuntimeError, match='cannot close'):
        runtime.finish({}, {}, tmp_path, server, True, 0, None)
    cleanup.assert_called_once()
    recover.assert_called_once()
    assert not json.loads((tmp_path/'completion.json').read_text())['shutdown_complete']


@pytest.mark.parametrize('failure', [None, 'startup', 'request'])
def test_managed_server_records_release_and_host_after_even_on_failure(tmp_path, monkeypatch, failure):
    from contextlib import nullcontext
    server = Mock(memory_abort=False)
    server.__enter__ = Mock(side_effect=RuntimeError('startup') if failure == 'startup' else None)
    monkeypatch.setattr(runtime.runtime, 'Server', Mock(return_value=server))
    monkeypatch.setattr(runtime.runtime, 'MemoryPolicy', nullcontext)
    monkeypatch.setattr(runtime.runtime, 'snapshot', lambda: {'gpu_power_control': 'auto', 'min_free_kbytes': 100})
    monkeypatch.setattr(runtime.runner, 'settle_memory', lambda config: None)
    monkeypatch.setattr(runtime.runner, 'reusable_memory', lambda config: 100)
    monkeypatch.setattr(runtime, 'prepare_comfy', lambda: None)
    cleanup = Mock()
    monkeypatch.setattr(runtime, 'cleanup_one', cleanup)
    monkeypatch.setattr(runtime, 'recover', lambda config, before: {'ok': True})
    def run():
        with runtime.managed_server({'argv': [], 'port': 18090}, {}, tmp_path/'run', tmp_path/'active.json'):
            if failure == 'request':
                raise RuntimeError('request')
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            run()
    else:
        run()
    assert (tmp_path/'run/host-after.json').exists()
    complete = json.loads((tmp_path/'run/completion.json').read_text())
    assert complete['shutdown_complete']
    assert complete['ready'] == (failure != 'startup')
    cleanup.assert_called_once()


def test_recovery_refuses_to_remove_unrelated_managed_container(monkeypatch):
    monkeypatch.setattr(runtime.runtime, 'managed_containers', lambda: ['another-experiment'])
    settle = Mock()
    monkeypatch.setattr(runtime.runner, 'settle_memory', settle)
    with pytest.raises(RuntimeError, match='container'):
        runtime.recover({'limits': {'release_tolerance_gib': 3, 'release_timeout_s': 10}}, 100)
    settle.assert_not_called()


def test_recovery_requires_memory_released_and_driver_plateau(monkeypatch):
    monkeypatch.setattr(runtime.runtime, 'managed_containers', lambda: [])
    monkeypatch.setattr(runtime.runner, 'settle_memory', lambda config: None)
    monkeypatch.setattr(runtime.runner, 'reusable_memory', lambda config: 100)
    monkeypatch.setattr(runtime.runner, 'driver_held_bytes', lambda: 1)
    monkeypatch.setattr(runtime.runtime, 'settled', lambda *args: True)
    result = runtime.recover({'limits': {'release_tolerance_gib': 0, 'release_timeout_s': 10}}, 100)
    assert result['available_bytes'] == 100 and result['forced_container_removal'] == []


def test_lowercase_docker_missing_object_is_idempotent(monkeypatch):
    import subprocess
    error = subprocess.CalledProcessError(1, ['docker'], stderr='error: no such object: thor-aligned-one\n')
    monkeypatch.setattr(runtime, 'command', Mock(side_effect=error))
    assert runtime.cleanup_one({'name':'thor-aligned-one'}) is False

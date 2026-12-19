from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import httpx
import pytest

from thorbench.validation import backend as b
from thorbench.validation.records import atomic_json
from thorbench.validation.traces import builtin_trace
from thorbench.validation.workloads import Options


def test_launch_changes_cache_flag_without_modifying_source(monkeypatch):
    source = {'argv': ['engine'], 'name': 'safe'}
    monkeypatch.setattr(b, 'launch', lambda *_: source)
    result = b.launch_group({'id': 'test', 'recipe': 'm3-b8192-nocache'})
    assert result['argv'][-1] == '--no-enable-prefix-caching'
    assert source['argv'] == ['engine']


def test_preflight_hashes_inputs_without_starting_model(tmp_path, monkeypatch):
    model = tmp_path/'model'
    model.mkdir()
    atomic_json(model/'config.json', {'language_model_only': True})
    atomic_json(model/'model.safetensors.index.json', {})
    assets = tmp_path/'assets'
    assets.mkdir()
    (assets/'draft_vocab_code_47149.npy').write_bytes(b'fixture')
    life = tmp_path/'lifecycle.json'
    atomic_json(life, {'limits': {}})
    monkeypatch.setattr(b, 'MODEL', model)
    monkeypatch.setattr(b, 'PREP', tmp_path)
    monkeypatch.setattr(b, 'LIFECYCLE', life)
    monkeypatch.setattr(b, 'overlay_mounts', lambda: {})
    monkeypatch.setattr(b, 'launch_group', lambda _: {'image_id': 'pinned', 'model_revision': 'revision', 'argv': ['engine']})
    backend = b.ThorBackend(builtin_trace())
    result = backend.preflight()
    assert result['mode'] == 'thor' and result['sha256'][str(model/'config.json')]
    atomic_json(model/'config.json', {'language_model_only': False})
    with pytest.raises(RuntimeError, match='language-only'):
        backend.preflight()
    (model/'model.safetensors.index.json').unlink()
    with pytest.raises(RuntimeError, match='missing'):
        backend.preflight()


def test_profile_lock_prevents_concurrent_runner_and_competing_units(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(b, 'active', lambda _: False)
    backend = b.ThorBackend(builtin_trace())
    with backend.lock():
        with pytest.raises(RuntimeError, match='owns'):
            with backend.lock():
                pytest.fail('acquired competing lock')
    monkeypatch.setattr(b, 'active', lambda _: True)
    with pytest.raises(RuntimeError, match='unit'):
        with backend.lock():
            pytest.fail('active competing benchmark was ignored')


@pytest.mark.parametrize('code,expected', [(3, False), (4, False), (1, None)])
def test_systemctl_errors_are_not_all_treated_as_inactive(monkeypatch, code, expected):
    def command(*_):
        raise subprocess.CalledProcessError(code, ['systemctl'])
    monkeypatch.setattr(b, 'command', command)
    if expected is None:
        with pytest.raises(subprocess.CalledProcessError):
            b.active('unit')
    else:
        assert b.active('unit') is expected


def test_service_restoration_refuses_unverified_model_cleanup(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(b, 'active', lambda _: True)
    monkeypatch.setattr(b, 'prepare_comfy', lambda: None)
    monkeypatch.setattr(b, 'command', lambda args, **kw: calls.append(args))
    @contextmanager
    def pause(_):
        yield
    monkeypatch.setattr(b, 'pause_chat', pause)
    monkeypatch.setattr(b, 'check_restoration', lambda _: (_ for _ in ()).throw(RuntimeError('unclean')))
    monkeypatch.setattr(b, 'verify_restoration', lambda _: calls.append(['verified']))
    with pytest.raises(RuntimeError, match='unclean'):
        with b.paused_services(tmp_path):
            pass
    assert not any('start' in c for c in calls)
    monkeypatch.setattr(b, 'check_restoration', lambda _: None)
    with pytest.raises(ValueError):
        with b.paused_services(tmp_path):
            raise ValueError('measurement failed')
    assert ['systemctl', '--user', 'start', 'thor-comfyui-local.service'] in calls
    assert ['verified'] in calls


def test_resume_checks_previous_cleanup_and_readiness(tmp_path, monkeypatch):
    session = tmp_path/'invocations/0001'
    session.mkdir(parents=True)
    checked = []
    monkeypatch.setattr(b, 'check_restoration', lambda p: checked.append(p))
    backend = b.ThorBackend(builtin_trace())
    with pytest.raises(RuntimeError, match='restoration'):
        backend.validate_previous(tmp_path, {'invocations': ['0001']})
    atomic_json(session/'restoration.json', {'verified': True})
    backend.validate_previous(tmp_path, {'invocations': ['0001']})
    assert checked == [session, session]


@pytest.mark.parametrize('reply,passed', [('4', True), ('', False)])
def test_restoration_requires_actual_chat_reply(tmp_path, monkeypatch, reply, passed):
    atomic_json(tmp_path/'services-before.json', {'active': ['thor-qwen.service', 'thor-qwen-chat.service']})
    atomic_json(tmp_path/'comfy-before.json', {'active': True})
    class Client:
        def __init__(self, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def get(self, url):
            return httpx.Response(200)
        def post(self, url, **kw):
            return httpx.Response(200, request=httpx.Request('POST', url),
                                  json={'choices': [{'message': {'content': reply}}]})
    monkeypatch.setattr(b.httpx, 'Client', Client)
    if passed:
        b.verify_restoration(tmp_path)
    else:
        with pytest.raises(RuntimeError, match='readiness'):
            b.verify_restoration(tmp_path)
    result = json.loads((tmp_path/'restoration.json').read_text())
    assert result['verified'] is passed and set(result['http']) == {'qwen', 'chat', 'comfy'}


@pytest.mark.parametrize('memory_abort', [False, True])
def test_attempt_reuses_owned_lifecycle(tmp_path, monkeypatch, memory_abort):
    events = []
    spec = {'name': 'thor-aligned-explore-v82-test'}
    monkeypatch.setattr(b, 'launch_group', lambda _: spec)
    life = tmp_path/'lifecycle.json'
    atomic_json(life, {})
    monkeypatch.setattr(b, 'LIFECYCLE', life)
    @contextmanager
    def managed(plan, config, directory, active):
        events.append('enter')
        directory.mkdir()
        try:
            yield SimpleNamespace(url='http://test')
        finally:
            events.append('cleanup')
            atomic_json(directory/'completion.json', {'shutdown_complete': True,
                         'memory_abort': memory_abort, 'failure': None})
    monkeypatch.setattr(b, 'managed_server', managed)
    monkeypatch.setattr(b, 'verify_loader', lambda *_: events.append('verify'))
    async def measure(*_):
        return [{'id': 'test', 'valid': True}]
    monkeypatch.setattr(b, 'measure_group', measure)
    backend = b.ThorBackend(builtin_trace())
    if memory_abort:
        with pytest.raises(RuntimeError, match='memory guard'):
            backend.attempt({'id': 'test'}, tmp_path, Options())
        return
    result = backend.attempt({'id': 'test'}, tmp_path, Options())
    assert events == ['enter', 'verify', 'cleanup']
    assert result['directory'].endswith('explore-v82-test')

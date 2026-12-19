import json
from pathlib import Path

import pytest

from thorbench import portable_entry as p


def settings():
    return {'argv': ['--model', '/unused', '--host', '0.0.0.0', '--port', '8000',
                     '--max-num-batched-tokens', '8192'], 'env': {'HF_HUB_OFFLINE': '1'}}


def test_runtime_uses_volume_and_profile_without_mutating_settings(tmp_path):
    original = settings()
    args, env = p.runtime_configuration(original, tmp_path/'model', tmp_path, {'THOR_PROFILE': 'responsive'})
    assert args[args.index('--model')+1] == str(tmp_path/'model')
    assert args[args.index('--max-num-batched-tokens')+1] == '4096'
    assert env['FLASHINFER_WORKSPACE_BASE'] == str(tmp_path/'cache/flashinfer')
    assert env['HF_HUB_OFFLINE'] == '1'
    assert original == settings()


def test_run_prepares_then_serves_while_lock_is_held(tmp_path, monkeypatch):
    marks = []
    monkeypatch.setattr(p.guard, 'available', lambda: p.guard.MIN_AVAILABLE+1)
    monkeypatch.setattr(p.bootstrap, 'prepare_model', lambda *a: marks.append('prepare') or tmp_path/'model')
    def serve(*args):
        with pytest.raises(RuntimeError):
            with p.bootstrap.model_lock(tmp_path): pass
        marks.append('serve')
        return 0
    monkeypatch.setattr(p.guard, 'supervise', serve)
    assert p.run(tmp_path, {}, settings(), {}, False) == 0
    assert marks == ['prepare', 'serve']
    with p.bootstrap.model_lock(tmp_path): pass


def test_prepare_only_never_starts_gpu_and_invalid_profile_never_downloads(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(p.bootstrap, 'prepare_model', lambda *a: calls.append('prepare') or tmp_path/'model')
    monkeypatch.setattr(p.guard, 'supervise', lambda *_: pytest.fail('unexpected GPU load'))
    assert p.run(tmp_path, {}, settings(), {}, True) == 0
    assert calls == ['prepare']
    with pytest.raises(ValueError): p.run(tmp_path, {}, settings(), {'THOR_PROFILE':'bad'}, True)
    assert calls == ['prepare']


def test_low_memory_stops_before_download(tmp_path, monkeypatch):
    monkeypatch.setattr(p.guard, 'available', lambda: 0)
    monkeypatch.setattr(p.bootstrap, 'prepare_model', lambda *_: pytest.fail('unexpected download'))
    with pytest.raises(RuntimeError, match='memory'): p.run(tmp_path, {}, settings(), {}, False)


@pytest.mark.parametrize('outcome,code', [('ok', 0), ('interrupt', 130), ('error', 1)])
def test_main_returns_explicit_status_and_restores_handlers(tmp_path, monkeypatch, outcome, code):
    (tmp_path/'model-lock.json').write_text('{}')
    (tmp_path/'defaults.json').write_text('{}')
    monkeypatch.setattr(p, 'SETTINGS_ROOT', tmp_path)
    def run(*_):
        if outcome == 'interrupt': raise KeyboardInterrupt()
        if outcome == 'error': raise RuntimeError('fixture failure')
        return 0
    monkeypatch.setattr(p, 'run', run)
    assert p.main(['--prepare-only']) == code

import hashlib
import json
from pathlib import Path

import pytest

from thorbench import public_bootstrap as public


def digest(data):
    return hashlib.sha256(data).hexdigest()


def asset(data=b'patch'):
    return {'target': 'packages/vllm/example.py', 'sha256': digest(data),
            'url': 'https://raw.githubusercontent.com/owner/repo/'+'a'*40+'/file.py'}


def test_download_verified_then_cache_reused(tmp_path):
    calls = []
    def fetch(url):
        calls.append(url)
        return b'patch'
    row = asset()
    public.install([row], tmp_path/'cache', tmp_path/'root', fetch)
    assert (tmp_path/'root/packages/vllm/example.py').read_bytes() == b'patch'
    public.install([row], tmp_path/'cache', tmp_path/'root', fetch)
    assert len(calls) == 1


def test_bad_download_never_applied(tmp_path):
    with pytest.raises(ValueError, match='SHA256'):
        public.install([asset()], tmp_path/'cache', tmp_path/'root', lambda _: b'bad')
    assert not (tmp_path/'root/packages/vllm/example.py').exists()


@pytest.mark.parametrize('target', ['../escape', '/etc/x', 'packages/../escape', 'unknown/x'])
def test_target_escape_rejected(tmp_path, target):
    with pytest.raises(ValueError):
        public.install([{**asset(), 'target': target}], tmp_path/'cache', tmp_path/'root')


def test_corrupt_cache_repaired(tmp_path):
    row = asset()
    cache = tmp_path/'cache'
    cache.mkdir()
    (cache/row['sha256']).write_bytes(b'bad')
    public.install([row], cache, tmp_path/'root', lambda _: b'patch')
    assert (cache/row['sha256']).read_bytes() == b'patch'


def test_all_downloads_verified_before_any_install(tmp_path):
    second = {**asset(b'other'), 'target': 'packages/vllm/second.py'}
    with pytest.raises(ValueError):
        public.install([asset(), second], tmp_path/'cache', tmp_path/'root', lambda _: b'patch')
    assert not (tmp_path/'root/packages/vllm/example.py').exists()


def test_qsa_patch_exact_source_and_idempotent(tmp_path):
    path = tmp_path/'qsa.py'
    path.write_bytes(b'before\n')
    spec = {'before_sha256': digest(b'before\n'), 'sha256': digest(b'after\n'),
            'old': 'before', 'new': 'after'}
    public.patch_qsa(path, spec)
    public.patch_qsa(path, spec)
    assert path.read_bytes() == b'after\n'
    path.write_bytes(b'unexpected')
    with pytest.raises(ValueError, match='base'):
        public.patch_qsa(path, spec)


def test_qsa_result_checked_before_write(tmp_path):
    path = tmp_path/'qsa.py'
    path.write_bytes(b'before')
    with pytest.raises(ValueError):
        public.patch_qsa(path, {'before_sha256': digest(b'before'), 'sha256': digest(b'bad'),
                               'old': 'before', 'new': 'after'})
    assert path.read_bytes() == b'before'


@pytest.mark.parametrize('url', ['http://raw.githubusercontent.com/x', 'https://example.com/x',
                                'https://raw.githubusercontent.com/o/r/main/f.py'])
def test_only_fixed_public_sources_allowed(tmp_path, url):
    with pytest.raises(ValueError):
        public.install([{**asset(), 'url': url}], tmp_path/'cache', tmp_path/'root')


def test_network_failure_keeps_no_final_cache(tmp_path):
    def broken(_):
        raise OSError('network')
    with pytest.raises(OSError):
        public.install([asset()], tmp_path/'cache', tmp_path/'root', broken)
    assert not (tmp_path/'cache'/asset()['sha256']).exists()


@pytest.mark.parametrize('patch_only,prepare_only', [(True, False), (False, False), (False, True)])
def test_launch_installs_records_and_executes(tmp_path, monkeypatch, patch_only, prepare_only):
    real_path = Path
    def mapped(value):
        text = str(value)
        return tmp_path/text.lstrip('/') if text.startswith(('/opt/', '/usr/', '/data')) else real_path(value)
    monkeypatch.setattr(public, 'Path', mapped)
    qsa = mapped('/usr/local/lib/python3.12/dist-packages/vllm/qsa.py')
    qsa.parent.mkdir(parents=True)
    qsa.write_bytes(b'before')
    cache = tmp_path/'data/public-patches'
    cache.mkdir(parents=True)
    (cache/asset()['sha256']).write_bytes(b'patch')
    payload = {'assets': [asset()], 'image': 'upstream@sha256:fixed', 'embedded': {'__init__.py': ''},
               'qsa': {'path': 'vllm/qsa.py', 'before_sha256': digest(b'before'),
                       'sha256': digest(b'after'), 'old': 'before', 'new': 'after'}}
    monkeypatch.setenv('THOR_PATCH_ONLY', '1' if patch_only else '0')
    monkeypatch.setenv('THOR_PREPARE_ONLY', '1' if prepare_only else '0')
    calls = []
    monkeypatch.setattr(public.os, 'execve', lambda *args: calls.append(args))
    public.launch(payload)
    record = json.loads((tmp_path/'data/public-patch-receipt.json').read_text())
    assert record['qsa_sha256'] == digest(b'after')
    assert (tmp_path/'usr/local/lib/python3.12/dist-packages/vllm/example.py').read_bytes() == b'patch'
    assert bool(calls) != patch_only
    if calls:
        assert ('--prepare-only' in calls[0][1]) == prepare_only
        assert calls[0][2]['PYTHONPATH'] == '/opt/thor'


def test_public_fetch_uses_timeout(monkeypatch):
    from io import BytesIO
    calls = []
    def opener(url, timeout):
        calls.append((url, timeout))
        return BytesIO(b'public')
    monkeypatch.setattr(public.urllib.request, 'urlopen', opener)
    assert public.fetch_public('https://example.test') == b'public'
    assert calls[0][1] == 90


def test_contained_symlink_escape_rejected(tmp_path):
    (tmp_path/'link').symlink_to('/tmp')
    with pytest.raises(ValueError):
        public.contained(tmp_path, 'link/file')


def test_qsa_replacement_count_checked(tmp_path):
    path = tmp_path/'qsa.py'
    path.write_bytes(b'xx')
    with pytest.raises(ValueError, match='exactly one'):
        public.patch_qsa(path, {'before_sha256': digest(b'xx'), 'sha256': digest(b'yy'), 'old': 'x', 'new': 'y'})


def test_multiple_backport_edits_verified(tmp_path):
    path = tmp_path/'loader.py'
    path.write_bytes(b'one\ntwo\n')
    public.patch_qsa(path, {'before_sha256':digest(b'one\ntwo\n'), 'sha256':digest(b'1\n2\n'),
                           'edits':[{'old':'one','new':'1'},{'old':'two','new':'2'}]})
    assert path.read_bytes() == b'1\n2\n'

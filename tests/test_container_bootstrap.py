import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from thorbench import container_bootstrap as b


def fixture_model():
    files = {'config.json': json.dumps({'architectures': ['Qwen'], 'language_model_only': False}).encode(),
             'model.safetensors.index.json': json.dumps({'metadata': {'total_size': 7},
                 'weight_map': {'model.weight': 'tensors/one.safetensors'}}).encode(),
             'tokenizer.json': b'{}', 'tensors/one.safetensors': b'weights'}
    manifest = {'repo': 'owner/model', 'revision': 'a'*40, 'files': [
        {'path': name, 'size': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
        for name, content in files.items()]}
    return files, manifest


def downloader(files, calls):
    def fetch(**kwargs):
        calls.append(kwargs)
        p = Path(kwargs['local_dir'])/kwargs['filename']
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(files[kwargs['filename']])
        return str(p)
    return fetch


def test_first_start_prepares_relative_links_without_changing_weights(tmp_path):
    files, manifest = fixture_model()
    calls = []
    model = b.prepare_model(tmp_path, manifest, fetch=downloader(files, calls), reserve=0)
    assert len(calls) == 4 and all(c['revision'] == 'a'*40 for c in calls)
    assert json.loads((model/'config.json').read_text())['language_model_only'] is True
    assert json.loads((model/'model.safetensors.index.json').read_text())['weight_map'] == {'model.weight': 'one.safetensors'}
    assert (model/'one.safetensors').read_bytes() == b'weights'
    assert not Path((model/'one.safetensors').readlink()).is_absolute()
    source = model.parent/'source'
    assert json.loads((source/'config.json').read_text())['language_model_only'] is False
    renamed = tmp_path.with_name(tmp_path.name+'-moved')
    tmp_path.rename(renamed)
    assert (renamed/model.relative_to(tmp_path)/'one.safetensors').read_bytes() == b'weights'


def test_restart_uses_verified_files_without_network(tmp_path, monkeypatch):
    files, manifest = fixture_model()
    model = b.prepare_model(tmp_path, manifest, fetch=downloader(files, []), reserve=0)
    def forbidden(**_):
        raise AssertionError('restart should not download')
    monkeypatch.setattr(b, 'file_digest', lambda _: (_ for _ in ()).throw(AssertionError('weights rehashed')))
    assert b.prepare_model(tmp_path, manifest, fetch=forbidden, reserve=0) == model


def test_modified_weight_is_repaired_and_reverified(tmp_path):
    files, manifest = fixture_model()
    calls = []
    model = b.prepare_model(tmp_path, manifest, fetch=downloader(files, calls), reserve=0)
    (model.parent/'source/tensors/one.safetensors').write_bytes(b'changed')
    assert b.prepare_model(tmp_path, manifest, fetch=downloader(files, calls), reserve=0) == model
    assert len(calls) == 5 and calls[-1]['force_download'] is True
    assert (model/'one.safetensors').read_bytes() == b'weights'


def test_download_interrupt_can_resume_and_never_marks_prepared(tmp_path):
    files, manifest = fixture_model()
    calls = []
    fetch = downloader(files, calls)
    def interrupted(**kwargs):
        if kwargs['filename'] == 'tokenizer.json':
            raise KeyboardInterrupt()
        return fetch(**kwargs)
    with pytest.raises(KeyboardInterrupt):
        b.prepare_model(tmp_path, manifest, fetch=interrupted, reserve=0)
    assert not list(tmp_path.glob('models/*/text'))
    model = b.prepare_model(tmp_path, manifest, fetch=downloader(files, calls), reserve=0)
    assert model.is_dir() and len(calls) == 4


@pytest.mark.parametrize('change', ['path', 'duplicate', 'sha', 'revision', 'size', 'required'])
def test_rejects_invalid_manifest_before_writing(tmp_path, change):
    _, original = fixture_model()
    manifest = json.loads(json.dumps(original))
    if change == 'path': manifest['files'][0]['path'] = '../escape'
    if change == 'duplicate': manifest['files'].append(manifest['files'][0])
    if change == 'sha': manifest['files'][0]['sha256'] = 'invalid'
    if change == 'revision': manifest['revision'] = 'main'
    if change == 'size': manifest['files'][0]['size'] = -1
    if change == 'required': manifest['files'] = manifest['files'][1:]
    with pytest.raises(ValueError): b.prepare_model(tmp_path, manifest, reserve=0)
    assert not list(tmp_path.iterdir())


def test_disk_preflight_refuses_before_download(tmp_path, monkeypatch):
    files, manifest = fixture_model()
    calls = []
    monkeypatch.setattr(b.shutil, 'disk_usage', lambda _: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match='disk'):
        b.prepare_model(tmp_path, manifest, fetch=downloader(files, calls))
    assert calls == []


def test_bad_download_hash_is_not_marked_verified(tmp_path):
    files, manifest = fixture_model()
    bad = {**files, 'config.json': b'bad'}
    with pytest.raises(RuntimeError, match='verification'):
        b.prepare_model(tmp_path, manifest, fetch=downloader(bad, []), reserve=0)
    assert not list(tmp_path.glob('models/*/text'))


def test_symlink_escape_and_modified_prepared_config_are_rejected(tmp_path):
    files, manifest = fixture_model()
    outside = tmp_path/'outside'; outside.mkdir()
    root = tmp_path/'volume'; root.mkdir()
    (root/'models').symlink_to(outside)
    with pytest.raises(ValueError, match='path'):
        b.prepare_model(root, manifest, reserve=0)
    (root/'models').unlink()
    model = b.prepare_model(root, manifest, fetch=downloader(files, []), reserve=0)
    (model/'config.json').write_text('{}')
    with pytest.raises(RuntimeError, match='prepared'):
        b.prepare_model(root, manifest, reserve=0)


def test_volume_lock_prevents_concurrent_start_and_releases(tmp_path):
    with b.model_lock(tmp_path):
        with pytest.raises(RuntimeError, match='already'):
            with b.model_lock(tmp_path): pass
    with b.model_lock(tmp_path): pass


def test_unknown_index_file_is_rejected(tmp_path):
    files, manifest = fixture_model()
    invalid = json.dumps({'weight_map': {'x': '../escape'}}).encode()
    files = {**files, 'model.safetensors.index.json': invalid}
    manifest = {**manifest, 'files': [{**r, 'size': len(invalid), 'sha256': hashlib.sha256(invalid).hexdigest()}
                if r['path'] == 'model.safetensors.index.json' else r for r in manifest['files']]}
    with pytest.raises(ValueError, match='index'):
        b.prepare_model(tmp_path, manifest, fetch=downloader(files, []), reserve=0)


def test_resume_accounts_for_partial_bytes_and_records_network_failure(tmp_path,monkeypatch):
    files,manifest=fixture_model()
    source=tmp_path/'models'/manifest['revision']/'source';source.mkdir(parents=True)
    for name,content in files.items():
        if not name.endswith('.safetensors'):(source/name).write_bytes(content)
    partial=source/'.cache/huggingface/download/tensors/one.safetensors.fixture.incomplete'
    partial.parent.mkdir(parents=True);partial.write_bytes(b'wei')
    monkeypatch.setattr(b.shutil,'disk_usage',lambda _:SimpleNamespace(free=4))
    assert b.partial_bytes(source,'tensors/one.safetensors')==3
    def failed(**_):raise ConnectionError('fixture')
    with pytest.raises(RuntimeError,match='rerun to resume'):
        b.prepare_model(tmp_path,manifest,fetch=failed,reserve=0)
    calls=[]
    assert b.prepare_model(tmp_path,manifest,fetch=downloader(files,calls),reserve=0).is_dir()
    assert len(calls)==1 and calls[0]['force_download'] is False

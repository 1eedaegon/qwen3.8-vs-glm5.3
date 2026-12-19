import hashlib
import json
from pathlib import Path

import pytest

from thorbench import portable_image as p
from test_container_bootstrap import fixture_model


def test_locked_model_uses_existing_expected_hashes_and_hashes_metadata(tmp_path):
    files, manifest = fixture_model()
    for name, content in files.items():
        target = tmp_path/name; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(content)
    source = {**manifest, 'files': [{**row, 'sha256': None} if row['path']=='config.json' else row for row in manifest['files']]}
    assert p.locked_model(source, tmp_path)['files'] == manifest['files']
    (tmp_path/'tensors/one.safetensors').unlink()
    with pytest.raises(ValueError): p.locked_model(source, tmp_path)


def parent_receipt(tmp_path):
    context = tmp_path/'parent';context.mkdir()
    defaults = {'argv':['--model','old','--host','127.0.0.1','--port','18090','--max-num-batched-tokens','8192'],'env':{}}
    (context/'defaults.json').write_text(json.dumps(defaults))
    entry = Path(p.__file__).with_name('packaged_entry.py')
    return {'image':'parent:fixed','image_id':'sha256:parent','context':str(context),'files':{
        'defaults.json':hashlib.sha256((context/'defaults.json').read_bytes()).hexdigest(),
        'entry.py':hashlib.sha256(entry.read_bytes()).hexdigest()}}


def test_context_is_self_contained_without_weights_or_host_paths(tmp_path):
    receipt = parent_receipt(tmp_path)
    _, manifest = fixture_model()
    out = tmp_path/'out'
    p.prepare_context(out,receipt,manifest,'MIT license fixture')
    dockerfile = (out/'Dockerfile').read_text()
    assert 'portable.portable_entry' in dockerfile and 'COPY portable/' in dockerfile
    settings = json.loads((out/'portable/defaults.json').read_text())
    assert settings['argv'][settings['argv'].index('--host')+1]=='0.0.0.0'
    assert settings['argv'][settings['argv'].index('--port')+1]=='8000'
    assert (out/'portable/container_bootstrap.py').exists()
    assert not list(out.rglob('*.safetensors'))
    assert (out/'licenses/NemoClaw-Thor-LICENSE').read_text()=='MIT license fixture'
    with pytest.raises(FileExistsError):p.prepare_context(out,receipt,manifest,'license')


def test_context_rejects_changed_parent_defaults(tmp_path):
    receipt = parent_receipt(tmp_path)
    (Path(receipt['context'])/'defaults.json').write_text('{}')
    with pytest.raises(ValueError,match='parent'):
        p.prepare_context(tmp_path/'out',receipt,fixture_model()[1],'license')


def test_build_verifies_parent_and_writes_receipt(tmp_path,monkeypatch):
    receipt = parent_receipt(tmp_path)
    calls=[]
    monkeypatch.setattr(p,'inspect_image',lambda image: 'sha256:parent' if image=='parent:fixed' else 'sha256:new')
    monkeypatch.setattr(p.subprocess,'run',lambda *args,**kwargs:calls.append(args))
    result=p.build(tmp_path/'build',receipt,fixture_model()[1],'license')
    assert result['image_id']=='sha256:new' and calls
    assert json.loads((tmp_path/'build/image.json').read_text())['files']['portable/model-lock.json']
    monkeypatch.setattr(p,'inspect_image',lambda _: 'changed')
    with pytest.raises(RuntimeError,match='parent'):p.build(tmp_path/'bad',receipt,fixture_model()[1],'license')


def test_inspect_and_build_cli_use_pinned_inputs(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(p.subprocess,'check_output',lambda *a,**k:'sha256:fixture\n')
    assert p.inspect_image('image')=='sha256:fixture'
    prep=tmp_path/'runs/thor-aligned-20261117/preparation';prep.mkdir(parents=True)
    (prep/'model-manifest.json').write_text('{}')
    (prep/'flat-manifest.json').write_text(json.dumps({'source':str(tmp_path/'source')}))
    (prep/'overlay-manifest.json').write_text(json.dumps({'nemoclaw_commit':'a'*40}))
    parent=tmp_path/'runs/thor-followup-20261121';parent.mkdir()
    (parent/'image.json').write_text('{}')
    monkeypatch.setattr(p,'ROOT',tmp_path)
    monkeypatch.setattr(p,'locked_model',lambda *a:fixture_model()[1])
    monkeypatch.setattr(p,'build',lambda *a:{'image_id':'sha256:fixture'})
    monkeypatch.setattr('sys.argv',['portable_image','--out',str(tmp_path/'out')])
    p.main()
    assert 'sha256:fixture' in capsys.readouterr().out

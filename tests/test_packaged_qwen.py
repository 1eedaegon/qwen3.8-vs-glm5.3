import json
from pathlib import Path

import pytest

from thorbench.packaged_qwen import embedded_plan, prepare_context


def test_embedded_plan_removes_overlay_dependencies_and_preserves_identity():
    source={'name':'thor-aligned-test','image_id':'base','model':'/models/qwen','argv':[
        'docker','run','--mount','type=bind,src=/patch,dst=/usr/local/lib/python3.12/dist-packages/vllm/a.py,readonly',
        '--mount','type=bind,src=/models,dst=/models,readonly','-v','/assets:/opt/qwen4exp:ro',
        '--entrypoint','python3','base','-m','vllm.entrypoints.openai.api_server','--model','/models/qwen']}
    result=embedded_plan(source,'candidate')
    assert result['image_id']=='candidate' and result['model']==source['model']
    assert '/patch' not in str(result['argv']) and '/assets' not in str(result['argv'])
    assert '/models/qwen' in result['argv'] and '/opt/thor/entry.py' in result['argv']
    assert source['image_id']=='base'


def test_prepare_context_copies_only_reviewed_overlays_and_assets(tmp_path,monkeypatch):
    from thorbench import packaged_qwen as p
    patch=tmp_path/'patch.py';patch.write_text('# patch\n')
    assets=tmp_path/'assets';assets.mkdir();(assets/'draft_vocab_code_47149.npy').write_bytes(b'fixture')
    monkeypatch.setattr(p,'PREP',tmp_path)
    monkeypatch.setattr(p,'overlay_mounts',lambda: {'/usr/local/lib/python3.12/dist-packages/vllm/a.py':str(patch)})
    monkeypatch.setattr(p,'base_launch',lambda: {'argv':['docker','run','-e','HF_HUB_OFFLINE=1','--entrypoint','python3',p.VLLM,'-m','vllm.entrypoints.openai.api_server']})
    out=tmp_path/'build';prepare_context(out)
    assert (out/'overlay/vllm/a.py').read_text()=='# patch\n'
    assert (out/'assets/draft_vocab_code_47149.npy').exists()
    assert 'COPY overlay/' in (out/'Dockerfile').read_text()
    assert json.loads((out/'defaults.json').read_text())['env']['HF_HUB_OFFLINE']=='1'
    with pytest.raises(FileExistsError): prepare_context(out)


def test_build_receipt_and_identity_check(tmp_path,monkeypatch):
    from thorbench import packaged_qwen as p
    out=tmp_path/'context'
    def prepare(path):
        path.mkdir();(path/'Dockerfile').write_text('FROM base\n')
    monkeypatch.setattr(p,'prepare_context',prepare)
    monkeypatch.setattr(p.subprocess,'run',lambda *a,**k:None)
    monkeypatch.setattr(p,'command',lambda *a,**k:'sha256:candidate\n')
    monkeypatch.setattr(p,'RECEIPT',tmp_path/'receipt.json')
    assert p.build(out)==p.image_id()=='sha256:candidate'
    monkeypatch.setattr(p,'command',lambda *a,**k:'different')
    with pytest.raises(RuntimeError):p.image_id()


def test_serve_uses_host_lifecycle_and_errors_on_exit(tmp_path,monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from thorbench import packaged_qwen as p
    marks=[]
    @contextmanager
    def scope(label):
        marks.append(label)
        try:yield
        finally:marks.append('exit-'+label)
    class Backend:
        def __init__(self,*_):pass
        def lock(self):return scope('lock')
        def paused(self,*_):return scope('pause')
    monkeypatch.setattr(p,'ThorBackend',Backend)
    monkeypatch.setattr(p,'ROOT',tmp_path);(tmp_path/'runs').mkdir()
    life=tmp_path/'life';life.write_text('{}');monkeypatch.setattr(p,'LIFECYCLE',life)
    monkeypatch.setattr(p,'image_id',lambda:'candidate')
    monkeypatch.setattr(p,'launch',lambda *args:{'name':'thor-aligned-test','argv':[]})
    monkeypatch.setattr(p,'embedded_plan',lambda source,image:source)
    @contextmanager
    def managed(*args):
        with scope('model'):
            yield SimpleNamespace(url='http://local',proc=SimpleNamespace(poll=lambda:1,returncode=1))
    monkeypatch.setattr(p,'managed_server',managed)
    with pytest.raises(RuntimeError,match='exited'):p.serve('balanced')
    assert marks==['lock','pause','model','exit-model','exit-pause','exit-lock']


def test_base_launch_uses_frozen_recipe(monkeypatch):
    from thorbench import packaged_qwen as p
    monkeypatch.setattr(p,'launch',lambda *args:args)
    assert p.base_launch()[1:]==(3,8192,.5)


@pytest.mark.parametrize('extra,expected',[([],['balanced']),(['responsive'],['responsive'])])
def test_sh_launcher_defaults_and_argument_forwarding(tmp_path,extra,expected):
    import os
    import subprocess
    import sys
    from thorbench.packaged_qwen import ROOT
    stub=tmp_path/'python-stub'
    stub.write_text('#!'+sys.executable+'\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    stub.chmod(0o700)
    result=subprocess.run(['sh',str(ROOT/'scripts/qwen-container.sh'),*extra],capture_output=True,text=True,
                          env={**os.environ,'THORBENCH_PYTHON':str(stub)},check=True)
    assert json.loads(result.stdout)==['-m','thorbench.packaged_qwen',*expected]

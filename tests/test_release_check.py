import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from thorbench import release_check as r


def test_wait_requires_followup_completion_and_verified_cleanup(tmp_path,monkeypatch):
    (tmp_path/'state.json').write_text(json.dumps({'status':'invalid'}))
    with pytest.raises(RuntimeError):r.wait_followup(tmp_path)
    (tmp_path/'state.json').write_text(json.dumps({'status':'complete','invocations':[]}))
    marks=[]
    monkeypatch.setattr(r.ThorBackend,'validate_previous',lambda *args:marks.append('checked'))
    r.wait_followup(tmp_path)
    assert marks==['checked']


def test_release_checks_keep_profiles_separate_and_restore(tmp_path,monkeypatch):
    marks=[]
    class Backend:
        def __init__(self,*args):pass
        @contextmanager
        def lock(self):yield
        @contextmanager
        def paused(self,out):
            try:yield
            finally:marks.append('restored')
    monkeypatch.setattr(r,'ThorBackend',Backend)
    monkeypatch.setattr(r,'image_id',lambda:'candidate')
    monkeypatch.setattr(r,'probe_profile',lambda name,out,image:{'profile':name,'valid':True})
    monkeypatch.setattr(r,'publish',lambda *args:None)
    result=r.run_checks(tmp_path/'checks')
    assert result['status']=='complete' and len(result['profiles'])==2
    assert marks==['restored']


def test_profile_uses_packaged_image_and_checks_cleanup(tmp_path,monkeypatch):
    monkeypatch.setattr(r,'launch',lambda *args:{'name':'thor-aligned-check','argv':[]})
    monkeypatch.setattr(r,'embedded_plan',lambda plan,image:{**plan,'image_id':image})
    life=tmp_path/'life.json';life.write_text('{}');monkeypatch.setattr(r,'LIFECYCLE',life)
    @contextmanager
    def managed(plan,config,directory,active):
        directory.mkdir()
        yield SimpleNamespace(url='http://test')
        (directory/'completion.json').write_text(json.dumps({'shutdown_complete':True,'memory_abort':False,'failure':None}))
    monkeypatch.setattr(r,'managed_server',managed)
    monkeypatch.setattr(r,'verify_loader',lambda *args:None)
    async def measure(*args):return {'valid':True,'chat':{'valid':True},'agent':{'valid':True}}
    monkeypatch.setattr(r,'measure',measure)
    assert r.probe_profile('balanced',tmp_path,'candidate')['valid']


def test_publish_identifies_probe_scope_and_measure_collects_both(tmp_path,monkeypatch):
    import asyncio
    monkeypatch.setattr(r,'ROOT',tmp_path);(tmp_path/'docs').mkdir()
    async def probe(*args):return {'valid':True}
    monkeypatch.setattr(r,'chat_probe',probe);monkeypatch.setattr(r,'run_agent',probe)
    result=asyncio.run(r.measure('http://test',tmp_path/'probe'))
    r.publish(tmp_path,{'status':'complete','profiles':[{**result,'profile':'balanced','cleanup_verified':True}]})
    assert '일반 코딩 품질 벤치' in (tmp_path/'docs/THOR-AGENT-CHECK.md').read_text()


def test_cli_waits_then_runs_checks(tmp_path,monkeypatch):
    monkeypatch.setattr('sys.argv',['check','--after',str(tmp_path),'--out',str(tmp_path/'out')])
    seen=[]
    monkeypatch.setattr(r,'wait_followup',lambda path:seen.append('wait'))
    monkeypatch.setattr(r,'run_checks',lambda path:seen.append('run') or {'status':'complete'})
    assert r.main()==0 and seen==['wait','run']


def test_wait_has_bounded_deadline(tmp_path):
    with pytest.raises(TimeoutError):r.wait_followup(tmp_path,timeout=0)

import json
import signal
import subprocess
from types import SimpleNamespace

import pytest

from thorbench import packaged_entry as e


def test_default_profiles_and_explicit_arguments():
    settings={'argv':['--max-num-batched-tokens','8192'],'env':{'A':'default'}}
    args,env=e.configuration([],settings,{'THOR_PROFILE':'responsive','A':'override'})
    assert args[-1]=='4096' and env['A']=='override'
    assert e.configuration(['--help'],settings,{})[0][-1]=='--help'
    with pytest.raises(ValueError):e.configuration([],settings,{'THOR_PROFILE':'unknown'})


def test_available_memory_parsing(monkeypatch):
    monkeypatch.setattr(e.Path,'read_text',lambda _: 'MemAvailable: 123 kB\n')
    assert e.available()==123*1024
    monkeypatch.setattr(e.Path,'read_text',lambda _: '')
    with pytest.raises(RuntimeError):e.available()


@pytest.mark.parametrize('mode',['normal','low','signal','startup-low'])
def test_supervisor_owns_cleanup_and_returns_failure(monkeypatch,mode):
    polls=iter([None,0]);sent=[];handlers={};checks=iter([e.MIN_AVAILABLE+1,0])
    process=SimpleNamespace(pid=123,returncode=0,poll=lambda:next(polls,0),wait=lambda **_:0)
    monkeypatch.setattr(e.subprocess,'Popen',lambda *a,**k:process)
    monkeypatch.setattr(e,'stop_owned',lambda p:sent.append(p.pid))
    monkeypatch.setattr(e,'available',lambda:0 if mode=='startup-low' else next(checks,e.MIN_AVAILABLE+1) if mode=='low' else e.MIN_AVAILABLE+1)
    def register(sig,handler):
        handlers[sig]=handler
        if mode=='signal' and sig==signal.SIGTERM and callable(handler):handler()
        return signal.SIG_DFL
    monkeypatch.setattr(e.signal,'signal',register)
    monkeypatch.setattr(e.time,'sleep',lambda _:None)
    if mode=='startup-low':
        with pytest.raises(RuntimeError):e.supervise(['server'],{})
        assert not sent
    else:
        assert e.supervise(['server'],{})=={'normal':0,'low':137,'signal':130}[mode]
        assert sent==[123]


def test_owned_stop_escalates_timeout_and_handles_exit_race(monkeypatch):
    signals=[];waits=[]
    monkeypatch.setattr(e.os,'killpg',lambda pid,sig:signals.append((pid,sig)))
    def wait(**kwargs):
        waits.append(kwargs)
        if len(waits)==1:raise subprocess.TimeoutExpired('server',35)
    p=SimpleNamespace(pid=123,poll=lambda:None,wait=wait)
    e.stop_owned(p)
    assert signals==[(123,signal.SIGTERM),(123,signal.SIGKILL)]
    monkeypatch.setattr(e.os,'killpg',lambda *_:(_ for _ in ()).throw(ProcessLookupError()))
    e.stop_owned(p)
    e.stop_owned(SimpleNamespace(poll=lambda:0))


def test_main_loads_baked_defaults(monkeypatch):
    monkeypatch.setattr(e.Path,'read_text',lambda _:json.dumps({'argv':['--help'],'env':{}}))
    monkeypatch.setattr(e.sys,'argv',['entry'])
    monkeypatch.setattr(e,'supervise',lambda *args:0)
    assert e.main()==0

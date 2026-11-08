"""Service boundaries use fake lifecycle objects; no host operations are allowed."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest

SPEC = importlib.util.spec_from_file_location('round5_serve_test_target', Path(__file__).with_name('serve.py'))
serve = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serve)
PIN = 'sha256:' + 'a' * 64


@pytest.fixture(autouse=True)
def forbid_host_operations(monkeypatch):
    attempted = []
    def denied(*args, **kwargs):
        attempted.append((args, kwargs))
        raise AssertionError('real host/process/network operation forbidden in service tests')
    for obj, names in ((subprocess, ('run', 'Popen')), (httpx, ('Client', 'AsyncClient')),
                       (os, ('sync', 'killpg')),
                       (serve.runner, ('recover_memory', 'settle_memory', 'ensure_released',
                                       'reusable_memory', 'exclusive_port', 'capture', 'snapshot')),
                       (serve.runtime, ('snapshot', 'managed_containers', 'port_available',
                                        'gpu_healthy', 'write_root', 'drop_caches', 'read_text', 'capture'))):
        for name in names:
            monkeypatch.setattr(obj, name, denied)
    monkeypatch.setattr(serve.runtime.MemoryPolicy, '__enter__', denied)
    monkeypatch.setattr(serve.runtime.MemoryPolicy, '__exit__', denied)
    monkeypatch.setattr(serve.runtime.Server, '__enter__', denied)
    yield
    assert not attempted, 'a blocked real operation was attempted, even if the helper caught it'


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    events = []
    original = {'gpu_power_control': 'auto', 'min_free_kbytes': '45390'}
    f = SimpleNamespace(events=events, out=tmp_path/'service', config=tmp_path/'config.json',
                        cases=tmp_path/'cases.json', ready_error=None, close_error=None,
                        enter_error=None, restore_error=None, final_host=original)
    c = {'models': {'qwen': {'artifacts': {'weights': str(tmp_path/'weights')}}},
         'engines': {'engine': {'kind': 'vllm', 'image': PIN, 'env': [],
                               'args': [], 'cache': str(tmp_path/'cache')}},
         'engine_store': str(tmp_path), 'engine_cache': str(tmp_path/'cache'),
         'limits': {'startup_timeout_s': 30, 'stop_timeout_s': 5, 'reserve_gib': 6,
                    'min_available_gib': 4, 'release_tolerance_gib': 3,
                    'release_timeout_s': 30, 'release_settle_s': 0, 'drop_caches': True,
                    'max_runs': 1, 'max_hours': 2}, 'benchmark': {'seed': 20261104}}
    case = {'id': 'qwen-service', 'model': 'qwen', 'artifact': 'weights', 'engine': 'engine',
            'mtp': 4, 'kv': 'auto', 'resident_gib': 77, 'reasoning_parser': 'qwen3',
            'tool_call_parser': 'qwen3_coder', 'server_args': ['--reasoning-parser', 'qwen3',
                           '--tool-call-parser', 'qwen3_coder', '--enable-auto-tool-choice']}
    f.config.write_text(json.dumps(c)); f.cases.write_text(json.dumps([case]))

    @contextlib.contextmanager
    def lock(port):
        events.append('lock')
        try:
            yield
        finally:
            events.append('unlock')

    class Policy:
        sudo_ok = True
        def __enter__(self):
            events.append('policy-enter')
            if f.enter_error:
                raise f.enter_error
            return self
        def __exit__(self, *_):
            events.append('policy-exit')
            if f.restore_error:
                raise f.restore_error

    class Server:
        def __init__(self, command, env, port, directory, **kwargs):
            f.server_args = (command, env, port, directory, kwargs)
            self.url = f'http://127.0.0.1:{port}'
            self.proc = SimpleNamespace(poll=lambda: None)
            self.memory_abort = False
        def __enter__(self):
            events.append('server-enter')
            if f.ready_error:
                raise f.ready_error
            return self
        def close(self):
            assert signal.getsignal(signal.SIGINT)==signal.SIG_IGN
            assert signal.getsignal(signal.SIGTERM)==signal.SIG_IGN
            events.append('server-close')
            if f.close_error:
                raise f.close_error

    def snapshot():
        events.append('snapshot')
        return f.final_host if 'policy-exit' in events else original

    monkeypatch.setattr(serve.runner, 'exclusive_port', lock)
    monkeypatch.setattr(serve.runtime, 'managed_containers', lambda: [])
    monkeypatch.setattr(serve.runtime, 'port_available', lambda p: True)
    monkeypatch.setattr(serve.runtime, 'gpu_healthy', lambda: True)
    monkeypatch.setattr(serve.runtime, 'snapshot', snapshot)
    monkeypatch.setattr(serve.runtime, 'read_text', lambda path: f.final_host[
        'gpu_power_control' if path == serve.runtime.GPU_POWER_CONTROL else 'min_free_kbytes'])
    monkeypatch.setattr(serve.runtime, 'capture', lambda *a, **k: events.append('min-free-recovery') or {'returncode': 1, 'output': 'fake recovery failed'})
    monkeypatch.setattr(serve.runtime, 'write_root', lambda *a: events.append('power-recovery'))
    monkeypatch.setattr(serve, 'MemoryPolicy', Policy)
    monkeypatch.setattr(serve, 'Server', Server)
    monkeypatch.setattr(serve.runner, 'settle_memory', lambda c: events.append('settle'))
    monkeypatch.setattr(serve.runner, 'reusable_memory', lambda c: 120 * 2**30)
    monkeypatch.setattr(serve.runner, 'parse_total_memory', lambda: 123 * 2**30)
    monkeypatch.setattr(serve.runner, 'ensure_released',
                        lambda *a, **k: events.append('release') or {'available_bytes': 120 * 2**30})
    monkeypatch.setattr(serve.engines, 'preflight', lambda *a: None)
    monkeypatch.setattr(serve, 'wait_server', lambda s: events.append('wait'))
    return f


def invoke(f, **kwargs):
    return serve.run_service(f.config, f.cases, f.out, **kwargs)


def edit(f, config=None, case=None):
    if config is not None:
        f.config.write_text(json.dumps(config))
    if case is not None:
        f.cases.write_text(json.dumps([case]))


def test_config_is_immutable_and_explicit_native_parser(fixture):
    f=fixture; before=(f.config.read_bytes(), f.cases.read_bytes())
    config, case=serve.configuration(f.config, f.cases)
    assert config['engines']['engine']['image']==PIN and case['mtp']==4
    assert before==(f.config.read_bytes(),f.cases.read_bytes()) and f.events==[]


@pytest.mark.parametrize('kind', ['two', 'tag', 'no-tool', 'wrong-tool', 'no-auto',
                                 'override', 'plugin', 'no-reserve', 'zero-timeout'])
def test_reject_bad_inputs_before_host_activity(fixture, kind):
    f=fixture; c=json.loads(f.config.read_text()); case=json.loads(f.cases.read_text())[0]
    if kind=='two': f.cases.write_text(json.dumps([case,case]))
    if kind=='tag': edit(f,config={**c,'engines':{'engine':{**c['engines']['engine'],'image':'latest'}}})
    if kind=='no-tool': edit(f,case={k:v for k,v in case.items() if k!='tool_call_parser'})
    if kind=='wrong-tool': edit(f,case={**case,'tool_call_parser':'other'})
    if kind=='no-auto': edit(f,case={**case,'server_args':case['server_args'][:-1]})
    if kind=='override': edit(f,case={**case,'server_args':case['server_args']+['-c','99']})
    if kind=='plugin': edit(f,case={**case,'server_args':case['server_args']+['--tool-parser-plugin','/tmp/plugin.py']})
    if kind=='no-reserve': edit(f,config={**c,'limits':{**c['limits'],'reserve_gib':1}})
    if kind=='zero-timeout': edit(f,config={**c,'limits':{**c['limits'],'stop_timeout_s':0}})
    with pytest.raises(ValueError): invoke(f)
    assert not f.out.exists() and f.events==[]


@pytest.mark.parametrize('kind', ['port', 'managed', 'gpu'])
def test_existing_resources_never_cleaned_or_changed(fixture,monkeypatch,kind):
    f=fixture
    if kind=='port': monkeypatch.setattr(serve.runtime,'port_available',lambda p:False)
    if kind=='managed': monkeypatch.setattr(serve.runtime,'managed_containers',lambda:['another-server'])
    if kind=='gpu': monkeypatch.setattr(serve.runtime,'gpu_healthy',lambda:False)
    with pytest.raises(RuntimeError): invoke(f)
    assert 'policy-enter' not in f.events and 'release' not in f.events and not f.out.exists()


def test_fake_service_e2e_records_16k_native_args_and_restores(fixture):
    f=fixture; result=invoke(f)
    launch=json.loads((f.out/'launch.json').read_text())
    assert launch['context']==16384 and launch['concurrency']==1
    assert launch['reasoning_parser']=='qwen3' and launch['tool_call_parser']=='qwen3_coder'
    args=launch['argv']; assert args[args.index('--max-model-len')+1]=='16384'
    assert args[args.index('--max-num-seqs')+1]=='1' and '--enable-auto-tool-choice' in args
    assert result['ready'] and result['shutdown_complete'] and result['policy_restored']
    assert result['returncode']==0 and f.events.index('server-close')<f.events.index('release')<f.events.index('policy-exit')<f.events.index('unlock')
    assert f.server_args[4]['min_available_bytes']==4*2**30
    assert all((f.out/name).is_file() for name in ['manifest.json','host-before.json','host-after.json','ready.json','completion.json'])


@pytest.mark.parametrize('phase', ['startup', 'wait', 'policy'])
def test_interrupt_at_every_active_phase_still_releases_restores(fixture,monkeypatch,phase):
    f=fixture
    def interrupt(*a): raise KeyboardInterrupt
    if phase=='startup': f.ready_error=KeyboardInterrupt()
    if phase=='wait': monkeypatch.setattr(serve,'wait_server',interrupt)
    if phase=='policy': f.enter_error=KeyboardInterrupt()
    result=invoke(f)
    assert result['returncode']==130 and result['shutdown_complete'] and result['policy_restored']
    assert f.events.count('release')==1 and f.events.count('policy-exit')==1
    assert result['ready']==(phase=='wait')


def test_startup_failure_closes_server_and_preserves_failure(fixture):
    f=fixture; f.ready_error=RuntimeError('startup failed')
    result=invoke(f)
    assert result['returncode']==1 and not result['ready'] and 'startup failed' in result['error']
    assert 'server-close' in f.events and result['shutdown_complete']


def test_partial_policy_enter_failure_still_exits_and_checks_restore(fixture):
    f=fixture; f.enter_error=RuntimeError('policy partly applied')
    result=invoke(f)
    assert result['returncode']==1 and 'policy-exit' in f.events and 'server-enter' not in f.events
    assert result['policy_restored'] and result['release']


@pytest.mark.parametrize('phase', ['close','settle','release','restore','snapshot'])
def test_cleanup_step_failure_does_not_skip_later_steps(fixture,monkeypatch,phase):
    f=fixture
    def fail(*a,**k): raise RuntimeError(phase+' failed')
    if phase=='close': f.close_error=RuntimeError('close failed')
    if phase=='settle':
        monkeypatch.setattr(serve.runner,'settle_memory',lambda c: fail() if 'wait' in f.events else f.events.append('settle'))
    if phase=='release': monkeypatch.setattr(serve.runner,'ensure_released',fail)
    if phase=='restore': f.restore_error=RuntimeError('restore failed')
    if phase=='snapshot':
        monkeypatch.setattr(serve.runtime,'snapshot',lambda: fail() if 'policy-exit' in f.events else {'gpu_power_control':'auto','min_free_kbytes':'45390'})
    result=invoke(f)
    assert result['returncode']==1 and not result['shutdown_complete'] and result['cleanup_errors']
    assert 'policy-exit' in f.events and f.events[-1]=='unlock'
    if phase not in ('release',): assert result['release']


def test_silent_policy_restore_failure_is_detected(fixture):
    f=fixture; f.final_host={'gpu_power_control':'on','min_free_kbytes':'2097152'}
    result=invoke(f)
    assert result['returncode']==1 and not result['policy_restored'] and not result['shutdown_complete']


def test_restore_recovery_attempts_both_owned_fields_independently(fixture,monkeypatch):
    f=fixture; f.restore_error=RuntimeError('min-free restore raised')
    f.final_host={'gpu_power_control':'on','min_free_kbytes':'2097152'}
    def recover_min(*a,**k):
        f.events.append('min-free-recovery')
        raise OSError('sysctl unavailable')
    def recover_power(path,value):
        f.events.append('power-recovery')
        f.final_host={**f.final_host,'gpu_power_control':value}
    monkeypatch.setattr(serve.runtime,'capture',recover_min)
    monkeypatch.setattr(serve.runtime,'write_root',recover_power)
    result=invoke(f)
    assert 'min-free-recovery' in f.events and 'power-recovery' in f.events
    assert f.final_host['gpu_power_control']=='auto' and not result['policy_restored']
    assert len(result['cleanup_errors'])>=2 and result['returncode']==1


def test_launch_persistence_failure_still_runs_release_restore(fixture,monkeypatch):
    real=serve.runner.write_json
    def write(path,value):
        if Path(path).name=='launch.json': raise OSError('disk failure')
        return real(path,value)
    monkeypatch.setattr(serve.runner,'write_json',write)
    result=invoke(fixture)
    assert result['returncode']==1 and 'disk failure' in result['error']
    assert 'server-enter' not in fixture.events and result['release'] and result['policy_restored']


def test_ready_log_failure_stops_live_server(fixture,monkeypatch):
    real=serve.runner.write_json
    def write(path,value):
        if Path(path).name=='ready.json': raise OSError('ready log failed')
        return real(path,value)
    monkeypatch.setattr(serve.runner,'write_json',write)
    result=invoke(fixture)
    assert result['returncode']==1 and 'server-close' in fixture.events and result['release']


def test_preflight_failure_cannot_start_server(fixture,monkeypatch):
    monkeypatch.setattr(serve.engines,'preflight',lambda *a:'memory gate: too large')
    result=invoke(fixture)
    assert result['returncode']==1 and 'memory gate' in result['error']
    assert 'server-enter' not in fixture.events and result['release'] and result['policy_restored']


def llama_fixture(f):
    c=json.loads(f.config.read_text()); source=json.loads(f.cases.read_text())[0]
    runtime=[sys.executable,'-m','thorbench.containers','--image',PIN,'--store',str(f.config.parent)]
    case={k:v for k,v in source.items() if k!='engine'}
    case={**case,'id':'glm-service','model':'glm','kv':'f16','mtp':3,'load':'mmap','lazy':'off',
          'flash':'on','moe':'gpu','threads':14,'ubatch':512,'reasoning_parser':'template-native',
          'tool_call_parser':'template-native','server_args':['--jinja']}
    c={**c,'models':{'glm':{**c['models']['qwen'],'draft':'draft.gguf','load_mode':'dio'}},
       'runtimes':{'llama':{'command':runtime}}}
    edit(f,config=c,case=case)
    return c,case


def test_llama_reuses_preflight_dio_help_native_template(fixture,monkeypatch):
    f=fixture; c,case=llama_fixture(f); calls=[]
    monkeypatch.setattr(serve.runner,'check_preflight',lambda c,k:calls.append('preflight'))
    monkeypatch.setattr(serve.runner,'command_for',lambda c,k,p,n,slots:c['runtimes']['llama']['command']+['--load-mode','mmap','--ctx-size',str(n),'--parallel',str(slots)])
    monkeypatch.setattr(serve.runner,'capture',lambda *a,**k:{'returncode':0,'output':'--load-mode --ctx-size --parallel --jinja'})
    result=invoke(f); launch=json.loads((f.out/'launch.json').read_text())
    assert result['ready'] and calls==['preflight']
    assert 'dio' in launch['argv'] and '--jinja' in launch['argv'] and '--reasoning-parser' not in launch['argv']
    assert launch['reasoning_parser']==launch['tool_call_parser']=='template-native'


@pytest.mark.parametrize('kind',['failed','missing'])
def test_llama_help_failure_releases_before_exit(fixture,monkeypatch,kind):
    f=fixture;llama_fixture(f)
    monkeypatch.setattr(serve.runner,'check_preflight',lambda *a:None)
    monkeypatch.setattr(serve.runner,'command_for',lambda c,*a:c['runtimes']['llama']['command']+['--load-mode','mmap'])
    monkeypatch.setattr(serve.runner,'capture',lambda *a,**k:{'returncode':1 if kind=='failed' else 0,'output':''})
    result=invoke(f)
    assert result['returncode']==1 and result['release'] and 'server-enter' not in f.events


def test_sglang_keeps_explicit_parser_arguments(fixture):
    f=fixture;c=json.loads(f.config.read_text());case=json.loads(f.cases.read_text())[0]
    edit(f,config={**c,'engines':{'engine':{**c['engines']['engine'],'kind':'sglang'}}})
    result=invoke(f);args=json.loads((f.out/'launch.json').read_text())['argv']
    assert result['ready'] and args[-len(case['server_args']):]==case['server_args']


def test_missing_policy_permission_does_not_start_unprotected_server(fixture,monkeypatch):
    monkeypatch.setattr(serve.MemoryPolicy,'sudo_ok',False)
    result=invoke(fixture)
    assert result['returncode']==1 and 'passwordless' in result['error']
    assert 'server-enter' not in fixture.events and result['policy_restored']


@pytest.mark.parametrize('kind',['runtime','no-jinja','no-native'])
def test_llama_rejects_custom_launcher_or_parser_disable(fixture,kind):
    f=fixture;c,case=llama_fixture(f)
    if kind=='runtime': edit(f,config={**c,'runtimes':{'llama':{'command':['custom','--image',PIN]}}})
    if kind=='no-jinja': edit(f,case={**case,'server_args':['--jinja','--no-jinja']})
    if kind=='no-native': edit(f,case={**case,'tool_call_parser':'qwen3_coder'})
    with pytest.raises(ValueError): invoke(f)
    assert f.events==[]


def test_reused_output_is_never_overwritten(fixture):
    f=fixture;f.out.mkdir();sentinel=f.out/'completion.json';sentinel.write_text('old')
    with pytest.raises(ValueError):invoke(f)
    assert sentinel.read_text()=='old' and f.events==[]


def test_wait_detects_dead_process_and_memory_guard(monkeypatch):
    server=SimpleNamespace(proc=SimpleNamespace(poll=lambda:1),memory_abort=False)
    with pytest.raises(RuntimeError):serve.wait_server(server)
    server=SimpleNamespace(proc=SimpleNamespace(poll=lambda:None),memory_abort=True)
    with pytest.raises(RuntimeError):serve.wait_server(server)


def test_cleanup_temporarily_ignores_interrupts_and_restores_handlers():
    old={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
    with serve.cleanup_signals():
        assert all(signal.getsignal(s)==signal.SIG_IGN for s in old)
    assert all(signal.getsignal(s)==h for s,h in old.items())


def test_cli_fake_e2e_and_signal_handlers_restored(fixture):
    f=fixture;old={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
    assert serve.main(['--config',str(f.config),'--cases',str(f.cases),'--out',str(f.out)])==0
    assert all(signal.getsignal(s)==h for s,h in old.items())
    assert json.loads((f.out/'completion.json').read_text())['shutdown_complete']
    with pytest.raises(KeyboardInterrupt):serve.interrupted(None,None)


def test_cli_validation_error_and_help_have_no_host_activity(fixture):
    f=fixture;f.cases.write_text('[]')
    assert serve.main(['--config',str(f.config),'--cases',str(f.cases),'--out',str(f.out)])==1
    with pytest.raises(SystemExit) as result:serve.main(['--help'])
    assert result.value.code==0 and f.events==[]


def test_recovery_rejects_invalid_values_without_operations():
    with pytest.raises(RuntimeError):serve.restore_min_free('unavailable: error')
    with pytest.raises(RuntimeError):serve.restore_power('unexpected')


@pytest.mark.parametrize('port',[0,True,65536])
def test_invalid_port_rejected_before_any_activity(fixture,port):
    with pytest.raises(ValueError):invoke(fixture,port=port)
    assert fixture.events==[]

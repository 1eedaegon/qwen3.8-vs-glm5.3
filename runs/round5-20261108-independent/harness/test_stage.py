import asyncio
import contextlib
import copy
import importlib.util
import json
import signal
import subprocess

import httpx
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location('independent_stage', Path(__file__).with_name('stage.py'))
stage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage)
OLD = importlib.util.spec_from_file_location('existing_chat_tests', ROOT / 'tests/test_chatrun.py')
old = importlib.util.module_from_spec(OLD)
OLD.loader.exec_module(old)
isolated = old.isolated
PIN = 'sha256:' + 'a' * 64


@pytest.fixture(autouse=True)
def deny_real_external_operations(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError('tests must not invoke real processes, network, or host recovery')
    monkeypatch.setattr(subprocess, 'run', denied)
    monkeypatch.setattr(subprocess, 'Popen', denied)
    monkeypatch.setattr(httpx, 'AsyncClient', denied)
    monkeypatch.setattr(stage.runner, 'recover_memory', denied)


@pytest.fixture
def setup_stage(isolated, monkeypatch):
    config = json.loads(isolated.source.read_text())['config']
    spec = config['engines']['vllm-nemoclaw']
    config = {**config, 'engines': {'independent': {**spec, 'image': PIN}},
              'limits': {**config['limits'], 'release_tolerance_gib': 3, 'max_hours': 2, 'max_runs': 12}}
    isolated.source.write_text(json.dumps(config))
    cases = [{'id': 'qwen-independent', 'model': 'qwen', 'engine': 'independent', 'artifact': 'fp8hybrid',
              'kv': 'auto', 'mtp': 0, 'resident_gib': 77, 'reasoning_parser': 'qwen3', 'tool_call_parser': None,
              'server_args': ['--reasoning-parser', 'qwen3']}]
    isolated.cases = isolated.source.with_name('cases.json')
    isolated.cases.write_text(json.dumps(cases))
    monkeypatch.setattr(stage, 'MemoryPolicy', contextlib.nullcontext)
    return isolated


def invoke(f, **options):
    return stage.run_stage(f.source, f.cases, f.out, mode='chat', script=f.script, **options)


def cli(f, *extra):
    return stage.main(['--config', str(f.source), '--cases', str(f.cases), '--out', str(f.out),
                       '--mode', 'chat', '--sgbench-script', str(f.script), *extra])


def test_normalization_is_immutable_and_does_not_invent_parser(setup_stage):
    f = setup_stage
    before = f.source.read_bytes(), f.cases.read_bytes()
    config, cases = stage.configuration(f.source, f.cases, 'chat', 2, f.script)
    assert (f.source.read_bytes(), f.cases.read_bytes()) == before
    assert config['benchmark']['requests_per_slot'] == 6
    assert config['benchmark']['fixed_seed'] and config['benchmark']['fresh_connections']
    assert config['chat_replay']['reasoning_parser_by_case'] == {'qwen-independent': 'qwen3'}
    assert config['chat_replay']['expected_requests_per_restart'] == 32
    assert cases[0]['server_args'] == ['--reasoning-parser', 'qwen3']
    assert config['stage_identity']['wrapper_sha256']


@pytest.mark.parametrize('bad', [0, 4, True, -1])
def test_invalid_restart_count(setup_stage, bad):
    with pytest.raises(ValueError): invoke(setup_stage, repeats=bad)
    assert 'start' not in setup_stage.events


@pytest.mark.parametrize('kind', ['tag', 'traversal', 'duplicate', 'mixed', 'parser', 'missing-parser', 'override', 'nullarg', 'memory', 'shell'])
def test_invalid_configuration_rejected_before_activity(setup_stage, kind):
    f = setup_stage
    c = json.loads(f.source.read_text()); rows = json.loads(f.cases.read_text())
    case = rows[0]
    if kind == 'tag': c = {**c, 'engines': {'independent': {**c['engines']['independent'], 'image': 'latest'}}}
    if kind == 'traversal': rows = [{**case, 'id': '../escape'}]
    if kind == 'duplicate': rows = [case, case]
    if kind == 'mixed': rows = [case, {**case, 'id': 'glm-other', 'model': 'glm'}]
    if kind == 'parser': rows = [{**case, 'reasoning_parser': 'glm'}]
    if kind == 'missing-parser': rows = [{k:v for k,v in case.items() if k != 'reasoning_parser'}]
    if kind == 'override': rows = [{**case, 'server_args': case['server_args'] + ['--port=99']}]
    if kind == 'nullarg': rows = [{**case, 'server_args': ['bad\x00']}]
    if kind == 'memory': c = {**c, 'limits': {**c['limits'], 'reserve_gib': 1}}
    if kind == 'shell': c = {**c, 'engines': {'independent': {**c['engines']['independent'], 'kind': 'shell'}}}
    f.source.write_text(json.dumps(c)); f.cases.write_text(json.dumps(rows))
    with pytest.raises(ValueError): invoke(f)
    assert 'start' not in f.events


def test_glm_null_parser_is_honest(setup_stage):
    f=setup_stage; c=json.loads(f.source.read_text()); rows=json.loads(f.cases.read_text())
    f.source.write_text(json.dumps({**c,'models':{'glm':c['models']['qwen']}}))
    f.cases.write_text(json.dumps([{**rows[0],'model':'glm','id':'glm-independent','reasoning_parser':None,'server_args':[]}]))
    config,_=stage.configuration(f.source,f.cases,'chat',1,f.script)
    assert config['chat_replay']['reasoning_parser_by_case']=={'glm-independent':None}
    assert invoke(f)[0]['case']['model']=='glm'


def test_fake_lifecycle_e2e_three_servers_quality_and_raw(setup_stage):
    f=setup_stage; rows=invoke(f,repeats=3)
    assert len(rows)==3 and all(r['execution_complete'] and r['release'] for r in rows)
    assert f.events.count('start')==f.events.count('stop')==f.events.count('release')==3
    for r in rows:
        p=Path(r['directory']);assert (p/'replay.json').exists() and (p/'sgbench-thinking-off.json').exists()
        assert r['summary']['measured_requests']==32
    before=len(f.events);invoke(f,repeats=3,resume=True);assert f.events.count('start')==3
    assert len(f.events)>=before
    with pytest.raises(ValueError,match='already exists'):invoke(f,repeats=3)


def test_changed_case_rejects_resume(setup_stage):
    f=setup_stage;invoke(f);rows=json.loads(f.cases.read_text())
    f.cases.write_text(json.dumps([{**rows[0],'mtp':3}]))
    with pytest.raises(ValueError,match='fingerprint'):invoke(f,resume=True)


def test_quality_failure_is_not_execution_failure(setup_stage,monkeypatch):
    async def wrong(*args,**kwargs):
        return {'results':[],'summary':{'valid':True,'quality_passed':False,'requests':12}}
    monkeypatch.setattr(stage.chatrun.replay,'replay',wrong)
    assert cli(setup_stage)==0
    d=json.loads((setup_stage.out/'completion.json').read_text())
    assert d['execution_complete'] and d['all_released'] and d['quality_passed'] is False


@pytest.mark.parametrize('error,code',[(RuntimeError('fail'),1),(KeyboardInterrupt(),130),(asyncio.CancelledError(),130)])
def test_failure_interrupt_release_cli(setup_stage,monkeypatch,error,code):
    async def fail(*args,**kwargs):raise error
    monkeypatch.setattr(stage.chatrun.replay,'replay',fail)
    assert cli(setup_stage)==code
    d=json.loads((setup_stage.out/'completion.json').read_text())
    assert not d['execution_complete'] and d['all_released']
    assert setup_stage.events.count('release')==1


def test_release_failure_blocks_completion(setup_stage,monkeypatch):
    def fail(*args,**kwargs):raise stage.ReleaseError('not released')
    monkeypatch.setattr(stage.runner,'ensure_released',fail)
    assert cli(setup_stage)==2
    d=json.loads((setup_stage.out/'completion.json').read_text())
    assert not d['execution_complete'] and not d['all_released']


def test_budget_stops_before_new_chat_server(setup_stage,monkeypatch):
    monkeypatch.setattr(stage.time,'monotonic',iter([0,8000]).__next__)
    assert invoke(setup_stage)==[]
    assert 'start' not in setup_stage.events


def test_screen_delegates_frozen_runner_and_null_quality(setup_stage,monkeypatch):
    f=setup_stage;calls=[]
    def run(config,out,**kw):
        calls.append((config,kw));return [{'key':'qwen-independent--p512-o256-c1--r1','status':'ok','summary':{'valid':True},'release':{'released':True}}]
    monkeypatch.setattr(stage.runner,'run',run)
    rows=stage.run_stage(f.source,f.cases,f.out,mode='screen')
    assert len(rows)==1 and calls[0][1]['suite']=='screen'
    assert calls[0][0]['benchmark']['warmups']==2 and calls[0][0]['benchmark']['seed']==20261104
    assert stage.completion(rows,1,'screen')['quality_passed'] is None


def test_incomplete_or_wrong_state_keys_never_complete():
    row={'key':'a','status':'ok','summary':{'valid':True},'release':{}}
    assert not stage.completion([row],2,'screen')['execution_complete']
    assert not stage.completion([{**row,'status':'skipped'}],1,'screen')['execution_complete']


def test_cli_parser_and_signal_restore(setup_stage):
    old_handler=signal.getsignal(signal.SIGTERM)
    assert cli(setup_stage)==0
    assert signal.getsignal(signal.SIGTERM)==old_handler
    with pytest.raises(KeyboardInterrupt):stage.interrupted(None,None)


def enable_coding(f):
    rows=json.loads(f.cases.read_text());case=rows[0]
    f.cases.write_text(json.dumps([{**case,'tool_call_parser':'hermes',
        'server_args':case['server_args']+['--tool-call-parser','hermes','--enable-auto-tool-choice']}]))


def test_coding_runs_after_core_and_tracks_separate_quality(setup_stage, monkeypatch):
    enable_coding(setup_stage)
    f=setup_stage
    async def coding(url,model,**kwargs):
        f.events.append('coding')
        assert kwargs['out'].name=='coding-agent' and kwargs['sandbox_image']==PIN
        return {'summary':{'execution_complete':True,'quality_passed':False,'task_count':3,'model_requests':9}}
    monkeypatch.setattr(stage.adapter,'load_coding',lambda: coding)
    monkeypatch.setattr(stage.adapter,'coding_identity',lambda image:{'sandbox_image':image,'source_sha256':{}})
    rows=stage.run_stage(f.source,f.cases,f.out,mode='coding',script=f.script,coding_image=PIN)
    assert rows[0]['execution_complete'] and rows[0]['summary']['measured_requests']==9
    assert rows[0]['coding_agent']['summary']['model_requests']==9
    assert ('sgbench',2) not in f.events and 'quality' not in f.events
    assert f.events.index('coding')<f.events.index('stop')<f.events.index('release')
    assert stage.completion(rows,1,'chat')['coding_quality_passed'] is False


def test_coding_protocol_failure_prevents_completion(setup_stage,monkeypatch):
    enable_coding(setup_stage)
    async def coding(*args,**kwargs):return {'summary':{'execution_complete':False,'quality_passed':False}}
    monkeypatch.setattr(stage.adapter,'load_coding',lambda:coding)
    monkeypatch.setattr(stage.adapter,'coding_identity',lambda image:{'sandbox_image':image})
    r=stage.run_stage(setup_stage.source,setup_stage.cases,setup_stage.out,mode='coding',script=setup_stage.script,coding_image=PIN)[0]
    assert not r['execution_complete'] and r['release']
    assert not r['summary']['valid'] and 'replay' not in r


def test_llama_chat_uses_gguf_preflight_help_and_native_template(setup_stage,monkeypatch):
    f=setup_stage;c=json.loads(f.source.read_text())
    command=['python','-m','thorbench.containers','--image',PIN,'--store',str(f.source.parent)]
    c={**c,'runtimes':{'llama':{'command':command}}};f.source.write_text(json.dumps(c))
    case={'id':'qwen-llama','model':'qwen','artifact':'fp8hybrid','kv':'f16','load':'mmap','lazy':'off','flash':'on','moe':'gpu','ubatch':512,'threads':14,'mtp':0,'reasoning_parser':'template-native','tool_call_parser':'template-native','server_args':['--jinja']}
    f.cases.write_text(json.dumps([case]));monkeypatch.setattr(stage.runner,'check_preflight',lambda *a:None)
    monkeypatch.setattr(stage.runner,'capture',lambda *a,**k:{'returncode':0,'output':'--jinja'})
    monkeypatch.setattr(stage.runner,'capability_check',lambda cmd,help:[])
    async def smoke(*a):return {'ok':True}
    monkeypatch.setattr(stage.runner,'protocol_smoke',smoke)
    r=invoke(f)[0];assert r['execution_complete']
    launched=json.loads((Path(r['directory'])/'launch.json').read_text())
    assert '--jinja' in launched['argv'] and '--reasoning-parser' not in launched['argv']
    assert launched['reasoning_parser']=='template-native'


def test_resume_error_does_not_overwrite_success_completion(setup_stage):
    f=setup_stage;assert cli(f)==0;old=(f.out/'completion.json').read_bytes()
    assert cli(f)==2
    assert (f.out/'completion.json').read_bytes()==old


def test_sglang_screen_cannot_silently_drop_launch_args(setup_stage):
    f=setup_stage;c=json.loads(f.source.read_text());s=c['engines']['independent']
    f.source.write_text(json.dumps({**c,'engines':{'independent':{**s,'kind':'sglang'}}}))
    with pytest.raises(ValueError,match='SGLang'):stage.run_stage(f.source,f.cases,f.out,mode='screen')


@pytest.mark.parametrize('error', [KeyboardInterrupt(), asyncio.CancelledError(), RuntimeError('coding error')])
def test_adapter_errors_stop_and_release(setup_stage,monkeypatch,error):
    enable_coding(setup_stage)
    async def coding(*a,**k):raise error
    monkeypatch.setattr(stage.adapter,'load_coding',lambda:coding)
    monkeypatch.setattr(stage.adapter,'coding_identity',lambda image:{'sandbox_image':image})
    f=setup_stage
    if isinstance(error,RuntimeError):
        assert not stage.run_stage(f.source,f.cases,f.out,mode='coding',script=f.script,coding_image=PIN)[0]['execution_complete']
    else:
        with pytest.raises(type(error)):stage.run_stage(f.source,f.cases,f.out,mode='coding',script=f.script,coding_image=PIN)
    assert f.events.count('start')==f.events.count('stop')==f.events.count('release')==1


def test_fixed_coding_package_identity_and_loader(tmp_path,monkeypatch):
    package=tmp_path/'coding_agent';package.mkdir()
    (package/'__init__.py').write_text('from .worker import benchmark\n')
    (package/'worker.py').write_text('async def benchmark(*args, **kwargs):\n    return {"ok":True}\n')
    monkeypatch.setattr(stage.adapter,'PACKAGE',package)
    identity=stage.adapter.coding_identity(PIN)
    assert len(identity['source_sha256'])==2
    assert asyncio.run(stage.adapter.load_coding()())=={'ok':True}
    monkeypatch.setattr(stage.adapter,'PACKAGE',tmp_path/'absent')
    with pytest.raises(ValueError,match='not prepared'):stage.adapter.coding_identity(PIN)


@pytest.mark.parametrize('failure', ['preflight','help','flags','gpu'])
def test_llama_support_failures_never_start_model(setup_stage,monkeypatch,failure):
    f=setup_stage;c=json.loads(f.source.read_text());case=json.loads(f.cases.read_text())[0]
    monkeypatch.setattr(stage.runner,'check_preflight',lambda *a:'memory gate' if failure=='preflight' else None)
    monkeypatch.setattr(stage.runner,'capture',lambda *a,**k:{'returncode':1 if failure in ('help','gpu') else 0,'output':''})
    monkeypatch.setattr(stage.runner,'gpu_healthy',lambda:failure!='gpu')
    monkeypatch.setattr(stage.runner,'capability_check',lambda *a:['--jinja'])
    c={**c,'stage_identity':{'mode':'chat'},'runtimes':{'llama':{'command':['python']}}}
    monkeypatch.setattr(stage.runner,'command_for',lambda *a:['python','--jinja'])
    monkeypatch.setattr(stage.runner,'with_load_mode',lambda command,*a:command)
    if failure=='gpu':
        with pytest.raises(stage.GpuError):stage.adapter.llama_launch(c,case,18080,f.source.parent)
    else:
        command,result=stage.adapter.llama_launch(c,case,18080,f.source.parent)
        assert command is None and result['status'] in ('failed','skipped')
    assert 'start' not in f.events


@pytest.mark.parametrize('flag',['-m','-a','-c','-np','-p','--no-jinja','--skip-chat-parsing'])
def test_override_aliases_and_native_parser_disablers_rejected(setup_stage,flag):
    f=setup_stage;rows=json.loads(f.cases.read_text());case=rows[0]
    f.cases.write_text(json.dumps([{**case,'server_args':case['server_args']+[flag,'other']}]))
    with pytest.raises(ValueError):invoke(f)


def test_coding_requires_actual_auto_tool_parser(setup_stage,monkeypatch):
    f=setup_stage;monkeypatch.setattr(stage.adapter,'coding_identity',lambda image:{'sandbox_image':image})
    with pytest.raises(ValueError,match='tool'):stage.run_stage(f.source,f.cases,f.out,mode='coding',script=f.script,coding_image=PIN)


def test_unexpected_state_key_blocks_before_activity(setup_stage):
    f=setup_stage;invoke(f);old=json.loads(next((f.out/'state').glob('*.json')).read_text())
    stage.runner.write_json(f.out/'state'/'unexpected.json',{**old,'key':'unrelated'})
    starts=f.events.count('start')
    with pytest.raises(ValueError,match='state'):invoke(f,resume=True)
    assert f.events.count('start')==starts
    assert not stage.completion([old],1,'chat',expected_keys={'unrelated'})['execution_complete']


def test_coding_uses_separate_fresh_server_16k_without_core_suite(setup_stage,monkeypatch):
    f=setup_stage;enable_coding(f)
    async def coding(*args,**kwargs):
        f.events.append('coding16k')
        return {'summary':{'execution_complete':True,'quality_passed':False,'task_count':3,'model_requests':7}}
    monkeypatch.setattr(stage.adapter,'load_coding',lambda:coding)
    monkeypatch.setattr(stage.adapter,'coding_identity',lambda image:{'sandbox_image':image})
    row=stage.run_stage(f.source,f.cases,f.out,mode='coding',script=f.script,coding_image=PIN)[0]
    assert row['workload']['context']==16384 and row['workload']['id']=='coding-c1-context16384'
    assert row['summary']['context']==16384 and row['summary']['measured_requests']==7
    assert row['execution_complete'] and row['quality_passed'] is False and row['release']
    assert 'quality' not in f.events and ('sgbench',2) not in f.events
    command=next(e for e in f.events if isinstance(e,tuple) and e[0]=='command')
    assert command[1:3]==(16384,1)


def test_coding_mode_requires_sandbox_and_cannot_mix_core_chat(setup_stage):
    f=setup_stage
    with pytest.raises(ValueError):stage.run_stage(f.source,f.cases,f.out,mode='coding')
    with pytest.raises(ValueError):stage.run_stage(f.source,f.cases,f.out,mode='chat',coding_image=PIN)

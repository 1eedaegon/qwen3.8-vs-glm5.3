import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from thorbench.agent_smoke import prepare_project, handle_tool, sandbox_command, run_agent


def test_tool_file_writes_are_confined_and_tests_have_no_network(tmp_path, monkeypatch):
    project=prepare_project(tmp_path)
    from thorbench import agent_smoke as s
    monkeypatch.setattr(s.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0,stdout='OK',stderr=''))
    assert 'def average' in handle_tool('read_file',{'path':'stats.py'},project)['content']
    with pytest.raises(ValueError):handle_tool('write_file',{'path':'../escape','content':'x'},project)
    with pytest.raises(ValueError):handle_tool('write_file',{'path':'test_stats.py','content':'x'},project)
    with pytest.raises(ValueError):handle_tool('unknown',{},project)
    handle_tool('write_file',{'path':'stats.py','content':'def average(values): return 0\n'},project)
    assert handle_tool('run_tests',{},project)['passed']
    argv=sandbox_command(project)
    assert '--network=none' in argv and '--read-only' in argv and '--runtime=runc' in argv


def test_agent_requires_real_tool_flow_and_independent_test_pass(tmp_path,monkeypatch):
    from thorbench import agent_smoke as s
    prepare_project(tmp_path)
    monkeypatch.setattr(s.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0,stdout='OK',stderr=''))
    calls=[('read_file',{'path':'stats.py'}),('write_file',{'path':'stats.py','content':'def average(values): return 1\n'}),('run_tests',{})]
    seen=[]
    def handler(request):
        seen.append(json.loads(request.content))
        if calls:
            name,args=calls.pop(0)
            message={'role':'assistant','content':None,'tool_calls':[{'id':str(len(seen)),'type':'function','function':{'name':name,'arguments':json.dumps(args)}}]}
        else: message={'role':'assistant','content':'수정하고 테스트했습니다.'}
        return httpx.Response(200,json={'choices':[{'message':message}]})
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler),base_url='http://test') as client:
            return await run_agent(client,tmp_path)
    result=asyncio.run(scenario())
    assert result['valid'] and result['turns']==4
    assert len(seen[-1]['messages'])>len(seen[0]['messages'])


def test_text_only_claim_is_not_tool_success(tmp_path):
    prepare_project(tmp_path)
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _:httpx.Response(200,json={'choices':[{'message':{'role':'assistant','content':'완료'}}]})),base_url='http://test') as client:
            return await run_agent(client,tmp_path)
    assert not asyncio.run(scenario())['valid']


@pytest.mark.parametrize('answer,valid',[('청록도토리42',True),('모름',False)])
def test_chat_probe_checks_previous_turn(tmp_path,answer,valid):
    from thorbench.agent_smoke import chat_probe
    seen=[]
    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200,json={'choices':[{'message':{'role':'assistant','content':answer}}]})
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler),base_url='http://test') as client:
            return await chat_probe(client,tmp_path)
    assert asyncio.run(scenario())['valid'] is valid
    assert len(seen[1]['messages'])==3


def test_tool_validation_rejects_invalid_arguments(tmp_path):
    project=prepare_project(tmp_path)
    with pytest.raises(ValueError):handle_tool('read_file',[],project)
    with pytest.raises(ValueError):handle_tool('run_tests',{'command':'anything'},project)
    with pytest.raises(ValueError):handle_tool('write_file',{'path':'stats.py','content':'x'*65537},project)
    with pytest.raises(ValueError):sandbox_command(tmp_path/'bad,name')


def test_timeout_removes_only_its_owned_test_container(tmp_path,monkeypatch):
    import subprocess
    from thorbench import agent_smoke as s
    calls=[]
    def run(argv,**kwargs):
        calls.append(argv)
        if argv[1]=='run':raise subprocess.TimeoutExpired(argv,45)
        if argv[1]=='inspect':
            return SimpleNamespace(returncode=0,stdout=json.dumps([{'Id':'owned','Config':{'Labels':{'thorbench.agent-test':argv[2]}}}]),stderr='')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(s.subprocess,'run',run)
    assert s.run_tests(tmp_path)['exit_code']==124
    assert calls[-1]==['docker','rm','--force','owned']

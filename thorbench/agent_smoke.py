"""Local chat/tool integration probe; generated Python runs only in a bounded CPU container."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

import httpx

from .aligned_profiles import VLLM
from .validation.records import atomic_json

TOOLS = [
    {'type': 'function', 'function': {'name': 'read_file', 'description': 'Read stats.py in the test project.',
     'parameters': {'type': 'object', 'properties': {'path': {'type': 'string', 'enum': ['stats.py']}}, 'required': ['path'], 'additionalProperties': False}}},
    {'type': 'function', 'function': {'name': 'write_file', 'description': 'Replace stats.py with corrected Python source.',
     'parameters': {'type': 'object', 'properties': {'path': {'type': 'string', 'enum': ['stats.py']}, 'content': {'type': 'string'}}, 'required': ['path','content'], 'additionalProperties': False}}},
    {'type': 'function', 'function': {'name': 'run_tests', 'description': 'Run the immutable unit tests in an isolated container.',
     'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}},
]
TESTS = '''import unittest
from stats import average
class TestAverage(unittest.TestCase):
    def test_positive(self): self.assertEqual(average([2,4,6]),4)
    def test_negative(self): self.assertEqual(average([-4,0,4]),0)
    def test_none(self): self.assertEqual(average([None,3,9,None]),6)
    def test_generator(self): self.assertEqual(average(x for x in [1,2,3]),2)
    def test_empty(self):
        with self.assertRaises(ValueError): average([])
    def test_only_none(self):
        with self.assertRaises(ValueError): average([None,None])
'''


def prepare_project(out):
    project = Path(out)/'project'
    project.mkdir(parents=True, exist_ok=False, mode=0o700)
    (project/'stats.py').write_text('def average(values):\n    return sum(values) / (len(values) + 1)\n')
    (project/'test_stats.py').write_text(TESTS)
    return project


def sandbox_command(project, name=None):
    directory = str(Path(project).resolve())
    if any(char in directory for char in (',', '\n')):
        raise ValueError('unsupported project path')
    identity = ['--name',name,'--label','thorbench.agent-test='+name] if name else []
    return ['docker','run',*identity,'--rm','--init','--pull=never','--runtime=runc','--network=none',
            '--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--memory=256m',
            '--memory-swap=256m','--pids-limit=64','--cpus=1','--user',f'{os.getuid()}:{os.getgid()}',
            '--tmpfs','/tmp:rw,nosuid,nodev,size=64m','--env','PYTHONDONTWRITEBYTECODE=1',
            '--mount',f'type=bind,src={directory},dst=/workspace,readonly',
            '--workdir','/workspace','--entrypoint','python3',VLLM,'-I','-m','unittest','discover','-s','/workspace','-v']


def run_tests(project):
    name = 'thor-agent-test-'+uuid.uuid4().hex
    try:
        result = subprocess.run(sandbox_command(project,name),capture_output=True,text=True,timeout=45)
        return {'passed':result.returncode==0,'exit_code':result.returncode,
                'output':(result.stdout+result.stderr)[-16000:]}
    except subprocess.TimeoutExpired:
        inspected = subprocess.run(['docker','inspect',name],capture_output=True,text=True,timeout=10)
        if inspected.returncode:
            if 'No such object' not in inspected.stderr and 'No such container' not in inspected.stderr:
                raise RuntimeError('cannot verify timed-out test container cleanup')
        else:
            info = json.loads(inspected.stdout)[0]
            if info['Config'].get('Labels',{}).get('thorbench.agent-test') != name:
                raise RuntimeError('test container identity mismatch; refusing removal')
            subprocess.run(['docker','rm','--force',info['Id']],capture_output=True,text=True,timeout=15,check=True)
        return {'passed':False,'exit_code':124,'output':'test timeout; owned container cleanup verified'}


def handle_tool(name, arguments, project):
    if not isinstance(arguments, dict):
        raise ValueError('tool arguments must be an object')
    if name == 'run_tests':
        if arguments:
            raise ValueError('run_tests accepts no arguments')
        return run_tests(project)
    if name not in ('read_file', 'write_file') or arguments.get('path') != 'stats.py':
        raise ValueError('only stats.py read/write and run_tests are allowed')
    path = Path(project)/'stats.py'
    if name == 'read_file':
        return {'content': path.read_text()}
    content = arguments.get('content')
    if not isinstance(content, str) or len(content.encode()) > 65536:
        raise ValueError('source must be text of at most64KiB')
    path.write_text(content)
    return {'written': 'stats.py'}


async def agent_turn(client, messages, out, turn):
    payload = {'model': 'qwen', 'messages': messages, 'tools': TOOLS, 'tool_choice': 'auto',
               'temperature': 0, 'max_tokens': 2048, 'chat_template_kwargs': {'enable_thinking': False}}
    response = await client.post('/v1/chat/completions', json=payload, timeout=120)
    atomic_json(out/f'turn-{turn:02}.json', {'request': payload, 'http_status': response.status_code,
                                          'response': response.text})
    response.raise_for_status()
    return response.json()['choices'][0]['message']


async def run_agent(client, out):
    out, observed = Path(out), []
    project = out/'project'
    before = hashlib.sha256((project/'stats.py').read_bytes()).hexdigest()
    messages = [{'role':'system','content':'You are a coding assistant. Use the provided tools to inspect, edit, and test. Answer in Korean.'},
                {'role':'user','content':'stats.py의 average(values)를 고쳐줘. iterable을 받아 None을 제외한 산술평균을 반환해야 해. 유효한 값이 없으면 ValueError를 발생시켜. 파일을 읽고 수정한 다음 테스트를 실행해서 확인해줘.'}]
    final = ''
    for turn in range(1, 11):
        message = await agent_turn(client, messages, out, turn)
        messages = [*messages, message]
        calls = message.get('tool_calls') or []
        if not calls:
            final = message.get('content') or ''
            break
        if len(calls) > 8:
            raise ValueError('too many tool calls in one turn')
        for call in calls:
            name = call['function']['name']
            result = await asyncio.to_thread(handle_tool, name, json.loads(call['function']['arguments']), project)
            observed = [*observed, {'name':name,'result':result}]
            messages = [*messages, {'role':'tool','tool_call_id':call['id'],'content':json.dumps(result,ensure_ascii=False)}]
    required = {'read_file','write_file','run_tests'} <= {row['name'] for row in observed}
    check = await asyncio.to_thread(handle_tool,'run_tests',{},project) if required else {'passed':False}
    changed = hashlib.sha256((project/'stats.py').read_bytes()).hexdigest() != before
    result = {'valid': bool(required and check['passed'] and changed and final), 'turns':turn,
              'tools':observed,'independent_tests':check,'file_changed':changed,'final':final,
              'scope':'small tool integration probe, not general coding quality benchmark'}
    atomic_json(out/'result.json',result)
    return result


async def chat_probe(client, out):
    messages = [{'role':'user','content':'이번 대화의 확인 암호는 청록도토리42야. 기억하고 한국어로 짧게 확인해줘.'}]
    replies = []
    for index, question in enumerate((None,'앞서 알려준 확인 암호만 정확히 답해줘.')):
        if question is not None:
            messages = [*messages, {'role':'user','content':question}]
        body = {'model':'qwen','messages':messages,'temperature':0,'max_tokens':128,
                'chat_template_kwargs':{'enable_thinking':False}}
        response = await client.post('/v1/chat/completions',json=body,timeout=120)
        atomic_json(Path(out)/f'chat-{index}.json',{'request':body,'response':response.text,'http_status':response.status_code})
        response.raise_for_status()
        reply = response.json()['choices'][0]['message']
        messages, replies = [*messages,reply], [*replies,reply.get('content') or '']
    result = {'valid': '청록도토리42' in replies[-1], 'replies':replies}
    atomic_json(Path(out)/'chat-result.json',result)
    return result

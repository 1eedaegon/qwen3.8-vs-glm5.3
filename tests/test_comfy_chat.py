import json

import httpx
import pytest

from thorbench.comfy_chat import Chat, chat_body


@pytest.mark.parametrize('body', [
    {}, {'messages': []}, {'messages': [{'role': 'tool', 'content': 'fake'}]},
    {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'http://127.0.0.1/secret'}}]}]},
    {'messages': [{'role': 'user', 'content': 'hi'}], 'model': 'remote'},
])
def test_chat_boundary_rejects_external_inputs(body):
    with pytest.raises(ValueError):
        chat_body(body)


def test_chat_keeps_image_data_and_caps_output():
    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,aGVsbG8='}}
    result = chat_body({'messages': [{'role': 'user', 'content': [image]}], 'max_tokens': -1})
    assert result['messages'][1]['content'] == [image]
    assert result['max_tokens'] == 1024
    assert result['tools']


def test_client_tools_are_replaced_not_forwarded_or_executed():
    result = chat_body({'messages': [{'role': 'user', 'content': 'hi'}],
        'tools': [{'type': 'function', 'function': {'name': 'shell'}}],
        'tool_choice': {'type': 'function', 'function': {'name': 'shell'}}})
    assert {t['function']['name'] for t in result['tools']} == {
        'comfy_list_workflows', 'comfy_status', 'comfy_generate', 'comfy_result', 'comfy_cancel'}
    assert result['tool_choice'] == 'auto'


def stream(*deltas, reason='stop'):
    rows = [{'choices': [{'delta': d, 'finish_reason': None}]} for d in deltas]
    rows += [{'choices': [{'delta': {}, 'finish_reason': reason}]}]
    return ''.join('data: ' + json.dumps(row) + '\n\n' for row in rows) + 'data: [DONE]\n\n'


class FakeBridge:
    def __init__(self):
        self.calls = []

    def call(self, owner, name, args):
        self.calls.append((owner, name, args))
        return {'ok': True, 'running_count': 0}


def test_tool_loop_executes_server_tools_and_preserves_text_stream():
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            content = stream({'tool_calls': [{'index': 0, 'id': 'call_1', 'type': 'function',
                             'function': {'name': 'comfy_status', 'arguments': '{'}}]},
                             {'tool_calls': [{'index': 0, 'function': {'arguments': '}'}}]}, reason='tool_calls')
        else:
            content = stream({'content': '정상'}, {'content': '입니다.'})
        return httpx.Response(200, text=content)

    bridge = FakeBridge()
    chat = Chat(httpx.Client(base_url='http://127.0.0.1:18080', transport=httpx.MockTransport(handler)), bridge)
    text = ''.join(chat.run('owner', chat_body({'messages': [{'role': 'user', 'content': '상태 알려줘'}]})))
    assert '정상입니다.' in text
    assert bridge.calls == [('owner', 'comfy_status', {})]
    assert requests[1]['messages'][-1]['role'] == 'tool'


def test_unknown_tool_never_reaches_dispatcher():
    count = 0

    def handler(request):
        nonlocal count
        count += 1
        response = stream({'tool_calls': [{'index': 0, 'id': 'x', 'type': 'function',
                         'function': {'name': 'shell', 'arguments': '{"command":"id"}'}}]}, reason='tool_calls')
        return httpx.Response(200, text=response if count == 1 else stream({'content': '실행 불가'}))

    bridge = FakeBridge()
    chat = Chat(httpx.Client(base_url='http://127.0.0.1:18080', transport=httpx.MockTransport(handler)), bridge)
    assert '실행 불가' in ''.join(chat.run('a', chat_body({'messages': [{'role': 'user', 'content': 'test'}]})))
    assert not bridge.calls


def test_truncated_model_stream_is_an_error():
    client = httpx.Client(base_url='http://127.0.0.1:18080', transport=httpx.MockTransport(
        lambda r: httpx.Response(200, text='data: {"choices":[{"delta":{"content":"x"}}]}\n\n')))
    with pytest.raises(ValueError, match='stream'):
        list(Chat(client, FakeBridge()).run('a', chat_body({'messages': [{'role': 'user', 'content': 'hi'}]})))

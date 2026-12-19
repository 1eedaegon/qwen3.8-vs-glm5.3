import json
import threading

import httpx
import pytest

from thorbench.comfy_http import Gateway, Handler
from thorbench.comfy_store import Store


class FakeChat:
    def run(self, owner, body):
        yield '연결 '
        yield '정상'


class FakeBridge:
    def __init__(self, store):
        self.store = store

    def call(self, owner, name, args):
        return {'ok': False, 'error': '이 브라우저의 작업이 아닙니다.'}


@pytest.fixture
def gateway(tmp_path):
    store = Store(tmp_path / 'db.sqlite')
    upstream = httpx.Client(base_url='http://127.0.0.1:18080', transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={'data': [{'id': 'qwen'}]})))
    server = Gateway(('127.0.0.1', 0), Handler, FakeChat(), FakeBridge(store), upstream,
                     allowed_hosts={'127.0.0.1', 'localhost'})
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with httpx.Client(base_url=f'http://127.0.0.1:{server.server_port}', timeout=5) as client:
        client.test_server = server
        yield client
    server.shutdown()
    server.server_close()
    thread.join(5)


def test_normal_streaming_and_session_cookie(gateway):
    response = gateway.post('/v1/chat/completions', json={
        'messages': [{'role': 'user', 'content': 'hi'}], 'stream': True})
    assert response.status_code == 200
    assert 'text/event-stream' in response.headers['content-type']
    rows = [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith('data: ') and '[DONE]' not in line]
    assert ''.join(r['choices'][0]['delta'].get('content', '') for r in rows) == '연결 정상'
    assert '[DONE]' in response.text
    assert 'HttpOnly' in response.headers['set-cookie']
    assert 'SameSite=Strict' in response.headers['set-cookie']


def test_nonstream_response_and_metadata(gateway):
    response = gateway.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'hi'}]})
    assert response.json()['choices'][0]['message']['content'] == '연결 정상'
    assert gateway.get('/v1/models').json()['data'][0]['id'] == 'qwen'


@pytest.mark.parametrize('headers', [
    {'Origin': 'https://evil.test'}, {'Origin': 'null'},
    {'Sec-Fetch-Site': 'cross-site'}, {'Host': 'evil.test'},
])
def test_cross_site_requests_and_dns_rebinding_are_rejected(gateway, headers):
    result = gateway.post('/v1/chat/completions', headers=headers,
                          json={'messages': [{'role': 'user', 'content': 'hi'}]})
    assert result.status_code == 403


def test_no_general_proxy_or_raw_tool_endpoint(gateway):
    assert gateway.post('/prompt', json={'prompt': {}}).status_code == 404
    assert gateway.get('/comfy/media/' + 'a' * 32).status_code == 404
    assert gateway.get('/comfy/jobs/' + 'a' * 32).status_code == 404
    assert gateway.post('/v1/chat/completions', content='{}', headers={'Content-Type': 'text/plain'}).status_code == 400


def test_invalid_json_and_message_body(gateway):
    response = gateway.post('/v1/chat/completions', content='{', headers={'Content-Type': 'application/json'})
    assert response.status_code == 400
    assert gateway.post('/v1/chat/completions', json={}).status_code == 400


def test_busy_and_rate_limits(gateway):
    gateway.test_server.chats.acquire()
    gateway.test_server.chats.acquire()
    body = {'messages': [{'role': 'user', 'content': 'hi'}]}
    assert gateway.post('/v1/chat/completions', json=body).status_code == 429
    gateway.test_server.chats.release()
    gateway.test_server.chats.release()
    owner, _ = gateway.test_server.bridge.store.session(gateway.cookies['thor_comfy_session'])
    for _ in range(20):
        gateway.test_server.permit(owner)
    assert gateway.post('/v1/chat/completions', json=body).status_code == 429


def test_owned_result_page_is_escaped_and_media_is_typed(gateway):
    gateway.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'hi'}]})
    bridge = gateway.test_server.bridge
    owner, _ = bridge.store.session(gateway.cookies['thor_comfy_session'])
    asset_id = 'b' * 32
    bridge.store.save_asset(owner, {'id': asset_id, 'filename': 'safe.png', 'subfolder': 'qwen-chat/test', 'type': 'output'})
    bridge.call = lambda *args: {'ok': True, 'status': '<script>bad</script>', 'assets': [
        {'url': '/comfy/media/' + asset_id, 'kind': 'image'}]}
    page = gateway.get('/comfy/jobs/' + 'a' * 32)
    assert page.status_code == 200
    assert '<script>bad</script>' not in page.text
    assert '&lt;script&gt;' in page.text and 'refresh' in page.text
    assert 'frame-ancestors' in page.headers['content-security-policy']
    bridge.client = httpx.Client(base_url='http://127.0.0.1:8188', transport=httpx.MockTransport(
        lambda r: httpx.Response(206, headers={'Content-Type': 'image/png', 'Content-Range': 'bytes 0-2/3'}, content=b'png')))
    response = gateway.get('/comfy/media/' + asset_id, headers={'Range': 'bytes=0-2'})
    assert response.status_code == 206 and response.content == b'png'
    assert gateway.get('/comfy/media/' + asset_id, headers={'Range': 'bytes=0-1,3-4'}).status_code == 416
    bridge.client = httpx.Client(base_url='http://127.0.0.1:8188', transport=httpx.MockTransport(
        lambda r: httpx.Response(200, headers={'Content-Type': 'text/html'}, content=b'<script>')))
    assert gateway.get('/comfy/media/' + asset_id).status_code == 502


def test_stream_error_is_visible_and_closed(gateway):
    def fail(*args):
        raise ValueError('bad upstream stream')
        yield
    gateway.test_server.chat.run = fail
    response = gateway.post('/v1/chat/completions', json={
        'messages': [{'role': 'user', 'content': 'hi'}], 'stream': True})
    assert '연결 오류' in response.text and '[DONE]' in response.text


def test_gateway_main_starts_watchdog_and_closes_on_interrupt(tmp_path, monkeypatch):
    from thorbench import comfy_gateway
    calls = []

    class FakeServer:
        def __init__(self, *args):
            calls.append(args[0])

        def serve_forever(self, **kwargs):
            raise KeyboardInterrupt

        def server_close(self):
            calls.append('closed')

    monkeypatch.setattr(comfy_gateway, 'Gateway', FakeServer)
    assert comfy_gateway.main(['--port', '18791', '--state', str(tmp_path / 'state')]) == 0
    assert calls == [('127.0.0.1', 18791), 'closed']
    with pytest.raises(SystemExit):
        comfy_gateway.main(['--port', '80'])


def test_state_lock_prevents_duplicate_gateway_and_releases_after_exit(tmp_path):
    from thorbench.comfy_gateway import state_lock
    path = tmp_path / 'nested' / 'state.sqlite'
    with state_lock(path):
        with pytest.raises(RuntimeError, match='already running'):
            with state_lock(path):
                pytest.fail('Two gateways acquired the same state')
    with state_lock(path):
        assert path.with_suffix('.lock').stat().st_mode & 0o777 == 0o600

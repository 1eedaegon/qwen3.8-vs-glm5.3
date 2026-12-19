import io
import json
import signal
import subprocess
import sys
import threading
import time
import urllib.error
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from thorbench import local_inference_smoke as smoke


KEY = 'local-test-secret-123456'


def completed(content='4', tokens=1, finish='stop', tools=None):
    message = {'role': 'assistant', 'content': content}
    if tools is not None:
        message = {**message, 'tool_calls': tools}
    return {'status': 200, 'elapsed_seconds': 0.01, 'data': {
        'choices': [{'message': message, 'finish_reason': finish}],
        'usage': {'completion_tokens': tokens}}}


def good_responses():
    return [
        {'status': 401, 'elapsed_seconds': 0.01, 'data': None},
        {'status': 200, 'elapsed_seconds': 0.01, 'data': {'data': [{'id': 'qwen'}]}},
        completed(), completed('네, 기억하겠습니다.'), completed('청록도토리42'),
        completed('{"answer":42,"language":"ko"}', 12),
        completed(None, 24, 'tool_calls', [{'id': 'call_1', 'type': 'function',
            'function': {'name': 'lookup_color', 'arguments': '{"code":"blue"}'}}]),
        completed('1, 2, 3, 4, 5, 6, 7, 8', 16, 'length'),
    ]


@pytest.mark.parametrize('url', ['https://127.0.0.1:18284', 'http://localhost:18284',
    'http://example.com', 'http://127.0.0.1@evil.example', 'http://127.0.0.1/v1',
    'http://127.0.0.1/?token=bad', 'http://127.0.0.1/#x', 'file:///tmp/key',
    'http://127.0.0.1:99999', 'http://127.0.0.1\n:123'])
def test_rejects_nonliteral_or_ambiguous_endpoint(url):
    with pytest.raises(smoke.ProbeError):
        smoke.validate_base_url(url)


@pytest.mark.parametrize('url', ['http://127.0.0.1:18284', 'http://[::1]:18284/'])
def test_accepts_literal_loopback_endpoint(url):
    assert smoke.validate_base_url(url) == url.rstrip('/')


def test_key_is_read_from_absolute_bounded_file(tmp_path):
    key = tmp_path / 'key'
    key.write_text(KEY + '\n')
    assert smoke.read_key(key) == KEY
    for value in ['', 'bad\nheader', 'x' * 513]:
        key.write_text(value)
        with pytest.raises(smoke.ProbeError):
            smoke.read_key(key)
    with pytest.raises(smoke.ProbeError):
        smoke.read_key('relative-key')
    with pytest.raises(smoke.ProbeError):
        smoke.read_key(tmp_path / 'missing')


def test_suite_has_eight_requests_bounded_payloads_and_no_executed_tools(monkeypatch):
    responses, calls = good_responses(), []
    def request(*args, **kwargs):
        calls.append((args, kwargs))
        return responses[len(calls) - 1]
    monkeypatch.setattr(smoke, 'request_json', request)
    result = smoke.run('http://127.0.0.1:18284', KEY, 'qwen')
    assert result['valid'] and result['request_count'] == 8
    assert len(result['checks']) == 8
    assert result['generated_code_executed'] is False
    assert result['tools_executed'] is False
    assert 'not a quality benchmark' in result['scope']
    for args, kwargs in calls[2:]:
        payload = kwargs['payload']
        assert 0 < payload['max_tokens'] <= 256
        assert payload['temperature'] == 0
        assert payload['chat_template_kwargs'] == {'enable_thinking': False, 'reasoning_effort': 'off'}
    assert len(calls[4][1]['payload']['messages']) == 3


@pytest.mark.parametrize('index', [0, 1])
def test_auth_failures_stop_before_generating(monkeypatch, index):
    responses = good_responses()
    responses[index] = {'status': 200, 'elapsed_seconds': 0.01, 'data': {}}
    calls = []
    def request(*args, **kwargs):
        calls.append(1)
        return responses[len(calls) - 1]
    monkeypatch.setattr(smoke, 'request_json', request)
    result = smoke.run('http://127.0.0.1:18284', KEY, 'qwen')
    assert not result['valid'] and result['request_count'] <= 2


@pytest.mark.parametrize('replacement', [completed('5'), completed(tokens=999),
    completed(tokens=True), {'status': 200, 'data': {}},
    {'status': 503, 'data': {'error': KEY}}])
def test_malformed_wrong_or_overbudget_generation_fails(monkeypatch, replacement):
    responses = iter([*good_responses()[:2], replacement, *good_responses()[3:]])
    monkeypatch.setattr(smoke, 'request_json', lambda *a, **k: next(responses))
    result = smoke.run('http://127.0.0.1:18284', KEY, 'qwen')
    assert not result['valid'] and not result['checks'][2]['passed']
    assert KEY not in json.dumps(result)


def test_echoed_key_is_redacted_from_report(monkeypatch):
    responses = good_responses()
    responses[2] = completed(KEY)
    responses = iter(responses)
    monkeypatch.setattr(smoke, 'request_json', lambda *a, **k: next(responses))
    result = smoke.run('http://127.0.0.1:18284', KEY, 'qwen')
    assert KEY not in json.dumps(result)
    assert '[REDACTED]' in json.dumps(result)


def test_deep_json_is_a_structured_failure():
    with pytest.raises(smoke.ProbeError, match='malformed_json'):
        smoke.read_response(io.BytesIO(b'[' * 1500 + b'0' + b']' * 1500), True)


def test_completion_does_not_copy_unknown_server_fields():
    row = completed()
    message = {**row['data']['choices'][0]['message'], 'untrusted_extra': {'deep': KEY}}
    row = {**row, 'data': {**row['data'], 'choices': [
        {**row['data']['choices'][0], 'message': message}]}}
    checked = smoke.completion(row, 32)
    assert checked['message'] == {'role': 'assistant', 'content': '4'}


def test_malformed_tool_shape_is_a_structured_failure():
    with pytest.raises(smoke.ProbeError, match='invalid_tool_calls'):
        smoke.completion(completed(None, tools=[{'function': {'arguments': {}}}]), 32)


@pytest.mark.parametrize('index,value', [(3, completed('ok')), (4, completed('다른 값')),
    (5, completed('{"answer":41,"language":"ko"}')), (5, completed('not json')),
    (6, completed('I called it')), (6, completed(None, tools=[{'function': {
        'name': 'lookup_color', 'arguments': 'bad'}}])), (7, completed('1', 1))])
def test_individual_semantic_failures_remain_failures(monkeypatch, index, value):
    responses = good_responses()
    responses[index] = value
    responses = iter(responses)
    monkeypatch.setattr(smoke, 'request_json', lambda *a, **k: next(responses))
    result = smoke.run('http://127.0.0.1:18284', KEY, 'qwen')
    assert not result['valid'] and not result['checks'][index]['passed']


@contextmanager
def local_server(handler):
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{server.server_address[1]}'
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)


class QuietHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass


def test_network_ignores_ambient_proxy_and_accepts_json(monkeypatch):
    class Handler(QuietHandler):
        def do_GET(self):
            assert self.headers['Authorization'] == 'Bearer ' + KEY
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')
    monkeypatch.setenv('http_proxy', 'http://127.0.0.1:1')
    monkeypatch.setenv('no_proxy', '')
    with local_server(Handler) as url:
        result = smoke.request_json(url, KEY, '/v1/models')
    assert result['status'] == 200 and result['data'] == {'ok': True}


@pytest.mark.parametrize('mode,error', [('redirect', 'redirect_blocked'),
    ('large', 'response_too_large'), ('invalid', 'malformed_json')])
def test_http_boundary_rejects_redirects_oversize_and_invalid_json(mode, error):
    class Handler(QuietHandler):
        def do_GET(self):
            self.send_response(302 if mode == 'redirect' else 200)
            if mode == 'redirect':
                self.send_header('Location', 'http://127.0.0.1:1/private')
            self.end_headers()
            self.wfile.write(b'x' * (smoke.MAX_RESPONSE_BYTES + 1 if mode == 'large' else 1))
    with local_server(Handler) as url:
        with pytest.raises(smoke.ProbeError, match=error):
            smoke.request_json(url, KEY, '/v1/models')


def test_unauthorized_status_does_not_require_json_body():
    class Handler(QuietHandler):
        def do_GET(self):
            assert not self.headers.get('Authorization')
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b'Unauthorized')
    with local_server(Handler) as url:
        result = smoke.request_json(url, KEY, '/v1/models', authenticated=False, parse_json=False)
    assert result['status'] == 401 and result['data'] is None


def test_deadline_interrupts_request_and_restores_signal_handler():
    previous = signal.getsignal(signal.SIGALRM)
    with pytest.raises(smoke.ProbeError, match='request_timeout'):
        with smoke.deadline(0.01):
            time.sleep(0.2)
    assert signal.getsignal(signal.SIGALRM) == previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_transport_error_is_reported_without_exception_secret(monkeypatch):
    def failed(*args, **kwargs):
        raise smoke.ProbeError('transport_error')
    monkeypatch.setattr(smoke, 'request_json', failed)
    result = smoke.run('http://127.0.0.1:18284', KEY, 'qwen')
    assert not result['valid'] and result['checks'][0]['error'] == 'transport_error'


def test_cli_reports_failure_without_key_or_traceback(tmp_path, capsys):
    key = tmp_path / 'api-key'
    key.write_text(KEY)
    code = smoke.main(['--base-url', 'http://evil.example', '--key-file', str(key)])
    output = capsys.readouterr()
    assert code == 1 and not json.loads(output.out)['valid']
    assert KEY not in output.out + output.err


def test_cli_end_to_end_against_bounded_local_stub(tmp_path):
    responses = iter(good_responses())
    class Handler(QuietHandler):
        def do_GET(self):
            self.respond()
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert body['max_tokens'] <= 256
            self.respond()
        def respond(self):
            row = next(responses)
            self.send_response(row['status'])
            self.end_headers()
            self.wfile.write(json.dumps(row['data']).encode())
    key = tmp_path / 'key'
    key.write_text(KEY)
    with local_server(Handler) as url:
        result = subprocess.run([sys.executable, smoke.__file__, '--base-url', url,
            '--key-file', str(key)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0 and json.loads(result.stdout)['valid']
    assert KEY not in result.stdout + result.stderr

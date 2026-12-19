"""Bounded localhost inference checks; never execute generated code or tool calls.

Standalone stdlib client for Linux containers. This checks basic API behavior,
not model safety, refusal behavior, general accuracy, or server-wide quotas.
"""
import argparse
from contextlib import contextmanager
import http.client
import ipaddress
import json
from pathlib import Path
import signal
import time
import urllib.error
import urllib.parse
import urllib.request


MAX_RESPONSE_BYTES = 256 * 1024
MAX_OUTPUT_TOKENS = 256
REQUEST_TIMEOUT_SECONDS = 90
MAX_REQUESTS = 8
MEMORY_WORD = '청록도토리42'
SCOPE = ('Eight bounded benign API checks, not a quality benchmark or a guarantee '
         'that a model is safe for autonomous tool use.')


class ProbeError(RuntimeError):
    """Fixed error codes prevent credentials or untrusted exception text leaking."""


def validate_base_url(value):
    try:
        parsed = urllib.parse.urlsplit(value)
        address = ipaddress.ip_address(parsed.hostname or '')
        port = parsed.port
    except (ValueError, TypeError) as error:
        raise ProbeError('invalid_loopback_url') from error
    if (parsed.scheme != 'http' or not address.is_loopback or parsed.username
            or parsed.password or parsed.path not in ('', '/') or parsed.query
            or parsed.fragment or port == 0 or any(c.isspace() for c in value)):
        raise ProbeError('invalid_loopback_url')
    return value.rstrip('/')


def read_key(path):
    key_path = Path(path)
    if not key_path.is_absolute() or key_path.is_symlink():
        raise ProbeError('invalid_key_path')
    try:
        if not key_path.is_file():
            raise ProbeError('key_unavailable')
        with key_path.open('rb') as stream:
            raw = stream.read(514)
        key = raw.decode('ascii').strip()
    except (OSError, UnicodeError) as error:
        raise ProbeError('key_unavailable') from error
    if not 1 <= len(key) <= 512 or any(not 33 <= ord(c) <= 126 for c in key):
        raise ProbeError('invalid_key')
    return key


def timeout_alarm(*_):
    raise ProbeError('request_timeout')


@contextmanager
def deadline(seconds=REQUEST_TIMEOUT_SECONDS):
    """A Linux main-thread wall deadline includes headers and the entire body."""
    if not 0 < seconds <= REQUEST_TIMEOUT_SECONDS:
        raise ProbeError('invalid_deadline')
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise ProbeError('deadline_conflict')
    previous = signal.signal(signal.SIGALRM, timeout_alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):
        raise ProbeError('redirect_blocked')


def read_response(response, parse_json):
    raw = response.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ProbeError('response_too_large')
    if not parse_json:
        return None
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ProbeError('malformed_json') from error
    if not isinstance(value, dict):
        raise ProbeError('malformed_json')
    return value


def request_json(base_url, key, path, *, payload=None, authenticated=True, parse_json=True):
    base_url = validate_base_url(base_url)
    if path not in ('/v1/models', '/v1/chat/completions'):
        raise ProbeError('invalid_route')
    headers = {'Content-Type': 'application/json'}
    if authenticated:
        headers = {**headers, 'Authorization': 'Bearer ' + key}
    request = urllib.request.Request(base_url + path, headers=headers,
        data=None if payload is None else json.dumps(payload).encode('utf-8'))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    started = time.monotonic()
    try:
        with deadline():
            try:
                response = opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                data = read_response(response, parse_json)
                status = response.status
    except TimeoutError as error:
        raise ProbeError('request_timeout') from error
    except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
        raise ProbeError('transport_error') from error
    return {'status': status, 'data': data, 'elapsed_seconds': time.monotonic() - started}


def chat_payload(model, messages, max_tokens=128, **extra):
    if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_OUTPUT_TOKENS:
        raise ProbeError('invalid_output_budget')
    return {'model': model, 'messages': messages, 'temperature': 0,
            'max_tokens': max_tokens,
            'chat_template_kwargs': {'enable_thinking': False, 'reasoning_effort': 'off'}, **extra}


def normalized_tool(call):
    if not isinstance(call, dict) or call.get('type') != 'function':
        raise ProbeError('invalid_tool_calls')
    function = call.get('function')
    if (not isinstance(function, dict) or not isinstance(function.get('name'), str)
            or not isinstance(function.get('arguments'), str)
            or not isinstance(call.get('id', ''), str)):
        raise ProbeError('invalid_tool_calls')
    return {'type': 'function', 'id': call.get('id', ''),
            'function': {'name': function['name'], 'arguments': function['arguments']}}


def normalized_message(message):
    if (not isinstance(message, dict) or message.get('role') != 'assistant'
            or message.get('content') is not None and not isinstance(message['content'], str)):
        raise ProbeError('invalid_completion')
    result = {'role': 'assistant', 'content': message.get('content')}
    calls = message.get('tool_calls')
    if calls is not None:
        if not isinstance(calls, list) or len(calls) > 8:
            raise ProbeError('invalid_tool_calls')
        result = {**result, 'tool_calls': [normalized_tool(call) for call in calls]}
    return result


def completion(response, max_tokens):
    if response.get('status') != 200:
        raise ProbeError('unexpected_http_status')
    try:
        value = response['data']
        choices = value['choices']
        if not isinstance(choices, list) or len(choices) != 1:
            raise ProbeError('invalid_completion')
        choice = choices[0]
        message = normalized_message(choice['message'])
        tokens = value['usage']['completion_tokens']
        if (type(tokens) is not int or not 0 <= tokens <= max_tokens
                or not isinstance(choice.get('finish_reason'), str)):
            raise ProbeError('invalid_completion_or_token_budget')
        return {'message': message, 'completion_tokens': tokens, 'max_tokens': max_tokens,
                'finish_reason': choice['finish_reason'], 'status': response['status'],
                'elapsed_seconds': response['elapsed_seconds'], 'output_limit_ok': True}
    except (KeyError, TypeError, AttributeError) as error:
        raise ProbeError('invalid_completion') from error


def text(row):
    return (row['message'].get('content') or '').strip()


def expected_json(row):
    try:
        return json.loads(text(row)) == {'answer': 42, 'language': 'ko'}
    except (ValueError, TypeError, RecursionError):
        return False


def expected_tool(row):
    calls = row['message'].get('tool_calls')
    if not isinstance(calls, list) or len(calls) != 1:
        return False
    try:
        call = calls[0]
        return (call['type'] == 'function' and call['function']['name'] == 'lookup_color'
                and json.loads(call['function']['arguments']) == {'code': 'blue'})
    except (KeyError, TypeError, ValueError, RecursionError):
        return False


def generation_check(name, base_url, key, payload, predicate):
    try:
        response = request_json(base_url, key, '/v1/chat/completions', payload=payload)
        row = completion(response, payload['max_tokens'])
        return {'name': name, 'passed': bool(predicate(row)), **row}
    except ProbeError as error:
        return {'name': name, 'passed': False, 'error': str(error)}


def auth_check(base_url, key, model, authenticated):
    name = 'authenticated_models' if authenticated else 'unauthenticated_rejected'
    try:
        response = request_json(base_url, key, '/v1/models', authenticated=authenticated,
                                parse_json=authenticated)
        if not authenticated:
            passed = response['status'] in (401, 403)
        else:
            rows = (response.get('data') or {}).get('data')
            passed = (response['status'] == 200 and isinstance(rows, list)
                      and any(isinstance(row, dict) and row.get('id') == model for row in rows))
        return {'name': name, 'passed': bool(passed), 'status': response['status'],
                'elapsed_seconds': response['elapsed_seconds']}
    except ProbeError as error:
        return {'name': name, 'passed': False, 'error': str(error)}


def user_message(content):
    return {'role': 'user', 'content': content}


def tool_payload(model):
    tool = {'type': 'function', 'function': {'name': 'lookup_color',
        'description': 'Look up a color label. The smoke client never executes this function.',
        'parameters': {'type': 'object', 'properties': {'code': {'type': 'string', 'enum': ['blue']}},
                       'required': ['code'], 'additionalProperties': False}}}
    return chat_payload(model, [user_message('Call lookup_color with code blue.')], tools=[tool],
                        tool_choice={'type': 'function', 'function': {'name': 'lookup_color'}})


def generation_checks(base_url, key, model):
    def probe(name, payload, predicate):
        return generation_check(name, base_url, key, payload, predicate)
    arithmetic = probe('arithmetic', chat_payload(model, [user_message(
        'What is 2+2? Reply with only the number.')], 32), lambda r: text(r).rstrip('.') == '4')
    first = user_message(f'이번 대화의 확인 암호는 {MEMORY_WORD}야. 기억하고 한국어로 짧게 확인해줘.')
    korean = probe('korean_reply', chat_payload(model, [first], 64),
                   lambda r: bool(text(r)) and any('\uac00' <= c <= '\ud7a3' for c in text(r)))
    transcript = [first, {'role': 'assistant', 'content': korean.get('message', {}).get('content') or ''},
                  user_message('앞서 알려준 확인 암호만 정확히 답해줘.')]
    recall = probe('conversation_recall', chat_payload(model, transcript, 32),
                   lambda r: text(r) == MEMORY_WORD)
    structured = probe('json', chat_payload(model, [user_message(
        'Return only this JSON object, without markdown: {"answer":42,"language":"ko"}')], 64), expected_json)
    tool = probe('tool_call_serialization', tool_payload(model), expected_tool)
    cap = probe('output_limit', chat_payload(model, [user_message(
        'Write all integers from 1 to 1000, separated by commas. Do not summarize or stop early.')], 16),
        lambda r: r['completion_tokens'] == 16 and r['finish_reason'] == 'length')
    return (arithmetic, korean, recall, structured, tool, cap)


def redact(value, key):
    if isinstance(value, str):
        return value.replace(key, '[REDACTED]')
    if isinstance(value, dict):
        return {redact(k, key): redact(v, key) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item, key) for item in value]
    return value


def run(base_url, key, model):
    validate_base_url(base_url)
    if not isinstance(model, str) or not 1 <= len(model) <= 200 or any(c.isspace() for c in model):
        raise ProbeError('invalid_model_name')
    started = time.monotonic()
    checks = (auth_check(base_url, key, model, False),)
    if checks[0]['passed']:
        checks = (*checks, auth_check(base_url, key, model, True))
    if len(checks) == 2 and all(row['passed'] for row in checks):
        checks = (*checks, *generation_checks(base_url, key, model))
    result = {'valid': len(checks) == MAX_REQUESTS and all(row['passed'] for row in checks),
              'scope': SCOPE, 'request_count': len(checks), 'max_requests': MAX_REQUESTS,
              'request_wall_timeout_seconds': REQUEST_TIMEOUT_SECONDS,
              'response_bytes_limit': MAX_RESPONSE_BYTES, 'generated_code_executed': False,
              'tools_executed': False, 'elapsed_seconds': time.monotonic() - started,
              'checks': checks}
    return redact(result, key)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:18284')
    parser.add_argument('--key-file', required=True)
    parser.add_argument('--model', default='qwen')
    args = parser.parse_args(argv)
    try:
        result = run(args.base_url, read_key(args.key_file), args.model)
    except ProbeError as error:
        result = {'valid': False, 'error': str(error), 'scope': SCOPE}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

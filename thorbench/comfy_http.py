"""Loopback HTTP gateway for the existing llama-ui; closed routes, no generic proxy."""
from collections import defaultdict, deque
import html
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import re
import sqlite3
import threading
import time
from urllib.parse import urlsplit
import uuid

import httpx

from .comfy_chat import chat_body


MAX_BODY = 12 * 1024 * 1024
MEDIA_TYPES = ('image/png', 'image/jpeg', 'image/webp', 'video/mp4', 'video/webm',
               'audio/wav', 'audio/x-wav', 'audio/flac', 'audio/ogg')


class Gateway(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, chat, bridge, upstream, allowed_hosts):
        self.chat, self.bridge, self.upstream = chat, bridge, upstream
        self.allowed_hosts = set(allowed_hosts)
        self.chats = threading.BoundedSemaphore(2)
        self.connections = threading.BoundedSemaphore(32)
        self.rate_lock, self.rates = threading.Lock(), defaultdict(deque)
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        if not self.connections.acquire(blocking=False):
            request.sendall(b'HTTP/1.0 503 Busy\r\nContent-Length: 0\r\n\r\n')
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def permit(self, owner):
        now = time.monotonic()
        with self.rate_lock:
            for key in list(self.rates):
                if not self.rates[key] or self.rates[key][-1] < now - 60:
                    del self.rates[key]
            times = self.rates[owner]
            while times and times[0] < now - 60:
                times.popleft()
            if len(times) >= 20:
                return False
            times.append(now)
        return True


class Handler(BaseHTTPRequestHandler):
    server_version = 'ThorComfy/1'

    def setup(self):
        super().setup()
        self.connection.settimeout(15)
        self.new_cookie = None

    def log_message(self, fmt, *args):
        logging.info(fmt, *args)

    def boundary(self):
        host = self.headers.get('Host', '')
        parsed = urlsplit('http://' + host)
        origin = self.headers.get('Origin')
        if parsed.hostname not in self.server.allowed_hosts or parsed.username or parsed.password:
            raise PermissionError('허용되지 않은 Host입니다.')
        if self.headers.get('Sec-Fetch-Site') == 'cross-site':
            raise PermissionError('다른 사이트의 요청은 허용하지 않습니다.')
        if origin and (urlsplit(origin).scheme not in ('http', 'https') or urlsplit(origin).netloc != host):
            raise PermissionError('동일 출처 요청만 허용합니다.')
        if self.command == 'POST' and not origin and parsed.hostname not in ('localhost', '127.0.0.1'):
            raise PermissionError('원격 POST에는 Origin이 필요합니다.')
        if self.command == 'GET' and not urlsplit(self.path).path.startswith('/comfy/'):
            self.owner = ''
            return
        cookies = SimpleCookie()
        cookies.load(self.headers.get('Cookie', ''))
        value = cookies.get('thor_comfy_session')
        self.owner, self.new_cookie = self.server.bridge.store.session(value.value if value else None)

    def send_headers(self, status, mime, length=None, extra=None):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'same-origin')
        if self.new_cookie:
            self.send_header('Set-Cookie', f'thor_comfy_session={self.new_cookie}; Path=/; HttpOnly; SameSite=Strict')
        if length is not None:
            self.send_header('Content-Length', str(length))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()

    def respond(self, status, value):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_headers(status, 'application/json; charset=utf-8', len(data))
        self.wfile.write(data)

    def do_GET(self):
        try:
            self.boundary()
            self.get_route(urlsplit(self.path).path)
        except PermissionError as exc:
            self.respond(403, {'error': str(exc)})
        except (ValueError, KeyError, TypeError, CookieError, sqlite3.Error, httpx.HTTPError):
            logging.exception('Gateway GET failed')
            self.respond(502, {'error': '서비스 응답을 확인하지 못했습니다.'})
        except (BrokenPipeError, ConnectionResetError):
            logging.info('Browser disconnected')

    def get_route(self, path):
        if path == '/health':
            return self.respond(200, {'status': 'ok', 'tools': 'comfy-only'})
        if path in ('/v1/models', '/props', '/slots'):
            response = self.server.upstream.get(path)
            response.raise_for_status()
            return self.respond(200, response.json())
        match = re.fullmatch(r'/comfy/(jobs|media)/([a-f0-9]{32})', path)
        if not match:
            return self.respond(404, {'error': '허용되지 않은 경로입니다.'})
        if match[1] == 'jobs':
            return self.job_page(match[2])
        return self.media(match[2])

    def do_POST(self):
        try:
            self.boundary()
            if self.path != '/v1/chat/completions':
                return self.respond(404, {'error': '허용되지 않은 경로입니다.'})
            self.post_chat()
        except PermissionError as exc:
            self.respond(403, {'error': str(exc)})
        except (ValueError, TypeError, KeyError, CookieError) as exc:
            self.respond(400, {'error': str(exc)})
        except sqlite3.Error:
            logging.exception('Gateway state unavailable')
            self.respond(503, {'error': '작업 저장소를 사용할 수 없습니다. 잠시 후 다시 시도하세요.'})
        except httpx.HTTPError:
            self.respond(502, {'error': 'Qwen 응답 오류입니다. 대화 길이와 서버 상태를 확인하세요.'})
        except (BrokenPipeError, ConnectionResetError):
            logging.info('Chat client disconnected; accepted Comfy jobs remain queryable')

    def read_body(self):
        if self.headers.get_content_type() != 'application/json' or self.headers.get('Transfer-Encoding'):
            raise ValueError('Content-Length가 있는 application/json 요청만 허용합니다.')
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length <= MAX_BODY:
            raise ValueError('요청 크기는 12MiB 이하여야 합니다.')
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError('요청 본문이 잘렸습니다.')
        return json.loads(raw)

    def post_chat(self):
        raw = self.read_body()
        body = chat_body(raw)
        if not self.server.permit(self.owner) or not self.server.chats.acquire(blocking=False):
            return self.respond(429, {'error': '채팅 요청이 많습니다. 잠시 후 다시 시도하세요.'})
        try:
            if raw.get('stream') is True:
                return self.streaming(body)
            text = ''.join(self.server.chat.run(self.owner, body))
            return self.respond(200, {'id': 'chatcmpl-' + uuid.uuid4().hex, 'object': 'chat.completion',
                'created': int(time.time()), 'model': 'qwen',
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}]})
        finally:
            self.server.chats.release()

    def streaming(self, body):
        self.send_headers(200, 'text/event-stream; charset=utf-8', extra={'X-Accel-Buffering': 'no'})
        identity = {'id': 'chatcmpl-' + uuid.uuid4().hex, 'object': 'chat.completion.chunk',
                    'created': int(time.time()), 'model': 'qwen'}
        self.event(identity, {'role': 'assistant'})
        try:
            for part in self.server.chat.run(self.owner, body):
                self.event(identity, {'content': part})
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            logging.exception('Qwen/Comfy conversation failed')
            self.event(identity, {'content': '\n연결 오류로 요청을 마치지 못했습니다. 상태를 확인하거나 새 대화로 다시 시도하세요.'})
        self.event(identity, {}, 'stop')
        self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()

    def event(self, identity, delta, reason=None):
        value = {**identity, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': reason}]}
        self.wfile.write(('data: ' + json.dumps(value, ensure_ascii=False) + '\n\n').encode())
        self.wfile.flush()

    def job_page(self, job_id):
        result = self.server.bridge.call(self.owner, 'comfy_result', {'job_id': job_id})
        if not result['ok']:
            return self.respond(404, {'error': result['error']})
        escape = html.escape
        active = result['status'] not in ('success', 'failed', 'cancelled')
        refresh = '<meta http-equiv="refresh" content="5">' if active else ''
        items = []
        for asset in result['assets']:
            url = escape(asset['url'], quote=True)
            tag = {'image': 'img', 'video': 'video', 'audio': 'audio'}[asset['kind']]
            items.append(f'<p><{tag} src="{url}" controls style="max-width:100%"></{tag}>'
                         f'<br><a href="{url}">결과 열기</a></p>')
        page = ('<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" '
                f'content="width=device-width">{refresh}<title>ComfyUI 작업</title><body>'
                f'<h1>ComfyUI 작업</h1><p>상태: {escape(result["status"])}</p>'
                f'<p>작업 ID: <code>{job_id}</code></p>' + ''.join(items) + '</body></html>').encode()
        self.send_headers(200, 'text/html; charset=utf-8', len(page),
                     {'Content-Security-Policy': "default-src 'self'; style-src 'unsafe-inline'; frame-ancestors 'self'"})
        self.wfile.write(page)

    def media(self, asset_id):
        asset = self.server.bridge.store.asset(self.owner, asset_id)
        if asset is None:
            return self.respond(404, {'error': '이 브라우저의 결과 파일이 아닙니다.'})
        requested_range = self.headers.get('Range')
        if requested_range and not re.fullmatch(r'bytes=\d*-\d*', requested_range):
            return self.respond(416, {'error': '지원하지 않는 Range입니다.'})
        params = {key: asset[key] for key in ('filename', 'subfolder', 'type')}
        headers = {'Range': requested_range} if requested_range else {}
        with self.server.bridge.client.stream('GET', '/view', params=params, headers=headers) as response:
            response.raise_for_status()
            mime = response.headers.get('content-type', '').split(';')[0]
            if mime not in MEDIA_TYPES:
                raise ValueError('Unexpected media type')
            length = response.headers.get('content-length')
            extra = {key: response.headers[key] for key in ('content-range', 'accept-ranges') if key in response.headers}
            self.send_headers(response.status_code, mime, int(length) if length else None, extra)
            for chunk in response.iter_bytes():
                self.wfile.write(chunk)

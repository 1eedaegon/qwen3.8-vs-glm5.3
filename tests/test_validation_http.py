"""Real HTTP/SSE integration; no model, Docker, GPU or systemd is touched."""
import asyncio
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import pytest

from thorbench.validation.backend import measure_group
from thorbench.validation.matrix import cases
from thorbench.validation.traces import builtin_trace
from thorbench.validation.workloads import Options, BudgetExhausted


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'vllm:num_preemptions_total{engine="0"} 0\n')
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/tokenize':
                raw = json.dumps({'tokens': [1]*140000}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            chat = 'messages' in body
            choice = {'delta': {'content': 'answer'}} if chat else {'text': 'answer'}
            self.wfile.write(('data: '+json.dumps({'choices': [choice]})+'\n\n').encode())
            self.wfile.flush()
            time.sleep(.2)
            last = {**choice, 'finish_reason': 'length'}
            payload = {'choices': [last], 'usage': {'prompt_tokens': len(body['prompt']) if not chat else 3000,
                        'completion_tokens': body['max_tokens'], 'prompt_tokens_details': {'cached_tokens': 0}}}
            self.wfile.write(('data: '+json.dumps(payload)+'\n\ndata: [DONE]\n\n').encode())
            self.wfile.flush()
    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{http.server_port}'
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=2)


def test_four_workload_families_against_real_sse(tmp_path, server):
    selected = [replace(next(c for c in cases() if c.family == family), arrival_s=.06)
                for family in ('mixed', 'mtp', 'prefix', 'stability')]
    selected[0] = replace(selected[0], concurrency=4)
    group = {'cases': [asdict(c) for c in selected]}
    result = asyncio.run(measure_group(server, group, builtin_trace(), tmp_path,
                                       Options(samples=1, soak_seconds=.01)))
    assert len(result) == 4 and all(r['valid'] for r in result)
    assert result[0]['waves'][0]['overlap_verified']
    assert result[2]['waves'][-1]['stage'] == 'generated-followup'
    assert all((tmp_path/'cases'/c.id/'metrics-after.txt').exists() for c in selected)
    assert json.loads(next((tmp_path/'cases'/selected[0].id).glob('*-long.json')).read_text())['events']


def test_expired_group_budget_sends_no_workload(tmp_path, server):
    with pytest.raises(BudgetExhausted):
        asyncio.run(measure_group(server, {'cases': [asdict(cases()[0])]}, builtin_trace(),
                                 tmp_path, Options(deadline=time.monotonic()-1)))
    assert not (tmp_path/'cases').exists()

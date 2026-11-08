"""Deterministic protocol fixture, never a model performance measurement."""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            text = body.get("content", body.get("prompt", ""))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"tokens": [1] * len(text.split())}).encode())
            return
        if body.get("prompt") == "fail":
            self.send_error(500)
            return
        if self.path == "/v1/chat/completions":
            self.chat(body)
            return
        count = body.get("n_predict", body.get("max_tokens", 16))
        if self.server.mode == "short":
            count = 2
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        native = self.path == "/completion"
        for i in range(2):
            time.sleep(.01)
            data = ({"content": "4 " if count <= 16 else "word ", "stop": False}
                    if native else {"choices": [{"text": "4 word ", "finish_reason": None}]})
            self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()
        if self.server.mode == "truncated":
            return
        prompt = body.get("prompt", [])
        timings = {"predicted_n": count, "predicted_ms": count * 10,
                   "prompt_n": len(prompt), "cache_n": 0, "prompt_ms": 5}
        final = ({"stop": True, "content": "", "tokens_predicted": count,
                  "tokens_evaluated": len(prompt), "timings": timings}
                 if native else {"choices": [{"text": "", "finish_reason": "length"}],
                                 "usage": {"completion_tokens": count, "prompt_tokens": len(prompt)}})
        if self.server.mode == "no-usage":
            final = {"choices": [{"text": "", "finish_reason": "length"}]}
        self.wfile.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())
        self.wfile.flush()


def chat(self, body):
    count = body.get("max_tokens", 16)
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.end_headers()
    for _ in range(2):
        time.sleep(.01)
        piece = {"choices": [{"delta": {"content": "word "}, "finish_reason": None}]}
        self.wfile.write(f"data: {json.dumps(piece)}\n\n".encode())
        self.wfile.flush()
    words = len(body["messages"][0]["content"].split())
    final = {"choices": [{"delta": {}, "finish_reason": "length"}],
             "usage": {"completion_tokens": count, "prompt_tokens": words + 7}}
    self.wfile.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())
    self.wfile.flush()


Handler.chat = chat


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--mode", default="normal")
    for flag in ("model", "alias", "gpu-layers", "ctx-size", "parallel", "batch-size",
                 "ubatch-size", "threads", "flash-attn", "cache-type-k", "cache-type-v",
                 "load-mode", "lazy-mode", "host", "n-cpu-moe", "moe-cache-mib", "fit",
                 "spec-type", "spec-draft-model", "spec-draft-n-max", "spec-draft-ngl",
                 "log-verbosity", "timeout", "sse-ping-interval", "threads-http"):
        parser.add_argument("--" + flag)
    parser.add_argument("--no-context-shift", action="store_true")
    parser.add_argument("--cpu-moe", action="store_true")
    args, _ = parser.parse_known_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.mode = args.mode
    server.serve_forever()

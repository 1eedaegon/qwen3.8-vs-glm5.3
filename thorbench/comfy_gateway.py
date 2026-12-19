"""Run the Comfy-only gateway without changing either model server."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import logging
import os
from pathlib import Path
import signal
import threading

import httpx

from .comfy_bridge import Bridge, Store
from .comfy_chat import Chat
from .comfy_http import Gateway, Handler
from .comfy_policy import Registry


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def state_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path.with_suffix('.lock'), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('A gateway is already running with this state file') from exc
        yield
    finally:
        os.close(descriptor)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18781)
    parser.add_argument('--state', type=Path, default=Path.home() / '.cache/thorbench/comfy-chat/state.sqlite')
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error('Invalid port')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logging.getLogger('httpx').setLevel(logging.WARNING)
    registry = Registry(ROOT)
    allowed = json.loads((ROOT / 'configs/comfy-chat-access.json').read_text())['allowed_hosts']
    stop = threading.Event()
    with state_lock(args.state), httpx.Client(base_url='http://127.0.0.1:8188', timeout=30, trust_env=False,
                      follow_redirects=False) as comfy, httpx.Client(
            base_url='http://127.0.0.1:18080', timeout=180, trust_env=False, follow_redirects=False) as qwen:
        bridge = Bridge(registry, Store(args.state), comfy)
        server = Gateway(('127.0.0.1', args.port), Handler, Chat(qwen, bridge), bridge, qwen, allowed)
        watch = threading.Thread(target=bridge.watch, args=(stop,), daemon=True)
        watch.start()
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        previous = signal.signal(signal.SIGTERM, interrupted)
        try:
            print(f'Comfy-only gateway ready on 127.0.0.1:{args.port}', flush=True)
            server.serve_forever(poll_interval=.5)
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            server.server_close()
            watch.join(timeout=3)
            signal.signal(signal.SIGTERM, previous)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

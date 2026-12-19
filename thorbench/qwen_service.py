"""Systemd entry point for the pinned candidate and identity-scoped cleanup."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import httpx

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'configs/qwen-local.config.json'
CASES = 'configs/qwen-local.native.json'


def read_config():
    return json.loads((ROOT / CONFIG).read_text())


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=60, check=True)
    return result.stdout


def cleanup():
    ids = command(['docker', 'ps', '-q', '--filter', 'label=thorbench.managed=true',
                   '--filter', 'label=thorbench.service=thor-qwen']).split()
    if not ids:
        return 0
    records = json.loads(command(['docker', 'inspect', *ids]))
    config = read_config()
    image = config['runtimes']['llama']['command'][4]
    model = config['models']['qwen']['artifacts']['iq3']
    count = 0
    for record in records:
        spec = record['Config']
        args = spec.get('Cmd') or []
        labels = spec.get('Labels') or {}
        if (labels.get('thorbench.managed') != 'true' or labels.get('thorbench.service') != 'thor-qwen'
                or record['Image'] != image or '--model' not in args):
            continue
        index = args.index('--model') + 1
        if index < len(args) and args[index] == model:
            command(['docker', 'stop', '--time', '30', record['Id']])
            count += 1
    return count


def launch_command():
    config = read_config()
    out = Path(tempfile.mkdtemp(prefix='qwen-supervised-', dir=ROOT / 'runs')) / 'service'
    return [config['runtimes']['llama']['command'][0],
            str(ROOT / 'runs/round6-20261108-dflash/harness/serve.py'),
            '--config', str(ROOT / CONFIG), '--cases', str(ROOT / CASES),
            '--port', '18080', '--out', str(out)]


def prepare_comfy(client=None):
    """Release idle Comfy cache; never interrupt an existing generation job."""
    if client is None:
        with httpx.Client(base_url='http://127.0.0.1:8188', timeout=10,
                          trust_env=False, follow_redirects=False) as owned:
            return prepare_comfy(owned)
    try:
        response = client.get('/queue')
    except httpx.ConnectError:
        return
    response.raise_for_status()
    queue = response.json()
    if not isinstance(queue, dict) or any(
        not isinstance(queue.get(key), list) for key in ('queue_running', 'queue_pending')
    ):
        raise ValueError('Invalid ComfyUI queue response')
    if queue['queue_running'] or queue['queue_pending']:
        raise RuntimeError('ComfyUI is busy; wait for generation before starting Qwen')
    client.post('/free', json={'unload_models': True, 'free_memory': True}).raise_for_status()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'cleanup'))
    args = parser.parse_args(argv)
    if args.action == 'cleanup':
        print(f'Cleaned {cleanup()} matching candidate containers', flush=True)
        return 0
    prepare_comfy()
    launch = launch_command()
    print(f'Qwen guarded service logs: {launch[-1]}', flush=True)
    os.execve(launch[0], launch, {**os.environ, 'PYTHONPATH': str(ROOT)})


if __name__ == '__main__':
    raise SystemExit(main())

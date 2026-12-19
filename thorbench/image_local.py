"""Serve the installed, pinned ComfyUI image workflow on Thor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import httpx

from . import runtime
from .containers import clean_environment

ROOT = Path(__file__).resolve().parents[1]
IMAGE = 'sha256:30fcb89fc40b20d28dc7b96734ba3dcfdba46ae1e61e14c8a08af7f63d4d2774'
NAME = 'thor-comfyui-local'
PORT = 8188
LABEL = 'thorbench.image-local=true'
MOODY_MANIFEST = ROOT / 'configs/moody-rife-extension.json'


def moody_options(cache):
    if not MOODY_MANIFEST.is_file():
        raise ValueError('Missing Moody RIFE extension manifest')
    root = cache / 'source/custom_nodes/thor_rife'
    manifest = json.loads(MOODY_MANIFEST.read_text())
    if not manifest.get('files'):
        raise ValueError('Empty Moody extension manifest')
    for item in manifest['files']:
        path = (root / item['path']).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError('Missing or unsafe Moody extension path')
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Moody extension checksum mismatch')
    return ['--whitelist-custom-nodes', 'thor_rife']


def command(cache, *, moody=False):
    cache = Path(cache).resolve()
    if any(char in str(cache) for char in (',', '\n')):
        raise ValueError('Unsafe cache path')
    for relative in ('source/main.py', 'venv/bin/python', 'extra_model_paths.yaml', 'models/verified.json'):
        if not (cache / relative).is_file():
            raise ValueError(f'Missing image installation file: {cache / relative}')
    models = cache / 'models'
    for asset in json.loads((models / 'verified.json').read_text()):
        path = (models / asset['path']).resolve()
        if not path.is_relative_to(models):
            raise ValueError('Unsafe model path')
        if not path.is_file() or path.stat().st_size != asset['size']:
            raise ValueError(f'Model size mismatch: {path}')
    return ['docker', 'run', '--rm', '--init', '--pull=never', '--name', NAME,
            '--label', LABEL, '--runtime=nvidia', '--network=host', '--shm-size=1g',
            '--user', f'{os.getuid()}:{os.getgid()}', '--env', 'HOME=/opt/comfy/home',
            '--memory', '40g', '--memory-swap', '40g', '--cap-drop=ALL',
            '--security-opt=no-new-privileges', '--env', 'NVIDIA_VISIBLE_DEVICES=all',
            '--env', 'NVIDIA_DRIVER_CAPABILITIES=compute,utility',
            '--mount', f'type=bind,src={cache},dst=/opt/comfy',
            '--workdir', '/opt/comfy/source', '--entrypoint', '/opt/comfy/venv/bin/python', IMAGE,
            'main.py', '--listen', '0.0.0.0', '--port', str(PORT), '--offline',
            '--disable-all-custom-nodes', '--use-pytorch-cross-attention', '--reserve-vram', '6',
            '--extra-model-paths-config', '/opt/comfy/extra_model_paths.yaml',
            '--output-directory', '/opt/comfy/output', '--user-directory', '/opt/comfy/user',
            '--input-directory', '/opt/comfy/input'] + (moody_options(cache) if moody else [])


def running():
    result = subprocess.run(['docker', 'ps', '-q', '--filter', f'name=^/{NAME}$',
                             '--filter', f'label={LABEL}', '--filter', f'ancestor={IMAGE}'],
                            capture_output=True, text=True, check=True,
                            timeout=10, env=clean_environment(os.environ))
    return bool(result.stdout.strip())


class ComfyServer(runtime.Server):
    def wait_ready(self):
        deadline = time.monotonic() + self.startup_timeout
        with httpx.Client(base_url=self.url, timeout=2, trust_env=False) as client:
            while time.monotonic() < deadline:
                if self.memory_abort or self.proc.poll() is not None:
                    raise RuntimeError(f'ComfyUI startup failed; see {self.directory}/server.log')
                try:
                    if client.get('/system_stats').status_code == 200:
                        return
                except httpx.HTTPError:
                    pass  # The socket is unavailable until startup completes.
                time.sleep(.2)
        raise TimeoutError('ComfyUI startup timed out')


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--moody', action='store_true', help='Enable the pinned RIFE subset for Moody video postprocessing')
    args = parser.parse_args(argv)
    try:
        if running():
            if args.moody:
                response = httpx.get(f'http://127.0.0.1:{PORT}/object_info', timeout=10, trust_env=False)
                response.raise_for_status()
                if 'RIFE VFI' not in response.json():
                    raise ValueError('Running ComfyUI lacks Moody RIFE; restart it with --moody.')
            print(f'ComfyUI is already running: http://<Thor-IP>:{PORT}')
            return 0
        if not runtime.port_available(PORT):
            raise ValueError(f'Port {PORT} is occupied by another service; left unchanged.')
        if runtime.available_memory() < 24 * 2**30:
            raise ValueError('Need at least 24 GiB available RAM; stop the chat model first.')
        cache = Path.home() / '.cache/thorbench/comfyui'
        argv = command(cache, moody=True) if args.moody else command(cache)
        directory = Path(tempfile.mkdtemp(prefix='local-image-', dir=ROOT / 'runs'))
        previous = signal.signal(signal.SIGTERM, interrupted)
        try:
            with ComfyServer(argv, clean_environment(os.environ), PORT, directory,
                             startup_timeout=180, min_available_bytes=4 * 2**30) as server:
                print(f'Ready: http://<Thor-IP>:{PORT} | logs: {directory}', flush=True)
                code = server.proc.wait()
                return 1 if server.memory_abort else code
        finally:
            signal.signal(signal.SIGTERM, previous)
            if running():
                subprocess.run(['docker', 'stop', '--time', '15', NAME], check=True,
                               timeout=20, env=clean_environment(os.environ))
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, httpx.HTTPError) as exc:
        print(f'Image server: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

"""Prepare pinned Qwen weights and reload the existing localhost service."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import sys
import tempfile

from . import assets, local_model, runner, runtime
from .assets import download_candidate

ROOT = local_model.ROOT
RESERVE = assets.DISK_RESERVE
CLEANUP_RELATIVE = Path('models/deepseek/iq1/2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba')
STOP_TIMEOUT = 750


def cleanup_target(store):
    target = store / CLEANUP_RELATIVE
    for path in (store, *(store / Path(*CLEANUP_RELATIVE.parts[:i])
                          for i in range(1, len(CLEANUP_RELATIVE.parts) + 1))):
        if path.is_symlink() or (path != store and path.is_mount()):
            raise ValueError(f'refusing symlink or mount in cleanup path: {path}')
    if not target.exists():
        return target
    for directory, folders, files in os.walk(target):
        for name in folders + files:
            path = Path(directory) / name
            if path.is_symlink() or path.is_mount():
                raise ValueError(f'refusing symlink or mount: {path}')
            relative = path.relative_to(target)
            if path.is_file() and not (relative.parts[0] == '.cache' or
                                      path.name == 'verified.json' or path.suffix == '.gguf'):
                raise ValueError(f'unexpected file in model directory: {path}')
    return target


def remove_deepseek(store):
    target = cleanup_target(store)
    if target.exists():
        if not shutil.rmtree.avoids_symlink_attacks:
            raise RuntimeError('safe recursive removal is unavailable')
        shutil.rmtree(target)


def model_assets(root, config):
    items = json.loads((root / 'configs/qwen-local-assets.json').read_text())
    if not isinstance(items, list) or len(items) != 2:
        raise ValueError('expected Qwen target and DFlash manifests')
    expected = {'iq3': 'unsloth/Qwen3.8-Flash-Next-GGUF',
                'dflash-q8': 'incoai/Qwen3.8-Flash-Next-DFlash2-GGUF'}
    store = Path(config['runtimes']['llama']['command'][-1])
    if store != Path.home() / '.cache/thorbench':
        raise ValueError('unexpected model store')
    paths = {}
    for item in items:
        if (item['model'] != 'qwen' or item['repo'] != expected.get(item['quant'])
                or not re.fullmatch(r'[0-9a-f]{40}', item['revision']) or not item['files']):
            raise ValueError('invalid pinned Qwen manifest')
        for file in item['files']:
            assets.safe_path(assets.artifact_root(store, item), file['path'])
            if type(file['size']) is not int or file['size'] <= 0 or not re.fullmatch(r'[0-9a-f]{64}', file['sha256']):
                raise ValueError('size and SHA256 are required')
        paths = {**paths, item['quant']: assets.artifact_path(store, item)}
    wanted = config['models']['qwen']['artifacts']
    if paths != {'iq3': wanted['iq3'], 'dflash-q8': wanted['mtp']}:
        raise ValueError('download manifest does not match service config')
    if items[1]['files'][0]['sha256'] != config['round6_speculation']['draft_sha256']:
        raise ValueError('draft digest does not match service config')
    return store, items


def disk_plan(store, items):
    missing = sum(max(0, file['size'] - (path.stat().st_size if path.is_file() else 0))
                  for item in items for file in item['files']
                  for path in [assets.safe_path(assets.artifact_root(store, item), file['path'])])
    return {'missing_bytes': missing, 'free_bytes': shutil.disk_usage(store).free,
            'reserve_bytes': RESERVE}


def check_disk(store, items):
    plan = disk_plan(store, items)
    if plan['free_bytes'] < plan['missing_bytes'] + RESERVE:
        raise ValueError(f'insufficient disk space: {plan}')
    return plan


def prepare_weights(store, items):
    check_disk(store, items)
    return [download_candidate(item, store) for item in items]


def service_directory(root, argv):
    base = root / 'runs/round6-20261108-dflash'
    if len(argv) != 10 or argv[1] != str(base / 'harness/serve.py'):
        return None
    if argv[2::2] != ['--config', '--cases', '--port', '--out'] or argv[7] != '18080':
        return None
    for model, profile in local_model.PROFILES.items():
        pairs = [(str(base / f'configs/{profile}.config.json'),
                  str(base / f'configs/{profile}.native.json'))]
        if model == 'qwen':
            pairs = pairs + [(str(root / local_model.QWEN_LOCAL_CONFIG),
                              str(root / local_model.QWEN_LOCAL_CASES))]
        if (argv[3], argv[5]) not in pairs:
            continue
        out = Path(argv[9])
        if out.name == 'service' and out.parent.parent == root / 'runs' and out.parent.name.startswith(f'local-{model}-'):
            if out.resolve() == out:
                return out
    return None


def process_arguments(path):
    return [part.decode() for part in (path / 'cmdline').read_bytes().split(b'\0') if part]


def owned_services(root, proc=Path('/proc')):
    found = []
    for path in proc.iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid != os.getuid():
                continue
            argv = process_arguments(path)
            directory = service_directory(root, argv)
            if directory is not None:
                found = found + [(int(path.name), argv, directory)]
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return found


def stop_service(pid, argv, directory):
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        if process_arguments(Path('/proc') / str(pid)) != argv:
            raise RuntimeError('service process changed; refusing to signal it')
        print(f'Stopping local service PID {pid}; waiting for memory release.', flush=True)
        signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        if not select.select([descriptor], [], [], STOP_TIMEOUT)[0]:
            raise RuntimeError('service did not finish cleanup before timeout')
    finally:
        os.close(descriptor)
    result = json.loads((directory / 'completion.json').read_text())
    if not result.get('shutdown_complete') or not result.get('policy_restored') or result.get('cleanup_errors'):
        raise RuntimeError(f'previous service cleanup failed: {directory / "completion.json"}')


def idle_port():
    if not runtime.port_available(local_model.PORT) or runtime.managed_containers():
        raise RuntimeError('another server or benchmark is active; no model files were removed')


def reload_qwen(root, store, items, remove):
    with (store / 'qwen-reload.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for service in owned_services(root):
            stop_service(*service)
        with runner.exclusive_port(local_model.PORT):
            idle_port()
            directory = Path(tempfile.mkdtemp(prefix='qwen-reload-', dir=root / 'runs'))
            receipt = {'cleanup_target': str(cleanup_target(store)) if remove else None,
                       'before': disk_plan(store, items), 'assets': items}
            runner.write_json(directory / 'preparation.json', {**receipt, 'status': 'started'})
            try:
                if remove:
                    print(f'Removing {store / CLEANUP_RELATIVE}', flush=True)
                    remove_deepseek(store)
                paths = prepare_weights(store, items)
                command = local_model.server_command(root, 'qwen')
                runner.write_json(directory / 'preparation.json', {**receipt, 'status': 'prepared',
                    'after': disk_plan(store, items), 'verified_artifacts': paths, 'server_command': command})
            except Exception as exc:
                runner.write_json(directory / 'preparation.json', {**receipt, 'status': 'failed', 'error': str(exc)})
                raise
        print(f'Qwen prepared; service logs: {command[-1]}', flush=True)
        os.execvpe(command[0], command, {**os.environ, 'PYTHONPATH': str(root)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remove-deepseek', action='store_true', help='delete only the pinned DeepSeek benchmark weights')
    parser.add_argument('--dry-run', action='store_true', help='show plan without stopping, deleting, downloading or loading')
    args = parser.parse_args(argv)
    try:
        config = json.loads((ROOT / 'runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.config.json').read_text())
        store, items = model_assets(ROOT, config)
        target = cleanup_target(store) if args.remove_deepseek else None
        image = config['runtimes']['llama']['command'][4]
        if runtime.capture(['docker', 'image', 'inspect', image], timeout=30).get('returncode') != 0:
            raise ValueError('pinned runtime image is missing; no files removed')
        print(json.dumps({'cleanup_target': str(target) if target else None, 'disk': disk_plan(store, items),
                          'service_pids': [s[0] for s in owned_services(ROOT)], 'profile': local_model.PROFILES['qwen']}, indent=2), flush=True)
        if not args.dry_run:
            reload_qwen(ROOT, store, items, args.remove_deepseek)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as exc:
        print(f'Qwen reload: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

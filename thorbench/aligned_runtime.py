"""Owned-container cleanup and the existing Thor memory lifecycle for aligned runs."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import time

from . import runner, runtime
from .containers import clean_environment
from .qwen_service import prepare_comfy

CAMPAIGN = 'thor-aligned-20261117'


def command(argv, timeout=90):
    return subprocess.run(argv, check=True, capture_output=True, text=True,
                          timeout=timeout, env=clean_environment(os.environ)).stdout


def cleanup_one(plan):
    name = plan['name']
    if not re.fullmatch(r'thor-aligned-[a-z0-9-]+', name):
        raise ValueError('invalid owned container name')
    try:
        records = json.loads(command(['docker', 'inspect', name]))
    except subprocess.CalledProcessError as exc:
        pattern = rf'(?:error(?: response from daemon)?:\s*)?no such (?:object|container):\s*{re.escape(name)}'
        if re.fullmatch(pattern, (exc.stderr or '').strip(), flags=re.IGNORECASE):
            return False
        raise
    record = records[0]
    spec, flag = record['Config'], plan['model_flag']
    args = spec.get('Cmd') or []
    model_matches = flag in args and args.index(flag)+1 < len(args) and args[args.index(flag)+1] == plan['model']
    if (record['Name'] != '/'+name or record['Image'] != plan['image_id']
            or (spec.get('Labels') or {}).get('thorbench.campaign') != CAMPAIGN or not model_matches):
        raise RuntimeError('container identity mismatch; refusing cleanup')
    command(['docker', 'stop', '--time', '30', record['Id']])
    return True


def recover(config, before):
    if runtime.managed_containers():
        raise RuntimeError('managed container remains after identity-scoped cleanup; refusing global removal')
    runner.settle_memory(config)
    limits = config['limits']
    deadline, history = time.monotonic()+limits['release_timeout_s'], []
    while True:
        if runtime.managed_containers():
            raise RuntimeError('another managed container appeared during memory release')
        now, held = time.monotonic(), runner.driver_held_bytes()
        history = [*history, (now, held)]
        available = runner.reusable_memory(config)
        quiet = runtime.settled(history, now, limits.get('release_settle_s', 20), 2**29)
        if quiet and available >= before-limits['release_tolerance_gib']*2**30:
            return {'available_bytes': available, 'baseline_bytes': before,
                    'driver_held_bytes': held, 'forced_container_removal': []}
        if now >= deadline:
            raise runtime.ReleaseError('memory/driver release did not settle before deadline')
        time.sleep(2)


def finish(plan, config, directory, server, entered, before, failure):
    errors, released = [], None
    for label, action in [('server close', server.close if entered else lambda: None),
                          ('container cleanup', lambda: cleanup_one(plan)),
                          ('memory release', lambda: recover(config, before))]:
        try:
            value = action()
            if label == 'memory release':
                released = value
        except Exception as exc:
            errors = [*errors, f'{label}: {type(exc).__name__}: {exc}']
    runner.write_json(directory/'completion.json', {'ready': entered, 'failure': failure,
        'release': released, 'memory_abort': server.memory_abort if server else None,
        'finished_at': time.time(), 'shutdown_complete': not errors, 'cleanup_errors': errors})
    if errors:
        raise RuntimeError('; '.join(errors))


@contextmanager
def managed_server(plan, config, directory, active_plan):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    prepare_comfy()
    runner.write_json(active_plan, plan)
    runner.write_json(directory/'launch.json', plan)
    initial = runtime.snapshot()
    runner.write_json(directory/'host-before.json', initial)
    server, before, entered, failure, started = None, 0, False, None, time.monotonic()
    try:
        with runtime.MemoryPolicy():
            runner.settle_memory(config)
            before = runner.reusable_memory(config)
            try:
                server = runtime.Server(plan['argv'], {}, plan['port'], directory,
                    startup_timeout=1800, stop_timeout=45, min_available_bytes=8*2**30)
                server.__enter__()
                entered = True
                runner.write_json(directory/'ready.json', {'startup_s': time.monotonic()-started})
                yield server
            except BaseException as exc:
                failure = f'{type(exc).__name__}: {exc}'
                raise
            finally:
                finish(plan, config, directory, server, entered, before, failure)
    finally:
        after = runtime.snapshot()
        runner.write_json(directory/'host-after.json', after)
        if any(initial.get(key) != after.get(key) for key in ('gpu_power_control', 'min_free_kbytes')):
            raise RuntimeError('host memory/GPU policy restoration mismatch')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cleanup-plan', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cleanup_plan.exists():
        cleanup_one(json.loads(args.cleanup_plan.read_text()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

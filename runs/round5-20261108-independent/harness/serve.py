"""One pinned localhost model service with explicit release and policy restoration."""
import argparse
import contextlib
import hashlib
import importlib.util
import math
from pathlib import Path
import signal
import sys
import time

from thorbench import engines, runner, runtime
from thorbench.runtime import MemoryPolicy, Server

_spec = importlib.util.spec_from_file_location('round5_serve_stage', Path(__file__).with_name('stage.py'))
stage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage)
CONTEXT, CONCURRENCY = 16384, 1
POLICY_FIELDS = ('gpu_power_control', 'min_free_kbytes')


def configuration(config_path, cases_path):
    config, cases = stage.read_json(config_path), stage.read_json(cases_path)
    if not isinstance(config, dict) or not isinstance(cases, list) or len(cases) != 1:
        raise ValueError('one config object and exactly one explicit case are required')
    case = cases[0]
    stage.validate_case(config, case, 'coding')
    limits = config.get('limits', {})
    fields = ('reserve_gib', 'min_available_gib', 'release_tolerance_gib',
              'startup_timeout_s', 'stop_timeout_s', 'release_timeout_s')
    if any(type(limits.get(k)) not in (int, float) or not math.isfinite(limits[k]) or limits[k] <= 0 for k in fields):
        raise ValueError('positive finite memory limits and timeouts are required')
    if limits['reserve_gib'] < 6 or limits['min_available_gib'] < 4 or limits['release_tolerance_gib'] > 3:
        raise ValueError('reserve>=6GiB, live available>=4GiB, release tolerance<=3GiB required')
    if 'resident_gib' in case and (type(case['resident_gib']) not in (int, float) or not math.isfinite(case['resident_gib']) or case['resident_gib'] <= 0):
        raise ValueError('resident estimate must be positive and finite')
    spec = config.get('engines', {}).get(case.get('engine'), {})
    args = spec.get('args', []) + case.get('server_args', [])
    if any('plugin' in a.split('=', 1)[0] for a in args if a.startswith('-')):
        raise ValueError('external parser plugins are not supported')
    actual = stage.parser_value(args, '--tool-call-parser') if case.get('engine') else 'template-native'
    if not actual or case.get('tool_call_parser') != actual:
        raise ValueError('explicit native tool parser must match launch arguments')
    if spec.get('kind') == 'vllm' and '--enable-auto-tool-choice' not in args:
        raise ValueError('vLLM requires --enable-auto-tool-choice')
    if not case.get('engine'):
        command = config['runtimes']['llama']['command']
        if len(command) != 7 or command[1:4] != ['-m', 'thorbench.containers', '--image'] or command[5] != '--store' or Path(command[0]).resolve() != Path(sys.executable).resolve():
            raise ValueError('llama requires this Python -m thorbench.containers --image PIN --store PATH')
    return config, case


def launch(config, case, port, directory):
    if not case.get('engine'):
        reason = runner.check_preflight(config, case)
        if reason:
            raise RuntimeError(reason)
        command = runner.with_load_mode(runner.command_for(config, case, port, CONTEXT, CONCURRENCY), config, case)
        command = command + list(case.get('server_args', []))
        prefix = config['runtimes']['llama']['command']
        help_result = runner.capture(prefix + ['--help'], timeout=60)
        runner.write_json(directory / 'runtime-help.json', help_result)
        if help_result.get('returncode') != 0:
            raise RuntimeError('runtime --help failed; see runtime-help.json')
        missing = runner.capability_check(command[len(prefix):], help_result.get('output', ''))
        if missing:
            raise RuntimeError(f'runtime flags unsupported: {missing}')
        return {'argv': command, 'env_overrides': {'HF_HUB_OFFLINE': '1'},
                'engine_image': prefix[4], 'gpu_memory_fraction': None}
    spec = config['engines'][case['engine']]
    path = config['models'][case['model']]['artifacts'][case['artifact']]
    available = runner.reusable_memory(config)
    reason = engines.preflight(case, path, available, config['limits']['reserve_gib'])
    if reason:
        raise RuntimeError(reason)
    fraction = engines.memory_fraction(available, runner.parse_total_memory())
    cache = spec.get('cache') or Path(config['engine_cache']) / case['engine']
    command = engines.command(spec, case, path, port, CONTEXT, CONCURRENCY, fraction, config['engine_store'], cache)
    if spec['kind'] == 'sglang':
        command = command + list(spec.get('args', [])) + list(case.get('server_args', []))
    return {'argv': command, 'env_overrides': {}, 'engine_image': spec['image'],
            'gpu_memory_fraction': fraction}


def wait_server(server):
    while True:
        if server.memory_abort or server.proc.poll() is not None:
            raise RuntimeError('server exited or live available-memory guard triggered')
        time.sleep(.5)


@contextlib.contextmanager
def cleanup_signals():
    previous = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def step(name, function):
    try:
        return function(), []
    except BaseException as exc:
        return None, [f'{name}: {type(exc).__name__}: {exc}']


def restore_min_free(value):
    if not str(value).isdigit():
        raise RuntimeError('invalid original min_free_kbytes; refusing recovery write')
    result = runtime.capture(runtime.set_min_free(int(value)), timeout=30)
    if result.get('returncode') != 0:
        raise RuntimeError(f'min_free_kbytes recovery failed: {result}')


def restore_field(path, original, restore):
    if runtime.read_text(path).strip() != str(original):
        restore(original)


def restore_power(value):
    if value not in ('auto', 'on'):
        raise RuntimeError('invalid original GPU power policy; refusing recovery write')
    runtime.write_root(runtime.GPU_POWER_CONTROL, value)


def restore_policy(policy, initial):
    _, errors = step('policy restore', lambda: policy.__exit__(None, None, None))
    if not policy.sudo_ok:
        return errors
    _, memory_errors = step('min-free recovery', lambda: restore_field(
        runtime.MIN_FREE_PATH, initial.get('min_free_kbytes'), restore_min_free))
    power = initial.get('gpu_power_control')
    _, power_errors = step('GPU power recovery', lambda: restore_field(
        runtime.GPU_POWER_CONTROL, power, restore_power))
    return errors + memory_errors + power_errors


def shutdown(config, directory, policy, server, before, initial):
    limits = config['limits']
    with cleanup_signals():
        _, close_errors = step('close', server.close if server else lambda: None)
        _, settle_errors = step('settle', lambda: runner.settle_memory(config))
        released, release_errors = step('release', lambda: runner.ensure_released(
            before, limits['release_tolerance_gib'] * 2**30, limits['release_timeout_s'],
            measure=lambda: runner.reusable_memory(config), held=runner.driver_held_bytes,
            settle_s=limits.get('release_settle_s', 0)))
        policy_errors = restore_policy(policy, initial)
        after, snapshot_errors = step('host-after snapshot', runtime.snapshot)
        _, log_errors = step('host-after log', lambda: runner.write_json(directory / 'host-after.json', after))
    restored = bool(after) and all(initial.get(k) is not None and not str(initial[k]).startswith('unavailable:')
                                  and initial[k] == after.get(k) for k in POLICY_FIELDS)
    mismatch = [] if restored else ['policy restoration not verified against host-before']
    errors = close_errors + settle_errors + release_errors + policy_errors + snapshot_errors + log_errors + mismatch
    return {'release': released, 'policy_restored': restored, 'cleanup_errors': errors,
            'shutdown_complete': released is not None and not errors}


def lifecycle(config, case, directory, port, initial):
    policy, server, before, ready = MemoryPolicy(), None, 0, False
    error, code = None, 0
    try:
        policy.__enter__()
        if not policy.sudo_ok:
            raise RuntimeError('foreground service requires the existing passwordless GPU/memory policy rules')
        runner.settle_memory(config)
        before = runner.reusable_memory(config)
        plan = {**launch(config, case, port, directory), 'context': CONTEXT, 'concurrency': CONCURRENCY,
                'reasoning_parser': case['reasoning_parser'], 'tool_call_parser': case['tool_call_parser']}
        runner.write_json(directory / 'launch.json', plan)
        limits = config['limits']
        server = Server(plan['argv'], plan['env_overrides'], port, directory,
                        startup_timeout=limits['startup_timeout_s'], stop_timeout=limits['stop_timeout_s'],
                        min_available_bytes=limits['min_available_gib'] * 2**30)
        server.__enter__()
        ready = True
        endpoint = {'base_url': server.url + '/v1', 'model': case['model'],
                    'context': CONTEXT, 'concurrency': CONCURRENCY, 'ready_at': time.time()}
        runner.write_json(directory / 'ready.json', endpoint)
        print(f"Ready: {endpoint['base_url']} model={case['model']}; Ctrl+C stops and releases it.", flush=True)
        wait_server(server)
    except KeyboardInterrupt:
        error, code = 'shutdown requested by signal', 130
    except BaseException as exc:
        error, code = f'{type(exc).__name__}: {exc}', 1
    finally:
        cleanup = shutdown(config, directory, policy, server, before, initial)
    result = {'ready': ready, 'error': error, 'returncode': code if cleanup['shutdown_complete'] else 1,
              'finished_at': time.time(), 'benchmark_requests': 0,
              'cpu_frequency_policy': 'unchanged', **cleanup}
    runner.write_json(directory / 'completion.json', result)
    return result


def run_service(config_path, cases_path, out, port=18080):
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError('port must be in 1024..65535')
    config, case = configuration(config_path, cases_path)
    directory = Path(out).resolve()
    if directory.exists():
        raise ValueError('output already exists; choose a fresh service log directory')
    with runner.exclusive_port(port):
        if not runtime.port_available(port) or runtime.managed_containers():
            raise RuntimeError('occupied port or existing managed server; refusing to alter it')
        if not runtime.gpu_healthy():
            raise RuntimeError('GPU unavailable before service launch')
        directory.mkdir(parents=True, exist_ok=False)
        initial = runtime.snapshot()
        runner.write_json(directory / 'host-before.json', initial)
        sources = [Path(__file__), Path(stage.__file__), Path(runner.__file__), Path(runtime.__file__), Path(engines.__file__)]
        runner.write_json(directory / 'manifest.json', {'config': config, 'case': case,
            'context': CONTEXT, 'concurrency': CONCURRENCY, 'port': port, 'created_at': time.time(),
            'config_sha256': stage.digest(config_path), 'cases_sha256': stage.digest(cases_path),
            'source_sha256': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}})
        return lifecycle(config, case, directory, port, initial)


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18080)
    args = parser.parse_args(argv)
    previous = {s: signal.signal(s, interrupted) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        return run_service(args.config, args.cases, args.out, args.port)['returncode']
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())

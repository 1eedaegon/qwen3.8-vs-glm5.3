"""Pinned independent runtime stages using the frozen Thor benchmark lifecycle."""
import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import signal
import time

from thorbench import chatrun, runner, sgbench
from thorbench.runtime import GpuError, MemoryPolicy, ReleaseError

_spec = importlib.util.spec_from_file_location('round5_stage_adapter', Path(__file__).with_name('adapter.py'))
adapter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adapter)

PROTOCOL = {'warmups': 2, 'requests_per_slot': 6, 'target_tps': 40,
            'target_metric': 'e2e', 'seed': 20261104, 'prompt_file': None,
            'fixed_seed': True, 'fresh_connections': True}
RESERVED = {'--host', '--port', '--model', '--model-path', '--served-model-name',
            '--max-model-len', '--context-length', '--max-num-seqs', '--max-running-requests',
            '--gpu-memory-utilization', '--mem-fraction-static', '--kv-cache-dtype',
            '--ctx-size', '--parallel', '--alias', '-m', '-a', '-c', '-np', '-p',
            '--no-jinja', '--skip-chat-parsing'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    def unique(pairs):
        if len({k for k, _ in pairs}) != len(pairs):
            raise ValueError('duplicate JSON keys')
        return dict(pairs)
    return json.loads(Path(path).read_text(), object_pairs_hook=unique,
                      parse_constant=lambda s: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def pinned(image):
    return isinstance(image, str) and re.fullmatch(r'(?:[^\s]+@)?sha256:[0-9a-f]{64}', image) is not None


def strings(value):
    return isinstance(value, list) and all(isinstance(s, str) and '\0' not in s for s in value)


def parser_value(arguments, flag="--reasoning-parser"):
    values = [arg.split('=', 1)[1] if '=' in arg else
              (arguments[i + 1] if i + 1 < len(arguments) else None)
              for i, arg in enumerate(arguments) if arg.split('=', 1)[0] == flag]
    if len(values) > 1 or any(not v or v.startswith('-') for v in values):
        raise ValueError('ambiguous reasoning-parser arguments')
    return values[0] if values else None


def validate_case(config, case, mode):
    if not isinstance(case, dict) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,119}', case.get('id', '')):
        raise ValueError('case id must be a safe unique component')
    if case.get('model') not in ('qwen', 'glm'):
        raise ValueError('model must be qwen or glm')
    if case.get('artifact') not in config.get('models', {}).get(case['model'], {}).get('artifacts', {}):
        raise ValueError('unknown model artifact')
    if type(case.get('mtp')) is not int or not 0 <= case['mtp'] <= 8:
        raise ValueError('mtp must be an integer in 0..8')
    if 'engine' in case:
        spec = config.get('engines', {}).get(case['engine'], {})
        if spec.get('kind') not in ('vllm', 'sglang') or not pinned(spec.get('image')):
            raise ValueError('engine requires vllm/sglang and a pinned image digest')
        args = spec.get('args', []) + case.get('server_args', []) if strings(spec.get('args', [])) and strings(case.get('server_args', [])) else None
        if not strings(spec.get('env', [])):
            raise ValueError('engine env must contain strings')
    else:
        command = config.get('runtimes', {}).get('llama', {}).get('command', [])
        if not strings(command) or '--image' not in command or command.index('--image') + 1 >= len(command) or not pinned(command[command.index('--image') + 1]):
            raise ValueError('llama command requires a pinned --image')
        args = case.get('server_args', [])
    if not strings(args) or any(a.split('=', 1)[0] in RESERVED for a in args):
        raise ValueError('invalid args or protocol-owned launch override')
    if case.get('engine') and config['engines'][case['engine']]['kind'] == 'sglang' and mode == 'screen' and args:
        raise ValueError('frozen SGLang screen launcher ignores extra args; unsupported configuration')
    if mode != 'screen':
        expected = parser_value(args) if case.get('engine') else 'template-native'
        if case.get('reasoning_parser', 'missing') != expected:
            raise ValueError('explicit reasoning_parser must match actual launch arguments')
        if not case.get('engine') and '--jinja' not in args:
            raise ValueError('llama chat requires explicit --jinja template support')


def configuration(config_path, cases_path, mode, repeats, script, coding_image=None):
    if mode not in ('screen', 'chat', 'coding') or type(repeats) is not int or not 1 <= repeats <= 3:
        raise ValueError('mode screen/chat/coding and 1..3 restarts are required')
    config, cases = read_json(config_path), read_json(cases_path)
    if not isinstance(config, dict) or not isinstance(cases, list) or not 1 <= len(cases) <= 4:
        raise ValueError('config object and 1..4 explicit cases are required')
    for case in cases:
        validate_case(config, case, mode)
    if len({c['id'] for c in cases}) != len(cases) or len({c['model'] for c in cases}) != 1:
        raise ValueError('cases need unique ids and one model family per stage')
    limits = config.get('limits', {})
    if not (limits.get('reserve_gib', 0) >= 6 and limits.get('min_available_gib', 0) >= 4
            and 0 < limits.get('release_tolerance_gib', 99) <= 3
            and 0 < limits.get('max_hours', 0) <= 2 and limits.get('max_runs', 0) > 0):
        raise ValueError('memory safeguards and bounded limits are required')
    identity = {'config_path': str(Path(config_path).resolve()), 'config_sha256': digest(config_path),
                'cases_path': str(Path(cases_path).resolve()), 'cases_sha256': digest(cases_path),
                'wrapper_sha256': digest(__file__),
                'chat_module_sha256': {name: digest(Path(chatrun.__file__).parent / name) for name in chatrun.NEW_MODULES}, 'adapter_sha256': digest(adapter.__file__), 'mode': mode, 'restarts': repeats,
                'cpu_frequency_policy': 'unchanged by this wrapper'}
    result = {**config, 'benchmark': {**config.get('benchmark', {}), **PROTOCOL, 'repeats': repeats},
              'stage_identity': identity}
    if mode == 'chat':
        sgbench.read_prompts(script)
        chat = {**chatrun.identity(config_path, script, repeats, True),
                'reasoning_parser_by_case': {c['id']: c['reasoning_parser'] for c in cases}}
        result = {**result, 'chat_replay': {k: v for k, v in chat.items() if k != 'reasoning_parser'}}
    if (mode == 'coding') != (coding_image is not None):
        raise ValueError('coding mode requires sandbox image; core chat must remain separate')
    if coding_image is not None:
        if not pinned(coding_image):
            raise ValueError('coding-agent requires a pinned sandbox image')
        for case in cases:
            spec = config.get('engines', {}).get(case.get('engine'), {})
            actual = parser_value(spec.get('args', []) + case.get('server_args', []), '--tool-call-parser') if case.get('engine') else 'template-native'
            if 'tool_call_parser' not in case or case['tool_call_parser'] != actual:
                raise ValueError('explicit tool_call_parser must match actual launch arguments')
            if case.get('engine') and (not actual or (spec['kind'] == 'vllm' and '--enable-auto-tool-choice' not in spec.get('args', []) + case.get('server_args', []))):
                raise ValueError('coding requires actual tool parser and vLLM auto tool choice')
        result = {**result, 'coding_agent': adapter.coding_identity(coding_image)}
    return result, cases


def run_chat(config, cases, out, port, resume, script):
    with runner.exclusive_port(port):
        mode = config['stage_identity']['mode']
        runner.prepare(config, out, mode, '*', resume, cases)
        runner.write_json(out / f'{mode}-identity.json', config.get('chat_replay', config.get('coding_agent')))
        shape = adapter.shape_for(config)
        started, attempted = time.monotonic(), 0
        with MemoryPolicy():
            for repeat in range(config['benchmark']['repeats']):
                for case in cases:
                    key = f"{case['id']}--{shape['id']}--r{repeat + 1}"
                    state = out / 'state' / f'{key}.json'
                    prior = read_json(state) if state.exists() else {}
                    if prior.get('execution_complete') and prior.get('release') is not None:
                        continue
                    if attempted >= config['limits']['max_runs'] or time.monotonic() - started >= config['limits']['max_hours'] * 3600:
                        return runner.load_states(out)
                    execute = adapter.attempt if config.get('coding_agent') or not case.get('engine') or config['engines'][case['engine']]['kind'] == 'sglang' else chatrun._attempt
                    row = execute(config, out, case, port, repeat, script)
                    attempted += 1
                    if not row['execution_complete']:
                        return runner.load_states(out)
    return runner.load_states(out)


def run_stage(config_path, cases_path, out, *, mode, repeats=1, port=18080,
              resume=False, script=chatrun.DEFAULT_SCRIPT, coding_image=None):
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError('port must be in 1024..65535')
    config, cases = configuration(config_path, cases_path, mode, repeats, script, coding_image)
    out = Path(out).resolve()
    expected = expected_keys(cases, repeats, mode)
    prior = runner.load_states(out) if (out / 'state').exists() else []
    if any(r.get('key') not in expected for r in prior) or len({r.get('key') for r in prior}) != len(prior):
        raise ValueError('unexpected or duplicate state keys')
    if mode == 'screen':
        with MemoryPolicy():
            return runner.run(config, out, suite='screen', cases=cases, port=port, resume=resume)
    return run_chat(config, cases, out, port, resume, Path(script).resolve())


def expected_keys(cases, repeats, mode):
    shape = {'chat': chatrun.SHAPE['id'], 'coding': 'coding-c1-context16384', 'screen': 'p512-o256-c1'}[mode]
    return {f"{case['id']}--{shape}--r{repeat + 1}" for case in cases for repeat in range(repeats)}


def completion(rows, expected, mode, expected_keys=None):
    released = bool(rows) and all(r.get('release') is not None and not r.get('release_error') for r in rows)
    valid = all(r.get('status') == 'ok' and r.get('summary', {}).get('valid') for r in rows)
    lifecycle = mode == 'screen' or all(r.get('execution_complete') for r in rows)
    keys = [r.get('key') for r in rows]
    key_match = len(set(keys)) == len(keys) and (expected_keys is None or set(keys) == expected_keys)
    complete = len(rows) == expected and released and valid and lifecycle and key_match
    return {'execution_complete': bool(complete), 'all_released': released,
            'quality_passed': (complete and all(r.get('quality_passed', False) for r in rows)) if mode != 'screen' else None,
            'coding_quality_passed': (all(r.get('coding_agent', {}).get('summary', {}).get('quality_passed', False) for r in rows) if any('coding_agent' in r for r in rows) else None),
            'expected_restarts': expected, 'recorded_restarts': len(rows),
            'scope': 'Chat32 and coding API turns are separate stages; screen quality ungraded. CPU frequency unchanged.'}


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=('screen', 'chat', 'coding'), required=True)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--port', type=int, default=18080)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--sgbench-script', type=Path, default=chatrun.DEFAULT_SCRIPT)
    parser.add_argument('--coding-sandbox-image', help='required only for separate context16384 coding mode')
    args = parser.parse_args(argv)
    previous_completion = (args.out / 'completion.json').exists()
    previous = signal.signal(signal.SIGTERM, interrupted)
    expected, keys, code, error = 0, set(), 2, None
    try:
        _, cases = configuration(args.config, args.cases, args.mode, args.repeats, args.sgbench_script, args.coding_sandbox_image)
        expected = len(cases) * args.repeats
        keys = expected_keys(cases, args.repeats, args.mode)
        rows = run_stage(args.config, args.cases, args.out, mode=args.mode, repeats=args.repeats,
                         port=args.port, resume=args.resume, script=args.sgbench_script, coding_image=args.coding_sandbox_image)
        code = 0 if completion(rows, expected, args.mode, keys)['execution_complete'] else 1
    except (KeyboardInterrupt, asyncio.CancelledError):
        code, error = 130, 'interrupted; see attempts for release evidence'
    except (GpuError, ReleaseError, RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        signal.signal(signal.SIGTERM, previous)
    if args.out.exists() and not (error and previous_completion):
        rows = runner.load_states(args.out)
        runner.write_json(args.out / 'completion.json', {**completion(rows, expected, args.mode, keys), **({'execution_complete': False} if error else {}), 'error': error, 'returncode': code})
    elif error:
        print(error)
    return code


if __name__ == '__main__':
    raise SystemExit(main())

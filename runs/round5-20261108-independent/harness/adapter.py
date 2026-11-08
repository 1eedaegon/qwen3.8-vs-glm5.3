"""Compose frozen chat measurement with an optional local coding-agent suite."""
import asyncio
import hashlib
import importlib.util
from pathlib import Path
import sys
import time

from thorbench import chatrun, engines, runner
from thorbench.runtime import GpuError

PACKAGE = Path(__file__).resolve().parent.parent / 'coding-agent' / 'coding_agent'


def coding_identity(image):
    files = sorted(PACKAGE.glob('*.py'))
    if not (PACKAGE / '__init__.py').is_file():
        raise ValueError('coding-agent package is not prepared')
    return {'sandbox_image': image,
            'source_sha256': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            'context': 16384, 'concurrency': 1, 'order': 'coding only; separate server from core chat32'}


def load_coding():
    spec = importlib.util.spec_from_file_location('round5_coding_agent', PACKAGE / '__init__.py',
                                                 submodule_search_locations=[str(PACKAGE)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # Required by Python's package-relative import machinery.
    spec.loader.exec_module(module)
    return module.benchmark


def shape_for(config):
    if config['stage_identity']['mode'] == 'coding':
        return {'id': 'coding-c1-context16384', 'concurrency': 1, 'context': 16384,
                'input_tokens': None, 'output_tokens': None}
    return chatrun.SHAPE


async def measure(url, model, config, script, directory):
    coding = config.get('coding_agent')
    if coding is None:
        return await chatrun._measure(url, model, config, script, directory)
    if coding_identity(coding['sandbox_image']) != coding:
        raise ValueError('coding-agent sources changed after preparation')
    result = await load_coding()(url, model, out=directory / 'coding-agent',
                                sandbox_image=coding['sandbox_image'], seed=config['benchmark']['seed'])
    runner.write_json(directory / 'coding-agent.json', result)
    summary = result['summary']
    return {'coding_agent': result, 'quality_passed': summary['quality_passed'],
            'summary': {'valid': summary['execution_complete'] and summary.get('task_count') == 3,
                        'context': 16384, 'concurrency': 1, 'expected_tasks': 3,
                        'measured_requests': summary.get('model_requests', 0),
                        'quality_passed': summary['quality_passed']}}


def llama_launch(config, case, port, directory):
    reason = runner.check_preflight(config, case)
    if reason:
        return None, {'status': 'skipped', 'reason': reason}
    runtime = config['runtimes']['llama']['command']
    command = runner.with_load_mode(runner.command_for(config, case, port, shape_for(config)['context'], 1), config, case)
    command = command + list(case.get('server_args', []))
    help_result = runner.capture(runtime + ['--help'], timeout=60)
    runner.write_json(directory / 'runtime-help.json', help_result)
    if help_result.get('returncode') != 0:
        if not runner.gpu_healthy():
            raise GpuError('GPU lost during runtime help probe')
        return None, {'status': 'failed', 'reason': 'runtime --help failed'}
    missing = runner.capability_check(command[len(runtime):], help_result.get('output', ''))
    if missing:
        return None, {'status': 'skipped', 'reason': f'runtime flags unsupported: {missing}'}
    return command, None


def launch(config, case, port, directory, repeat, script):
    if config['stage_identity']['mode'] == 'chat' and hashlib.sha256(Path(script).read_bytes()).hexdigest() != config['chat_replay']['script_sha256']:
        raise ValueError('sgbench script changed after preparation')
    env, fraction, smoke = {}, None, None
    if case.get('engine'):
        spec = config['engines'][case['engine']]
        path = config['models'][case['model']]['artifacts'][case['artifact']]
        reason = engines.preflight(case, path, runner.reusable_memory(config), config['limits']['reserve_gib'])
        if reason:
            return {'status': 'skipped', 'reason': reason}
        fraction = engines.memory_fraction(runner.reusable_memory(config), runner.parse_total_memory())
        cache = spec.get('cache') or Path(config['engine_cache']) / case['engine']
        command = engines.command(spec, case, path, port, shape_for(config)['context'], 1, fraction, config['engine_store'], cache)
        if spec['kind'] == 'sglang':
            command = command + list(spec.get('args', [])) + list(case.get('server_args', []))
        smoke = lambda url: engines.smoke(url, case['model'], spec.get('tokenizer', path), config['limits']['request_timeout_s'])
        image = spec['image']
    else:
        command, failure = llama_launch(config, case, port, directory)
        if failure:
            return failure
        runtime = config['runtimes']['llama']['command']
        image, env = runtime[runtime.index('--image') + 1], {'HF_HUB_OFFLINE': '1'}
    runner.write_json(directory / 'launch.json', {'argv': command, 'env_overrides': env,
                      'engine_image': image, 'gpu_memory_fraction': fraction,
                      'context': shape_for(config)['context'], 'concurrency': 1, 'mode': config['stage_identity']['mode'],
                      'reasoning_parser': case['reasoning_parser'],
                      'tool_call_parser': case.get('tool_call_parser')})
    return runner.execute(config, case, shape_for(config), port, directory, repeat, command, env,
                          measure=lambda url: measure(url, case['model'], config, script, directory), smoke=smoke)


def attempt(config, out, case, port, repeat, script):
    shape = shape_for(config)
    key = f"{case['id']}--{shape['id']}--r{repeat + 1}"
    directory = out / 'attempts' / f'{time.time_ns()}-{key}'
    directory.mkdir()
    base = {'key': key, 'case': case, 'workload': shape, 'repeat': repeat + 1,
            'directory': str(directory.resolve()), 'started_at': time.time()}
    runner.write_json(directory / 'started.json', base)
    before, interruption = 0, None
    try:
        if not runner.gpu_healthy():
            raise GpuError('GPU unavailable before chat launch')
        runner.settle_memory(config)
        before = runner.reusable_memory(config)
        result = launch(config, case, port, directory, repeat, script)
    except (KeyboardInterrupt, SystemExit, asyncio.CancelledError, GpuError) as exc:
        interruption = exc
        result = {'status': 'failed' if isinstance(exc, GpuError) else 'interrupted',
                  'reason': f'{type(exc).__name__}: {exc}'}
    except Exception as exc:
        result = {'status': 'failed', 'reason': f'{type(exc).__name__}: {exc}'}
    complete = chatrun._release(config, out, directory, {**base, **result}, before)
    if interruption is not None:
        raise interruption
    return complete

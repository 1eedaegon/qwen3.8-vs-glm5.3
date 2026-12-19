"""Experiment-only orchestration; reuses audited Nov26 launch and telemetry."""
import ast
import asyncio
import importlib.util
import inspect
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import httpx
from thorbench import model_compare, optimized_compare as opt, runtime
from thorbench.aligned_bench import stream_request
from thorbench.validation.records import atomic_json

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent
OLD = ROOT / 'runs/qwen-inkling-compare-20261126'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load('audited_compare', OLD / 'resume.py')
campaign = audit.campaign
campaign.OUT = OUT
campaign.runtime.Server = audit.AuditedServer
CURRENT = None


def launch_code(variant):
    if variant.startswith('qwen'):
        code = campaign.qwen_code()
        node = ast.parse(code).body[-1]
        payload = ast.literal_eval(node.value.args[0])
        defaults = json.loads(payload['embedded']['defaults.json'])
        defaults = {**defaults, 'argv': opt.arguments(defaults['argv'], variant)}
        payload = {**payload, 'embedded': {**payload['embedded'],
                    'defaults.json': json.dumps(defaults)}}
        return '\n'.join(code.splitlines()[:node.lineno-1]) + '\nlaunch(' + repr(payload) + ')\n'
    code = campaign.inkling_code()
    node = next(n for n in ast.parse(code).body if isinstance(n, ast.Assign)
                and n.targets[0].id == 'sources')
    sources = json.loads(ast.literal_eval(node.value.args[0]))
    entry = sources['compare_entry.py']
    helpers = 'VARIANTS = ' + repr(opt.VARIANTS) + '\n' + inspect.getsource(opt.arguments)
    entry = entry.replace("data=Path('/data')", helpers + "\ndata=Path('/data')")
    entry = entry.replace('argv=[*aligned_arguments(argv)',
                          'env={**env,**' + repr(opt.environment(variant)) + '}\n    '
                          'argv=[*arguments(argv,' + repr(variant) + ')')
    sources = {**sources, 'compare_entry.py': entry}
    lines = code.splitlines()
    return '\n'.join([*lines[:node.lineno-1], 'sources=' + repr(sources), *lines[node.end_lineno:]])


async def measure(model, restart, path):
    rows = []
    async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{campaign.PORT}',
            timeout=600, trust_env=False, limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for case, prompt in model_compare.prompts().items():
            for phase, index in [('warmup', 0), ('fixed', 0), ('fixed', 1), ('natural', 0)]:
                row = await stream_request(client, '/v1/chat/completions', opt.body(model, prompt, phase), 600)
                row = {**opt.checked(row, phase), 'model': model, 'variant': CURRENT,
                       'restart': restart, 'case': case, 'phase': phase, 'sample': index}
                atomic_json(path / f'{phase}-{case}-{index}.json', row)
                rows = [*rows, row]
                atomic_json(path / 'requests.json', rows)
                print(json.dumps({key: row.get(key) for key in ('variant', 'case', 'phase',
                      'sample', 'valid', 'elapsed_s', 'decode_chunk_estimate_tps',
                      'ttft_generation_s', 'ttft_content_s', 'answer_complete')}), flush=True)
                if not row['valid']:
                    raise RuntimeError('invalid request; see ' + str(path))
    return rows


def group(variant, sequence):
    global CURRENT
    CURRENT = variant
    model = variant.split('-')[0]
    code = launch_code(variant)
    compile(code, variant, 'exec')
    atomic_json(OUT / 'current.json', {'variant': variant, 'sequence': sequence})
    print('START', sequence, variant, flush=True)
    rows = campaign.run_group(model, sequence, sequence, code)
    path = OUT / f'{sequence:02}-{model}-r{sequence}'
    if (path / 'kernel-alert.json').exists():
        raise RuntimeError('kernel alert; stopping campaign')
    print('DONE', sequence, variant, flush=True)
    return rows


def main():
    if (OUT / 'status.json').exists():
        raise RuntimeError('existing run; inspect evidence instead of overwriting')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    with httpx.Client(timeout=5, trust_env=False) as client:
        queue = client.get('http://127.0.0.1:8188/queue').raise_for_status().json()
    if queue.get('queue_running') or queue.get('queue_pending'):
        raise RuntimeError('ComfyUI queue is busy')
    active = subprocess.check_output(['systemctl', '--user', 'is-active',
                                     'thor-comfyui-local.service'], text=True).strip()
    atomic_json(OUT / 'before.json', {'boot_id': boot, 'comfy_active': active,
                'queue': queue, 'host': runtime.snapshot()})
    atomic_json(OUT / 'protocol.json', {'screen': opt.VARIANTS, 'context': 32768,
        'batch': 8192, 'concurrency': 1, 'fixed_tokens': 1024, 'natural_cap': 4096,
        'samples_per_case': 2, 'prompts': model_compare.prompts(),
        'criterion': 'minimum geometric mean of case median fixed elapsed_s',
        'deadline_s': 10800, 'kernel_guard': True, 'min_available_gib': 8})
    subprocess.run(['systemctl', '--user', 'stop', 'thor-comfyui-local.service'],
                   check=True, timeout=180)
    campaign.measure = measure
    rows, status, started = [], 'failed', time.monotonic()
    atomic_json(OUT / 'status.json', {'status': 'running'})
    try:
        for sequence, variant in enumerate(opt.VARIANTS, 1):
            rows = [*rows, *group(variant, sequence)]
            atomic_json(OUT / 'requests.json', rows)
        winners = {model: opt.winner(rows, model) for model in ('qwen', 'inkling')}
        atomic_json(OUT / 'selection.json', winners)
        confirmation = ('inkling-base', 'qwen-mtp3', winners['inkling'], winners['qwen'])
        for sequence, variant in enumerate(confirmation, len(opt.VARIANTS) + 1):
            if time.monotonic() - started > 10800:
                raise TimeoutError('campaign search budget exhausted')
            rows = [*rows, *group(variant, sequence)]
            atomic_json(OUT / 'requests.json', rows)
        status = 'complete'
    finally:
        atomic_json(OUT / 'status.json', {'status': status, 'requests': len(rows),
            'elapsed_s': time.monotonic() - started, 'boot_id': boot})
        fault = list(OUT.glob('*/kernel-alert.json'))
        if not fault and active == 'active':
            audit.restore_comfy()
        atomic_json(OUT / 'after.json', {'host': runtime.snapshot(),
                    'kernel_alerts': [str(path) for path in fault]})


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()

"""Bounded same-checkpoint performance campaign; restore prior chat services."""
import argparse
import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import statistics
import re
import subprocess
import time

import httpx

from .aligned_bench import forum
from .aligned_profiles import MODEL, ROOT, VARIANTS, plan
from .aligned_runtime import command, managed_server
from .aligned_suite import chat_probes, fixed, history, sanity
from .qwen_service import prepare_comfy
from .runner import write_json

SCRIPT = ROOT/'runs/round3-20261107/upstream-sgbench/sgbench.sh'


async def metrics(url, path):
    async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
        response = await client.get(url+'/metrics')
        response.raise_for_status()
        path.write_text(response.text)


async def measure(url, directory, expanded):
    await sanity(url, directory/'sanity.json')
    await metrics(url, directory/'metrics-before.txt')
    fixed_result = await fixed(url, directory/'fixed.json')
    if not fixed_result['summary']['valid']:
        raise RuntimeError('fixed token count mismatch')
    for concurrency in ((1, 2, 4) if expanded else (1,)):
        await chat_probes(url, directory/f'streaming-c{concurrency}.json', concurrency=concurrency)
        for thinking in (None, False):
            prepare_comfy()
            path = directory/f'forum-c{concurrency}-{"default" if thinking is None else "off"}.json'
            result = await forum(url, 'qwen', SCRIPT, concurrency=concurrency, thinking=thinking,
                                 on_result=lambda data: write_json(path, data))
            if not result['summary']['valid']:
                raise RuntimeError(f'invalid forum suite {path.name}')
    if expanded:
        await history(url, directory/'history.json', [2048, 8192])
    await metrics(url, directory/'metrics-after.txt')


def verify_loader(variant, directory):
    log = (directory/'server.log').read_text(errors='replace')
    pattern = (r'\[language_model_only\].*skipped [1-9][0-9]* visual weights'
               if variant == 'sglang-off' else r"Using 'FLASHINFER_CUTEDSL' NvFp4 MoE backend")
    evidence = re.search(pattern, log)
    write_json(directory/'loader-evidence.json', {'verified': bool(evidence),
        'log_match': evidence.group(0) if evidence else None,
        'vision_source_contract': 'preparation/vision-exclusion-evidence.json; config and vLLM CLI language_model_only=true'})
    if not evidence:
        raise RuntimeError('loader did not confirm the claimed recipe; inspect server.log')


def attempt(variant, restart, out, config, expanded):
    directory = out/f'{variant}-r{restart}'
    launch = plan(variant, f'{variant}-r{restart}')
    try:
        with managed_server(launch, config, directory, out/'active-plan.json') as server:
            verify_loader(variant, directory)
            asyncio.run(measure(server.url, directory, expanded))
        result = {'variant': variant, 'restart': restart, 'status': 'ok', 'cleanup_ok': True}
    except Exception as exc:
        completion = directory/'completion.json'
        clean = completion.exists() and json.loads(completion.read_text()).get('shutdown_complete')
        result = {'variant': variant, 'restart': restart, 'status': 'failed',
                  'error': f'{type(exc).__name__}: {exc}', 'cleanup_ok': bool(clean)}
        write_json(out/f'{variant}-r{restart}-status.json', result)
        if not clean:
            raise
    write_json(out/f'{variant}-r{restart}-status.json', result)
    print(json.dumps(result), flush=True)
    return result


def check_restoration(out):
    active = out/'active-plan.json'
    if not active.exists():
        return
    name = json.loads(active.read_text())['name']
    if not re.fullmatch(r'thor-aligned-[a-z0-9-]+', name):
        raise RuntimeError('invalid active cleanup identity')
    directory = out/name.removeprefix('thor-aligned-')
    completion = directory/'completion.json'
    if not completion.exists() or not json.loads(completion.read_text()).get('shutdown_complete'):
        raise RuntimeError('benchmark cleanup unverified; refusing another model load')
    before, after = [json.loads((directory/f'host-{phase}.json').read_text()) for phase in ('before', 'after')]
    if any(before.get(key) != after.get(key) for key in ('gpu_power_control', 'min_free_kbytes')):
        raise RuntimeError('host policy cleanup unverified; refusing another model load')


@contextmanager
def pause_chat(out, restore_from=None):
    services = []
    for name in ('thor-qwen.service', 'thor-qwen-chat.service'):
        try:
            state = command(['systemctl', '--user', 'is-active', name]).strip()
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 3:
                raise
            state = 'inactive'
        if state in ('active', 'activating'):
            services = [*services, name]
    if restore_from is not None:
        saved = json.loads(Path(restore_from).read_text()).get('active')
        if (not isinstance(saved, list) or len(saved) != len(set(saved))
                or any(name not in ('thor-qwen.service', 'thor-qwen-chat.service') for name in saved)):
            raise ValueError('invalid original service restoration state')
        services = saved
    write_json(out/'services-before.json', {'active': services})
    prepare_comfy()
    try:
        command(['systemctl', '--user', 'stop', 'thor-qwen-chat.service', 'thor-qwen.service'], timeout=750)
        yield
    finally:
        try:
            check_restoration(out)
        except Exception as exc:
            write_json(out/'services-restored.json', {'services': services, 'start_requested': False,
                'reason': str(exc)})
            raise
        if services:
            command(['systemctl', '--user', 'start', *services], timeout=120)
        write_json(out/'services-restored.json', {'services': services, 'start_requested': True})


def run(out, config, variants, budget_s=10800):
    started, rows, failed = time.monotonic(), [], set()
    for restart in range(1, 4):
        for variant in variants:
            if variant in failed:
                continue
            if time.monotonic()-started >= budget_s:
                result = {'attempts': rows, 'budget_exhausted': True}
                write_json(out/'campaign.json', result)
                return result
            row = attempt(variant, restart, out, config, expanded=restart == 1)
            rows = [*rows, row]
            if row['status'] != 'ok':
                failed = failed | {variant}
            write_json(out/'campaign.json', {'attempts': rows, 'budget_exhausted': False})
    return {'attempts': rows, 'budget_exhausted': False}


def long_history(out, config, result, remaining_s):
    candidates = []
    for variant in ('r8b-off', 'r8b-mtp3', 'r8b-mtp4'):
        successes = [row for row in result['attempts'] if row.get('variant') == variant and row['status'] == 'ok']
        if len(successes) == 3:
            rates = [json.loads((out/f'{variant}-r{n}/fixed.json').read_text())['summary']['e2e_tps']
                     for n in (1, 2, 3)]
            candidates = [*candidates, (statistics.median(rates), variant)]
    if not candidates or remaining_s < 1800:
        write_json(out/'long-history-status.json', {'status': 'not-run', 'remaining_s': remaining_s,
            'reason': 'requires three successful restarts and at least 30 minutes remaining'})
        return
    variant = max(candidates)[1]
    directory = out/f'{variant}-long'
    launch = plan(variant, f'{variant}-long', context=262144)
    with managed_server(launch, config, directory, out/'active-plan.json') as server:
        verify_loader(variant, directory)
        asyncio.run(history(server.url, directory/'history.json', [2048, 8192, 32768, 131072]))
    write_json(out/'long-history-status.json', {'status': 'ok', 'variant': variant,
        'context': 262144, 'note': 'capacity probe; separate from the 16K-context comparisons'})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--restore-services-from', type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    if not (MODEL/'model.safetensors.index.json').exists():
        raise RuntimeError('verified flat checkpoint not prepared')
    if json.loads((MODEL/'config.json').read_text()).get('language_model_only') is not True:
        raise RuntimeError('shared checkpoint must explicitly exclude vision')
    config = {'models': {'qwen': {'artifacts': {'fp4': str(MODEL)}}},
              'limits': {'drop_caches': True, 'release_tolerance_gib': 3,
                         'release_timeout_s': 600, 'release_settle_s': 20,
                         'idle_unaccounted_bytes': 1993289728}}
    write_json(args.out/'lifecycle-config.json', {**config,
        'idle_reference_source': 'runs/round7-20261109-radixark/configs/sglang-fp4local-off-agent.chat.config.json',
        'memory_note': 'reusable nvmap cache credited only with no managed server; live guard uses MemAvailable'})
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'campaign stopped by signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    with pause_chat(args.out, restore_from=args.restore_services_from):
        started = time.monotonic()
        result = run(args.out, config, args.variants)
        long_history(args.out, config, result, 10800-(time.monotonic()-started))
    return 0 if result['attempts'] and all(row['status'] == 'ok' for row in result['attempts']) else 1


if __name__ == '__main__':
    raise SystemExit(main())

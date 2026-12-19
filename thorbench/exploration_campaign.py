"""Bounded experiments using existing engine paths; unsupported work is deferred."""
import argparse
from contextlib import contextmanager
import asyncio
import hashlib
import json
from pathlib import Path
import re
import signal
import subprocess
import time

from .aligned_campaign import pause_chat, verify_loader, metrics
from .aligned_profiles import MODEL, ROOT, plan
from .aligned_runtime import command, managed_server
from .aligned_suite import sanity, fixed
from .exploration import workloads
from .qwen_service import prepare_comfy
from .runner import write_json

VARIANTS = (('baseline',3,8192,0.5), ('mtp1',1,8192,0.5), ('mtp2',2,8192,0.5),
            ('mtp4',4,8192,0.5), ('batch4096',3,4096,0.5), ('ple1',3,8192,1.0),
            ('baseline-repeat',3,8192,0.5))


def launch(name, k, batch, ple):
    if (not re.fullmatch(r'[a-z0-9-]+', name) or k not in (1,2,3,4)
            or batch not in (4096,8192) or ple not in (0.5,1.0)):
        raise ValueError('unsupported exploration profile')
    source = plan('r8b-mtp3', 'explore-'+name, context=262144)
    args = source['argv']
    replacements = {'--speculative-config': json.dumps({'method':'mtp','num_speculative_tokens':k}),
                    '--max-num-batched-tokens': str(batch)}
    adjusted = [replacements.get(args[i-1], item) if i else item for i, item in enumerate(args)]
    adjusted = [f'VLLM_PLE_DISK_CACHE_GB={ple}' if item.startswith('VLLM_PLE_DISK_CACHE_GB=')
                else item for item in adjusted]
    return {**source, 'argv': adjusted, 'exploration': {'name':name, 'k':k,'batch':batch,'ple_gib':ple},
            'differences_from_primary': 'context262144 for every variant; controlled workloads, not public sgbench'}


@contextmanager
def pause_comfy(out):
    unit = 'thor-comfyui-local.service'
    try:
        active = command(['systemctl','--user','is-active',unit]).strip() == 'active'
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 3:
            raise
        active = False
    write_json(out/'comfy-before.json', {'active':active})
    prepare_comfy()
    try:
        if active:
            command(['systemctl','--user','stop',unit], timeout=120)
        yield
    finally:
        if active:
            command(['systemctl','--user','start',unit], timeout=120)
        write_json(out/'comfy-restored.json', {'start_requested':active})


async def measure(url, directory):
    await sanity(url, directory/'sanity.json')
    await metrics(url, directory/'metrics-before.txt')
    result = await fixed(url, directory/'fixed.json', cache_salt='exploration-fixed')
    if not result['summary']['valid']:
        raise RuntimeError('fixed-token validation failed')
    await metrics(url, directory/'metrics-after-fixed.txt')
    result = await workloads(url, directory)
    await metrics(url, directory/'metrics-after.txt')
    return result


def attempt(spec, config, out):
    name, *settings = spec
    launch_plan = launch(name, *settings)
    directory = out/('explore-'+name)
    try:
        with managed_server(launch_plan, config, directory, out/'active-plan.json') as server:
            verify_loader('r8b-mtp3', directory)
            result = asyncio.run(measure(server.url, directory))
        row = {'name':name, 'status':'ok', 'summary':result}
    except Exception as exc:
        row = {'name':name, 'status':'failed', 'error':f'{type(exc).__name__}: {exc}'}
        completion = directory/'completion.json'
        if not completion.exists() or not json.loads(completion.read_text()).get('shutdown_complete'):
            write_json(out/(name+'-status.json'), row)
            raise
    write_json(out/(name+'-status.json'), row)
    print(json.dumps(row), flush=True)
    return row


def run(out, budget_s=5400):
    if not (MODEL/'model.safetensors.index.json').exists():
        raise RuntimeError('prepared model missing')
    if json.loads((MODEL/'config.json').read_text()).get('language_model_only') is not True:
        raise RuntimeError('vision exclusion contract failed')
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT/'runs/thor-aligned-20261117/measurements-isolated/lifecycle-config.json').read_text())
    write_json(out/'lifecycle-config.json', config)
    sources = [ROOT/'thorbench'/name for name in ('exploration.py','exploration_campaign.py',
        'aligned_runtime.py','aligned_profiles.py','aligned_bench.py','aligned_suite.py')]
    write_json(out/'manifest.json', {'variants':VARIANTS, 'budget_s':budget_s,
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'mode':'exploratory, one restart per variant plus baseline return; no default promotion'})
    started, rows = time.monotonic(), []
    with pause_comfy(out):
        with pause_chat(out):
            for spec in VARIANTS:
                if time.monotonic()-started >= budget_s:
                    break
                row = attempt(spec, config, out)
                rows = [*rows,row]
                write_json(out/'campaign.json', {'attempts':rows, 'elapsed_s':time.monotonic()-started})
                if spec[0] == 'baseline' and row['status'] != 'ok':
                    raise RuntimeError('baseline failed; fix measurement before trying variants')
    write_json(out/'finished.json', {'attempts':len(rows), 'elapsed_s':time.monotonic()-started,
        'all_requested_attempted':len(rows) == len(VARIANTS), 'services_start_requested':True})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'exploration interrupted by {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    run(args.out)


if __name__ == '__main__':
    main()

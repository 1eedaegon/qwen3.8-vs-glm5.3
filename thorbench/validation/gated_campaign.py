"""Six independent starts for generation-relative C4 interference; old data stays frozen."""
import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import signal

import httpx

from ..aligned_campaign import metrics, verify_loader
from ..aligned_runtime import managed_server
from .backend import LIFECYCLE, ThorBackend, launch_group
from .campaign import run_campaign
from .gated import run_case
from .matrix import cases
from .records import atomic_json
from .report import generate
from .traces import builtin_trace


def specification():
    selected = [asdict(c) for c in cases() if c.family == 'mixed' and c.phase == 'warm'
                and c.arrival_s == 1 and c.concurrency == 4]
    recipes = ('m3-b8192', 'm3-b4096')
    groups = [{'id': f'r{restart}-gate-{recipe}', 'restart': restart, 'recipe': recipe,
               'cases': [{**c, 'id': 'gate-'+c['id'], 'group': 'gate-'+recipe,
                          'arrival_reference': 'all-short-first-generation'} for c in selected if c['recipe'] == recipe]}
              for restart in range(1, 4) for recipe in (recipes if restart % 2 else tuple(reversed(recipes)))]
    return {'schema_version': 1, 'protocol': 'generation-relative-v1', 'restarts': 3,
            'samples': 3, 'soak_seconds': 300, 'request_timeout_s': 600,
            'trace': builtin_trace(), 'case_count': 6, 'groups': groups,
            'note': 'Warm conditions only; not replacements for request-start-relative fresh cases.'}


async def measure(url, group, directory, options):
    rows = []
    async with httpx.AsyncClient(base_url=url, timeout=options.request_timeout, trust_env=False,
                                 limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for case in group['cases']:
            path = directory/'cases'/case['id']
            path.mkdir(parents=True, exist_ok=False)
            await metrics(url, path/'metrics-before.txt')
            async with asyncio.timeout(options.timeout()):
                row = await run_case(client, case, path, options)
            await metrics(url, path/'metrics-after.txt')
            rows = [*rows, row]
    return rows


class GatedBackend(ThorBackend):
    def __init__(self, trace, packaged=False):
        super().__init__(trace)
        self.packaged = packaged

    def preflight(self):
        base = super().preflight()
        if not self.packaged:
            return base
        from ..packaged_qwen import image_id
        from .records import digest_files
        root = Path(__file__).resolve().parents[1]
        return {**base, 'packaged_image_id': image_id(),
                'packaged_source_sha256': digest_files([root/'packaged_qwen.py', root/'packaged_entry.py'])}

    def attempt(self, group, session, options):
        spec = launch_group(group)
        if self.packaged:
            from ..packaged_qwen import embedded_plan, image_id
            spec = embedded_plan(spec, image_id())
        directory = session/spec['name'].removeprefix('thor-aligned-')
        config = json.loads(LIFECYCLE.read_text())
        with managed_server(spec, config, directory, session/'active-plan.json') as server:
            verify_loader('r8b-mtp3', directory)
            rows = asyncio.run(measure(server.url, group, directory, options))
        complete = json.loads((directory/'completion.json').read_text())
        if complete.get('memory_abort') or complete.get('failure') or not complete.get('shutdown_complete'):
            raise RuntimeError('follow-up failed memory/cleanup verification')
        return {'directory': str(directory), 'cases': rows}


def report(out):
    status = generate(out)
    note = ('**GENERATION-RELATIVE follow-up: arrival1s means1s after ALL short streams produced a token. '
            'Warm conditions only. Do not merge with the original request-start-relative campaign.**\n\n')
    path = Path(out)/'report/README.md'
    path.write_text(note+path.read_text())
    atomic_json(Path(out)/'report/summary.json', {**status, 'protocol': 'generation-relative-v1'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--packaged', action='store_true')
    args = parser.parse_args()
    spec = specification()
    def interrupt(*_):
        raise KeyboardInterrupt('follow-up interrupted')
    signal.signal(signal.SIGTERM, interrupt)
    state = run_campaign(args.out, spec, resume=args.resume, budget_s=14400,
                         backend=GatedBackend(spec['trace'], args.packaged), report=report)
    print(json.dumps({'status': state['status']}), flush=True)
    return 0 if state['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())

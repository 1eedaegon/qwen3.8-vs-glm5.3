"""Thor-only adapter. All lifecycle effects are isolated from offline planning."""
import asyncio
from contextlib import contextmanager
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import time

import httpx

from ..aligned_campaign import check_restoration, metrics, pause_chat, verify_loader
from ..aligned_profiles import MODEL, ROOT, PREP, overlay_mounts
from ..aligned_runtime import command, managed_server
from ..exploration_campaign import launch
from ..qwen_service import prepare_comfy
from .matrix import RECIPES
from .records import atomic_json, digest_files
from .workloads import BudgetExhausted, run_case

LIFECYCLE = ROOT/'runs/thor-aligned-20261117/measurements-isolated/lifecycle-config.json'
COMPETING_UNITS = ('thor-qwen-benchmark.service', 'thor-qwen-profile-benchmark.service',
                   'thor-aligned-benchmark.service', 'thor-aligned-followup.service')


def launch_group(group):
    k, batch, cache = RECIPES[group['recipe']]
    result = launch('v82-'+group['id'], k, batch, .5)
    return {**result, 'argv': [*result['argv'],
                              '--enable-prefix-caching' if cache else '--no-enable-prefix-caching'],
            'validation': {'recipe': group['recipe'], 'prefix_cache': cache}}


def active(unit):
    try:
        return command(['systemctl', '--user', 'is-active', unit]).strip() in ('active', 'activating')
    except subprocess.CalledProcessError as exc:
        if exc.returncode not in (3, 4):
            raise
        return False


def required_endpoints(session):
    saved = session/'services-before.json'
    units = json.loads(saved.read_text())['active'] if saved.exists() else []
    mapping = {'thor-qwen.service': ('qwen', 'http://127.0.0.1:18080/v1/models'),
               'thor-qwen-chat.service': ('chat', 'http://127.0.0.1:18780/')}
    endpoints = dict(mapping[u] for u in units)
    if json.loads((session/'comfy-before.json').read_text())['active']:
        endpoints = {**endpoints, 'comfy': 'http://127.0.0.1:8188/system_stats'}
    return endpoints


def verify_restoration(session, timeout=600):
    endpoints, deadline = required_endpoints(session), time.monotonic()+timeout
    checks = {}
    with httpx.Client(timeout=3, trust_env=False) as client:
        while time.monotonic() < deadline:
            checks = {}
            for name, url in endpoints.items():
                try:
                    checks = {**checks, name: client.get(url).status_code}
                except httpx.HTTPError as exc:
                    checks = {**checks, name: type(exc).__name__}
            if all(value == 200 for value in checks.values()):
                break
            time.sleep(2)
        passed = all(value == 200 for value in checks.values()) and set(checks) == set(endpoints)
        reply = None
        if passed and 'qwen' in endpoints:
            try:
                response = client.post('http://127.0.0.1:18080/v1/chat/completions', timeout=45,
                    json={'model': 'qwen', 'messages': [{'role': 'user', 'content': '2+2는? 숫자만 답해.'}],
                          'temperature': 0, 'max_tokens': 128, 'chat_template_kwargs': {'enable_thinking': False}})
                response.raise_for_status()
                reply = response.json()['choices'][0]['message'].get('content', '')
                passed = reply.strip() == '4'
            except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                reply, passed = f'{type(exc).__name__}: {exc}', False
    atomic_json(session/'restoration.json', {'verified': passed, 'http': checks,
                'qwen_reply': reply, 'verified_at': time.time()})
    if not passed:
        raise RuntimeError('service restoration readiness failed; see restoration.json')


@contextmanager
def paused_services(session):
    comfy = active('thor-comfyui-local.service')
    atomic_json(session/'comfy-before.json', {'active': comfy})
    atomic_json(session/'restoration.json', {'verified': True, 'no_services_changed': True})
    prepare_comfy()
    try:
        atomic_json(session/'restoration.json', {'verified': False, 'phase': 'pausing'})
        if comfy:
            command(['systemctl', '--user', 'stop', 'thor-comfyui-local.service'], timeout=120)
        with pause_chat(session):
            yield
    finally:
        # Do not reload even Comfy if model cleanup/host policy is unverified.
        check_restoration(session)
        if comfy:
            command(['systemctl', '--user', 'start', 'thor-comfyui-local.service'], timeout=120)
        verify_restoration(session)


async def measure_group(url, group, trace, directory, options):
    rows = []
    async with httpx.AsyncClient(base_url=url, timeout=options.request_timeout, trust_env=False,
                                 limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for case in group['cases']:
            options.timeout()
            path = directory/'cases'/case['id']
            path.mkdir(parents=True, exist_ok=False)
            await metrics(url, path/'metrics-before.txt')
            try:
                # Bound tokenization and inter-arrival waits as well as generation.
                remaining = options.timeout() if options.deadline is not None else None
                async with asyncio.timeout(remaining):
                    row = await run_case(client, case, trace, path, options)
            except TimeoutError as exc:
                raise BudgetExhausted('invocation deadline during workload') from exc
            await metrics(url, path/'metrics-after.txt')
            rows = rows + [row]
    return rows


class ThorBackend:
    def __init__(self, trace):
        self.trace = trace

    def preflight(self):
        from .report import plotting
        plotting()  # Missing plotting dependencies fail before services stop.
        if not (MODEL/'model.safetensors.index.json').exists():
            raise RuntimeError('prepared FP4 model is missing')
        if json.loads((MODEL/'config.json').read_text()).get('language_model_only') is not True:
            raise RuntimeError('language-only model contract failed')
        source = launch_group({'id': 'preflight', 'recipe': 'm3-b8192'})
        files = [*Path(__file__).parent.glob('*.py'),
                 *(ROOT/'thorbench'/n for n in ('aligned_runtime.py', 'aligned_profiles.py',
                   'aligned_campaign.py', 'aligned_bench.py', 'aligned_suite.py', 'exploration.py',
                   'exploration_campaign.py', 'runtime.py', 'qwen_service.py', 'containers.py', 'runner.py')),
                 *map(Path, overlay_mounts().values()), MODEL/'config.json',
                 MODEL/'model.safetensors.index.json', PREP/'assets/draft_vocab_code_47149.npy', LIFECYCLE,
                 ROOT/'flake.lock', ROOT/'flake.nix', ROOT/'pyproject.toml']
        return {'mode': 'thor', 'image_id': source['image_id'], 'model_revision': source['model_revision'],
                'model': str(MODEL), 'base_launch': source['argv'], 'sha256': digest_files(files),
                'software': {'python': platform.python_version(), 'httpx': version('httpx'),
                             'matplotlib': version('matplotlib')},
                'lifecycle': json.loads(LIFECYCLE.read_text())}

    @contextmanager
    def lock(self):
        path = Path.home()/'.cache/thorbench/qwen-profile.lock'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('another benchmark/profile operation owns qwen-profile.lock') from exc
            if any(active(unit) for unit in COMPETING_UNITS):
                raise RuntimeError('another benchmark unit is active')
            yield

    def validate_previous(self, out, state):
        for name in state['invocations']:
            session = out/'invocations'/name
            check_restoration(session)
            verified = session/'restoration.json'
            if not verified.exists() or not json.loads(verified.read_text()).get('verified'):
                raise RuntimeError(f'unverified restoration in {session}; inspect cleanup and restore services before resume')

    def paused(self, session):
        return paused_services(session)

    def attempt(self, group, session, options):
        spec = launch_group(group)
        directory = session/spec['name'].removeprefix('thor-aligned-')
        config = json.loads(LIFECYCLE.read_text())
        with managed_server(spec, config, directory, session/'active-plan.json') as server:
            verify_loader('r8b-mtp3', directory)
            results = asyncio.run(measure_group(server.url, group, self.trace, directory, options))
        completion = json.loads((directory/'completion.json').read_text())
        if (completion.get('memory_abort') or completion.get('failure')
                or not completion.get('shutdown_complete')):
            raise RuntimeError('memory guard, server failure or cleanup failure invalidated the group')
        return {'directory': str(directory), 'cases': results}

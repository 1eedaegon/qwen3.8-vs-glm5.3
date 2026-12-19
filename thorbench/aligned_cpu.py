"""Single-server CPU-minimum A/B/A probe using the audited clock transaction."""
import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import signal

from .aligned_campaign import pause_chat, verify_loader
from .aligned_profiles import ROOT, VLLM, plan
from .aligned_runtime import managed_server
from .aligned_suite import fixed
from .runner import write_json


def adapt_helper(source, old_image):
    commands = source['helper_argv']
    if any(argv.count(old_image) != 1 for argv in commands.values()):
        raise ValueError('expected exactly one pinned helper image per action')
    return {**source, 'helper_argv': {
        action: [VLLM if arg == old_image else arg for arg in argv]
        for action, argv in commands.items()}, 'benchmark_argv': [],
        'benchmark_profile': {'workload': 'aligned-fixed-CPU-ABA', 'server_restarts': 1},
        'helper_image_note': 'Same audited stdlib helper and sandbox; use locally pinned vLLM Python image.'}


def load_driver():
    path = ROOT/'runs/round3-20261107/cpu-clock-experiment/run.py'
    expected = '67e2bfc55a0f8c94ca61afcd588881f97b83c61082c77fda223a1db618b1308a'
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError('audited CPU driver source hash mismatch')
    spec = importlib.util.spec_from_file_location('aligned_clock_driver', path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def prepare_driver(out, source):
    driver = load_driver()
    original = driver._prepare(out/'cpu-clock', source, 18090)
    # UMask0077 creates0600; cap-drop=ALL root needs its supplementary group's read bit.
    Path(original['helper_copy']).chmod(0o640)
    helper = adapt_helper(original, driver.IMAGE)
    write_json(out/'cpu-clock/manifest.json', helper)
    driver._preflight(helper)
    driver._helper('snapshot', helper)
    return driver, helper


async def phase(url, out, name):
    result = await fixed(url, out/f'{name}.json', cache_salt='aligned-cpu-'+name)
    rows = [*result['warmups'], *result['requests']]
    if (not result['summary']['valid'] or not rows
            or any(type(row.get('cached_tokens')) is not int or row['cached_tokens'] != 0 for row in rows)):
        raise RuntimeError('CPU comparison requires valid token counts and zero reported cache hits')
    return result


def compare(url, out, driver, helper):
    try:
        asyncio.run(phase(url, out, 'prime'))
        baseline = asyncio.run(phase(url, out, 'baseline'))
        applied = driver._helper('apply', helper)
        write_json(out/'cpu-applied.json', applied)
        boosted = asyncio.run(phase(url, out, 'boosted'))
    finally:
        restored = driver._helper('restore', helper)
        write_json(out/'cpu-restored.json', restored)
    final = asyncio.run(phase(url, out, 'restored'))
    result = {'cpu_restore_verified': True,
        'phases': {name: value['summary'] for name, value in
                   [('baseline', baseline), ('boosted', boosted), ('restored', final)]},
        'note': 'Exploratory A/B/A in one server; not three independent restarts. Priming excluded.'}
    write_json(out/'cpu-comparison.json', result)
    return result


def run(out, variant, source):
    config = json.loads(source.read_text())
    out.mkdir(parents=True, exist_ok=False)
    with pause_chat(out):
        driver, helper = prepare_driver(out, source)
        launch = plan(variant, variant+'-cpu')
        directory = out/(variant+'-cpu')
        with managed_server(launch, config, directory, out/'active-plan.json') as server:
            verify_loader(variant, directory)
            compare(server.url, directory, driver, helper)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variant', choices=('r8b-mtp3', 'r8b-mtp4'), required=True)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args(argv)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'CPU probe stopped by signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    run(args.out, args.variant, args.source)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""Resume only after diagnosed cache-capacity rejection, preserving Qwen evidence."""
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import time

import httpx
from thorbench.validation.records import atomic_json

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('experiment', OUT / 'experiment.py')
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


def main():
    before = json.loads((OUT / 'before.json').read_text())
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != before['boot_id']:
        raise RuntimeError('boot changed; manual investigation required')
    if list(OUT.glob('*/kernel-alert.json')):
        raise RuntimeError('kernel fault requires investigation')
    rows = json.loads((OUT / 'requests.json').read_text())
    if len(rows) != 24 or not all(r['valid'] for r in rows):
        raise RuntimeError('unexpected completed evidence')
    for group in ('01-qwen-r1', '02-qwen-r2'):
        shutdown = json.loads((OUT / group / 'shutdown.json').read_text())
        if shutdown['memory_abort'] or not shutdown['container_absent']:
            raise RuntimeError('unclean prior group')
    failed = OUT / '03-inkling-r3'
    log = (failed / 'server.log').read_text()
    if '17.77 GiB KV cache is needed' not in log or (failed / 'ready.json').exists():
        raise RuntimeError('not the diagnosed startup rejection')
    with httpx.Client(timeout=5, trust_env=False) as client:
        queue = client.get('http://127.0.0.1:8188/queue').raise_for_status().json()
    if queue.get('queue_running') or queue.get('queue_pending'):
        raise RuntimeError('ComfyUI queue busy')
    failed.rename(OUT / 'failed-03-inkling-kv8')
    (OUT / 'status.json').rename(OUT / 'initial-status.json')
    protocol = json.loads((OUT / 'protocol.json').read_text())
    atomic_json(OUT / 'protocol.json', {**protocol, 'kv_pool_gib': {'qwen': 8, 'inkling': 20},
        'revision': 'Inkling batch8192 requires >=17.77GiB planned cache; retry with20GiB'})
    atomic_json(OUT / 'resume-host.json', exp.runtime.snapshot())
    subprocess.run(['systemctl', '--user', 'stop', 'thor-comfyui-local.service'], check=True, timeout=180)
    exp.campaign.measure = exp.measure
    status, started = 'failed', time.monotonic()
    atomic_json(OUT / 'status.json', {'status': 'running', 'requests': 24})
    try:
        for sequence, variant in enumerate(exp.opt.VARIANTS[2:], 3):
            rows = [*rows, *exp.group(variant, sequence)]
            atomic_json(OUT / 'requests.json', rows)
        winners = {model: exp.opt.winner(rows, model) for model in ('qwen', 'inkling')}
        atomic_json(OUT / 'selection.json', winners)
        for sequence, variant in enumerate(('inkling-base', 'qwen-mtp3', winners['inkling'], winners['qwen']), 6):
            rows = [*rows, *exp.group(variant, sequence)]
            atomic_json(OUT / 'requests.json', rows)
        status = 'complete'
    finally:
        atomic_json(OUT / 'status.json', {'status': status, 'requests': len(rows),
                    'resume_elapsed_s': time.monotonic() - started, 'boot_id': before['boot_id']})
        fault = list(OUT.glob('*/kernel-alert.json'))
        if not fault and before['comfy_active'] == 'active':
            exp.audit.restore_comfy()
        atomic_json(OUT / 'after.json', {'host': exp.runtime.snapshot(),
                    'kernel_alerts': [str(path) for path in fault]})


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()

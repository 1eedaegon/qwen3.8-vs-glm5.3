"""Pinned Inkling 2 Mini preparation and bounded serving on Jetson Thor."""
import json
import os
from pathlib import Path
import signal
import sys

from . import container_bootstrap as bootstrap
from . import packaged_entry as guard
from . import inkling_patches as patches

SETTINGS_ROOT = Path(__file__).parent
MODEL = 'thinkingmachines/Inkling-2-Mini'
KV_BYTES = 8 * 2**30


def configuration(data, environment):
    profile = environment.get('THOR_PROFILE', 'baseline')
    if profile not in ('baseline', 'dspark'):
        raise ValueError('THOR_PROFILE must be baseline or dspark')
    cache = Path(data)/'cache'
    argv = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
            '--model', str(Path(data)/'model'), '--served-model-name', 'inkling',
            '--host', '0.0.0.0', '--port', '8000', '--dtype', 'bfloat16',
            '--max-model-len', '32768', '--max-num-seqs', '1',
            '--max-num-batched-tokens', '2048',
            '--kv-cache-memory-bytes', str(KV_BYTES),
            '--gpu-memory-utilization', '0.6', '--kv-cache-dtype', 'auto',
            '--language-model-only', '--enable-auto-tool-choice',
            '--tool-call-parser', 'inkling', '--reasoning-parser', 'inkling']
    if profile == 'dspark':
        argv = [*argv, '--speculative-config', json.dumps({
            'method': 'dspark', 'num_speculative_tokens': 7,
            'draft_sample_method': 'probabilistic'})]
    env = {**environment, 'HF_HUB_OFFLINE': '1', 'HF_HOME': str(Path(data)/'hf'),
           'XDG_CACHE_HOME': str(cache), 'CUDA_CACHE_PATH': str(cache/'cuda'),
           'FLASHINFER_WORKSPACE_BASE': str(cache/'flashinfer'),
           'HUMMING_CACHE_DIR': str(cache/'humming'),
           'TRITON_CACHE_DIR': str(cache/'triton'), 'VLLM_CACHE_ROOT': str(cache/'vllm'),
           'VLLM_USE_BREAKABLE_CUDAGRAPH': '1', 'MJOLNIR_LM_HEAD': '',
           'MJOLNIR_DRAFT_VOCAB': ''}
    return argv, env


def prepare(data, manifest):
    files = bootstrap.validate_manifest(manifest)
    names = {row['path'] for row in files}
    required = {'mtp.safetensors', 'tiktoken/tokenizer.model', 'hf_quant_config.json'}
    if manifest['repo'] != MODEL or not required <= names:
        raise ValueError('expected complete Inkling 2 Mini checkpoint including drafter')
    model = bootstrap.safe_file(data, 'model')
    bootstrap.ensure_files(model, manifest, bootstrap.hub_fetch, bootstrap.DISK_RESERVE)
    return model


def run(data, manifest, environment, action):
    if action not in ('serve', 'prepare'):
        raise ValueError('THOR_ACTION must be serve or prepare')
    argv, env = configuration(data, environment)
    if action == 'serve' and guard.available() < guard.MIN_AVAILABLE:
        raise RuntimeError('insufficient host memory: need at least8GiB available')
    with bootstrap.model_lock(data):
        model = prepare(data, manifest)
        print(json.dumps({'prepared': str(model), 'revision': manifest['revision'],
                          'profile': environment.get('THOR_PROFILE', 'baseline')}), flush=True)
        if action == 'prepare':
            return 0
        receipt = patches.install()
        bootstrap.atomic_json(bootstrap.safe_file(data, 'runtime-patch.json'), receipt)
        print(json.dumps(receipt), flush=True)
        return guard.supervise(argv, env)


def main():
    def interrupted(*_):
        raise KeyboardInterrupt('container preparation interrupted')
    prior = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        manifest = json.loads((SETTINGS_ROOT/'model-lock.json').read_text())
        return run(Path('/data'), manifest, dict(os.environ), os.environ.get('THOR_ACTION', 'serve'))
    except KeyboardInterrupt:
        print('Stopped; rerun to resume preparation.', file=sys.stderr)
        return 130
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        print(f'Inkling startup failed: {exc}', file=sys.stderr)
        return 1
    finally:
        for sig, handler in prior.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())

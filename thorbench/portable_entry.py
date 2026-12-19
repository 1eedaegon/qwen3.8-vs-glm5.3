"""One container command: prepare a pinned model in /data, then serve it."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys

from . import container_bootstrap as bootstrap
from . import packaged_entry as guard

SETTINGS_ROOT = Path('/opt/thor/portable')


def runtime_configuration(settings, model, data, environment):
    replacements = {'--model': str(model)}
    args = [replacements.get(settings['argv'][i-1], value) if i else value
            for i, value in enumerate(settings['argv'])]
    cache = Path(data)/'cache'
    env = {**environment, 'XDG_CACHE_HOME': str(cache), 'HF_HOME': str(Path(data)/'hf'),
           'CUDA_CACHE_PATH': str(cache/'cuda'), 'FLASHINFER_WORKSPACE_BASE': str(cache/'flashinfer'),
           'HF_HUB_OFFLINE': '1'}
    return guard.configuration([], {**settings, 'argv': args}, env)


def run(data, manifest, settings, environment, prepare_only):
    if environment.get('THOR_PROFILE', 'balanced') not in ('balanced', 'responsive'):
        raise ValueError('THOR_PROFILE must be balanced or responsive')
    if not prepare_only and guard.available() < guard.MIN_AVAILABLE:
        raise RuntimeError('insufficient host memory: need at least8GiB MemAvailable before startup')
    with bootstrap.model_lock(data):
        model = bootstrap.prepare_model(data, manifest)
        if prepare_only:
            print(json.dumps({'prepared': str(model), 'revision': manifest.get('revision')}), flush=True)
            return 0
        argv, env = runtime_configuration(settings, model, data, environment)
        print(f'Model prepared; starting Qwen {environment.get("THOR_PROFILE", "balanced")}', flush=True)
        return guard.supervise(argv, env)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    def interrupted(*_):
        raise KeyboardInterrupt('container preparation interrupted')
    prior = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        manifest = json.loads((SETTINGS_ROOT/'model-lock.json').read_text())
        settings = json.loads((SETTINGS_ROOT/'defaults.json').read_text())
        return run(Path('/data'), manifest, settings, dict(os.environ), args.prepare_only)
    except KeyboardInterrupt:
        print('Stopped; rerun the same command to resume model preparation.', file=sys.stderr)
        return 130
    except (RuntimeError, ValueError, OSError) as exc:
        print(f'Thor startup failed: {exc}', file=sys.stderr)
        return 1
    finally:
        for sig, handler in prior.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())

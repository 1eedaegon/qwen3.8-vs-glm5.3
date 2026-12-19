"""Container-local defaults and an owned-process MemAvailable guard (stdlib only)."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

MIN_AVAILABLE = 8 * 2**30


def available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable is unavailable')


def configuration(arguments, settings, environment):
    profile = environment.get('THOR_PROFILE', 'balanced')
    if profile not in ('balanced', 'responsive'):
        raise ValueError('THOR_PROFILE must be balanced or responsive')
    argv = list(arguments or settings['argv'])
    if not arguments and profile == 'responsive':
        index = argv.index('--max-num-batched-tokens') + 1
        argv = [*argv[:index], '4096', *argv[index+1:]]
    return [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', *argv], {**settings['env'], **environment}


def stop_owned(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=35)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
    except ProcessLookupError:
        process.wait(timeout=10)


def supervise(argv, environment):
    if available() < MIN_AVAILABLE:
        raise RuntimeError('less than8GiB host MemAvailable before startup')
    process = subprocess.Popen(argv, env=environment, start_new_session=True)
    stopping = False
    def interrupted(*_):
        nonlocal stopping
        stopping = True
    prior = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        while process.poll() is None:
            if stopping:
                return 130
            if available() < MIN_AVAILABLE:
                print('Thor memory guard: host MemAvailable below8GiB; stopping owned server', file=sys.stderr, flush=True)
                return 137
            time.sleep(.5)
        return process.returncode if process.returncode >= 0 else 128-process.returncode
    finally:
        stop_owned(process)
        for sig, handler in prior.items():
            signal.signal(sig, handler)


def main():
    settings = json.loads(Path('/opt/thor/defaults.json').read_text())
    argv, environment = configuration(sys.argv[1:], settings, dict(os.environ))
    return supervise(argv, environment)


if __name__ == '__main__':
    raise SystemExit(main())

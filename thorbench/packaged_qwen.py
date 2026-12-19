"""Build a local pinned image and launch it through the established host lifecycle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import time

from .aligned_profiles import PREP, ROOT, VLLM, overlay_mounts, vllm_args
from .aligned_runtime import command, managed_server
from .exploration_campaign import launch
from .validation.backend import LIFECYCLE, ThorBackend
from .validation.records import atomic_json
from .validation.traces import builtin_trace

RECEIPT = ROOT/'runs/thor-followup-20261121/image.json'
TAG = 'thor-qwen:r8b-20261121'


def base_launch():
    return launch('packaged-build', 3, 8192, .5)


def prepare_context(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    files = []
    for target, source in overlay_mounts().items():
        relative = Path(target).relative_to('/usr/local/lib/python3.12/dist-packages')
        destination = out/'overlay'/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        files = [*files, {'target': target, 'sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest()}]
    (out/'assets').mkdir()
    shutil.copyfile(PREP/'assets/draft_vocab_code_47149.npy', out/'assets/draft_vocab_code_47149.npy')
    shutil.copyfile(ROOT/'thorbench/packaged_entry.py', out/'entry.py')
    args = base_launch()['argv']
    env = dict(args[i+1].split('=', 1) for i, arg in enumerate(args) if arg == '-e')
    server = vllm_args('r8b-mtp3', 4, 262144)
    server = [('/model' if i and server[i-1] == '--model' else v) for i, v in enumerate(server)]
    server += ['--enable-prefix-caching', '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder']
    atomic_json(out/'defaults.json', {'argv': server, 'env': env})
    atomic_json(out/'overlays.json', {'base': VLLM, 'files': files})
    out.joinpath('Dockerfile').write_text(
        f'FROM {VLLM}\nCOPY overlay/ /usr/local/lib/python3.12/dist-packages/\n'
        'COPY assets/ /opt/qwen4exp/\nCOPY entry.py defaults.json overlays.json /opt/thor/\n'
        'LABEL org.opencontainers.image.title="Thor Qwen validated recipe candidate"\n'
        'ENTRYPOINT ["python3", "/opt/thor/entry.py"]\nCMD []\nSTOPSIGNAL SIGTERM\n')
    return out


def build(out):
    prepare_context(out)
    subprocess.run(['docker', 'build', '--pull=false', '-t', TAG, str(out)], check=True)
    image_id = command(['docker', 'image', 'inspect', '--format', '{{.Id}}', TAG]).strip()
    atomic_json(RECEIPT, {'image': TAG, 'image_id': image_id, 'base': VLLM,
                'context': str(Path(out).resolve()), 'built_at': time.time(),
                'files': {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(Path(out).rglob('*')) if p.is_file()}})
    return image_id


def embedded_plan(source, image_id):
    argv, clean, index = source['argv'], [], 0
    while index < len(argv):
        value = argv[index]
        if value == '--entrypoint':
            # Original launch tail is python3 IMAGE -m vllm... FLAGS.
            clean += ['--entrypoint', 'python3', image_id, '/opt/thor/entry.py', *argv[index+5:]]
            break
        if value in ('--mount', '-v'):
            mount = argv[index+1]
            if ('dst=/usr/local/lib/python3.12/dist-packages/' in mount or ':/opt/qwen4exp:' in mount):
                index += 2
                continue
        clean.append(value)
        index += 1
    return {**source, 'argv': clean, 'image_id': image_id, 'packaged': True}


def image_id():
    receipt = json.loads(RECEIPT.read_text())
    actual = command(['docker', 'image', 'inspect', '--format', '{{.Id}}', receipt['image_id']]).strip()
    if actual != receipt['image_id']:
        raise RuntimeError('packaged image identity mismatch')
    return actual


def serve(profile):
    batch = {'balanced': 8192, 'responsive': 4096}[profile]
    backend = ThorBackend(builtin_trace())
    with backend.lock():
        plan = embedded_plan(launch('serve-'+str(time.time_ns()), 3, batch, .5), image_id())
        plan = {**plan, 'argv': [*plan['argv'], '--enable-prefix-caching',
                     '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder']}
        out = ROOT/'runs'/('thor-container-'+str(time.time_ns()))
        out.mkdir(mode=0o700)
        with backend.paused(out):
            directory = out/plan['name'].removeprefix('thor-aligned-')
            with managed_server(plan, json.loads(LIFECYCLE.read_text()), directory, out/'active-plan.json') as server:
                print(f'Qwen {profile} ready: {server.url}/v1', flush=True)
                while server.proc.poll() is None:
                    time.sleep(1)
                raise RuntimeError(f'Qwen container exited: {server.proc.returncode}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'balanced', 'responsive'))
    parser.add_argument('--out', type=Path, default=ROOT/'runs/thor-followup-20261121/image-context')
    args = parser.parse_args()
    def interrupt(*_):
        raise KeyboardInterrupt('packaged Qwen interrupted')
    signal.signal(signal.SIGTERM, interrupt)
    if args.action == 'build':
        print(build(args.out))
    else:
        serve(args.action)


if __name__ == '__main__':
    main()

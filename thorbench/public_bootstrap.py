"""Apply pinned public patches to a disposable upstream container, without build."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import urllib.request


def sha(data):
    return hashlib.sha256(data).hexdigest()


def contained(root, relative):
    root = Path(root).resolve()
    parts = PurePosixPath(relative)
    path = root/relative
    if parts.is_absolute() or '..' in parts.parts or not path.resolve().is_relative_to(root):
        raise ValueError('unsafe patch path')
    return path


def fetch_public(url):
    with urllib.request.urlopen(url, timeout=90) as response:
        return response.read()


def validate(row):
    parts = PurePosixPath(row['target'])
    if parts.parts[0] not in ('packages', 'assets', 'licenses') or '..' in parts.parts:
        raise ValueError('invalid patch target')
    pattern = r'https://raw\.githubusercontent\.com/[\w.-]+/[\w.-]+/[0-9a-f]{40}/[^?#]+'
    if not re.fullmatch(pattern, row['url']) or not re.fullmatch('[0-9a-f]{64}', row['sha256']):
        raise ValueError('expected pinned public URL and SHA256')


def install(assets, cache, root, fetch=fetch_public):
    for row in assets:
        validate(row)
        contained(root, row['target'])
    cache.mkdir(parents=True, exist_ok=True)
    for row in assets:
        path = contained(cache, row['sha256'])
        if not path.is_file() or sha(path.read_bytes()) != row['sha256']:
            print('Fetching pinned patch: '+row['url'], flush=True)
            data = fetch(row['url'])
            if sha(data) != row['sha256']:
                raise ValueError('patch SHA256 mismatch: '+row['target'])
            temporary = contained(cache, row['sha256']+'.tmp')
            temporary.write_bytes(data)
            temporary.replace(path)
    for row in assets:
        destination = contained(root, row['target'])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(contained(cache, row['sha256']), destination)


def patch_qsa(path, spec):
    data = path.read_bytes()
    if sha(data) == spec['sha256']:
        return
    if sha(data) != spec['before_sha256']:
        raise ValueError('QSA base SHA256 mismatch')
    text = data.decode()
    for edit in spec.get('edits', [spec]):
        if text.count(edit['old']) != 1:
            raise ValueError('QSA expected exactly one replacement')
        text = text.replace(edit['old'], edit['new'])
    updated = text.encode()
    if sha(updated) != spec['sha256']:
        raise ValueError('QSA patched SHA256 mismatch')
    path.write_bytes(updated)


def launch(payload):
    stage = Path('/opt/thor/public-stage')
    data = Path('/data')
    install(payload['assets'], contained(data, 'public-patches'), stage)
    packages = Path('/usr/local/lib/python3.12/dist-packages')
    qsa = contained(packages, payload['qsa']['path'])
    patch_qsa(qsa, payload['qsa'])
    for spec in payload.get('backports', []):
        patch_qsa(contained(packages, spec['path']), spec)
    roots = {'packages': packages, 'assets': Path('/opt/qwen4exp'),
             'licenses': Path('/opt/thor/licenses')}
    for row in payload['assets']:
        group, relative = row['target'].split('/', 1)
        target = contained(roots[group], relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(contained(stage, row['target']), target)
    package = Path('/opt/thor/portable')
    package.mkdir(parents=True, exist_ok=True)
    for name, text in payload['embedded'].items():
        contained(package, name).write_text(text)
    actual = {row['target']: sha(contained(roots[row['target'].split('/', 1)[0]],
              row['target'].split('/', 1)[1]).read_bytes()) for row in payload['assets']}
    receipt = {'public_image': payload['image'], 'files_sha256': actual,
               'qsa_sha256': sha(qsa.read_bytes()), 'build_required': False,
               'backports_sha256': {spec['path']: sha(contained(packages, spec['path']).read_bytes())
                                    for spec in payload.get('backports', [])}}
    contained(data, 'public-patch-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print('Verified public patches; no image build performed.', flush=True)
    if os.environ.get('THOR_PATCH_ONLY') == '1':
        return
    env = {**os.environ, 'PYTHONPATH': '/opt/thor', 'HF_HOME': '/data/hf',
           'HF_HUB_DISABLE_XET': '1', 'HF_HUB_OFFLINE': '0'}
    arguments = ['--prepare-only'] if env.get('THOR_PREPARE_ONLY') == '1' else []
    os.execve(sys.executable, [sys.executable, '-m', 'portable.portable_entry', *arguments], env)

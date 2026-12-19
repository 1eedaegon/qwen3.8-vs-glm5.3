"""Pinned, resumable model preparation inside a portable container volume."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

DISK_RESERVE = 10 * 2**30


def safe_file(root, relative):
    root = Path(root).resolve()
    parts = PurePosixPath(relative)
    path = root/relative
    if parts.is_absolute() or '..' in parts.parts or not path.resolve().is_relative_to(root):
        raise ValueError(f'unsafe model path: {relative}')
    return path


def validate_manifest(manifest):
    if not re.fullmatch(r'[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+', manifest.get('repo', '')):
        raise ValueError('invalid model repository')
    if not re.fullmatch(r'[0-9a-f]{40}', manifest.get('revision', '')):
        raise ValueError('model revision must be a full commit')
    files = manifest.get('files', [])
    names = [row['path'] for row in files]
    if len(set(names)) != len(names) or not {'config.json', 'model.safetensors.index.json', 'tokenizer.json'} <= set(names):
        raise ValueError('duplicate or missing model files')
    for row in files:
        name = PurePosixPath(row['path'])
        if name.is_absolute() or '..' in name.parts or str(name) != row['path']:
            raise ValueError('invalid model path')
        if type(row['size']) is not int or row['size'] <= 0:
            raise ValueError('invalid model size')
        if not re.fullmatch(r'[0-9a-f]{64}', row['sha256']):
            raise ValueError('invalid model SHA256')
    return files


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def file_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stamp(path, expected):
    info = path.stat()
    with path.open('rb') as stream:
        head = stream.read(65536)
        stream.seek(max(0, info.st_size-65536))
        sample = hashlib.sha256(head+stream.read(65536)).hexdigest()
    return {'size': info.st_size, 'mtime_ns': info.st_mtime_ns,
            'ctime_ns': info.st_ctime_ns, 'sample_sha256': sample, 'sha256': expected}


def valid_file(path, metadata, previous):
    if not path.is_file() or path.stat().st_size != metadata['size']:
        return False
    return previous == stamp(path, metadata['sha256']) or file_digest(path) == metadata['sha256']


def partial_bytes(root, relative):
    folder = safe_file(root, '.cache/huggingface/download/'+relative).parent
    if not folder.is_dir():
        return 0
    return max((safe_file(root, str(p.relative_to(root))).stat().st_size
                for p in folder.glob(PurePosixPath(relative).name+'*.incomplete')), default=0)


def check_space(root, files, reserve):
    needed = 0
    for row in files:
        path = safe_file(root, row['path'])
        have = path.stat().st_size if path.is_file() else partial_bytes(root, row['path'])
        needed += max(0, row['size']-have)
    if shutil.disk_usage(root).free < needed+reserve:
        raise RuntimeError(f'insufficient disk space: need {needed/2**30:.2f}GiB plus {reserve/2**30:.1f}GiB reserve')


def hub_fetch(**kwargs):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(**kwargs)


def ensure_files(root, manifest, fetch, reserve):
    root.mkdir(parents=True, exist_ok=True)
    files = manifest['files']
    receipt = safe_file(root, 'verified.json')
    previous = json.loads(receipt.read_text()) if receipt.exists() else {}
    check_space(root, files, reserve)
    safe_file(root, '.cache/huggingface')
    for row in files:
        path = safe_file(root, row['path'])
        if not valid_file(path, row, previous.get(row['path'])):
            force = path.exists()
            required = row['size'] if force else max(0, row['size']-partial_bytes(root, row['path']))
            if shutil.disk_usage(root).free < required+reserve:
                raise RuntimeError(f'insufficient disk space for {row["path"]}')
            print(f'Downloading {manifest["repo"]}@{manifest["revision"]}: {row["path"]}', flush=True)
            try:
                fetch(repo_id=manifest['repo'], revision=manifest['revision'],
                      filename=row['path'], local_dir=str(root), force_download=force)
            except Exception as exc:
                raise RuntimeError(f'download failed for {row["path"]} ({type(exc).__name__}); rerun to resume') from exc
            if not valid_file(path, row, None):
                raise RuntimeError(f'download verification failed: {row["path"]}')
        current = stamp(path, row['sha256'])
        if previous.get(row['path']) != current:
            previous = {**previous, row['path']: current}
            atomic_json(receipt, previous)


def text_index(source, manifest):
    index = json.loads((source/'model.safetensors.index.json').read_text())
    known = {row['path'] for row in manifest['files'] if row['path'].endswith('.safetensors')}
    targets = set(index['weight_map'].values())
    if not targets or targets != known:
        raise ValueError('model index references unknown or unused weight files')
    if len({PurePosixPath(name).name for name in targets}) != len(targets):
        raise ValueError('model index has colliding shard names')
    return {**index, 'weight_map': {name: PurePosixPath(path).name for name, path in index['weight_map'].items()}}


def manifest_digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def prepared_valid(target, manifest):
    record = target/'prepared.json'
    if not record.is_file():
        return False
    state = json.loads(record.read_text())
    if state.get('manifest_sha256') != manifest_digest(manifest):
        return False
    for name, expected in state['generated_sha256'].items():
        path = safe_file(target, name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            return False
    for name, expected in state['links'].items():
        path = target/name
        if not path.is_symlink() or str(path.readlink()) != expected or not path.is_file():
            return False
    return True


def prepare_text(source, target, manifest):
    if target.exists():
        if prepared_valid(target, manifest):
            return target
        raise RuntimeError('prepared model was modified; inspect its text directory before rebuilding')
    config = {**json.loads((source/'config.json').read_text()), 'language_model_only': True}
    index = text_index(source, manifest)
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=target.parent) as temporary:
        stage = Path(temporary)/'text'
        stage.mkdir()
        atomic_json(stage/'config.json', config)
        atomic_json(stage/'model.safetensors.index.json', index)
        links = {}
        for row in manifest['files']:
            if row['path'] in ('config.json', 'model.safetensors.index.json'):
                continue
            name = PurePosixPath(row['path']).name
            if (stage/name).exists() or name in links:
                raise ValueError('model file names collide after flattening')
            relative = '../source/'+row['path']
            (stage/name).symlink_to(relative)
            links = {**links, name: relative}
        generated = {name: hashlib.sha256((stage/name).read_bytes()).hexdigest()
                     for name in ('config.json', 'model.safetensors.index.json')}
        atomic_json(stage/'prepared.json', {'manifest_sha256': manifest_digest(manifest),
                                          'generated_sha256': generated, 'links': links})
        stage.rename(target)
    return target


def prepare_model(data, manifest, fetch=None, reserve=DISK_RESERVE):
    validate_manifest(manifest)
    data = Path(data).resolve()
    data.mkdir(parents=True, exist_ok=True)
    root = safe_file(data, 'models/'+manifest['revision'])
    source = safe_file(data, str((root/'source').relative_to(data)))
    target = safe_file(data, str((root/'text').relative_to(data)))
    ensure_files(source, manifest, fetch or hub_fetch, reserve)
    return prepare_text(source, target, manifest)


@contextmanager
def model_lock(data):
    data = Path(data).resolve()
    data.mkdir(parents=True, exist_ok=True)
    with safe_file(data, '.qwen.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('this model volume is already in use') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

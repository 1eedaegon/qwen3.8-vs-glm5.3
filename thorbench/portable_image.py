"""Build the standalone first-start image without modifying the benchmark image."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from .container_bootstrap import atomic_json, text_index, validate_manifest

ROOT = Path(__file__).resolve().parents[1]
TAG = 'thor-qwen:portable-20261121'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def locked_model(metadata, source):
    source = Path(source)
    files = [{**row, 'sha256': row['sha256'] or sha256(source/row['path'])}
             for row in metadata['files'] if (source/row['path']).is_file()
             and Path(row['path']).suffix in ('.json', '.txt', '.jinja', '.safetensors')]
    manifest = {'repo': metadata['repo'], 'revision': metadata['revision'], 'files': files}
    validate_manifest(manifest)
    text_index(source, manifest)
    return manifest


def prepare_context(out, parent, manifest, license_text):
    defaults = Path(parent['context'])/'defaults.json'
    entry = Path(__file__).with_name('packaged_entry.py')
    if sha256(defaults) != parent['files']['defaults.json'] or sha256(entry) != parent['files']['entry.py']:
        raise ValueError('parent defaults or entrypoint changed after validation')
    validate_manifest(manifest)
    settings = json.loads(defaults.read_text())
    replacements = {'--host':'0.0.0.0','--port':'8000','--model':'/data/model'}
    args = [replacements.get(settings['argv'][i-1], value) if i else value
            for i, value in enumerate(settings['argv'])]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    package = out/'portable'; package.mkdir()
    (package/'__init__.py').write_text('')
    for name in ('container_bootstrap.py','portable_entry.py','packaged_entry.py'):
        shutil.copyfile(Path(__file__).with_name(name),package/name)
    atomic_json(package/'defaults.json',{**settings,'argv':args})
    atomic_json(package/'model-lock.json',manifest)
    (out/'licenses').mkdir()
    (out/'licenses/NemoClaw-Thor-LICENSE').write_text(license_text)
    (out/'Dockerfile').write_text(
        f'FROM {parent["image"]}\nCOPY portable/ /opt/thor/portable/\n'
        'COPY licenses/ /opt/thor/licenses/\n'
        'ENV PYTHONPATH=/opt/thor HF_HOME=/data/hf HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=0\n'
        'ENTRYPOINT ["python3", "-m", "portable.portable_entry"]\n'
        'CMD []\nEXPOSE 8000\nSTOPSIGNAL SIGTERM\n')
    return out


def inspect_image(image):
    return subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',image],text=True).strip()


def build(out, parent, manifest, license_text):
    if inspect_image(parent['image']) != parent['image_id']:
        raise RuntimeError('parent image identity mismatch')
    out = Path(out)
    prepare_context(out/'context',parent,manifest,license_text)
    subprocess.run(['docker','build','--pull=false','-t',TAG,str(out/'context')],check=True)
    if inspect_image(parent['image']) != parent['image_id']:
        raise RuntimeError('parent image changed during build')
    result = {'image':TAG,'image_id':inspect_image(TAG),'parent_image_id':parent['image_id'],
              'model_repo':manifest['repo'],'model_revision':manifest['revision'],
              'model_bytes':sum(row['size'] for row in manifest['files']),
              'files':{str(p.relative_to(out/'context')):sha256(p)
                       for p in sorted((out/'context').rglob('*')) if p.is_file()},
              'registry_status':'local only; not published'}
    atomic_json(out/'image.json',result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'runs/thor-portable-20261121')
    args = parser.parse_args()
    prep = ROOT/'runs/thor-aligned-20261117/preparation'
    metadata = json.loads((prep/'model-manifest.json').read_text())
    source = Path(json.loads((prep/'flat-manifest.json').read_text())['source'])
    parent = json.loads((ROOT/'runs/thor-followup-20261121/image.json').read_text())
    commit = json.loads((prep/'overlay-manifest.json').read_text())['nemoclaw_commit']
    license_text = subprocess.check_output(['git','-C',str(ROOT.parent/'NemoClaw-Thor'),
                                            'show',commit+':LICENSE'],text=True)
    result = build(args.out,parent,locked_model(metadata,source),license_text)
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()

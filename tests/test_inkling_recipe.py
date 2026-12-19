import json
from pathlib import Path
import subprocess

import pytest

from thorbench import inkling_recipe as r


def test_baseline_bounds_cache_concurrency_and_preserves_environment(tmp_path):
    env = {'PATH': '/usr/bin', 'THOR_PROFILE': 'baseline'}
    argv, actual = r.configuration(tmp_path, env)
    assert argv[argv.index('--max-model-len') + 1] == '32768'
    assert argv[argv.index('--max-num-seqs') + 1] == '1'
    assert argv[argv.index('--kv-cache-memory-bytes') + 1] == str(8 * 2**30)
    assert '--speculative-config' not in argv
    assert '--language-model-only' in argv
    assert actual['HF_HUB_OFFLINE'] == '1'
    assert actual['VLLM_USE_BREAKABLE_CUDAGRAPH'] == '1'
    assert actual['MJOLNIR_LM_HEAD'] == ''
    assert actual['HUMMING_CACHE_DIR'] == str(tmp_path/'cache/humming')
    assert actual['TRITON_CACHE_DIR'] == str(tmp_path/'cache/triton')
    assert env == {'PATH': '/usr/bin', 'THOR_PROFILE': 'baseline'}


def test_dspark_is_separate_profile(tmp_path):
    argv, _ = r.configuration(tmp_path, {'THOR_PROFILE': 'dspark'})
    spec = json.loads(argv[argv.index('--speculative-config') + 1])
    assert spec == {'method': 'dspark', 'num_speculative_tokens': 7,
                    'draft_sample_method': 'probabilistic'}


def test_unknown_profile_rejected_before_download(tmp_path, monkeypatch):
    monkeypatch.setattr(r.bootstrap, 'ensure_files', lambda *_: pytest.fail('download'))
    with pytest.raises(ValueError, match='THOR_PROFILE'):
        r.run(tmp_path, {}, {'THOR_PROFILE': 'typo'}, 'serve')


def test_low_memory_rejected_before_download(tmp_path, monkeypatch):
    monkeypatch.setattr(r.guard, 'available', lambda: 0)
    with pytest.raises(RuntimeError, match='memory'):
        r.run(tmp_path, {}, {}, 'serve')


def test_prepare_keeps_drafter_and_nested_tokenizer(tmp_path, monkeypatch):
    manifest = json.loads(Path('recipes/inkling/model-lock.json').read_text())
    seen = []
    monkeypatch.setattr(r.bootstrap, 'ensure_files', lambda root, spec, *a: seen.append((root, spec)))
    model = r.prepare(tmp_path, manifest)
    assert model == tmp_path/'model'
    assert seen[0][1] == manifest
    assert {'mtp.safetensors', 'tiktoken/tokenizer.model'} <= {
        row['path'] for row in manifest['files']}


def test_prepare_rejects_other_model_and_missing_draft(tmp_path):
    manifest = json.loads(Path('recipes/inkling/model-lock.json').read_text())
    for invalid in ({**manifest, 'repo': 'other/model'},
                    {**manifest, 'files': [x for x in manifest['files'] if x['path'] != 'mtp.safetensors']}):
        with pytest.raises(ValueError):
            r.prepare(tmp_path, invalid)


@pytest.mark.parametrize('action', ['serve', 'prepare'])
def test_run_holds_lock_and_prepare_does_not_launch(tmp_path, monkeypatch, action):
    monkeypatch.setattr(r.guard, 'available', lambda: 100 * 2**30)
    monkeypatch.setattr(r, 'prepare', lambda *_: tmp_path/'model')
    monkeypatch.setattr(r.patches, 'install', lambda: {'fixture': True})
    calls = []
    def supervise(*args):
        with pytest.raises(RuntimeError):
            with r.bootstrap.model_lock(tmp_path):
                pass
        calls.append(args)
        return 0
    monkeypatch.setattr(r.guard, 'supervise', supervise)
    assert r.run(tmp_path, {'revision': 'fixture'}, {}, action) == 0
    assert bool(calls) == (action == 'serve')


def test_unknown_action_is_error(tmp_path):
    with pytest.raises(ValueError, match='THOR_ACTION'):
        r.run(tmp_path, {}, {}, 'typo')


@pytest.mark.parametrize('error,code', [(RuntimeError('fixture'), 1), (KeyboardInterrupt(), 130)])
def test_main_handles_failure_and_interrupt(tmp_path, monkeypatch, error, code):
    (tmp_path/'model-lock.json').write_text('{}')
    monkeypatch.setattr(r, 'SETTINGS_ROOT', tmp_path)
    def fail(*args):
        raise error
    monkeypatch.setattr(r, 'run', fail)
    assert r.main() == code


def test_main_success(tmp_path, monkeypatch):
    (tmp_path/'model-lock.json').write_text('{}')
    monkeypatch.setattr(r, 'SETTINGS_ROOT', tmp_path)
    monkeypatch.setattr(r, 'run', lambda *args: 0)
    assert r.main() == 0


def test_standalone_bundle_passes_arguments_and_valid_python(tmp_path):
    from thorbench.recipe_bundle import inkling_command
    command = inkling_command(Path('.'))
    fake = tmp_path/'docker'
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$ARGS"\ncat > "$BODY"\n')
    fake.chmod(0o755)
    env = {'PATH': str(tmp_path)+':/usr/bin:/bin', 'ARGS': str(tmp_path/'args'),
           'BODY': str(tmp_path/'body'), 'THOR_BIND': '127.0.0.1',
           'THOR_DATA': str(tmp_path/'data with spaces')}
    subprocess.run(['sh'], input=command, text=True, env=env, check=True)
    args = (tmp_path/'args').read_text().splitlines()
    assert '127.0.0.1:18091:8000' in args
    assert str(tmp_path/'data with spaces')+':/data' in args
    assert 'NVIDIA_REQUIRE_CUDA=cuda>=13.0' in args
    assert not any('NVIDIA_DISABLE_REQUIRE' in a for a in args)
    compile((tmp_path/'body').read_text(), 'bundle', 'exec')
    assert Path('recipes/inkling/run.sh').read_text() == command


def test_qwen_public_wrapper_preserves_validated_payload(tmp_path):
    original = Path('scripts/qwen-public-image.sh').read_text()
    public = Path('recipes/qwen/run.sh').read_text()
    marker = "<<'THOR_BOOTSTRAP'\n"
    assert original.split(marker, 1)[1] == public.split(marker, 1)[1]
    fake = tmp_path/'docker'
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$ARGS"\ncat > /dev/null\n')
    fake.chmod(0o755)
    env = {'PATH': str(tmp_path)+':/usr/bin:/bin', 'ARGS': str(tmp_path/'args')}
    subprocess.run(['sh'], input=public, text=True, env=env, check=True)
    args = (tmp_path/'args').read_text().splitlines()
    assert '127.0.0.1:18090:8000' in args
    assert 'THOR_PROFILE=balanced' in args


def test_generator_writes_exact_reviewed_output(tmp_path, monkeypatch):
    from thorbench import recipe_bundle as b
    (tmp_path/'thorbench').mkdir()
    (tmp_path/'recipes/inkling').mkdir(parents=True)
    for name in b.MODULES:
        (tmp_path/'thorbench'/name).write_text('# fixture\n')
    (tmp_path/'recipes/inkling/model-lock.json').write_text('{}')
    monkeypatch.setattr(b, '__file__', str(tmp_path/'thorbench/recipe_bundle.py'))
    b.main()
    assert (tmp_path/'recipes/inkling/run.sh').read_text() == b.inkling_command(tmp_path)
    assert all((tmp_path/'recipes/inkling/runtime'/name).read_text() == '# fixture\n'
               for name in b.MODULES)

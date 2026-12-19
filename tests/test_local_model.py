import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from thorbench import local_model


@pytest.fixture
def repository(tmp_path):
    base = tmp_path / 'runs/round6-20261108-dflash'
    (base / 'configs').mkdir(parents=True)
    (base / 'harness').mkdir()
    (base / 'harness/serve.py').write_text('')
    for profile in ('qwen-dflash-q8-n2', 'glm-dflash-q8-n5'):
        (base / f'configs/{profile}.config.json').write_text(json.dumps({
            'runtimes': {'llama': {'command': ['/bin/true']}}
        }))
        (base / f'configs/{profile}.native.json').write_text('[]')
    return tmp_path


@pytest.mark.parametrize('model,profile', [
    ('qwen', 'qwen-dflash-q8-n2'), ('glm', 'glm-dflash-q8-n5')])
def test_server_uses_pinned_profile_and_unique_logs(repository, model, profile):
    first = local_model.server_command(repository, model)
    second = local_model.server_command(repository, model)
    assert first[0] == '/bin/true'
    assert first[first.index('--config') + 1].endswith(profile + '.config.json')
    assert first[first.index('--cases') + 1].endswith(profile + '.native.json')
    assert first[first.index('--port') + 1] == '18080'
    assert first[-1] != second[-1]
    assert Path(first[-1]).parent.is_dir()
    assert not Path(first[-1]).exists()


def test_missing_interpreter_fails_before_creating_logs(repository):
    config = repository / 'runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.config.json'
    config.write_text(json.dumps({'runtimes': {'llama': {'command': ['/missing/python']}}}))
    with pytest.raises(ValueError, match='interpreter'):
        local_model.server_command(repository, 'qwen')
    assert not list((repository / 'runs').glob('local-qwen-*'))


def test_qwen_uses_production_case_without_changing_benchmark(repository):
    override = repository / 'configs/qwen-local.native.json'
    override.parent.mkdir()
    override.write_text('[{"server_args": ["--mmproj", "/models/vision.gguf"]}]')
    config = repository / 'configs/qwen-local.config.json'
    config.write_text(json.dumps({'runtimes': {'llama': {'command': ['/bin/true']}}}))
    command = local_model.server_command(repository, 'qwen')
    assert command[command.index('--cases') + 1] == str(override)
    assert command[command.index('--config') + 1] == str(config)
    text = local_model.server_command(repository, 'qwen', text_only=True)
    assert text[text.index('--cases') + 1].endswith('qwen-dflash-q8-n2.native.json')
    baseline = repository / 'runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.native.json'
    assert baseline.read_text() == '[]'
    glm = local_model.server_command(repository, 'glm')
    assert glm[glm.index('--cases') + 1].endswith('glm-dflash-q8-n5.native.json')


def test_partial_production_configuration_fails(repository):
    path = repository / 'configs/qwen-local.config.json'
    path.parent.mkdir()
    path.write_text('{}')
    with pytest.raises(ValueError, match='missing'):
        local_model.server_command(repository, 'qwen')


def test_text_only_cli_uses_original_profile(monkeypatch, repository):
    monkeypatch.setattr(local_model, 'ROOT', repository)
    calls = []
    monkeypatch.setattr(local_model.os, 'execvpe', lambda *args: calls.append(args))
    assert local_model.main(['serve', 'qwen', '--text-only']) == 0
    assert 'qwen-dflash-q8-n2.native.json' in ' '.join(calls[0][1])


def test_client_preserves_settings_and_selects_both_models():
    original = {'PATH': '/bin', 'OPENCODE_CONFIG_CONTENT': json.dumps({
        'permission': {'bash': 'ask'}, 'model': 'other/model', 'small_model': 'other/small'
    })}
    result = local_model.client_environment('glm', original)
    config = json.loads(result['OPENCODE_CONFIG_CONTENT'])
    assert config['model'] == config['small_model'] == 'thor-local/glm'
    assert config['permission'] == {'bash': 'ask', 'skill': 'deny'}
    assert json.loads(original['OPENCODE_CONFIG_CONTENT'])['model'] == 'other/model'
    assert result['PATH'] == '/bin'


@pytest.mark.parametrize('content', ['{broken', '[]', 'null'])
def test_bad_inline_config_is_not_silently_discarded(content):
    with pytest.raises(ValueError, match='OPENCODE_CONFIG_CONTENT'):
        local_model.client_environment('qwen', {'OPENCODE_CONFIG_CONTENT': content})


def test_default_client_environment():
    config = json.loads(local_model.client_environment('qwen', {})['OPENCODE_CONFIG_CONTENT'])
    assert config['small_model'] == 'thor-local/qwen'
    assert config['permission'] == {'skill': 'deny'}
    assert config['compaction'] == {'auto': True, 'prune': True}


def test_client_keeps_explicit_skill_allowlist_and_compaction_preferences():
    original = {'permission': {'skill': {'*': 'deny', 'python-patterns': 'allow'},
                               'edit': 'ask'},
                'compaction': {'auto': False, 'reserved': 6000}}
    result = local_model.client_environment('glm', {
        'OPENCODE_CONFIG_CONTENT': json.dumps(original)})
    config = json.loads(result['OPENCODE_CONFIG_CONTENT'])
    assert config['permission'] == original['permission']
    assert config['compaction'] == {'auto': False, 'prune': True, 'reserved': 6000}


def test_client_expands_permission_shorthand_without_broadening_access():
    result = local_model.client_environment('qwen', {
        'OPENCODE_CONFIG_CONTENT': '{"permission":"ask"}'})
    config = json.loads(result['OPENCODE_CONFIG_CONTENT'])
    assert config['permission'] == {'*': 'ask', 'skill': 'deny'}


@pytest.mark.parametrize('config', [
    {'permission': None}, {'permission': []}, {'permission': 'invalid'},
    {'compaction': []}, {'compaction': None}])
def test_client_rejects_invalid_configuration_shapes(config):
    with pytest.raises(ValueError, match='OPENCODE_CONFIG_CONTENT'):
        local_model.client_environment('qwen', {'OPENCODE_CONFIG_CONTENT': json.dumps(config)})


def test_client_exec_preserves_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_model.shutil, 'which', lambda name: '/bin/opencode')
    calls = []
    monkeypatch.setattr(local_model.os, 'execvpe', lambda *args: calls.append(args))
    assert local_model.main(['opencode', 'glm', '--', '--agent', 'plan']) == 0
    assert Path.cwd() == tmp_path
    assert calls[0][1] == ['/bin/opencode', '--model', 'thor-local/glm', '--agent', 'plan']
    assert json.loads(calls[0][2]['OPENCODE_CONFIG_CONTENT'])['small_model'] == 'thor-local/glm'


def test_server_exec_uses_repo_imports(monkeypatch, repository):
    monkeypatch.setattr(local_model, 'ROOT', repository)
    calls = []
    monkeypatch.setattr(local_model.os, 'execvpe', lambda *args: calls.append(args))
    assert local_model.main(['serve', 'qwen']) == 0
    assert calls[0][2]['PYTHONPATH'] == str(repository)
    assert calls[0][1][0] == '/bin/true'


def test_missing_opencode_is_clear(monkeypatch, capsys):
    monkeypatch.setattr(local_model.shutil, 'which', lambda name: None)
    assert local_model.main(['opencode', 'qwen']) == 1
    assert 'OpenCode' in capsys.readouterr().err


@pytest.mark.parametrize('args', [['serve', '../bad'], ['serve', 'qwen', '--port', '1234']])
def test_invalid_arguments_fail_before_launch(args):
    with pytest.raises(SystemExit) as error:
        local_model.main(args)
    assert error.value.code == 2


def test_exec_failure_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(local_model.shutil, 'which', lambda name: '/bin/opencode')
    def fail(*args):
        raise OSError('exec failed')
    monkeypatch.setattr(local_model.os, 'execvpe', fail)
    assert local_model.main(['opencode', 'qwen']) == 1
    assert 'exec failed' in capsys.readouterr().err


def test_missing_service_fails_before_launch(repository):
    (repository / 'runs/round6-20261108-dflash/harness/serve.py').unlink()
    with pytest.raises(ValueError, match='Required service file'):
        local_model.server_command(repository, 'qwen')


@pytest.mark.parametrize('model', ['qwen', 'glm', 'deepseek'])
def test_shell_client_end_to_end_preserves_project_and_arguments(tmp_path, model):
    executable = tmp_path / 'opencode'
    executable.write_text(f'#!{sys.executable}\n' +
        'import json, os, sys\n'
        'print(json.dumps({"args": sys.argv[1:], "cwd": os.getcwd(), '
        '"config": json.loads(os.environ["OPENCODE_CONFIG_CONTENT"])}))\n')
    executable.chmod(0o700)
    environment = {**os.environ, 'PATH': f'{tmp_path}:{os.environ["PATH"]}',
                   'OPENCODE_CONFIG_CONTENT': '{"permission":{"edit":"ask"}}'}
    script = local_model.ROOT / 'scripts/opencode-local.sh'
    result = subprocess.run(['sh', str(script), model, '--', '--agent', 'plan'],
                            cwd=tmp_path, env=environment, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    received = json.loads(result.stdout)
    assert received['cwd'] == str(tmp_path)
    assert received['args'] == ['--model', f'thor-local/{model}', '--agent', 'plan']
    assert received['config']['small_model'] == f'thor-local/{model}'
    assert received['config']['permission'] == {'edit': 'ask', 'skill': 'deny'}


def test_reload_uses_pinned_python_and_passes_cleanup_flags(monkeypatch, repository):
    monkeypatch.setattr(local_model, 'ROOT', repository)
    calls = []
    monkeypatch.setattr(local_model.os, 'execvpe', lambda *args: calls.append(args))
    assert local_model.main(['reload', 'qwen', '--dry-run', '--remove-deepseek']) == 0
    assert calls[0][1] == ['/bin/true', '-m', 'thorbench.qwen_reload', '--dry-run', '--remove-deepseek']
    assert not list((repository / 'runs').glob('local-qwen-*'))


def test_reload_rejects_glm():
    with pytest.raises(SystemExit):
        local_model.main(['reload', 'glm'])


def test_deepseek_service_uses_validated_launcher(monkeypatch, repository):
    monkeypatch.setattr(local_model, 'ROOT', repository)
    calls=[]
    monkeypatch.setattr(local_model.os, 'execvpe', lambda *args:calls.append(args))
    assert local_model.main(['serve','deepseek']) == 0
    assert calls[0][1] == ['sh',str(repository/'scripts/serve-deepseek.sh')]


def test_reload_rejects_deepseek():
    with pytest.raises(SystemExit):local_model.main(['reload','deepseek'])

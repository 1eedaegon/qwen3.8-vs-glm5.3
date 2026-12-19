import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
from threading import Thread
from unittest.mock import Mock

import pytest

from thorbench import local_clients


def config_values(command):
    return dict(command[i + 1].split('=', 1) for i, v in enumerate(command) if v == '-c')


def test_codex_uses_native_responses_and_real_context_without_cloud_auth():
    command, env = local_clients.launch('codex', 'qwen', ['exec', '--json', 'hello'], {'PATH': '/bin'})
    config = config_values(command)
    assert json.loads(config['model']) == 'qwen'
    assert json.loads(config['model_provider']) == 'thor-local'
    assert json.loads(config['model_providers.thor-local.base_url']) == 'http://127.0.0.1:18080/v1'
    assert json.loads(config['model_providers.thor-local.wire_api']) == 'responses'
    assert config['model_providers.thor-local.requires_openai_auth'] == 'false'
    assert config['model_context_window'] == '16384'
    assert int(config['model_auto_compact_token_limit']) < 16384
    assert config['skills.include_instructions'] == 'false'
    assert command[-3:] == ['exec', '--json', 'hello']
    assert '--no-daemon' in command
    assert env['THOR_LOCAL_API_KEY'] == 'local-only'
    assert not any('dangerously' in item for item in command)


def test_claude_replaces_remote_routing_without_mutating_environment():
    original = {'ANTHROPIC_AUTH_TOKEN': 'secret', 'ANTHROPIC_BASE_URL': 'https://example.com',
                'CLAUDE_CODE_USE_BEDROCK': '1', 'CLAUDE_CODE_USE_VERTEX': '1',
                'CLAUDE_CODE_OAUTH_TOKEN': 'secret', 'HOME': '/home/example', 'PATH': '/bin'}
    command, env = local_clients.launch('claude', 'glm', ['-p', 'hello'], original)
    assert original['ANTHROPIC_AUTH_TOKEN'] == 'secret'
    assert 'ANTHROPIC_AUTH_TOKEN' not in env and 'CLAUDE_CODE_OAUTH_TOKEN' not in env
    assert 'CLAUDE_CODE_USE_BEDROCK' not in env and 'CLAUDE_CODE_USE_VERTEX' not in env
    assert env['ANTHROPIC_API_KEY'] == 'local-only'
    assert env['ANTHROPIC_BASE_URL'] == 'http://127.0.0.1:18080'
    assert env['CLAUDE_CODE_MAX_CONTEXT_TOKENS'] == '16384'
    assert env['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] == '2048'
    assert env['DISABLE_AUTO_COMPACT'] == '1'
    assert 'DISABLE_COMPACT' not in env
    assert env['ANTHROPIC_DEFAULT_HAIKU_MODEL'] == 'glm'
    assert env['ANTHROPIC_DEFAULT_SONNET_MODEL'] == 'glm'
    assert env['HOME'] == original['HOME']
    assert '--bare' in command and '--disable-slash-commands' in command
    assert command[-2:] == ['-p', 'hello']
    assert not any('bypass' in item or 'dangerously' in item for item in command)


@pytest.mark.parametrize('client', ['codex', 'claude'])
@pytest.mark.parametrize('model', ['qwen', 'glm', 'deepseek'])
def test_model_selection_and_argument_boundaries(client, model):
    command, _ = local_clients.launch(client, model, ['prompt with spaces; $(false)'], {})
    assert command[-1] == 'prompt with spaces; $(false)'
    assert model in str(command)


def test_check_server_requires_matching_alias(monkeypatch):
    response = Mock()
    response.read.return_value = b'{"data":[{"id":"glm"}]}'
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    opener = Mock()
    opener.open.return_value = response
    monkeypatch.setattr(local_clients, 'build_opener', lambda *args: opener)
    with pytest.raises(ValueError, match='qwen'):
        local_clients.check_server('qwen')
    properties = Mock()
    properties.read.return_value = b'{"default_generation_settings":{"n_ctx":16384}}'
    properties.__enter__ = Mock(return_value=properties)
    properties.__exit__ = Mock(return_value=False)
    opener.open.side_effect = [response, properties]
    local_clients.check_server('glm')
    assert opener.open.call_args.kwargs['timeout'] == 5


@pytest.mark.parametrize('context', [1024, 16384])
def test_real_http_preflight_rejects_undersized_server(monkeypatch, context):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = ({'data': [{'id': 'qwen'}]} if self.path == '/v1/models' else
                       {'default_generation_settings': {'n_ctx': context}})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    monkeypatch.setattr(local_clients, 'BASE_URL', f'http://127.0.0.1:{server.server_port}')
    try:
        if context < 16384:
            with pytest.raises(ValueError, match='context'):
                local_clients.check_server('qwen')
        else:
            local_clients.check_server('qwen')
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


@pytest.mark.parametrize('body', [b'bad', b'[]', b'{"data":null}', b'{"data":[{}]}'])
def test_check_server_rejects_malformed_model_listing(monkeypatch, body):
    response = Mock()
    response.read.return_value = body
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    opener = Mock()
    opener.open.return_value = response
    monkeypatch.setattr(local_clients, 'build_opener', lambda *args: opener)
    with pytest.raises(ValueError):
        local_clients.check_server('qwen')


@pytest.mark.parametrize('client', ['codex', 'claude'])
def test_main_preserves_cwd_and_execs_without_shell(monkeypatch, tmp_path, client):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_clients.shutil, 'which', lambda _: '/bin/client')
    monkeypatch.setattr(local_clients, 'check_server', lambda _: None)
    monkeypatch.setattr(local_clients, 'container_command', lambda executable, command: command)
    execute = Mock()
    monkeypatch.setattr(local_clients.os, 'execvpe', execute)
    assert local_clients.main([client, 'qwen', '--', '--help']) == 0
    assert Path.cwd() == tmp_path
    assert execute.call_args.args[0] == '/bin/client'
    assert execute.call_args.args[1][-1] == '--help'


def test_codex_container_restricts_mounts_and_preserves_project_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local_clients.sys.stdin, 'isatty', lambda: False)
    command = local_clients.container_command('/nix/store/example/bin/codex', ['codex', 'exec', 'fix'])
    assert command[:3] == ['docker', 'run', '--rm']
    assert '--read-only' in command and '--cap-drop=ALL' in command
    assert '--security-opt=no-new-privileges' in command and '--runtime=runc' in command
    mounts = [command[i + 1] for i, value in enumerate(command) if value == '--mount']
    assert mounts == ['type=bind,src=/nix/store,dst=/nix/store,readonly',
                      f'type=bind,src={tmp_path},dst={tmp_path}']
    assert command[command.index('--workdir') + 1] == str(tmp_path)
    assert command[-3:] == ['codex', 'exec', 'fix'] or command[-2:] == ['exec', 'fix']
    assert '--network=host' in command
    assert any(value.startswith('/home/ubuntu:rw,') for value in command)


@pytest.mark.parametrize('directory', ['/', '/nix/store', '/home', '/tmp/a,b'])
def test_container_refuses_overbroad_or_ambiguous_mounts(monkeypatch, directory):
    monkeypatch.setattr(local_clients.Path, 'cwd', lambda: Path(directory))
    with pytest.raises(ValueError):
        local_clients.container_command('/nix/store/example/bin/codex', ['codex'])


def test_container_requires_nix_binary():
    with pytest.raises(ValueError, match='Nix'):
        local_clients.container_command('/bin/codex', ['codex'])


def test_missing_cli_and_unavailable_server_fail_clearly(monkeypatch, capsys):
    monkeypatch.setattr(local_clients.shutil, 'which', lambda _: None)
    assert local_clients.main(['codex', 'qwen']) == 1
    assert 'not installed' in capsys.readouterr().err
    monkeypatch.setattr(local_clients.shutil, 'which', lambda _: '/bin/client')
    monkeypatch.setattr(local_clients, 'check_server', Mock(side_effect=OSError('connection refused')))
    assert local_clients.main(['codex', 'qwen']) == 1
    assert 'connection refused' in capsys.readouterr().err


@pytest.mark.parametrize('arguments', [['other', 'qwen'], ['codex', '../bad']])
def test_invalid_client_or_model_is_rejected(arguments):
    with pytest.raises(SystemExit) as exc:
        local_clients.main(arguments)
    assert exc.value.code == 2


@pytest.mark.parametrize('client', ['codex', 'claude'])
def test_shell_entrypoint_from_other_directory(client, tmp_path):
    script = Path(__file__).resolve().parents[1] / f'scripts/{client}-local.sh'
    result = subprocess.run(['sh', str(script), '--help'], cwd=tmp_path,
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert 'qwen' in result.stdout

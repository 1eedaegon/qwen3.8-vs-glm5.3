"""Connect installed coding CLIs to the existing guarded local model server."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from urllib.request import ProxyHandler, build_opener


BASE_URL = 'http://127.0.0.1:18080'
MODELS = ('qwen', 'glm', 'deepseek')
CONTEXT = 16384
CLIENT_IMAGE = 'sha256:df9f8524fe22ebab73129d3f29314933cdbd25595dacadb5b61eb58ad2e4a6a3'
CODEX_OPTIONS = {
    'model_provider': 'thor-local',
    'model_providers.thor-local.name': 'Thor local llama.cpp',
    'model_providers.thor-local.base_url': BASE_URL + '/v1',
    'model_providers.thor-local.wire_api': 'responses',
    'model_providers.thor-local.env_key': 'THOR_LOCAL_API_KEY',
    'model_providers.thor-local.requires_openai_auth': False,
    'model_providers.thor-local.request_max_retries': 0,
    'model_providers.thor-local.stream_max_retries': 0,
    'model_providers.thor-local.stream_idle_timeout_ms': 600000,
    'model_providers.thor-local.capabilities.remote_compaction': 'unsupported',
    'model_context_window': CONTEXT,
    'model_auto_compact_token_limit': 12000,
    'model_reasoning_effort': 'none',
    'model_reasoning_summary': 'none',
    'skills.include_instructions': False,
    'skills.bundled.enabled': False,
    'features.skip_host_skill_discovery': True,
    'features.plugins': False,
    'features.apps': False,
    'features.hooks': False,
    'features.multi_agent': False,
    'features.code_mode': False,
    'features.apply_patch_freeform': False,
    'web_search': 'disabled',
}


def check_server(model):
    """Fail before launching a CLI if the selected alias is not loaded."""
    opener = build_opener(ProxyHandler({}))
    with opener.open(BASE_URL + '/v1/models', timeout=5) as response:
        data = json.loads(response.read())
    if not isinstance(data, dict) or not isinstance(data.get('data'), list):
        raise ValueError('Invalid local server model listing')
    aliases = [item.get('id') for item in data['data'] if isinstance(item, dict)]
    if model not in aliases:
        raise ValueError(f'Local server does not have {model}; start scripts/local-model.sh {model}')
    with opener.open(BASE_URL + '/props', timeout=5) as response:
        properties = json.loads(response.read())
    settings = properties.get('default_generation_settings', {}) if isinstance(properties, dict) else {}
    context = settings.get('n_ctx') if isinstance(settings, dict) else None
    if type(context) is not int or context < CONTEXT:
        raise ValueError(f'Local server context must be at least {CONTEXT}; got {context}')


def claude_environment(model, environment):
    excluded = {'ANTHROPIC_AUTH_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN',
                'CLAUDE_CODE_USE_BEDROCK', 'CLAUDE_CODE_USE_VERTEX',
                'CLAUDE_CODE_USE_FOUNDRY', 'CLAUDE_CODE_USE_MANTLE'}
    clean = {key: value for key, value in environment.items() if key not in excluded}
    return {**clean, 'ANTHROPIC_BASE_URL': BASE_URL, 'ANTHROPIC_API_KEY': 'local-only',
            'ANTHROPIC_MODEL': model, 'ANTHROPIC_DEFAULT_MODEL': model,
            'ANTHROPIC_DEFAULT_HAIKU_MODEL': model, 'ANTHROPIC_DEFAULT_SONNET_MODEL': model,
            'ANTHROPIC_DEFAULT_OPUS_MODEL': model, 'ANTHROPIC_DEFAULT_FABLE_MODEL': model,
            'CLAUDE_CODE_SUBAGENT_MODEL': model,
            'CLAUDE_CODE_MAX_CONTEXT_TOKENS': str(CONTEXT),
            'CLAUDE_CODE_MAX_OUTPUT_TOKENS': '2048', 'MAX_THINKING_TOKENS': '0',
            'DISABLE_AUTO_COMPACT': '1',
            'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1',
            'CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS': '1'}


def launch(client, model, extra, environment):
    if client == 'codex':
        options = {**CODEX_OPTIONS, 'model': model, 'review_model': model}
        overrides = [part for key, value in options.items()
                     for part in ('-c', f'{key}={json.dumps(value)}')]
        return ([client, '--no-daemon', *overrides, *extra],
                {**environment, 'THOR_LOCAL_API_KEY': 'local-only'})
    command = [client, '--bare', '--disable-slash-commands', '--strict-mcp-config',
               '--model', model, '--tools', 'Read,Edit,Write,Bash,Glob,Grep', *extra]
    return command, claude_environment(model, environment)


def container_command(executable, command):
    """Use a project-scoped container as the Codex execution sandbox on Thor."""
    directory = Path.cwd().resolve()
    binary = Path(executable).resolve()
    if not binary.is_relative_to('/nix/store'):
        raise ValueError('Codex container requires the installed Nix binary')
    if directory in (Path('/'), Path('/home'), Path('/nix/store'), Path.home()) or any(
            char in str(directory) for char in (',', '\n')):
        raise ValueError('Run Codex from a specific project directory, not a home/system root')
    identity = f'{os.getuid()}:{os.getgid()}'
    temporary = f'/home/ubuntu:rw,nosuid,nodev,size=128m,uid={os.getuid()},gid={os.getgid()},mode=700'
    return ['docker', 'run', '--rm', '--init', '--pull=never', '--runtime=runc',
            '--label', 'thorbench.client=codex', '--network=host', '--read-only',
            '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user', identity,
            '--memory=2g', '--memory-swap=2g', '--cpus=2', '--pids-limit=256',
            '--tmpfs', temporary, '--tmpfs', '/tmp:rw,nosuid,nodev,size=128m',
            '--mount', 'type=bind,src=/nix/store,dst=/nix/store,readonly',
            '--mount', f'type=bind,src={directory},dst={directory}',
            '--workdir', str(directory), '--env', 'THOR_LOCAL_API_KEY=local-only',
            *(['-it'] if sys.stdin.isatty() else ['-i']), '--entrypoint', str(binary),
            CLIENT_IMAGE, '--sandbox', 'danger-full-access', *command[1:]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('client', choices=('codex', 'claude'))
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        executable = shutil.which(args.client)
        if executable is None:
            raise ValueError(f'{args.client} is not installed or is not on PATH')
        check_server(args.model)
        extra = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
        command, environment = launch(args.client, args.model, extra, os.environ)
        if args.client == 'codex':
            command = container_command(executable, command)
            executable = shutil.which('docker')
            if executable is None:
                raise ValueError('Docker is not installed or is not on PATH')
        print(f'{args.client}: local {args.model} at {BASE_URL}, context {CONTEXT}', file=sys.stderr)
        os.execvpe(executable, [executable, *command[1:]], environment)
    except (OSError, ValueError) as exc:
        print(f'Local client: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

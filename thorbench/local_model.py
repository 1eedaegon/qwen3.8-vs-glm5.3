"""Small entry points for the installed Round6 servers and OpenCode."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PROFILES = {'qwen': 'qwen-dflash-q8-n2', 'glm': 'glm-dflash-q8-n5'}
PORT = 18080
QWEN_LOCAL_CASES = 'configs/qwen-local.native.json'
QWEN_LOCAL_CONFIG = 'configs/qwen-local.config.json'
COMPACTION_DEFAULTS = {'auto': True, 'prune': True}


def service_files(root, model, *, text_only=False):
    base = root / 'runs/round6-20261108-dflash'
    profile = PROFILES[model]
    config_path = base / f'configs/{profile}.config.json'
    cases_path = base / f'configs/{profile}.native.json'
    production = (root / QWEN_LOCAL_CONFIG, root / QWEN_LOCAL_CASES)
    if model == 'qwen' and not text_only and any(p.exists() for p in production):
        config_path, cases_path = production
    service_path = base / 'harness/serve.py'
    for path in (config_path, cases_path, service_path):
        if not path.is_file():
            raise ValueError(f'Required service file is missing: {path}')
    config = json.loads(config_path.read_text())
    interpreter = config['runtimes']['llama']['command'][0]
    if not Path(interpreter).is_file() or not os.access(interpreter, os.X_OK):
        raise ValueError(f'Pinned Python interpreter is unavailable: {interpreter}')
    return interpreter, service_path, config_path, cases_path


def server_command(root, model, *, text_only=False):
    interpreter, service_path, config_path, cases_path = service_files(root, model, text_only=text_only)
    directory = Path(tempfile.mkdtemp(prefix=f'local-{model}-', dir=root / 'runs'))
    return [interpreter, str(service_path), '--config', str(config_path),
            '--cases', str(cases_path), '--port', str(PORT),
            '--out', str(directory / 'service')]


def client_environment(model, environment):
    try:
        existing = json.loads(environment.get('OPENCODE_CONFIG_CONTENT', '{}'))
    except json.JSONDecodeError as exc:
        raise ValueError('OPENCODE_CONFIG_CONTENT must be valid JSON') from exc
    if not isinstance(existing, dict):
        raise ValueError('OPENCODE_CONFIG_CONTENT must be a JSON object')
    permission = existing.get('permission', {})
    if isinstance(permission, str) and permission in ('allow', 'ask', 'deny'):
        permission = {'*': permission}
    if not isinstance(permission, dict):
        raise ValueError('OPENCODE_CONFIG_CONTENT.permission must be an object or permission action')
    compaction = existing.get('compaction', {})
    if not isinstance(compaction, dict):
        raise ValueError('OPENCODE_CONFIG_CONTENT.compaction must be an object')
    selected = f'thor-local/{model}'
    config = {**existing, 'model': selected, 'small_model': selected,
              'permission': {**permission, 'skill': permission.get('skill', 'deny')},
              'compaction': {**COMPACTION_DEFAULTS, **compaction}}
    return {**environment, 'OPENCODE_CONFIG_CONTENT': json.dumps(config)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('serve', 'opencode', 'reload'))
    parser.add_argument('model', choices=(*PROFILES, 'deepseek'))
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    text_only = args.model == 'qwen' and args.arguments == ['--text-only']
    if args.action == 'serve' and args.arguments and not text_only:
        parser.error('Server options are fixed; only qwen accepts --text-only.')
    if args.action == 'reload' and args.model != 'qwen':
        parser.error('The reload workflow supports only the pinned Qwen profile.')
    try:
        if args.action == 'serve' and args.model == 'deepseek':
            command = ['sh', str(ROOT / 'scripts/serve-deepseek.sh')]
            environment = {**os.environ, 'PYTHONPATH': str(ROOT)}
            print('Starting the validated DeepSeek profile; Ctrl+C stops and releases it.', flush=True)
        elif args.action == 'serve':
            command = server_command(ROOT, args.model, text_only=text_only)
            environment = {**os.environ, 'PYTHONPATH': str(ROOT)}
            print(f'Starting {args.model}; logs: {command[-1]}', flush=True)
            print('Wait for Ready. Ctrl+C stops the server and releases memory.', flush=True)
        elif args.action == 'reload':
            interpreter, *_ = service_files(ROOT, args.model)
            command = [interpreter, '-m', 'thorbench.qwen_reload', *args.arguments]
            environment = {**os.environ, 'PYTHONPATH': str(ROOT)}
        else:
            executable = shutil.which('opencode')
            if executable is None:
                raise ValueError('OpenCode is not installed or is not on PATH.')
            extra = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
            command = [executable, '--model', f'thor-local/{args.model}', *extra]
            environment = client_environment(args.model, os.environ)
        os.execvpe(command[0], command, environment)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f'Local model: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import httpx

from thorbench import qwen_service
from thorbench.runtime import Server


def test_cleanup_stops_only_exact_candidate_model_and_image(monkeypatch):
    config = {'runtimes': {'llama': {'command': ['py', '-m', 'x', '--image', 'sha256:abc']}},
              'models': {'qwen': {'artifacts': {'iq3': '/models/candidate.gguf'}}}}
    monkeypatch.setattr(qwen_service, 'read_config', lambda: config)
    def inspect(model, image='sha256:abc', owned='true'):
        return {'Id': model.replace('/', ''), 'Image': image,
                'Config': {'Labels': {'thorbench.managed': owned, 'thorbench.service': 'thor-qwen'},
                           'Cmd': ['--model', model]}}
    records = [inspect('/models/candidate.gguf'), inspect('/models/original.gguf'),
               inspect('/models/candidate.gguf', owned='false'),
               inspect('/models/candidate.gguf', image='other')]
    original = inspect('/models/candidate.gguf')
    unscoped = {**original, 'Config': {**original['Config'], 'Labels': {'thorbench.managed': 'true'}}}
    records = [*records, unscoped]
    calls = []
    def command(args):
        calls.append(args)
        if args[1] == 'ps': return 'one\ntwo\nthree\nfour'
        if args[1] == 'inspect': return json.dumps(records)
        return ''
    monkeypatch.setattr(qwen_service, 'command', command)
    assert qwen_service.cleanup() == 1
    assert [c for c in calls if c[1] == 'stop'] == [['docker', 'stop', '--time', '30', 'modelscandidate.gguf']]


def test_cleanup_handles_no_owned_containers(monkeypatch):
    monkeypatch.setattr(qwen_service, 'command', lambda args: '')
    assert qwen_service.cleanup() == 0


def test_cleanup_rejects_failed_inspection(monkeypatch):
    monkeypatch.setattr(qwen_service, 'command', Mock(side_effect=['abc', RuntimeError('inspect failed')]))
    with pytest.raises(RuntimeError, match='inspect failed'):
        qwen_service.cleanup()


def test_launch_reuses_pinned_guarded_harness(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen_service, 'ROOT', tmp_path)
    monkeypatch.setattr(qwen_service, 'read_config', lambda: {'runtimes': {'llama': {'command': ['/pinned/python']}}})
    (tmp_path / 'runs').mkdir()
    command = qwen_service.launch_command()
    assert command[0] == '/pinned/python'
    assert '--port' in command and '18080' in command
    assert Path(command[-1]).parent.is_dir()
    assert command[-1].endswith('/service')


def test_memory_reader_failure_aborts_instead_of_silently_losing_guard(tmp_path, monkeypatch):
    from thorbench import runtime
    server = Server([], {}, 18080, tmp_path, min_available_bytes=8 * 2**30)
    server.proc = SimpleNamespace(pid=123)
    monkeypatch.setattr(runtime, 'available_memory', Mock(side_effect=OSError('cannot read memory')))
    kill = Mock()
    monkeypatch.setattr(runtime.os, 'killpg', kill)
    server.watch_memory()
    assert server.memory_abort
    kill.assert_called_once()
    assert 'monitor_error' in (tmp_path / 'memory.jsonl').read_text()


def test_low_memory_stops_only_the_owned_process_group(tmp_path, monkeypatch):
    from thorbench import runtime
    server = Server([], {}, 18080, tmp_path, min_available_bytes=8 * 2**30)
    server.proc = SimpleNamespace(pid=123)
    monkeypatch.setattr(runtime, 'available_memory', lambda: 7 * 2**30)
    kill = Mock()
    monkeypatch.setattr(runtime.os, 'killpg', kill)
    server.watch_memory()
    assert server.memory_abort
    kill.assert_called_once_with(123, runtime.signal.SIGTERM)


def test_monitor_log_failure_also_stops_owned_process(tmp_path, monkeypatch):
    from thorbench import runtime
    server = Server([], {}, 18080, tmp_path / 'missing', min_available_bytes=8 * 2**30)
    server.proc = SimpleNamespace(pid=123)
    monkeypatch.setattr(runtime.os, 'killpg', Mock(side_effect=ProcessLookupError))
    server.watch_memory()
    assert server.memory_abort


def test_service_scope_label_is_explicit_and_validated(tmp_path):
    from thorbench.containers import docker_argv
    args = docker_argv('image', 'name', tmp_path, [], service_scope='thor-qwen')
    assert 'thorbench.service=thor-qwen' in args
    assert 'thorbench.service=thor-qwen' not in docker_argv('image', 'name', tmp_path, [])
    with pytest.raises(ValueError, match='service scope'):
        docker_argv('image', 'name', tmp_path, [], service_scope='other')


def test_entrypoint_cleanup_and_start(tmp_path, monkeypatch):
    cleanup = Mock(return_value=0)
    monkeypatch.setattr(qwen_service, 'cleanup', cleanup)
    assert qwen_service.main(['cleanup']) == 0
    cleanup.assert_called_once()
    monkeypatch.setattr(qwen_service, 'launch_command', lambda: ['/pinned/python', 'harness'])
    monkeypatch.setattr(qwen_service, 'prepare_comfy', lambda: None)
    execute = Mock()
    monkeypatch.setattr(qwen_service.os, 'execve', execute)
    qwen_service.main(['start'])
    assert execute.call_args.args[:2] == ('/pinned/python', ['/pinned/python', 'harness'])


def test_config_and_subprocess_wrappers(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen_service, 'ROOT', tmp_path)
    path = tmp_path / qwen_service.CONFIG
    path.parent.mkdir()
    path.write_text('{"value":42}')
    assert qwen_service.read_config() == {'value': 42}
    assert qwen_service.command(['/bin/echo', 'ok']).strip() == 'ok'


def test_container_launcher_propagates_service_scope_and_cleans_exact_instance(tmp_path, monkeypatch):
    from thorbench import containers
    monkeypatch.setenv('THORBENCH_SERVICE_SCOPE', 'thor-qwen')
    process = Mock()
    process.wait.return_value = 0
    process.poll.return_value = 0
    popen = Mock(return_value=process)
    cleanup = Mock()
    monkeypatch.setattr(containers.subprocess, 'Popen', popen)
    monkeypatch.setattr(containers, 'remove_owned', cleanup)
    assert containers.launch('image', tmp_path, ['--model', '/candidate']) == 0
    argv = popen.call_args.args[0]
    assert 'thorbench.service=thor-qwen' in argv
    cleanup.assert_called_once_with(argv[argv.index('--name') + 1])


def test_container_launcher_cleans_failed_start_without_touching_other_instances(tmp_path, monkeypatch):
    from thorbench import containers
    monkeypatch.setattr(containers.subprocess, 'Popen', Mock(side_effect=OSError('failed start')))
    cleanup = Mock()
    monkeypatch.setattr(containers, 'remove_owned', cleanup)
    with pytest.raises(OSError, match='failed start'):
        containers.launch('image', tmp_path, [])
    cleanup.assert_called_once()
    assert cleanup.call_args.args[0].startswith('thorbench-')


@pytest.mark.parametrize('busy', [False, True])
def test_startup_releases_only_idle_comfy_cache(busy):
    paths = []
    def respond(request):
        paths.append(request.url.path)
        if request.url.path == '/queue':
            return httpx.Response(200, json={'queue_running': [[1]] if busy else [], 'queue_pending': []})
        assert json.loads(request.content) == {'unload_models': True, 'free_memory': True}
        return httpx.Response(200)
    with httpx.Client(base_url='http://127.0.0.1:8188', transport=httpx.MockTransport(respond)) as client:
        if busy:
            with pytest.raises(RuntimeError, match='ComfyUI is busy'):
                qwen_service.prepare_comfy(client)
            assert paths == ['/queue']
        else:
            qwen_service.prepare_comfy(client)
            assert paths == ['/queue', '/free']


def test_startup_allows_absent_comfy_but_not_unresponsive_comfy():
    def absent(request):
        raise httpx.ConnectError('connection refused')
    with httpx.Client(base_url='http://127.0.0.1:8188', transport=httpx.MockTransport(absent)) as client:
        qwen_service.prepare_comfy(client)
    def unresponsive(request):
        raise httpx.ReadTimeout('timed out')
    with httpx.Client(base_url='http://127.0.0.1:8188', transport=httpx.MockTransport(unresponsive)) as client:
        with pytest.raises(httpx.ReadTimeout):
            qwen_service.prepare_comfy(client)


def test_startup_rejects_unknown_queue_schema_without_unloading():
    requests = []
    def respond(request):
        requests.append(request.url.path)
        return httpx.Response(200, json={'queue_running': []})
    with httpx.Client(base_url='http://127.0.0.1:8188', transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(ValueError, match='Invalid ComfyUI queue'):
            qwen_service.prepare_comfy(client)
    assert requests == ['/queue']

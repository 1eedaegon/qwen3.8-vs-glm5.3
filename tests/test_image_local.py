from pathlib import Path
import json
import pytest
from thorbench import image_local


def installed(tmp_path):
    for name in ('source/main.py', 'venv/bin/python', 'extra_model_paths.yaml'):
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.touch()
    p=tmp_path/'models/split_files/test.safetensors';p.parent.mkdir(parents=True);p.write_bytes(b'model')
    (tmp_path/'models/verified.json').write_text(json.dumps([{'path':'split_files/test.safetensors','size':5}]))
    return tmp_path


def test_missing_install_fails_before_start(tmp_path):
    with pytest.raises(ValueError, match='Missing'):
        image_local.command(tmp_path)


def test_modified_model_size_rejected(tmp_path):
    cache=installed(tmp_path)
    (cache/'models/split_files/test.safetensors').write_bytes(b'bad')
    with pytest.raises(ValueError, match='size'):
        image_local.command(cache)


def test_model_paths_cannot_escape_install(tmp_path):
    cache=installed(tmp_path)
    (cache/'models/verified.json').write_text(json.dumps([{'path':'../../outside','size':5}]))
    with pytest.raises(ValueError, match='Unsafe'):
        image_local.command(cache)


def test_command_keeps_argument_boundaries_and_caps_memory(tmp_path):
    cache=installed(tmp_path/'path with spaces')
    argv=image_local.command(cache)
    assert f'type=bind,src={cache},dst=/opt/comfy' in argv
    assert argv[argv.index('--memory')+1]=='40g'
    assert argv[argv.index('--listen')+1]=='0.0.0.0'
    assert '--offline' in argv and '--disable-all-custom-nodes' in argv
    assert '--privileged' not in argv


def test_existing_service_is_reused_without_launch(monkeypatch):
    monkeypatch.setattr(image_local,'running',lambda: True)
    monkeypatch.setattr(image_local,'command',lambda *_:pytest.fail('must not launch'))
    assert image_local.main([])==0


def test_port_conflict_does_not_kill_other_service(monkeypatch):
    monkeypatch.setattr(image_local,'running',lambda:False)
    monkeypatch.setattr(image_local.runtime,'port_available',lambda _:False)
    assert image_local.main([])==1


def test_low_memory_does_not_start_container(monkeypatch):
    monkeypatch.setattr(image_local,'running',lambda:False)
    monkeypatch.setattr(image_local.runtime,'port_available',lambda _:True)
    monkeypatch.setattr(image_local.runtime,'available_memory',lambda:2**30)
    assert image_local.main([])==1


def test_bad_mount_delimiter_rejected(tmp_path):
    with pytest.raises(ValueError,match='Unsafe'):
        image_local.command(tmp_path/'bad,name')


def test_running_requires_owned_image_and_name(monkeypatch):
    from types import SimpleNamespace
    def run(argv, **kwargs):
        assert f'label={image_local.LABEL}' in argv
        assert f'ancestor={image_local.IMAGE}' in argv
        assert f'name=^/{image_local.NAME}$' in argv
        return SimpleNamespace(stdout='container-id\n')
    monkeypatch.setattr(image_local.subprocess,'run',run)
    assert image_local.running()


def test_ready_wait_retries_connection_refusal_then_succeeds(monkeypatch,tmp_path):
    from types import SimpleNamespace
    attempts=iter([image_local.httpx.ConnectError('not ready'),SimpleNamespace(status_code=200)])
    class Client:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def get(self,path):
            assert path=='/system_stats'
            item=next(attempts)
            if isinstance(item,Exception):raise item
            return item
    monkeypatch.setattr(image_local.httpx,'Client',Client)
    monkeypatch.setattr(image_local.time,'sleep',lambda _:None)
    server=image_local.ComfyServer([],{},8188,tmp_path)
    server.proc=SimpleNamespace(poll=lambda:None)
    server.wait_ready()


@pytest.mark.parametrize('abort,exitcode',[(True,None),(False,1)])
def test_ready_wait_rejects_memory_guard_or_process_exit(monkeypatch,tmp_path,abort,exitcode):
    from types import SimpleNamespace
    server=image_local.ComfyServer([],{},8188,tmp_path)
    server.proc=SimpleNamespace(poll=lambda:exitcode)
    server.memory_abort=abort
    with pytest.raises(RuntimeError,match='startup failed'):
        server.wait_ready()


def test_ready_timeout(tmp_path):
    server=image_local.ComfyServer([],{},8188,tmp_path,startup_timeout=-1)
    with pytest.raises(TimeoutError):server.wait_ready()


@pytest.mark.parametrize('guard,exitcode,expected',[(False,0,0),(True,0,1),(False,3,3)])
def test_service_exit_propagates_and_restores_handler(monkeypatch,tmp_path,guard,exitcode,expected):
    from types import SimpleNamespace
    monkeypatch.setattr(image_local,'running',lambda:False)
    monkeypatch.setattr(image_local.runtime,'port_available',lambda _:True)
    monkeypatch.setattr(image_local.runtime,'available_memory',lambda:100*2**30)
    monkeypatch.setattr(image_local,'command',lambda _:['dummy'])
    monkeypatch.setattr(image_local,'ROOT',tmp_path)
    (tmp_path/'runs').mkdir()
    before=image_local.signal.getsignal(image_local.signal.SIGTERM)
    class Server:
        def __init__(self,*args,**kwargs):
            assert kwargs['min_available_bytes']==4*2**30
            self.memory_abort=guard;self.proc=SimpleNamespace(wait=lambda:exitcode)
        def __enter__(self):return self
        def __exit__(self,*args):pass
    monkeypatch.setattr(image_local,'ComfyServer',Server)
    assert image_local.main([])==expected
    assert image_local.signal.getsignal(image_local.signal.SIGTERM)==before


def test_interrupt_signal_translates_to_clean_shutdown():
    with pytest.raises(KeyboardInterrupt):image_local.interrupted(15,None)


def test_docker_error_is_reported(monkeypatch):
    def fail():raise image_local.subprocess.CalledProcessError(1,['docker'])
    monkeypatch.setattr(image_local,'running',fail)
    assert image_local.main([])==1


def test_service_writes_files_as_current_user(tmp_path):
    argv=image_local.command(installed(tmp_path))
    assert argv[argv.index('--user')+1]==f'{image_local.os.getuid()}:{image_local.os.getgid()}'
    assert 'HOME=/opt/comfy/home' in argv


def test_moody_profile_requires_reviewed_extension_manifest(tmp_path):
    cache=installed(tmp_path)
    with pytest.raises(ValueError,match='Moody'):
        image_local.command(cache,moody=True)


def test_moody_profile_only_allows_verified_rife_subset(tmp_path,monkeypatch):
    import hashlib
    cache=installed(tmp_path)
    plugin=cache/'source/custom_nodes/thor_rife/__init__.py'
    plugin.parent.mkdir(parents=True);plugin.write_text('NODE_CLASS_MAPPINGS = {}\n')
    manifest=tmp_path/'extension.json'
    manifest.write_text(json.dumps({'files':[{'path':'__init__.py','sha256':hashlib.sha256(plugin.read_bytes()).hexdigest()}]}))
    monkeypatch.setattr(image_local,'MOODY_MANIFEST',manifest)
    argv=image_local.command(cache,moody=True)
    assert '--disable-all-custom-nodes' in argv
    assert argv[argv.index('--whitelist-custom-nodes')+1]=='thor_rife'
    plugin.write_text('changed')
    with pytest.raises(ValueError,match='Moody'):
        image_local.command(cache,moody=True)


def test_moody_manifest_rejects_escape(tmp_path,monkeypatch):
    cache=installed(tmp_path);manifest=tmp_path/'extension.json'
    manifest.write_text(json.dumps({'files':[{'path':'../../outside.py','sha256':'0'*64}]}))
    monkeypatch.setattr(image_local,'MOODY_MANIFEST',manifest)
    with pytest.raises(ValueError,match='Moody'):
        image_local.command(cache,moody=True)


def test_empty_moody_manifest_rejected(tmp_path,monkeypatch):
    cache=installed(tmp_path);manifest=tmp_path/'empty.json';manifest.write_text('{"files": []}')
    monkeypatch.setattr(image_local,'MOODY_MANIFEST',manifest)
    with pytest.raises(ValueError,match='Empty Moody'):
        image_local.command(cache,moody=True)


@pytest.mark.parametrize('available,expected',[(True,0),(False,1)])
def test_existing_service_must_expose_rife_for_moody(monkeypatch,available,expected):
    from types import SimpleNamespace
    monkeypatch.setattr(image_local,'running',lambda:True)
    response=SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'RIFE VFI':{}} if available else {})
    monkeypatch.setattr(image_local.httpx,'get',lambda *a,**kw:response)
    assert image_local.main(['--moody'])==expected

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from thorbench import qwen_reload as reload


def test_cleanup_only_exact_revision_and_preserves_other_files(tmp_path):
    target = tmp_path / reload.CLEANUP_RELATIVE
    target.mkdir(parents=True)
    (target / 'verified.json').write_text('{}')
    (target / 'part.gguf').write_bytes(b'weights')
    other = tmp_path / 'models/qwen/keep'
    other.mkdir(parents=True)
    reload.remove_deepseek(tmp_path)
    assert not target.exists()
    assert other.exists()
    reload.remove_deepseek(tmp_path)


def test_cleanup_refuses_symlink_and_unknown_payload(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    (tmp_path / 'models').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        reload.cleanup_target(tmp_path)
    (tmp_path / 'models').unlink()
    target = tmp_path / reload.CLEANUP_RELATIVE
    target.mkdir(parents=True)
    (target / 'notes.txt').write_text('user work')
    with pytest.raises(ValueError, match='unexpected'):
        reload.remove_deepseek(tmp_path)
    assert (target / 'notes.txt').exists()


def test_disk_check_accounts_for_missing_and_reserve(tmp_path, monkeypatch):
    items = [{'model':'qwen','quant':'iq3','revision':'a'*40,
              'files':[{'path':'part.gguf','size':100,'sha256':'b'*64}]}]
    monkeypatch.setattr(reload.shutil, 'disk_usage', lambda _: SimpleNamespace(free=reload.RESERVE + 99))
    with pytest.raises(ValueError, match='disk'):
        reload.check_disk(tmp_path, items)
    path=tmp_path/'models/qwen/iq3'/('a'*40)/'part.gguf'
    path.parent.mkdir(parents=True);path.write_bytes(b'x'*100)
    assert reload.check_disk(tmp_path,items)['missing_bytes']==0


def test_prepare_download_failure_never_starts_server(tmp_path, monkeypatch):
    calls=[]
    monkeypatch.setattr(reload,'check_disk',lambda *_: {})
    def fail(*_):
        calls.append('download')
        raise RuntimeError('network failed')
    monkeypatch.setattr(reload,'download_candidate',fail)
    with pytest.raises(RuntimeError,match='network'):
        reload.prepare_weights(tmp_path,[{}])
    assert calls==['download']


def test_service_identity_rejects_unrelated_process(tmp_path):
    service=tmp_path/'runs/round6-20261108-dflash/harness/serve.py'
    config=tmp_path/'runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.config.json'
    cases=config.with_name('qwen-dflash-q8-n2.native.json')
    out=tmp_path/'runs/local-qwen-test/service'
    argv=['python',str(service),'--config',str(config),'--cases',str(cases),'--port','18080','--out',str(out)]
    assert reload.service_directory(tmp_path,argv)==out
    assert reload.service_directory(tmp_path,['python','unrelated.py']) is None
    assert reload.service_directory(tmp_path,argv[:-1]+['/tmp/other']) is None
    assert reload.service_directory(tmp_path,argv+['--extra']) is None


def test_service_identity_accepts_only_known_qwen_production_case(tmp_path):
    base = tmp_path / 'runs/round6-20261108-dflash'
    out = tmp_path / 'runs/local-qwen-vision/service'
    argv = ['python', str(base / 'harness/serve.py'), '--config',
            str(tmp_path / 'configs/qwen-local.config.json'), '--cases',
            str(tmp_path / 'configs/qwen-local.native.json'), '--port', '18080', '--out', str(out)]
    assert reload.service_directory(tmp_path, argv) == out
    unrelated = argv[:5] + [str(tmp_path / 'configs/other.json')] + argv[6:]
    assert reload.service_directory(tmp_path, unrelated) is None


@pytest.fixture
def installed(tmp_path, monkeypatch):
    source = reload.ROOT
    root = tmp_path / 'repo'
    store = tmp_path / '.cache/thorbench'
    store.mkdir(parents=True)
    (root/'configs').mkdir(parents=True)
    manifest = json.loads((source/'configs/qwen-local-assets.json').read_text())
    (root/'configs/qwen-local-assets.json').write_text(json.dumps(manifest))
    config_path = root/'runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.config.json'
    config_path.parent.mkdir(parents=True)
    original = source/'runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.config.json'
    config = json.loads(original.read_text().replace('/home/benchmark/.cache/thorbench', str(store)))
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(reload.Path, 'home', classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(reload, 'ROOT', root)
    return root, store, manifest, config


def test_manifest_pins_all_files_to_service_and_rejects_mismatch(installed):
    root, store, items, config = installed
    assert reload.model_assets(root, config) == (store, items)
    wrong = {**config, 'models': {'qwen': {'artifacts': {'iq3':'/wrong','mtp':'/wrong'}}}}
    with pytest.raises(ValueError, match='match service'):
        reload.model_assets(root, wrong)
    config = {**config, 'round6_speculation': {'draft_sha256':'0'*64}}
    with pytest.raises(ValueError, match='draft digest'):
        reload.model_assets(root, config)


@pytest.mark.parametrize('change', ['revision','sha','size','traversal','repo','empty'])
def test_invalid_manifest_fails_before_io(installed, change):
    root, _, items, config = installed
    if change == 'empty': items=[]
    elif change == 'revision': items[0]['revision']='main'
    elif change == 'repo': items[0]['repo']='untrusted/repo'
    elif change == 'sha': items[0]['files'][0]['sha256']='bad'
    elif change == 'size': items[0]['files'][0]['size']=-1
    else: items[0]['files'][0]['path']='../../escape'
    (root/'configs/qwen-local-assets.json').write_text(json.dumps(items))
    with pytest.raises(ValueError): reload.model_assets(root,config)


def test_dry_run_does_not_mutate_or_start(installed, monkeypatch, capsys):
    root, store, _, _ = installed
    monkeypatch.setattr(reload.runtime,'capture',lambda *_args,**_kw:{'returncode':0})
    monkeypatch.setattr(reload,'owned_services',lambda _:[])
    monkeypatch.setattr(reload,'reload_qwen',lambda *_: pytest.fail('dry-run mutated state'))
    assert reload.main(['--dry-run','--remove-deepseek'])==0
    assert str(store/reload.CLEANUP_RELATIVE) in capsys.readouterr().out
    assert not (store/'qwen-reload.lock').exists()


def test_missing_image_refuses_reload(installed,monkeypatch,capsys):
    monkeypatch.setattr(reload.runtime,'capture',lambda *_args,**_kw:{'returncode':1})
    assert reload.main([])==1
    assert 'runtime image' in capsys.readouterr().err


def test_orchestration_orders_stop_cleanup_download_start(installed,monkeypatch):
    import contextlib
    root,store,items,_=installed
    calls=[]
    monkeypatch.setattr(reload,'owned_services',lambda _: [(123,[],root/'service')])
    monkeypatch.setattr(reload,'stop_service',lambda *_:calls.append('stop'))
    monkeypatch.setattr(reload.runner,'exclusive_port',lambda _:contextlib.nullcontext())
    monkeypatch.setattr(reload,'idle_port',lambda:calls.append('idle'))
    monkeypatch.setattr(reload,'remove_deepseek',lambda _:calls.append('cleanup'))
    monkeypatch.setattr(reload,'prepare_weights',lambda *_:calls.append('download') or ['verified'])
    monkeypatch.setattr(reload.local_model,'server_command',lambda *_:['/bin/true','service'])
    monkeypatch.setattr(reload.os,'execvpe',lambda *_:calls.append('start'))
    reload.reload_qwen(root,store,items,True)
    assert calls==['stop','idle','cleanup','download','start']
    receipt=json.loads(next((root/'runs').glob('qwen-reload-*/preparation.json')).read_text())
    assert receipt['status']=='prepared'
    assert receipt['verified_artifacts']==['verified']


def test_failed_download_records_failure_without_start(installed,monkeypatch):
    import contextlib
    root,store,items,_=installed
    monkeypatch.setattr(reload,'owned_services',lambda _:[])
    monkeypatch.setattr(reload.runner,'exclusive_port',lambda _:contextlib.nullcontext())
    monkeypatch.setattr(reload,'idle_port',lambda:None)
    def fail(*_): raise RuntimeError('download failed')
    monkeypatch.setattr(reload,'prepare_weights',fail)
    monkeypatch.setattr(reload.os,'execvpe',lambda *_:pytest.fail('started after failure'))
    with pytest.raises(RuntimeError,match='download failed'):
        reload.reload_qwen(root,store,items,False)
    receipt=json.loads(next((root/'runs').glob('qwen-reload-*/preparation.json')).read_text())
    assert receipt['status']=='failed'


def test_idle_gate_rejects_foreign_server(monkeypatch):
    monkeypatch.setattr(reload.runtime,'port_available',lambda _:False)
    with pytest.raises(RuntimeError,match='another server'):reload.idle_port()
    monkeypatch.setattr(reload.runtime,'port_available',lambda _:True)
    monkeypatch.setattr(reload.runtime,'managed_containers',lambda:['benchmark'])
    with pytest.raises(RuntimeError,match='another server'):reload.idle_port()
    monkeypatch.setattr(reload.runtime,'managed_containers',lambda:[])
    reload.idle_port()


def test_real_service_process_stops_and_requires_cleanup(tmp_path):
    import subprocess
    import sys
    import time
    service=tmp_path/'runs/round6-20261108-dflash/harness/serve.py'
    service.parent.mkdir(parents=True)
    config=service.parent.parent/'configs/qwen-dflash-q8-n2.config.json'
    cases=config.with_name('qwen-dflash-q8-n2.native.json')
    out=tmp_path/'runs/local-qwen-test/service';out.mkdir(parents=True)
    service.write_text('import json, signal, sys, time\nfrom pathlib import Path\n'
        'out=Path(sys.argv[-1])\n'
        'def stop(*args):\n'
        ' (out/"completion.json").write_text(json.dumps({"shutdown_complete":True,"policy_restored":True,"cleanup_errors":[]}))\n'
        ' sys.exit(0)\n'
        'signal.signal(signal.SIGTERM,stop)\n(out/"ready").touch()\n'
        'while True: time.sleep(.1)\n')
    argv=[sys.executable,str(service),'--config',str(config),'--cases',str(cases),'--port','18080','--out',str(out)]
    proc= subprocess.Popen(argv)
    try:
        deadline=time.monotonic()+5
        while not (out/'ready').exists() and time.monotonic()<deadline: time.sleep(.01)
        assert (out/'ready').exists()
        assert any(pid==proc.pid for pid,_,_ in reload.owned_services(tmp_path))
        reload.stop_service(proc.pid,argv,out)
        assert proc.wait(timeout=5)==0
    finally:
        if proc.poll() is None:proc.terminate();proc.wait(timeout=5)


def test_prepare_uses_existing_verified_downloader(monkeypatch,tmp_path):
    monkeypatch.setattr(reload,'check_disk',lambda *_:None)
    monkeypatch.setattr(reload,'download_candidate',lambda item,store:str(store/item['name']))
    assert reload.prepare_weights(tmp_path,[{'name':'one'},{'name':'two'}])==[str(tmp_path/'one'),str(tmp_path/'two')]


def test_main_applies_selected_cleanup_option(installed,monkeypatch):
    calls=[]
    monkeypatch.setattr(reload.runtime,'capture',lambda *_args,**_kw:{'returncode':0})
    monkeypatch.setattr(reload,'owned_services',lambda _:[])
    monkeypatch.setattr(reload,'reload_qwen',lambda *args:calls.append(args))
    assert reload.main(['--remove-deepseek'])==0
    assert calls[0][-1] is True

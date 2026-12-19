import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec=importlib.util.spec_from_file_location('portable_acceptance_check',Path(__file__).with_name('check.py'))
check=importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


@pytest.mark.parametrize('prefix',['error: no such object: ','Error: No such object: ','Error response from daemon: No such container: '])
def test_cleanup_accepts_exact_absence_case_insensitively(monkeypatch,prefix):
    monkeypatch.setattr(check.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stderr=prefix+check.NAME+'\n',stdout='[]'))
    check.cleanup()


@pytest.mark.parametrize('message',['permission denied','error: no such object: another-container'])
def test_cleanup_does_not_hide_unrelated_errors(monkeypatch,message):
    monkeypatch.setattr(check.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stderr=message,stdout='[]'))
    with pytest.raises(RuntimeError):check.cleanup()


@pytest.mark.parametrize('matches',[True,False])
def test_cleanup_only_stops_matching_image_label_and_volume(monkeypatch,matches):
    commands=[]
    record={'Name':'/'+check.NAME,'Id':'owned-id','Image':check.IMAGE if matches else 'wrong',
            'Config':{'Labels':{'thorbench.portable-check':check.NAME}},
            'Mounts':[{'Source':str(check.DATA),'Destination':'/data'}]}
    def run(argv,**kwargs):
        commands.append(argv)
        return SimpleNamespace(returncode=0,stdout=json.dumps([record]),stderr='')
    monkeypatch.setattr(check.subprocess,'run',run)
    if matches:
        check.cleanup()
        assert commands[-1]==['docker','stop','--time','120','owned-id']
    else:
        with pytest.raises(RuntimeError):check.cleanup()
        assert len(commands)==1

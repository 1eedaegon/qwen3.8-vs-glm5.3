import json
import pytest
from thorbench import compare_recovery as r

@pytest.mark.parametrize('line',[
 'NVRM: Xid (PCI:0000:01:00): 43',
 'NVRM: Out of memory [NV_ERR_NO_MEMORY]',
 'Kernel panic - not syncing',
 'Out of memory: Killed process 42',
])
def test_fault_signatures_stop_the_experiment(line):
 assert r.kernel_fault(line)

@pytest.mark.parametrize('line',['docker0: link down','nvmap initialized','INFO allocation complete'])
def test_normal_kernel_messages_are_not_faults(line):
 assert not r.kernel_fault(line)

def test_only_completed_valid_groups_can_resume(tmp_path):
 path=tmp_path/'group';path.mkdir()
 rows=[{'valid':True,'phase':phase} for phase in ['cold']+['warmup']*3+['measurement']*9]
 (path/'requests.json').write_text(json.dumps(rows))
 (path/'shutdown.json').write_text(json.dumps({'container_absent':True,'memory_abort':False}))
 assert r.completed_rows(path)==rows
 (path/'shutdown.json').write_text(json.dumps({'container_absent':True,'memory_abort':True}))
 with pytest.raises(ValueError):r.completed_rows(path)
 (path/'shutdown.json').unlink()
 with pytest.raises(FileNotFoundError):r.completed_rows(path)

def test_incomplete_request_set_is_rejected(tmp_path):
 (tmp_path/'shutdown.json').write_text(json.dumps({'container_absent':True,'memory_abort':False}))
 (tmp_path/'requests.json').write_text('[]')
 with pytest.raises(ValueError):r.completed_rows(tmp_path)

import json
from pathlib import Path

import httpx
import pytest

from thorbench.comfy_policy import Registry, validate_call
from thorbench.comfy_bridge import Bridge, Store


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('name,args', [
    ('shell', {'command': 'id'}), ('comfy_status', {'url': 'http://example.com'}),
    ('comfy_generate', {'workflow': 'flux_image', 'prompt': 'tree', 'graph': {}}),
    ('comfy_generate', {'workflow': '../escape', 'prompt': 'tree'}),
    ('comfy_generate', {'workflow': 'flux_image', 'prompt': 'tree', 'seed': True}),
    ('comfy_generate', {'workflow': 'flux_image', 'prompt': ''}),
    ('comfy_generate', {'workflow': 'h3_video', 'prompt': 'tree', 'image_id': '/etc/passwd'}),
    ('comfy_result', {'job_id': '../../secret'}), ('comfy_cancel', {}),
    ('comfy_status', []),
])
def test_rejects_untrusted_tool_names_arguments_and_paths(name, args):
    with pytest.raises(ValueError):
        validate_call(name, args)


def test_registry_only_changes_declared_fields_and_preserves_source():
    registry = Registry(ROOT)
    source = (ROOT / 'configs/flux-klein-image.api.json').read_bytes()
    graph = registry.graph('flux_image', 'a tree', 12, 'a' * 32)
    assert graph['74']['inputs']['text'] == 'a tree'
    assert graph['73']['inputs']['noise_seed'] == 12
    assert graph['66']['inputs']['width'] == 512
    assert graph['78']['inputs']['filename_prefix'] == 'qwen-chat/' + 'a' * 32 + '/image'
    assert (ROOT / 'configs/flux-klein-image.api.json').read_bytes() == source


@pytest.fixture
def fixture(tmp_path):
    state = {'queue_running': [], 'queue_pending': [], 'history': {}, 'posts': [], 'fail': False}

    def handle(request):
        path = request.url.path
        if request.method == 'POST':
            body = json.loads(request.content or '{}')
            state['posts'].append((path, body))
            if path == '/prompt':
                if state['fail']:
                    raise httpx.ReadTimeout('lost reply', request=request)
                state['queue_pending'] = [[0, body['prompt_id']]]
                return httpx.Response(200, json={'prompt_id': body['prompt_id']})
            if path.endswith('/cancel'):
                state['queue_pending'] = []
                return httpx.Response(200, json={'cancelled': True})
        if path == '/queue':
            return httpx.Response(200, json={k: state[k] for k in ('queue_running', 'queue_pending')})
        if path.startswith('/history/'):
            return httpx.Response(200, json=state['history'])
        return httpx.Response(404, json={})

    store = Store(tmp_path / 'state.sqlite')
    bridge = Bridge(Registry(ROOT), store, httpx.Client(base_url='http://127.0.0.1:8188',
                    transport=httpx.MockTransport(handle)), memory=lambda: 32 * 2**30)
    return bridge, store, state


def test_submission_is_owned_bounded_and_other_sessions_cannot_access(fixture):
    bridge, store, state = fixture
    result = bridge.call('owner-a', 'comfy_generate', {'workflow': 'flux_image', 'prompt': 'a lake'})
    job = store.job('owner-a', result['job_id'])
    assert state['posts'][0][1]['prompt_id'] == job['prompt_id']
    assert bridge.call('owner-b', 'comfy_result', {'job_id': result['job_id']})['ok'] is False
    assert bridge.call('owner-b', 'comfy_cancel', {'job_id': result['job_id']})['ok'] is False
    assert len(state['posts']) == 1
    assert bridge.call('owner-a', 'comfy_generate', {'workflow': 'flux_image', 'prompt': 'another'})['ok'] is False


def test_cancel_uses_atomic_job_endpoint_never_global_interrupt(fixture):
    bridge, store, state = fixture
    result = bridge.call('a', 'comfy_generate', {'workflow': 'flux_image', 'prompt': 'tree'})
    job = store.job('a', result['job_id'])
    cancelled = bridge.call('a', 'comfy_cancel', {'job_id': job['id']})
    assert cancelled['ok']
    assert state['posts'][-1][0] == f"/api/jobs/{job['prompt_id']}/cancel"
    assert all(path != '/interrupt' for path, _ in state['posts'])


def test_low_memory_and_foreign_queue_prevent_submission(fixture):
    bridge, _, state = fixture
    bridge.memory = lambda: 15 * 2**30
    assert not bridge.call('a', 'comfy_generate', {'workflow': 'flux_image', 'prompt': 'tree'})['ok']
    bridge.memory = lambda: 32 * 2**30
    state['queue_running'] = [[0, 'foreign-job']]
    assert not bridge.call('a', 'comfy_generate', {'workflow': 'flux_image', 'prompt': 'tree'})['ok']
    assert not state['posts']


def test_uncertain_submission_is_not_automatically_retried(fixture):
    bridge, store, state = fixture
    state['fail'] = True
    result = bridge.call('a', 'comfy_generate', {'workflow': 'flux_image', 'prompt': 'tree'})
    assert result['status'] == 'unknown'
    assert store.job('a', result['job_id'])['status'] == 'unknown'
    assert not bridge.call('a', 'comfy_generate', {'workflow': 'flux_image', 'prompt': 'tree'})['ok']
    assert len(state['posts']) == 1


def test_outputs_are_scoped_and_can_be_reused_as_video_reference(fixture):
    bridge, store, state = fixture
    created = bridge.call('a', 'comfy_generate', {'workflow': 'flux_image', 'prompt': 'tree'})
    job = store.job('a', created['job_id'])
    state['queue_pending'] = []
    state['history'] = {job['prompt_id']: {'status': {'status_str': 'success'}, 'outputs': {
        '78': {'images': [{'filename': 'image_00001_.png', 'subfolder': 'qwen-chat/' + job['id'], 'type': 'output'}]}}}}
    result = bridge.call('a', 'comfy_result', {'job_id': job['id']})
    assert result['status'] == 'success'
    asset = result['assets'][0]
    assert asset['url'].startswith('/comfy/media/')
    assert store.asset('b', asset['image_id']) is None
    video = bridge.call('a', 'comfy_generate', {'workflow': 'h3_video', 'prompt': 'gentle camera movement', 'image_id': asset['image_id']})
    assert video['ok']
    graph = state['posts'][-1][1]['prompt']
    assert graph['1']['inputs']['image'].endswith(' [output]')
    assert graph['7']['inputs']['length'] == 107


def test_untrusted_output_paths_are_not_exposed(fixture):
    bridge, store, state = fixture
    created = bridge.call('a', 'comfy_generate', {'workflow': 'flux_image', 'prompt': 'tree'})
    job = store.job('a', created['job_id'])
    state['history'] = {job['prompt_id']: {'status': {'status_str': 'success'}, 'outputs': {
        '78': {'images': [{'filename': '../secret', 'subfolder': '', 'type': 'output'}]}}}}
    assert bridge.call('a', 'comfy_result', {'job_id': job['id']})['assets'] == []


def test_memory_watchdog_targets_only_owned_job(fixture):
    bridge, store, state = fixture
    created = bridge.call('a', 'comfy_generate', {'workflow': 'flux_image', 'prompt': 'tree'})
    job = store.job('a', created['job_id'])
    bridge.memory = lambda: 7 * 2**30
    bridge.tick()
    assert state['posts'][-1][0] == f"/api/jobs/{job['prompt_id']}/cancel"
    assert store.job('a', job['id'])['status'] == 'cancel_requested'


def test_status_and_catalog_do_not_disclose_other_session_jobs(fixture):
    bridge, store, state = fixture
    bridge.call('a', 'comfy_generate', {'workflow': 'flux_image', 'prompt': 'tree'})
    assert bridge.call('b', 'comfy_status', {})['jobs'] == []
    assert len(bridge.call('b', 'comfy_list_workflows', {})['workflows']) == 3


def test_h3_requires_owned_image_and_cancelled_job_is_terminal(fixture):
    bridge, store, state = fixture
    assert not bridge.call('a', 'comfy_generate', {'workflow': 'h3_video', 'prompt': 'lake'})['ok']
    result = bridge.call('a', 'comfy_generate', {'workflow': 'h3_video', 'prompt': 'wave', 'image_id': 'moody_lake'})
    assert result['ok']
    job_id = result['job_id']
    bridge.call('a', 'comfy_cancel', {'job_id': job_id})
    assert bridge.call('a', 'comfy_result', {'job_id': job_id})['status'] == 'cancelled'
    count = len(state['posts'])
    bridge.call('a', 'comfy_cancel', {'job_id': job_id})
    assert len(state['posts']) == count


def test_registry_detects_tampering_and_moody_has_fixed_output(tmp_path):
    registry = Registry(ROOT)
    graph = registry.graph('moody_image', 'a mountain lake', 4294967295, 'c' * 32)
    assert graph['11']['inputs']['noise_seed'] == 68
    assert graph['9']['inputs']['filename_prefix'].startswith('qwen-chat/')
    (tmp_path / 'configs').mkdir()
    manifest = json.loads((ROOT / 'configs/comfy-chat-registry.json').read_text())
    for entry in manifest.values():
        (tmp_path / 'configs' / entry['file']).write_text('{}')
    (tmp_path / 'configs/comfy-chat-registry.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='checksum'):
        Registry(tmp_path)


@pytest.mark.parametrize('template,node,key', [
    ('moody-lake-image', '4', 'text'),
    ('moody-lake-video', '6', 'text'),
    ('h3-moody-lake', '7', 'prompt'),
])
def test_lake_prompts_match_between_api_and_ui(template, node, key):
    configs = ROOT / 'configs'
    api = json.loads((configs / f'{template}.api.json').read_text())
    ui = json.loads((configs / f'{template}.workflow.json').read_text())
    prompt = api[node]['inputs'][key]
    assert 'lake' in prompt.lower()
    assert any(prompt in (item.get('widgets_values') or []) for item in ui['nodes'])

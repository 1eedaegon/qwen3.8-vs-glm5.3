"""CPU-only contracts for the one pinned SGLang capacity retry."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import httpx
import pytest

SPEC = importlib.util.spec_from_file_location('r7_capacity_tested', Path(__file__).with_name('capacity_stage.py'))
capacity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capacity)


@pytest.fixture(autouse=True)
def no_external(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail('capacity tests must not start processes, models, recovery, or HTTP')
    monkeypatch.setattr(subprocess, 'run', denied)
    monkeypatch.setattr(subprocess, 'Popen', denied)
    monkeypatch.setattr(httpx, 'AsyncClient', denied)
    monkeypatch.setattr(capacity.stage.frozen.runner, 'execute', denied)
    monkeypatch.setattr(capacity.stage.frozen.runner, 'recover_memory', denied)


@pytest.fixture
def setup():
    root = Path(__file__).parents[1] / 'configs'
    config = json.loads((root / 'sglang-fp4local-off-deferred.config.json').read_text())
    cases = json.loads((root / 'sglang-fp4local-off.screen.json').read_text())
    return {**config, 'round7_sglang_static_fraction': 0.95, 'stage_identity': {'mode': 'screen'}}, cases


def prepare(tmp_path, setup):
    config, cases = setup
    cp, ap = tmp_path / 'config.json', tmp_path / 'cases.json'
    cp.write_text(json.dumps(config)); ap.write_text(json.dumps(cases))
    return cp, ap


@pytest.mark.parametrize('fraction', [0.85, 0.923, 0.94, 0.95])
def test_fraction_and_identity_preserve_frozen_configuration(setup, tmp_path, fraction):
    config, cases = setup
    config = {**config, 'round7_sglang_static_fraction': fraction}
    before = copy.deepcopy((config, cases))
    cp, ap = prepare(tmp_path, (config, cases))
    original = capacity.engines.memory_fraction
    with capacity.extension(), capacity.stage.extension():
        result, actual = capacity.stage.frozen.configuration(cp, ap, 'screen', 1, Path('unused'))
        assert capacity.engines.memory_fraction(1, 1) == fraction
        identity = result['round7_capacity_extension']
        assert identity['source_sha256'] == hashlib.sha256(capacity.SOURCE.read_bytes()).hexdigest()
        assert identity['stage_sha256'] == hashlib.sha256(capacity.STAGE_SOURCE.read_bytes()).hexdigest()
        assert identity['static_fraction'] == fraction
        assert result['stage_identity']['config_sha256'] == hashlib.sha256(cp.read_bytes()).hexdigest()
        assert result['round7_extension']['source_sha256'] == identity['stage_sha256']
        assert actual == cases and result['limits'] == config['limits']
    assert capacity.engines.memory_fraction is original
    assert (config, cases) == before


@pytest.mark.parametrize('fraction', [None, True, False, '0.95', 0, 0.849, 0.951, 1, float('nan'), float('inf'), float('-inf')])
def test_rejects_invalid_fraction_before_runtime(setup, fraction):
    config, cases = setup
    with pytest.raises(ValueError):
        capacity.validate({**config, 'round7_sglang_static_fraction': fraction}, cases)


@pytest.mark.parametrize('change', ['vllm', 'llama', 'unpinned', 'other_image', 'reserve', 'live', 'tokens', 'mamba', 'empty_cases', 'extra_engine'])
def test_rejects_other_engines_images_and_changed_guards(setup, change):
    config, cases = copy.deepcopy(setup)
    spec = config['engines']['sglang-r7']
    if change == 'vllm': spec['kind'] = 'vllm'
    elif change == 'llama': cases[0].pop('engine')
    elif change == 'unpinned': spec['image'] = 'tag:latest'
    elif change == 'other_image': spec['image'] = 'sha256:' + 'a' * 64
    elif change == 'reserve': config['limits']['reserve_gib'] = 5
    elif change == 'live': config['limits']['min_available_gib'] = 3
    elif change == 'tokens': spec['args'][spec['args'].index('--max-total-tokens')+1] = '4096'
    elif change == 'mamba': spec['args'][spec['args'].index('--max-mamba-cache-size')+1] = '8'
    elif change == 'empty_cases': cases = []
    elif change == 'extra_engine': config['engines']['other'] = {'kind':'vllm'}
    with pytest.raises(ValueError): capacity.validate(config, cases)


def test_missing_configuration_cannot_enable_fraction():
    original = capacity.engines.memory_fraction
    with capacity.extension():
        with pytest.raises(ValueError, match='validated'): capacity.engines.memory_fraction(100, 200)
    assert capacity.engines.memory_fraction is original


@pytest.mark.parametrize('raises', [False, True])
def test_main_preserves_return_and_restores_on_exception(monkeypatch, raises):
    original_config = capacity.stage.frozen.configuration
    original_fraction = capacity.engines.memory_fraction
    def main(argv):
        assert argv == ['sentinel']
        assert capacity.engines.memory_fraction is not original_fraction
        if raises: raise RuntimeError('expected failure')
        return 7
    monkeypatch.setattr(capacity.stage, 'main', main)
    if raises:
        with pytest.raises(RuntimeError): capacity.main(['sentinel'])
    else: assert capacity.main(['sentinel']) == 7
    assert capacity.stage.frozen.configuration is original_config
    assert capacity.engines.memory_fraction is original_fraction


def test_real_cli_rejects_non_sglang_before_run_stage(setup, tmp_path, monkeypatch):
    config, cases = copy.deepcopy(setup)
    config['engines']['sglang-r7']['kind'] = 'vllm'
    cp, ap = prepare(tmp_path, (config, cases))
    monkeypatch.setattr(capacity.stage.frozen, 'run_stage', lambda *a, **k: pytest.fail('runtime reached'))
    assert capacity.main(['--config',str(cp),'--cases',str(ap),'--out',str(tmp_path/'out'),'--mode','screen']) == 2


@pytest.mark.parametrize('fraction', [0.923, 0.94, 0.95])
def test_generated_sglang_command_receives_exact_fraction_once(setup, tmp_path, fraction):
    source, cases = setup
    cp, ap = prepare(tmp_path, ({**source, 'round7_sglang_static_fraction': fraction}, cases))
    with capacity.extension(), capacity.stage.extension():
        config, cases = capacity.stage.frozen.configuration(cp, ap, 'screen', 1, Path('unused'))
        case=cases[0]; spec=config['engines'][case['engine']]
        fraction=capacity.engines.memory_fraction(100,200)
        args=capacity.engines.command(spec,case,'/model',18080,1024,1,fraction,'/store','/cache')
        assert args.count('--mem-fraction-static') == 1
        assert args[args.index('--mem-fraction-static')+1] == str(fraction)
        assert args[1] == str(capacity.stage.LAUNCHER)


@pytest.mark.parametrize('mode', ['screen'])
def test_configuration_boundary_retains_mode_for_all_paths(setup, monkeypatch, mode):
    config, cases = setup
    original = {**config, 'stage_identity': {'mode': mode}}
    monkeypatch.setattr(capacity.stage.frozen, 'configuration', lambda *a, **k: (original, cases))
    with capacity.extension():
        actual, selected = capacity.stage.frozen.configuration()
        assert actual['stage_identity'] == {'mode': mode}
        assert selected == cases
        assert capacity.engines.memory_fraction(1, 2) == 0.95
    assert 'round7_capacity_extension' not in original


def test_every_case_must_use_selected_sglang(setup):
    config, cases = setup
    with pytest.raises(ValueError, match='pinned SGLang'):
        capacity.validate(config, cases + [{**cases[0], 'engine':'other'}])


@pytest.mark.parametrize('mode', ['chat', 'coding'])
def test_native_modes_rejected_before_any_runtime(setup, monkeypatch, mode):
    config, cases = setup
    monkeypatch.setattr(capacity.stage.frozen, 'configuration',
                        lambda *a, **k: ({**config, 'stage_identity': {'mode': mode}}, cases))
    with capacity.extension():
        with pytest.raises(ValueError, match='screen'):
            capacity.stage.frozen.configuration()
        with pytest.raises(ValueError, match='validated'):
            capacity.engines.memory_fraction(1, 2)


@pytest.mark.parametrize('mtp', [1, 4, -1, False])
def test_only_target_off_is_authorized(setup, mtp):
    config, cases = setup
    with pytest.raises(ValueError, match='mtp'):
        capacity.validate(config, [{**cases[0], 'mtp': mtp}])

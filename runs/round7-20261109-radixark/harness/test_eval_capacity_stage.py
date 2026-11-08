"""No-runtime contracts for native Chat32/coding3 SGLang capacity evaluation."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import httpx
import pytest

SPEC = importlib.util.spec_from_file_location('r7_eval_capacity_tested', Path(__file__).with_name('eval_capacity_stage.py'))
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)
SANDBOX = 'sha256:' + 'a' * 64


@pytest.fixture(autouse=True)
def no_external(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail('evaluation-wrapper tests cannot start processes, models, HTTP, or recovery')
    monkeypatch.setattr(subprocess, 'run', denied)
    monkeypatch.setattr(subprocess, 'Popen', denied)
    monkeypatch.setattr(httpx, 'AsyncClient', denied)
    monkeypatch.setattr(evaluation.capacity.stage.frozen.runner, 'execute', denied)
    monkeypatch.setattr(evaluation.capacity.stage.frozen.runner, 'recover_memory', denied)
    monkeypatch.setattr(evaluation.capacity.stage.frozen.adapter, 'load_coding', denied)


def fixture(mode):
    root = Path(__file__).parents[1] / 'configs'
    config = json.loads((root / 'sglang-fp4local-off-native-allocator.config.json').read_text())
    cases = json.loads((root / 'sglang-fp4local-off.screen.json').read_text())
    spec = config['engines']['sglang-r7']
    spec['args'][spec['args'].index('--max-total-tokens') + 1] = str(4096 if mode == 'chat' else 16384)
    spec['args'] += ['--reasoning-parser', 'qwen3', '--cuda-graph-backend-prefill', 'disabled',
                     '--cuda-graph-backend-decode', 'full']
    cases[0]['reasoning_parser'] = 'qwen3'
    if mode == 'coding':
        spec['args'] += ['--tool-call-parser', 'qwen3_coder']
        cases[0]['tool_call_parser'] = 'qwen3_coder'
    config['stage_identity'] = {'mode': mode}
    return config, cases


def prepared(tmp_path, mode):
    config, cases = fixture(mode)
    cp, ap = tmp_path / 'config.json', tmp_path / 'cases.json'
    cp.write_text(json.dumps(config)); ap.write_text(json.dumps(cases))
    base = evaluation.capacity.stage.frozen
    prepared_config, prepared_cases = base.configuration(cp, ap, mode, 1, base.chatrun.DEFAULT_SCRIPT,
                                                         SANDBOX if mode == 'coding' else None)
    return prepared_config, prepared_cases, cp, ap


@pytest.mark.parametrize('mode', ['chat', 'coding'])
def test_native_configuration_preserves_real_mode_and_source_identity(tmp_path, mode):
    cap = evaluation.capacity
    before = fixture(mode)
    with evaluation.extension(), cap.extension(), cap.stage.extension():
        config, cases, cp, _ = prepared(tmp_path, mode)
        assert config['stage_identity']['mode'] == mode
        assert cap.engines.memory_fraction(1, 2) == 0.94
        identity = config['round7_capacity_extension']
        assert identity['source_sha256'] == hashlib.sha256(evaluation.SOURCE.read_bytes()).hexdigest()
        assert identity['capacity_stage_sha256'] == hashlib.sha256(cap.SOURCE.read_bytes()).hexdigest()
        assert identity['stage_sha256'] == hashlib.sha256(cap.STAGE_SOURCE.read_bytes()).hexdigest()
        assert identity['static_fraction'] == 0.94
        assert identity['contracts']['chat']['context'] == 4096
        assert identity['contracts']['coding']['context'] == 16384
        assert config['stage_identity']['config_sha256'] == hashlib.sha256(cp.read_bytes()).hexdigest()
        assert config['round7_extension']['source_sha256'] == identity['stage_sha256']
        if mode == 'chat':
            assert config['chat_replay']['quality_cases'] == 12
            assert config['chat_replay']['expected_requests_per_restart'] == 32
        else:
            assert config['coding_agent']['context'] == 16384
        assert cases == before[1]
    assert fixture(mode) == before


@pytest.mark.parametrize('mode', ['chat', 'coding'])
def test_native_adapter_launch_uses_exact_context_and_extras_once(tmp_path, monkeypatch, mode):
    cap = evaluation.capacity
    base = cap.stage.frozen
    with evaluation.extension(), cap.extension(), cap.stage.extension():
        config, cases, _, _ = prepared(tmp_path, mode)
        case = cases[0]
        monkeypatch.setattr(cap.engines, 'preflight', lambda *a: None)
        monkeypatch.setattr(base.runner, 'reusable_memory', lambda *a: 110 * 2**30)
        monkeypatch.setattr(base.runner, 'parse_total_memory', lambda: 123 * 2**30)
        monkeypatch.setattr(base.runner, 'execute', lambda *a, **kw: {'status':'captured'})
        result = base.adapter.launch(config, case, 18199, tmp_path, 1, base.chatrun.DEFAULT_SCRIPT)
        launch = json.loads((tmp_path / 'launch.json').read_text())
        args = launch['argv']
        assert result == {'status':'captured'}
        assert launch['mode'] == mode and launch['gpu_memory_fraction'] == 0.94
        assert launch['context'] == (4096 if mode == 'chat' else 16384)
        assert args[args.index('--context-length') + 1] == str(launch['context'])
        assert args[args.index('--max-total-tokens') + 1] == str(launch['context'])
        assert args[args.index('--mem-fraction-static') + 1] == '0.94'
        assert args.count('--max-total-tokens') == args.count('--reasoning-parser') == 1
        assert args[1] == str(cap.stage.LAUNCHER)
        if mode == 'coding':
            assert args.count('--tool-call-parser') == 1
            assert launch['tool_call_parser'] == 'qwen3_coder'


@pytest.mark.parametrize('mode', ['screen', None, 'unknown'])
def test_other_modes_rejected(mode):
    config, cases = fixture('chat')
    with pytest.raises(ValueError, match='chat/coding'):
        evaluation.validate({**config, 'stage_identity': {'mode': mode}}, cases)


@pytest.mark.parametrize('fraction', [None, True, '0.94', 0.85, 0.95, float('nan'), float('inf')])
def test_fraction_must_be_exact_094(fraction):
    config, cases = fixture('chat')
    with pytest.raises(ValueError):
        evaluation.validate({**config, 'round7_sglang_static_fraction': fraction}, cases)


@pytest.mark.parametrize('change', ['vllm', 'llama', 'image', 'mtp', 'reserve', 'live', 'tokens', 'mamba',
                                     'reasoning_arg', 'reasoning_case', 'tool_arg', 'tool_case',
                                     'allocator_true', 'allocator_missing', 'allocator_alias',
                                     'allocator_duplicate', 'empty_cases', 'other_case', 'extra_engine'])
def test_scope_and_parser_and_allocator_guards(change):
    config, cases = fixture('coding')
    spec = config['engines']['sglang-r7']
    if change == 'vllm': spec['kind'] = 'vllm'
    elif change == 'llama': cases[0].pop('engine')
    elif change == 'image': spec['image'] = SANDBOX
    elif change == 'mtp': cases[0]['mtp'] = 1
    elif change == 'reserve': config['limits']['reserve_gib'] = 5
    elif change == 'live': config['limits']['min_available_gib'] = 3
    elif change == 'tokens': spec['args'][spec['args'].index('--max-total-tokens')+1] = '4096'
    elif change == 'mamba': spec['args'][spec['args'].index('--max-mamba-cache-size')+1] = '8'
    elif change == 'reasoning_arg': spec['args'][spec['args'].index('--reasoning-parser')+1] = 'auto'
    elif change == 'reasoning_case': cases[0]['reasoning_parser'] = 'auto'
    elif change == 'tool_arg': spec['args'][spec['args'].index('--tool-call-parser')+1] = 'auto'
    elif change == 'tool_case': cases[0]['tool_call_parser'] = 'auto'
    elif change == 'allocator_true': spec['env'] = [x.replace('expandable_segments:False', 'expandable_segments:True') for x in spec['env']]
    elif change == 'allocator_missing': spec['env'] = [x for x in spec['env'] if not x.startswith('PYTORCH_CUDA_ALLOC_CONF=')]
    elif change == 'allocator_alias': spec['env'] += ['PYTORCH_ALLOC_CONF=expandable_segments:True']
    elif change == 'allocator_duplicate': spec['env'] += [next(x for x in spec['env'] if x.startswith('PYTORCH_CUDA_ALLOC_CONF='))]
    elif change == 'empty_cases': cases = []
    elif change == 'other_case': cases += [{**cases[0], 'engine': 'other'}]
    elif change == 'extra_engine': config['engines']['other'] = {'kind': 'vllm'}
    with pytest.raises(ValueError): evaluation.validate(config, cases)


@pytest.mark.parametrize('mode', ['chat', 'coding'])
def test_validate_does_not_mutate_input_or_rename_mode(mode):
    pair = fixture(mode)
    original = copy.deepcopy(pair)
    assert evaluation.validate(*pair) == 0.94
    assert pair == original


@pytest.mark.parametrize('raises', [False, True])
def test_main_restores_capacity_functions_and_preserves_failure(monkeypatch, raises):
    cap = evaluation.capacity
    originals = cap.validate, cap.identity, cap.engines.memory_fraction, cap.stage.frozen.configuration
    def fake_main(argv):
        assert argv == ['sentinel']
        assert cap.validate is evaluation.validate and cap.identity is evaluation.identity
        if raises: raise RuntimeError('expected')
        return 130
    monkeypatch.setattr(cap, 'main', fake_main)
    if raises:
        with pytest.raises(RuntimeError): evaluation.main(['sentinel'])
    else: assert evaluation.main(['sentinel']) == 130
    assert (cap.validate, cap.identity, cap.engines.memory_fraction, cap.stage.frozen.configuration) == originals


def test_invalid_native_parser_rejected_by_frozen_cli_before_runtime(tmp_path, monkeypatch):
    config, cases = fixture('coding')
    cases[0]['reasoning_parser'] = 'wrong'
    cp, ap = tmp_path / 'config.json', tmp_path / 'cases.json'
    cp.write_text(json.dumps(config)); ap.write_text(json.dumps(cases))
    base = evaluation.capacity.stage.frozen
    monkeypatch.setattr(base, 'run_stage', lambda *a, **kw: pytest.fail('runtime reached'))
    assert evaluation.main(['--config',str(cp),'--cases',str(ap),'--out',str(tmp_path/'out'),
                            '--mode','coding','--coding-sandbox-image',SANDBOX]) == 2


@pytest.mark.parametrize('change', ['missing_prefill', 'prefill_full', 'missing_decode', 'decode_disabled',
                                     'disable_alias', 'disable_decode_alias', 'config_override'])
def test_graph_contract_cannot_increase_prefill_or_disable_decode(change):
    config, cases = fixture('chat')
    args = config['engines']['sglang-r7']['args']
    if change == 'missing_prefill':
        i = args.index('--cuda-graph-backend-prefill'); del args[i:i+2]
    elif change == 'prefill_full': args[args.index('--cuda-graph-backend-prefill')+1] = 'full'
    elif change == 'missing_decode':
        i = args.index('--cuda-graph-backend-decode'); del args[i:i+2]
    elif change == 'decode_disabled': args[args.index('--cuda-graph-backend-decode')+1] = 'disabled'
    elif change == 'disable_alias': args.append('--disable-cuda-graph')
    elif change == 'disable_decode_alias': args.append('--disable-decode-cuda-graph')
    elif change == 'config_override': args += ['--cuda-graph-config', '{"decode":{"backend":"disabled"}}']
    with pytest.raises(ValueError): evaluation.validate(config, cases)


@pytest.mark.parametrize('argument', ['--disable-cuda', '--disable-decode-cuda',
                                      '--cuda-graph-conf', '--cuda-graph-conf={"decode":{"backend":"disabled"}}'])
def test_abbreviated_graph_override_is_rejected(argument):
    config, cases = fixture('chat')
    config['engines']['sglang-r7']['args'].append(argument)
    with pytest.raises(ValueError, match='graph override'):
        evaluation.validate(config, cases)


def test_valid_longer_graph_options_are_preserved():
    config, cases = fixture('chat')
    arguments = config['engines']['sglang-r7']['args']
    assert '--cuda-graph-max-bs-decode' in arguments
    assert '--cuda-graph-max-bs-prefill' in arguments
    assert evaluation.validate(config, cases) == 0.94

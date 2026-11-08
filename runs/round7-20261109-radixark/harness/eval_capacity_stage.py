"""Native Chat32/coding3 contracts over the unchanged capacity and R5 lifecycle."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path

SOURCE = Path(__file__).resolve()
CAPACITY_SOURCE = SOURCE.with_name('capacity_stage.py')
_spec = importlib.util.spec_from_file_location('round7_eval_capacity_base', CAPACITY_SOURCE)
capacity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(capacity)
ALLOCATOR_ENV = 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False,pinned_max_round_threshold_mb:1024'
CONTRACTS = {'chat': {'context': 4096, 'quality_requests': 12, 'speed_requests': 20,
                      'expected_requests': 32},
             'coding': {'context': 16384, 'expected_tasks': 3}}


def validate_case(config, case, mode):
    if type(case.get('mtp')) is not int or case['mtp'] != 0:
        raise ValueError('native capacity evaluation requires target-only mtp=0')
    spec = config['engines'].get(case.get('engine'), {})
    if spec.get('kind') != 'sglang' or spec.get('image') != capacity.PINNED_IMAGE:
        raise ValueError('native evaluation requires the exact pinned SGLang image')
    arguments = capacity.stage.extra_arguments(spec, case)
    forbidden = {'--cuda-graph-config', '--disable-cuda-graph', '--disable-decode-cuda-graph'}
    flags = [argument.split('=', 1)[0] for argument in arguments if argument.startswith('--')]
    if any(key.startswith(flag) for flag in flags for key in forbidden):
        raise ValueError('graph override conflicts with explicit prefill-disabled/decode-full contract')
    expected = {'--max-total-tokens': str(CONTRACTS[mode]['context']),
                '--max-mamba-cache-size': '4', '--reasoning-parser': 'qwen3',
                '--cuda-graph-backend-prefill': 'disabled', '--cuda-graph-backend-decode': 'full'}
    if mode == 'coding':
        expected = {**expected, '--tool-call-parser': 'qwen3_coder'}
    if any(capacity.stage.frozen.parser_value(arguments, flag) != value for flag, value in expected.items()):
        raise ValueError('native pool limits and explicit parser arguments must match the evaluation contract')
    if case.get('reasoning_parser') != 'qwen3' or (mode == 'coding' and case.get('tool_call_parser') != 'qwen3_coder'):
        raise ValueError('declared native parsers must match qwen3/qwen3_coder')
    env = spec.get('env', [])
    if not capacity.stage.frozen.strings(env):
        raise ValueError('native allocator environment must be a string list')
    allocator = [v for v in env if v.split('=', 1)[0] in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF')]
    if allocator != [ALLOCATOR_ENV]:
        raise ValueError('native non-expandable allocator environment must remain exact and unambiguous')


def validate(config, cases):
    mode = config.get('stage_identity', {}).get('mode')
    if mode not in CONTRACTS:
        raise ValueError('native capacity wrapper supports only actual chat/coding modes')
    fraction = config.get('round7_sglang_static_fraction')
    if type(fraction) not in (int, float) or fraction != 0.94:
        raise ValueError('native capacity evaluation requires explicit static fraction 0.94')
    limits = config.get('limits', {})
    if limits.get('reserve_gib') != 6 or limits.get('min_available_gib') != 4:
        raise ValueError('native evaluation retains reserve 6 GiB and live minimum 4 GiB')
    if len(config.get('engines', {})) != 1 or not cases:
        raise ValueError('native evaluation requires one explicitly selected SGLang engine')
    for case in cases:
        validate_case(config, case, mode)
    return 0.94


def identity(fraction):
    digest = capacity.stage.frozen.digest
    return {'schema_version': 1, 'source_path': str(SOURCE), 'source_sha256': digest(SOURCE),
            'capacity_stage_path': str(CAPACITY_SOURCE), 'capacity_stage_sha256': digest(CAPACITY_SOURCE),
            'stage_path': str(capacity.STAGE_SOURCE), 'stage_sha256': digest(capacity.STAGE_SOURCE),
            'image': capacity.PINNED_IMAGE, 'static_fraction': fraction,
            'contracts': {mode: dict(contract) for mode, contract in CONTRACTS.items()},
            'allocator_env': ALLOCATOR_ENV,
            'cuda_graph': {'prefill': 'disabled', 'decode': 'full'},
            'scope': 'native chat/coding, mtp=0; unchanged R5 requests and live guards; no physical-memory guarantee'}


@contextmanager
def extension():
    original_validate, original_identity = capacity.validate, capacity.identity
    try:
        capacity.validate, capacity.identity = validate, identity
        yield
    finally:
        capacity.validate, capacity.identity = original_validate, original_identity


def main(argv=None):
    with extension():
        return capacity.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())

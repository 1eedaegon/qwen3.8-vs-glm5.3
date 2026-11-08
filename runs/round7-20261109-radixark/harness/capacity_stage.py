"""Explicit cache-budget retry for one pinned SGLang image; physical guards remain."""
from contextlib import contextmanager
import importlib.util
import math
from pathlib import Path

from thorbench import engines

SOURCE = Path(__file__).resolve()
STAGE_SOURCE = SOURCE.with_name('stage.py')
PINNED_IMAGE = 'sha256:30011d0eb7c9ce905eca2e71f0bdf6b7580ecc041c48ed1184e9876c58472f5b'
_spec = importlib.util.spec_from_file_location('round7_capacity_base', STAGE_SOURCE)
stage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage)


def validate(config, cases):
    if config.get('stage_identity', {}).get('mode') != 'screen':
        raise ValueError('capacity retry is restricted to screen mode')
    fraction = config.get('round7_sglang_static_fraction')
    if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0.85 <= fraction <= 0.95:
        raise ValueError('explicit finite SGLang static fraction in 0.85..0.95 required')
    limits = config.get('limits', {})
    if limits.get('reserve_gib') != 6 or limits.get('min_available_gib') != 4:
        raise ValueError('capacity retry must retain reserve 6 GiB and live minimum 4 GiB')
    specs = config.get('engines', {})
    if len(specs) != 1 or not cases:
        raise ValueError('capacity retry requires one explicitly selected SGLang engine')
    for case in cases:
        if type(case.get('mtp')) is not int or case['mtp'] != 0:
            raise ValueError('capacity retry requires target-only mtp=0')
        spec = specs.get(case.get('engine'), {})
        if spec.get('kind') != 'sglang' or spec.get('image') != PINNED_IMAGE:
            raise ValueError('capacity retry accepts only the exact pinned SGLang image')
        arguments = stage.extra_arguments(spec, case)
        for flag, expected in (('--max-total-tokens', '2048'), ('--max-mamba-cache-size', '4')):
            if stage.frozen.parser_value(arguments, flag) != expected:
                raise ValueError(f'capacity retry must retain {flag} {expected}')
    return float(fraction)


def identity(fraction):
    return {'schema_version': 1, 'source_path': str(SOURCE),
            'source_sha256': stage.frozen.digest(SOURCE),
            'stage_path': str(STAGE_SOURCE), 'stage_sha256': stage.frozen.digest(STAGE_SOURCE),
            'image': PINNED_IMAGE, 'static_fraction': fraction,
            'scope': 'screen/mtp=0 SGLang cache budget; no physical-memory guarantee; guards unchanged'}


@contextmanager
def extension():
    original_configuration = stage.frozen.configuration
    original_fraction = engines.memory_fraction
    fraction = None

    def configuration(*args, **kwargs):
        nonlocal fraction
        fraction = None
        config, cases = original_configuration(*args, **kwargs)
        fraction = validate(config, cases)
        return {**config, 'round7_capacity_extension': identity(fraction)}, cases

    def memory_fraction(*args, **kwargs):
        if fraction is None:
            raise ValueError('capacity fraction requires a validated SGLang configuration')
        return fraction

    try:
        stage.frozen.configuration = configuration
        engines.memory_fraction = memory_fraction
        yield
    finally:
        stage.frozen.configuration = original_configuration
        engines.memory_fraction = original_fraction


def main(argv=None):
    with extension():
        return stage.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())

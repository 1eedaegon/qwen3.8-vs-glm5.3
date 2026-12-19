"""Bounded C1 recipe selection; speed eligibility is not semantic accuracy."""
import json
import math
import statistics

from .model_compare import request_body

VARIANTS = ('qwen-mtp3', 'qwen-mtp4', 'inkling-base', 'inkling-head', 'inkling-split')


def arguments(argv, variant):
    if variant not in VARIANTS:
        raise ValueError('unknown optimization variant')
    qwen = variant.startswith('qwen')
    spec = ({'method': 'mtp', 'num_speculative_tokens': int(variant[-1])} if qwen else
            {'method': 'dspark', 'num_speculative_tokens': 7,
             'draft_sample_method': 'probabilistic', 'kv_cache_dtype': 'bfloat16'})
    overrides = {'--max-model-len': '32768', '--max-num-seqs': '1',
                 '--max-num-batched-tokens': '8192',
                 '--kv-cache-memory-bytes': str((8 if qwen else 20) * 2**30),
                 '--gpu-memory-utilization': '0.1',
                 '--kv-cache-dtype': 'fp8_e4m3' if variant == 'inkling-split' else 'bfloat16',
                 '--speculative-config': json.dumps(spec)}
    result, skip = [], False
    for value in argv:
        if skip:
            skip = False
        elif value in overrides:
            skip = True
        elif value not in ('--enable-prefix-caching', '--no-enable-prefix-caching'):
            result = [*result, value]
    return [*result, *(item for pair in overrides.items() for item in pair),
            '--no-enable-prefix-caching']


def environment(variant):
    if variant.startswith('qwen'):
        return {}
    return {'MJOLNIR_LM_HEAD': '' if variant == 'inkling-base' else 'fp8'}


def body(model, prompt, phase):
    base = {key: value for key, value in request_body(model, prompt).items()
            if key not in ('min_tokens', 'ignore_eos', 'max_tokens')}
    if phase in ('fixed', 'warmup'):
        return {**base, 'max_tokens': 1024, 'min_tokens': 1024, 'ignore_eos': True}
    return {**base, 'max_tokens': 4096}


def checked(row, phase):
    valid = row.get('valid', False) and row.get('cached_tokens') in (None, 0)
    if phase in ('fixed', 'warmup'):
        valid = (valid and row.get('usage', {}).get('completion_tokens') == 1024
                 and row.get('finish_reason') == 'length')
    complete = bool(valid and row.get('content') and row.get('finish_reason') == 'stop')
    return {**row, 'valid': bool(valid), 'answer_complete': complete,
            'semantic_accuracy_checked': False}


def winner(rows, model):
    scores = {}
    for variant in VARIANTS:
        if not variant.startswith(model):
            continue
        subset = [r for r in rows if r['variant'] == variant and r['phase'] == 'fixed']
        if not subset or not all(r['valid'] for r in subset):
            continue
        if {r['case'] for r in subset} != {'short', 'code', 'long'}:
            continue
        restarts = sorted({r.get('restart', 0) for r in subset})
        if any({r['case'] for r in subset if r.get('restart', 0) == restart}
               != {'short', 'code', 'long'} for restart in restarts):
            continue
        medians = [statistics.median(statistics.median(r['elapsed_s'] for r in subset
                   if r['case'] == case and r.get('restart', 0) == restart)
                   for restart in restarts) for case in ('short', 'code', 'long')]
        scores[variant] = math.exp(statistics.mean(math.log(value) for value in medians))
    if not scores:
        raise ValueError('no eligible complete candidate for ' + model)
    return min(scores, key=scores.get)


def confirmed_winner(rows, model):
    repeated = {variant for variant in VARIANTS
                if len({r['restart'] for r in rows if r['variant'] == variant
                        and r['phase'] == 'fixed'}) >= 2}
    return winner([r for r in rows if r['variant'] in repeated], model)

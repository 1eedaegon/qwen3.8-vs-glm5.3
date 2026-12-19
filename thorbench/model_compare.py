"""Controlled cross-model HTTP timing; not a quality or pure kernel benchmark."""
import hashlib
import statistics

from .aligned_bench import stream_request
from .validation.records import atomic_json

OUTPUT_TOKENS = 256
COMMON = {'--max-model-len': '32768', '--max-num-seqs': '1',
          '--max-num-batched-tokens': '2048', '--kv-cache-memory-bytes': str(8*2**30),
          '--kv-cache-dtype': 'bfloat16', '--gpu-memory-utilization': '0.1'}
METRICS = ('ttft_generation_s', 'ttft_content_s', 'decode_chunk_estimate_tps', 'elapsed_s')


def aligned_arguments(arguments):
    result, skip = [], False
    for value in arguments:
        if skip:
            skip = False
            continue
        if value in COMMON:
            skip = True
            continue
        if value not in ('--enable-prefix-caching', '--no-enable-prefix-caching'):
            result = [*result, value]
    return [*result, *(item for pair in COMMON.items() for item in pair),
            '--no-enable-prefix-caching']


def prompts():
    short = ('통합 메모리를 사용하는 로컬 AI 서버에서 첫 응답 지연과 생성 속도가 왜 다른지 '
             '한국어로 자세히 설명해 주세요. 모델 적재, 입력 처리, 토큰 생성, 캐시를 순서대로 설명하세요.')
    code = ('Write a complete Python implementation of a capacity-bounded LRU cache. '
            'Use OrderedDict, support get(key), put(key, value), and len(cache). '
            'Reject nonpositive capacities with ValueError. A missing get must return None. '
            'Updating an existing key must refresh its recency without increasing size. '
            'Evict exactly the least recently used key when adding a new key beyond capacity. '
            'Include type hints, clear docstrings, and tests for replacement, missing keys, '
            'eviction order and invalid capacity. Explain the complexity and why no global state is needed.')
    reference = '\n'.join(f'Reference note {i}: The local server uses shared memory. '
                          'Input processing, generation, cached state and kernel startup have different costs.'
                          for i in range(400))
    return {'short': short, 'code': code,
            'long': reference+'\n위 자료를 바탕으로 서버 성능 측정 절차를 한국어로 자세히 설명하세요.'}


def request_body(model, text):
    if model not in ('qwen', 'inkling'):
        raise ValueError('unknown comparison model')
    control = {'enable_thinking': False} if model == 'qwen' else {'reasoning_effort': 'none'}
    return {'model': model, 'messages': [{'role':'user','content':text}],
            'temperature': 0, 'seed': 20261126, 'max_tokens': OUTPUT_TOKENS,
            'min_tokens': OUTPUT_TOKENS, 'ignore_eos': True,
            'chat_template_kwargs': control}


def checked(row):
    valid = (row.get('valid', False) and
             row.get('usage', {}).get('completion_tokens') == OUTPUT_TOKENS and
             row.get('finish_reason') == 'length' and row.get('cached_tokens') in (None, 0))
    return {**row, 'valid': bool(valid), 'comparison_error': None if valid else
            row.get('error', 'fixed output length, finish or cache mismatch')}


async def sample(client, model, restart, case, phase, index, directory):
    text = prompts()[case]
    body = request_body(model, text)
    row = await stream_request(client, '/v1/chat/completions', body, 600)
    result = {**checked(row), 'model': model, 'restart': restart, 'case': case,
              'phase': phase, 'sample': index,
              'input_text_sha256': hashlib.sha256(text.encode()).hexdigest()}
    atomic_json(directory/f'{phase}-{case}-{index}.json', result)
    return result


def metric_summary(rows, metric):
    medians = []
    for restart in sorted({r['restart'] for r in rows}):
        values = [r[metric] for r in rows if r['restart'] == restart and r.get(metric) is not None]
        if values:
            medians = [*medians, statistics.median(values)]
    if not medians:
        return None
    return {'median': statistics.median(medians), 'min': min(medians), 'max': max(medians),
            'restart_medians': medians, 'restarts': len(medians)}


def summarize(rows):
    measured = [r for r in rows if r['phase'] == 'measurement']
    result = []
    for model, case in sorted({(r['model'], r['case']) for r in measured}):
        selected = [r for r in measured if (r['model'], r['case']) == (model, case)]
        valid = [r for r in selected if r['valid']]
        result = [*result, {'model': model, 'case': case, 'valid_samples': len(valid),
            'invalid_samples': len(selected)-len(valid),
            'input_tokens': sorted({r['usage']['prompt_tokens'] for r in valid}),
            'no_visible_content_samples': sum(not r.get('content') for r in valid),
            'cache_usage_unreported_samples': sum(r.get('cached_tokens') is None for r in valid),
            **{metric: metric_summary(valid, metric) for metric in METRICS}}]
    return result

"""Controlled workload experiments; not captured user traffic or quality scores."""
import asyncio
import statistics
import time

import httpx

from .aligned_bench import stream_parts, stream_request
from .aligned_suite import completion_body, prompt_tokens
from .runner import write_json

TIMEOUT = 600


def require_valid(row):
    if not row.get('valid'):
        raise RuntimeError(f'workload failed: {row.get("error")}')


def valid_tokens(row, inputs, outputs):
    return (row.get('valid') is True and row.get('usage', {}).get('prompt_tokens') == inputs
            and row.get('usage', {}).get('completion_tokens') == outputs)


def overlaps(row, arrival):
    stamps = stream_parts(row.get('events', []))[2]
    return bool(stamps) and stamps[0] < arrival < stamps[-1]


async def measured(client, route, body, path):
    row = await stream_request(client, route, body, TIMEOUT)
    write_json(path, row)
    require_valid(row)
    return row


def messages(marker):
    context = '\n'.join(
        f'Module {i:03}: read immutable input, validate bounds, preserve cache keys, '
        'record failures, and release owned buffers after completion.' for i in range(96))
    return [{'role': 'system', 'content': f'Request metadata: {marker}. '
             'This metadata is not part of the question. Answer in Korean. '
             'Explain concisely using the reference below.\n'+context},
            {'role': 'user', 'content': '이 시스템에서 캐시 키와 버퍼 수명 관리를 분리해야 하는 이유를 설명해줘.'}]


def chat_body(turns, salt):
    return {'model': 'qwen', 'messages': turns, 'temperature': 0, 'seed': 20261104,
            'max_tokens': 96, 'cache_salt': salt,
            'chat_template_kwargs': {'enable_thinking': False}}


async def prefix(client, directory):
    rows = []
    for repeat in range(3):
        modes = ('stable', 'volatile') if repeat % 2 == 0 else ('volatile', 'stable')
        for mode in modes:
            salt = f'prefix-{repeat}-{mode}'
            initial = messages('0000')
            body = chat_body(initial, salt)
            first = await measured(client, '/v1/chat/completions', body,
                                   directory/f'prefix-{repeat}-{mode}-first.json')
            repeated = messages('0000' if mode == 'stable' else '0001')
            second = await measured(client, '/v1/chat/completions', chat_body(repeated, salt),
                                    directory/f'prefix-{repeat}-{mode}-repeat.json')
            turns = [*repeated, {'role': 'assistant', 'content': second['content']},
                     {'role': 'user', 'content': '그렇다면 비동기 읽기가 끝나기 전에 버퍼를 재사용하면 어떤 문제가 생겨?'}]
            third = await measured(client, '/v1/chat/completions', chat_body(turns, salt),
                                   directory/f'prefix-{repeat}-{mode}-next.json')
            rows = [*rows, *[{'repeat': repeat, 'mode': mode, 'phase': phase,
                'cached_tokens': row.get('cached_tokens'), 'usage': row['usage'],
                'ttft_s': row['ttft_generation_s'], 'body_ttft_s': row['ttft_content_s'],
                'finish_reason': row['finish_reason'], 'output_sha256': row['output_sha256']}
                for phase, row in [('first', first), ('repeat', second), ('next', third)]]]
            write_json(directory/'prefix-summary.json', {'requests': rows,
                'note': 'Controlled fixture, not actual user traces. Metadata change invalidates early prefix; no cache-off control.'})
    return rows


async def concurrency(client, directory):
    waves = []
    for count in (1, 2, 4):
        for repeat in range(4):
            tokens = [await prompt_tokens(client, 512, f'concurrency-{repeat}-{slot}')
                      for slot in range(count)]
            bodies = [{**completion_body(ids, 256), 'cache_salt': f'c{count}-{repeat}-{slot}'}
                      for slot, ids in enumerate(tokens)]
            start = time.perf_counter()
            results = await asyncio.gather(*(measured(client, '/v1/completions', body,
                directory/f'concurrency-{count}-{repeat}-{slot}.json')
                for slot, body in enumerate(bodies)))
            wall = time.perf_counter()-start
            valid = all(valid_tokens(row, 512, 256) for row in results)
            row = {'concurrency': count, 'repeat': repeat, 'warmup': repeat == 0,
                'valid': valid, 'wall_s': wall, 'aggregate_tps': count*256/wall if valid else None,
                'ttft_s': [r['ttft_generation_s'] for r in results],
                'cached_tokens': [r.get('cached_tokens') for r in results]}
            waves = [*waves, row]
            write_json(directory/'concurrency-summary.json', {'waves': waves})
            if not valid:
                raise RuntimeError('concurrency authoritative token count mismatch')
    return waves


async def mixed_pair(client, directory, repeat, mixed):
    short = await prompt_tokens(client, 512, f'mixed-short-{repeat}')
    long = await prompt_tokens(client, 32768, f'mixed-long-{repeat}') if mixed else None
    label = f'mixed-{repeat}' if mixed else f'alone-{repeat}'
    body = {**completion_body(short, 512), 'cache_salt': label+'-short'}
    short_task = asyncio.create_task(measured(client, '/v1/completions', body,
                                            directory/f'{label}-short.json'))
    arrival, long_row = None, None
    try:
        if mixed:
            await asyncio.sleep(1)
            arrival = time.perf_counter()
            long_row = await measured(client, '/v1/completions',
                {**completion_body(long, 64), 'cache_salt': label+'-long'},
                directory/f'{label}-long.json')
        short_row = await short_task
    finally:
        if not short_task.done():
            short_task.cancel()
        await asyncio.gather(short_task, return_exceptions=True)
    valid = valid_tokens(short_row, 512, 512)
    if mixed:
        valid = valid and valid_tokens(long_row, 32768, 64) and overlaps(short_row, arrival)
    return {'repeat': repeat, 'mixed': mixed, 'valid': valid, 'arrival_clock': arrival,
        'overlap_verified': overlaps(short_row, arrival) if mixed else None,
        'short_ttft_s': short_row['ttft_generation_s'], 'short_elapsed_s': short_row['elapsed_s'],
        'short_max_gap_s': short_row['max_generation_gap_s'],
        'long_ttft_s': long_row['ttft_generation_s'] if mixed else None,
        'long_cached_tokens': long_row.get('cached_tokens') if mixed else None}


async def mixed(client, directory):
    rows = []
    for repeat in range(3):
        for injected in ((False, True) if repeat % 2 == 0 else (True, False)):
            row = await mixed_pair(client, directory, repeat, injected)
            rows = [*rows, row]
            write_json(directory/'mixed-summary.json', {'requests': rows,
                'note': 'Chunk gap is not token ITL. Invalid overlap is excluded from comparison.'})
    return rows


async def workloads(url, directory):
    async with httpx.AsyncClient(base_url=url, timeout=TIMEOUT, trust_env=False,
                                 limits=httpx.Limits(max_keepalive_connections=0)) as client:
        prefix_rows = await prefix(client, directory)
        waves = await concurrency(client, directory)
        mixed_rows = await mixed(client, directory)
    result = {'prefix_requests': len(prefix_rows),
        'concurrency_tps': {str(c): sum(c*256 for w in waves if w['concurrency'] == c and not w['warmup']) /
            sum(w['wall_s'] for w in waves if w['concurrency'] == c and not w['warmup']) for c in (1,2,4)},
        'mixed_valid': all(row['valid'] for row in mixed_rows),
        'short_gap_s': {str(mode): statistics.median(r['short_max_gap_s'] for r in mixed_rows
            if r['mixed'] == mode and r['valid']) if any(r['mixed'] == mode and r['valid'] for r in mixed_rows)
            else None for mode in (False, True)}}
    write_json(directory/'workloads-summary.json', result)
    return result

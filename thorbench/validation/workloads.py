"""Bounded workloads. Raw HTTP/SSE evidence precedes every validity decision."""
import asyncio
from dataclasses import dataclass
import time

from ..aligned_bench import stream_request
from ..aligned_suite import completion_body, prompt_tokens
from ..exploration import overlaps
from .records import atomic_json, distribution
from .traces import messages_for


class BudgetExhausted(RuntimeError):
    """Stop admitting work; the caller still has to clean up and restore."""


@dataclass(frozen=True)
class Options:
    samples: int = 3
    soak_seconds: float = 300
    request_timeout: float = 600
    deadline: float | None = None

    def timeout(self):
        remaining = self.deadline-time.monotonic() if self.deadline is not None else self.request_timeout
        if remaining <= 0:
            raise BudgetExhausted('invocation time budget exhausted')
        return min(self.request_timeout, remaining)


def chat_body(messages, salt):
    return {'model': 'qwen', 'messages': messages, 'temperature': 0, 'seed': 20261104,
            'max_tokens': 256, 'cache_salt': salt,
            'chat_template_kwargs': {'enable_thinking': False}}


async def request(client, body, path, options, *, uncached=False):
    route = '/v1/chat/completions' if 'messages' in body else '/v1/completions'
    started = time.time()
    try:
        row = await stream_request(client, route, body, options.timeout())
    except asyncio.CancelledError:
        atomic_json(path, {'valid': False, 'cancelled': True, 'request_payload': body,
                    'started_at': started, 'finished_at': time.time(),
                    'error': 'cancelled; existing stream parser did not return partial events'})
        raise
    valid = row.get('valid', False)
    cached = row.get('cached_tokens')
    if valid:
        valid = type(cached) is int and 0 <= cached <= row['usage']['prompt_tokens']
    if valid and 'prompt' in body:
        valid = (row['usage']['prompt_tokens'] == len(body['prompt'])
                 and row['usage']['completion_tokens'] == body['max_tokens'])
    if uncached:
        valid = valid and cached == 0
    result = {**row, 'valid': bool(valid), 'started_at': started, 'finished_at': time.time(),
              'validation_error': None if valid else row.get('error', 'token count or cache-state mismatch')}
    atomic_json(path, result)
    return result


def summarize_wave(rows, wall, *, overlap=True, stage='measurement'):
    valid = bool(rows) and all(r['valid'] for r in rows) and overlap and wall > 0
    return {'valid': valid, 'stage': stage, 'wall_s': wall,
            'output_tokens': sum(r.get('usage', {}).get('completion_tokens', 0) for r in rows),
            'ttft_s': [r['ttft_generation_s'] for r in rows if r['valid']],
            'body_ttft_s': [r['ttft_content_s'] for r in rows if r['valid'] and r.get('ttft_content_s') is not None],
            'max_gap_s': max((r['max_generation_gap_s'] for r in rows if r['valid']), default=None),
            'cached_tokens': [r.get('cached_tokens') for r in rows],
            'prompt_tokens': [r.get('usage', {}).get('prompt_tokens') for r in rows],
            'finish_reasons': [r.get('finish_reason') for r in rows], 'overlap_verified': overlap,
            'errors': [r.get('validation_error') for r in rows if not r['valid']]}


async def gather_requests(client, bodies, directory, label, options, *, uncached=False):
    tasks = [asyncio.create_task(request(client, body, directory/f'{label}-s{slot}.json',
                                        options, uncached=uncached)) for slot, body in enumerate(bodies)]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def chat_wave(client, case, trace, directory, label, options):
    messages = messages_for(trace['traces'][case['trace']][0], 'original')
    bodies = [chat_body(messages, f'{case["id"]}-{label}-{slot}')
              for slot in range(case['concurrency'])]
    start = time.perf_counter()
    rows = await gather_requests(client, bodies, directory, label, options, uncached=True)
    return summarize_wave(rows, time.perf_counter()-start)


async def short_bodies(client, case, label, count, output):
    # Recipe/phase are excluded from prompt seeds, included in cache salts.
    seeds = [f'p512-{label}-{slot}' for slot in range(count)]
    tokens = [await prompt_tokens(client, 512, seed) for seed in seeds]
    return [{**completion_body(ids, output), 'cache_salt': f'{case["id"]}-{label}-{slot}'}
            for slot, ids in enumerate(tokens)]


async def short_wave(client, case, directory, label, options):
    bodies = await short_bodies(client, case, label, case['concurrency'], 256)
    start = time.perf_counter()
    rows = await gather_requests(client, bodies, directory, label, options, uncached=True)
    return summarize_wave(rows, time.perf_counter()-start)


async def mixed_wave(client, case, directory, label, options):
    options.timeout()
    bodies = await short_bodies(client, case, label, case['concurrency']-1, 512)
    tokens = await prompt_tokens(client, case['input_tokens'], f'long-{label}-{case["input_tokens"]}')
    long_body = {**completion_body(tokens, 64), 'cache_salt': f'{case["id"]}-{label}-long'}
    start = time.perf_counter()
    task = asyncio.create_task(gather_requests(client, bodies, directory, label, options, uncached=True))
    try:
        await asyncio.sleep(min(case['arrival_s'], options.timeout()))
        options.timeout()
        arrival = time.perf_counter()
        long_row = await request(client, long_body, directory/f'{label}-long.json', options, uncached=True)
        short_rows = await task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    overlap = all(overlaps(r, arrival) for r in short_rows)
    wave = summarize_wave([*short_rows, long_row], time.perf_counter()-start, overlap=overlap)
    return {**wave, 'arrival_clock': arrival,
            'short_max_gap_s': max((r['max_generation_gap_s'] for r in short_rows if r['valid']), default=None),
            'long_ttft_s': long_row.get('ttft_generation_s')}


async def prefix_round(client, case, trace, directory, index, options):
    snapshots = trace['traces'][case['trace']]
    salts = [f'{case["id"]}-round{index}-s{s}' for s in range(case['concurrency'])]
    waves, previous = [], []
    for turn, snapshot in enumerate(snapshots):
        messages = messages_for(snapshot, case['serialization'])
        bodies = [chat_body(messages, salt) for salt in salts]
        start = time.perf_counter()
        previous = await gather_requests(client, bodies, directory, f'r{index}-turn{turn}', options,
                                         uncached=case['recipe'].endswith('-nocache'))
        wave = summarize_wave(previous, time.perf_counter()-start, stage='first-turn' if turn == 0 else 'replay')
        waves = waves + [{**wave, 'turn': turn, 'round': index}]
        if not wave['valid']:
            return waves
    if not all(row.get('content') for row in previous):
        return [*waves, {'valid': False, 'stage': 'generated-followup', 'errors': ['no assistant content']}]
    bodies = [chat_body([*messages, {'role': 'assistant', 'content': row['content']},
                         {'role': 'user', 'content': trace['followup']}], salts[slot])
              for slot, row in enumerate(previous)]
    start = time.perf_counter()
    rows = await gather_requests(client, bodies, directory, f'r{index}-followup', options,
                                 uncached=case['recipe'].endswith('-nocache'))
    return [*waves, {**summarize_wave(rows, time.perf_counter()-start, stage='generated-followup'),
                     'turn': len(snapshots), 'round': index}]


async def repeated_waves(client, case, trace, directory, options):
    if case['family'] == 'mixed':
        async def call(label):
            return await mixed_wave(client, case, directory, label, options)
    else:
        async def call(label):
            return await chat_wave(client, case, trace, directory, label, options)
    if case['phase'] != 'fresh':
        warmup = await call('warmup')
        atomic_json(directory/'warmup.json', warmup)
        if not warmup['valid']:
            return [warmup]
    count = 1 if case['phase'] == 'fresh' else options.samples
    rows = []
    for index in range(count):
        options.timeout()
        rows = rows + [await call(f'measured{index}')]
        atomic_json(directory/'progress.json', {'waves': rows})
        if not rows[-1]['valid']:
            break
    return rows


async def soak(client, case, directory, options):
    started, rows = time.monotonic(), []
    while time.monotonic()-started < options.soak_seconds:
        options.timeout()
        label = f'measured{len(rows)}'
        row = (await mixed_wave(client, case, directory, label, options) if case['load'] == 'mixed'
               else await short_wave(client, case, directory, label, options))
        rows = rows + [{**row, 'offset_s': time.monotonic()-started}]
        atomic_json(directory/'progress.json', {'waves': rows})
        if not row['valid']:
            break
    return rows


def case_summary(case, waves, started, finished, trace_source):
    valid = bool(waves) and all(w['valid'] for w in waves)
    measured = [w for w in waves if w['valid']]
    wall = finished-started if case['family'] == 'stability' else sum(w['wall_s'] for w in measured)
    return {**case, 'valid': valid, 'trace_source': trace_source,
            'throughput_time_basis': 'condition_elapsed' if case['family'] == 'stability' else 'measured_wave_wall',
            'started_at': started, 'finished_at': finished, 'waves': waves,
            'aggregate_tps': sum(w['output_tokens'] for w in measured)/wall if valid and wall else None,
            'ttft_s': distribution([x for w in measured for x in w['ttft_s']]),
            'gap_s': distribution([w.get('short_max_gap_s', w['max_gap_s']) for w in measured
                                   if w.get('short_max_gap_s', w['max_gap_s']) is not None]),
            'long_ttft_s': distribution([w['long_ttft_s'] for w in measured if w.get('long_ttft_s') is not None])}


async def run_case(client, case, trace, directory, options):
    options.timeout()
    directory.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if case['family'] == 'prefix':
        waves = []
        for index in range(options.samples):
            waves = waves + await prefix_round(client, case, trace, directory, index, options)
            atomic_json(directory/'progress.json', {'waves': waves})
            if not all(w['valid'] for w in waves):
                break
    elif case['family'] == 'stability':
        waves = await soak(client, case, directory, options)
    else:
        waves = await repeated_waves(client, case, trace, directory, options)
    result = case_summary(case, waves, started, time.time(), trace['source'])
    atomic_json(directory/'result.json', result)
    return result

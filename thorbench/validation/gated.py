"""Separate follow-up: inject long input after every short stream is generating."""
import asyncio
import time

import httpx

from ..aligned_bench import events, stream_parts, stream_result
from ..aligned_suite import completion_body, prompt_tokens
from ..exploration import overlaps
from .records import atomic_json
from .workloads import case_summary, request, short_bodies, summarize_wave


async def observed_request(client, body, path, options, ready=None):
    payload = {**body, 'stream': True, 'stream_options': {'include_usage': True}}
    start, started, records, done, status = time.perf_counter(), time.time(), [], False, None
    try:
        async with asyncio.timeout(options.timeout()):
            async with client.stream('POST', '/v1/completions', json=payload) as response:
                status = response.status_code
                response.raise_for_status()
                async for event in events(response):
                    if event is None:
                        done = True
                        break
                    record = (time.perf_counter(), event)
                    records = [*records, record]
                    if ready is not None and stream_parts([record])[2]:
                        ready.set()
        row = stream_result(records, start, time.perf_counter(), done)
        valid = (row['cached_tokens'] == 0
                 and row['usage']['prompt_tokens'] == len(body['prompt'])
                 and row['usage']['completion_tokens'] == body['max_tokens'])
        row = {**row, 'valid': valid, 'validation_error': None if valid else 'token/cache mismatch'}
    except asyncio.CancelledError:
        atomic_json(path, {'valid': False, 'cancelled': True, 'events': records,
                          'request_payload': payload, 'started_at': started, 'finished_at': time.time()})
        raise
    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
        row = {'valid': False, 'validation_error': f'{type(exc).__name__}: {exc}'}
    result = {**row, 'events': records, 'http_status': status, 'request_payload': payload,
              'started_at': started, 'finished_at': time.time()}
    atomic_json(path, result)
    return result


async def wait_generating(tasks, ready, timeout):
    waiting = asyncio.gather(*(event.wait() for event in ready))
    try:
        async with asyncio.timeout(timeout):
            finished, _ = await asyncio.wait([*tasks, waiting], return_when=asyncio.FIRST_COMPLETED)
            if any(task in finished for task in tasks):
                raise RuntimeError('short stream ended before all streams were generating')
            await waiting
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)


async def wave(client, case, directory, label, options):
    bodies = await short_bodies(client, case, label, 3, 512)
    tokens = await prompt_tokens(client, case['input_tokens'], f'long-{label}-{case["input_tokens"]}')
    body = {**completion_body(tokens, 64), 'cache_salt': f'{case["id"]}-{label}-long'}
    start, ready = time.perf_counter(), [asyncio.Event() for _ in bodies]
    tasks = [asyncio.create_task(observed_request(client, b, directory/f'{label}-s{i}.json', options, ready[i]))
             for i, b in enumerate(bodies)]
    try:
        await wait_generating(tasks, ready, options.timeout())
        gate = time.perf_counter()
        await asyncio.sleep(case['arrival_s'])
        options.timeout()
        if any(task.done() for task in tasks):
            raise RuntimeError('short stream ended during the generation-relative delay')
        arrival = time.perf_counter()
        long_row = await request(client, body, directory/f'{label}-long.json', options, uncached=True)
        short = await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    result = summarize_wave([*short, long_row], time.perf_counter()-start,
                            overlap=all(overlaps(row, arrival) for row in short))
    return {**result, 'arrival_clock': arrival, 'all_generating_clock': gate,
            'gate_wait_s': gate-start, 'generation_relative_delay_s': arrival-gate,
            'short_max_gap_s': max((r['max_generation_gap_s'] for r in short if r['valid']), default=None),
            'long_ttft_s': long_row.get('ttft_generation_s')}


async def run_case(client, case, directory, options):
    directory.mkdir(parents=True, exist_ok=True)
    started = time.time()
    warmup = await wave(client, case, directory, 'warmup', options)
    atomic_json(directory/'warmup.json', warmup)
    rows = []
    if warmup['valid']:
        for i in range(options.samples):
            rows = [*rows, await wave(client, case, directory, f'measured{i}', options)]
            atomic_json(directory/'progress.json', {'waves': rows})
            if not rows[-1]['valid']:
                break
    else:
        rows = [warmup]
    result = case_summary(case, rows, started, time.time(), 'synthetic')
    atomic_json(directory/'result.json', result)
    return result

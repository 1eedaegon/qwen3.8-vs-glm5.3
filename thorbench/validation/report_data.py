"""Offline result extraction; missing/failed observations remain missing."""
import json
from pathlib import Path
import re

from .records import distribution


def owned_file(out, directory, suffix):
    path = (Path(directory)/suffix).resolve()
    if not path.is_relative_to(out.resolve()):
        raise ValueError('recorded artifact path escapes the run directory')
    return path


def memory_samples(out, directory, start, end):
    if directory is None:
        return []
    path = owned_file(out, directory, 'memory.jsonl')
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [(r['time']-start, r['available_bytes']/2**30) for r in rows if start <= r['time'] <= end]


def preemptions(out, directory, case_id):
    if directory is None:
        return None
    values = []
    for phase in ('before', 'after'):
        path = owned_file(out, directory, f'cases/{case_id}/metrics-{phase}.txt')
        if not path.exists():
            return None
        found = re.findall(r'^vllm:num_preemptions_total\{[^\n]*\} ([0-9.e+\-]+)$', path.read_text(), re.M)
        if not found:
            return None
        values = values + [sum(map(float, found))]
    return values[1]-values[0]


def measured_fields(out, group, row):
    replay = [w for w in row['waves'] if w['valid'] and w.get('stage') == 'replay']
    cached = [x for w in replay for x in w['cached_tokens']]
    prompt = [x for w in replay for x in w['prompt_tokens']]
    known_cache = bool(prompt) and all(type(x) is int for x in [*cached, *prompt])
    memory = memory_samples(out, group.get('directory'), row['started_at'], row['finished_at'])
    return {'aggregate_tps': row['aggregate_tps'], 'ttft_median_s': row['ttft_s']['median'],
            'wall_median_s': distribution([w['wall_s'] for w in row['waves'] if w['valid']])['median'],
            'ttft_p95_s': row['ttft_s']['p95'], 'request_n': row['ttft_s']['n'],
            'gap_median_s': row['gap_s']['median'], 'long_ttft_median_s': row['long_ttft_s']['median'],
            'prefix_replay_ttft_s': distribution([x for w in replay for x in w['ttft_s']])['median'],
            'prefix_cache_fraction': sum(cached)/sum(prompt) if known_cache and sum(prompt) else None,
            'min_available_gib': min((v for _, v in memory), default=None),
            'preemptions': preemptions(out, group.get('directory'), row['id']),
            'trace_source': row['trace_source']}


def condition_rows(out, manifest, state):
    rows = []
    empty = dict.fromkeys(('aggregate_tps', 'ttft_median_s', 'wall_median_s', 'ttft_p95_s', 'request_n',
                          'gap_median_s', 'long_ttft_median_s', 'prefix_replay_ttft_s',
                          'prefix_cache_fraction', 'min_available_gib', 'preemptions', 'trace_source'))
    for expected in manifest['contract']['groups']:
        actual = state['groups'].get(expected['id'], {'status': 'pending', 'cases': []})
        by_id = {r['id']: r for r in actual.get('cases', [])}
        for case in expected['cases']:
            result = by_id.get(case['id'])
            valid = actual['status'] == 'ok' and result is not None and result['valid']
            fields = measured_fields(out, actual, result) if valid else empty
            status = 'ok' if valid else ('invalid' if actual['status'] == 'ok' else actual['status'])
            rows = rows + [{**case, 'restart': expected['restart'], 'group_id': expected['id'],
                      'status': status, **fields}]
    return rows

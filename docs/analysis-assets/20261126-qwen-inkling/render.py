"""Rebuild public, text-free comparison tables and figures from local evidence."""
import csv
import json
from pathlib import Path
import re
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from thorbench.model_compare import summarize

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'runs/qwen-inkling-compare-20261126'
OUT = Path(__file__).resolve().parent
CASES = ('short', 'code', 'long')
MODELS = ('qwen', 'inkling')
COLORS = ('#2368a2', '#c26715')


def save_csv(name, rows):
    with (OUT / name).open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def memory_row(path):
    ready = json.loads((path / 'ready.json').read_text())
    launch = json.loads((path / 'launch.json').read_text())
    samples = [json.loads(line) for line in (path / 'memory.jsonl').read_text().splitlines()]
    loaded = re.search(r'Model loading took ([\d.]+) GiB memory', (path / 'server.log').read_text())
    if loaded is None:
        raise ValueError(f'missing model loading allocation in {path}')
    live = [s['available_bytes'] / 2**30 for s in samples if s['time'] >= ready['ready_at']]
    return {'model': launch['model'], 'restart': launch['restart'],
            'model_loading_allocation_gib': float(loaded.group(1)),
            'startup_s': ready['startup_s'], 'before_available_gib': ready['before_available_gib'],
            'minimum_available_gib': min(s['available_bytes'] / 2**30 for s in samples),
            'serving_minimum_available_gib': min(live),
            'serving_median_available_gib': statistics.median(live),
            'after_available_gib': json.loads((path / 'shutdown.json').read_text())['available_gib']}


def make_figure(summary, memory):
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    panels = [('ttft_generation_s', 'First generated text (s; lower is better)'),
              ('decode_chunk_estimate_tps', 'SSE decode estimate (tokens/s; higher is better)'),
              ('ttft_content_s', 'First visible answer (s; lower is better)')]
    for ax, (metric, title) in zip(axes.flat, panels):
        for m, color, offset in zip(MODELS, COLORS, (-.18, .18)):
            for index, case in enumerate(CASES):
                value = next(s for s in summary if s['model'] == m and s['case'] == case)[metric]
                if value is None:
                    ax.text(index + offset, 0, 'No answer within 256 tokens', rotation=90,
                            ha='center', va='bottom', color=color, fontsize=9)
                    continue
                y = value['median']
                ax.bar(index + offset, y, .34, color=color,
                       label=m if index == 0 else None,
                       yerr=[[y-value['min']], [value['max']-y]], capsize=3)
        ax.set(xticks=range(3), xticklabels=CASES, title=title, xlim=(-.5, 2.5))
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    ax = axes.flat[3]
    for index, (model, color) in enumerate(zip(MODELS, COLORS)):
        values = [r['model_loading_allocation_gib'] for r in memory if r['model'] == model]
        ax.bar(index, statistics.median(values), color=color)
        ax.scatter([index]*len(values), values, color='black', s=15, zorder=3)
    ax.set(xticks=[0, 1], xticklabels=MODELS, ylabel='GiB',
           title='Engine-reported model loading allocation (excludes KV)')
    axes.flat[0].legend()
    figure.suptitle('Jetson Thor: Qwen MTP3 vs Inkling DSpark7\n32K context / C1 / batch2048 / BF16 KV 8GiB / output256\nBars: median of 3 restart medians; whiskers: restart range\nTwo restarts followed a host reboot; stability not established', fontsize=12)
    for suffix in ('png', 'svg'):
        figure.savefig(OUT / f'comparison.{suffix}', dpi=160)
    plt.close(figure)


def main():
    status = json.loads((SOURCE / 'status.json').read_text())
    if status['status'] != 'complete':
        raise RuntimeError('refuse to publish incomplete campaign')
    groups = sorted(SOURCE.glob('[0-9][0-9]-*'))
    rows = [row for path in groups for row in json.loads((path / 'requests.json').read_text())]
    measured = [r for r in rows if r['phase'] == 'measurement']
    assert len(groups) == 6 and len(measured) == 54 and all(r['valid'] for r in rows)
    for case in CASES:
        assert len({r['input_text_sha256'] for r in rows if r['case'] == case}) == 1
    summary = summarize(rows)
    memory = [memory_row(path) for path in groups]
    (OUT / 'summary.json').write_text(json.dumps({'timing': summary, 'memory': memory}, indent=2)+'\n')
    columns = ('model', 'restart', 'case', 'phase', 'sample', 'valid', 'ttft_generation_s',
               'ttft_content_s', 'decode_chunk_estimate_tps', 'elapsed_s', 'cached_tokens', 'input_text_sha256')
    save_csv('requests.csv', [{**{key:r.get(key) for key in columns},
            'prompt_tokens':r['usage']['prompt_tokens'], 'completion_tokens':r['usage']['completion_tokens'],
            'has_reasoning':bool(r.get('reasoning')), 'has_content':bool(r.get('content'))} for r in rows])
    save_csv('memory.csv', memory)
    make_figure(summary, memory)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

"""Export timing evidence and reproducible winning payloads after a complete run."""
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from thorbench.optimized_compare import confirmed_winner

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'runs/qwen-inkling-optimized-20261130'
OUT = Path(__file__).resolve().parent
CASES = ('short', 'code', 'long')
METRICS = ('ttft_generation_s', 'ttft_content_s', 'decode_chunk_estimate_tps', 'elapsed_s')


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def save_csv(name, rows):
    with (OUT / name).open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    result = []
    keys = sorted({(r['variant'], r['phase'], r['case']) for r in rows if r['phase'] != 'warmup'})
    for variant, phase, case in keys:
        selected = [r for r in rows if (r['variant'], r['phase'], r['case']) == (variant, phase, case)]
        metrics = {}
        for metric in METRICS:
            medians = [statistics.median(r[metric] for r in selected
                       if r['restart'] == restart and r.get(metric) is not None)
                       for restart in sorted({r['restart'] for r in selected if r.get(metric) is not None})]
            metrics = {**metrics, metric: None if not medians else {
                'median': statistics.median(medians), 'min': min(medians), 'max': max(medians),
                'restart_medians': medians}}
        result = [*result, {'variant': variant, 'phase': phase, 'case': case,
            'samples': len(selected), 'restarts': len({r['restart'] for r in selected}),
            'invalid': sum(not r['valid'] for r in selected),
            'complete_answers': sum(r['answer_complete'] for r in selected),
            'prompt_tokens': sorted({r['usage']['prompt_tokens'] for r in selected}),
            'output_tokens': [r['usage']['completion_tokens'] for r in selected],
            'reasoning_tokens': [r['usage'].get('completion_tokens_details', {}).get('reasoning_tokens')
                                 for r in selected], **metrics}]
    return result


def memory_row(path):
    ready = json.loads((path / 'ready.json').read_text())
    rows = json.loads((path / 'requests.json').read_text())
    samples = [json.loads(line) for line in (path / 'memory.jsonl').read_text().splitlines()]
    allocation = re.search(r'Model loading took ([\d.]+) GiB memory', (path / 'server.log').read_text())
    return {'variant': rows[0]['variant'], 'restart': rows[0]['restart'],
        'model_allocation_gib': float(allocation.group(1)) if allocation else None,
        'startup_s': ready['startup_s'],
        'serving_min_available_gib': min(s['available_bytes'] / 2**30 for s in samples
                                        if s['time'] >= ready['ready_at']),
        'whole_run_min_available_gib': min(s['available_bytes'] / 2**30 for s in samples)}


def figure(summary, winners):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    panels = [('fixed', 'decode_chunk_estimate_tps', '1024-token decode estimate (tokens/s)'),
              ('fixed', 'ttft_generation_s', 'First generated text, including reasoning (s)'),
              ('natural', 'ttft_content_s', 'First visible answer, natural stop (s)'),
              ('natural', 'elapsed_s', 'Natural response wall time, cap 4096 (s)')]
    for ax, (phase, metric, title) in zip(axes.flat, panels):
        for model, color, offset in [('qwen', '#2368a2', -.18), ('inkling', '#c26715', .18)]:
            variant = winners[model]
            for index, case in enumerate(CASES):
                cell = next(r for r in summary if (r['variant'], r['phase'], r['case']) ==
                            (variant, phase, case))
                value = cell[metric]
                if value is None:
                    ax.text(index + offset, 0, 'No visible answer', rotation=90)
                    continue
                mid = value['median']
                ax.bar(index + offset, mid, .34, color=color, label=variant if index == 0 else None,
                       yerr=[[mid-value['min']], [value['max']-mid]], capsize=3)
        ax.set(xticks=range(3), xticklabels=CASES, title=title)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    axes.flat[0].legend()
    fig.suptitle('Thor: best measured C1 candidates / 32K context / batch8192 / prefix off\n'
                 'Median of restart medians; whiskers are restart range, not confidence intervals\n'
                 'Different architectures/tokenizers; semantic quality not benchmarked', fontsize=11)
    for suffix in ('png', 'svg'):
        fig.savefig(OUT / f'comparison.{suffix}', dpi=150)
    plt.close(fig)


def main():
    status = json.loads((SOURCE / 'status.json').read_text())
    if status['status'] != 'complete':
        raise RuntimeError('campaign incomplete: refusing final export')
    rows = json.loads((SOURCE / 'requests.json').read_text())
    if len(rows) != 108 or not all(r['valid'] for r in rows):
        raise RuntimeError('unexpected request count or invalid records')
    groups = sorted(SOURCE.glob('[0-9][0-9]-*'))
    for path in groups:
        shutdown = json.loads((path / 'shutdown.json').read_text())
        if shutdown['memory_abort'] or not shutdown['container_absent'] or (path / 'kernel-alert.json').exists():
            raise RuntimeError('unclean group: ' + str(path))
    screening = json.loads((SOURCE / 'selection.json').read_text())
    winners = {model: confirmed_winner(rows, model) for model in ('qwen', 'inkling')}
    summary, memory = aggregate(rows), [memory_row(path) for path in groups]
    save_json(OUT / 'summary.json', {'screen_selected': screening, 'selected': winners,
                                   'timing': summary, 'memory': memory})
    save_json(OUT / 'confirmed-selection.json', winners)
    columns = ('variant', 'restart', 'phase', 'case', 'sample', 'valid', 'answer_complete', *METRICS)
    save_csv('requests.csv', [{**{key: r.get(key) for key in columns},
             'prompt_tokens': r['usage']['prompt_tokens'],
             'completion_tokens': r['usage']['completion_tokens'],
             'has_reasoning': bool(r.get('reasoning')), 'has_content': bool(r.get('content'))} for r in rows])
    save_csv('memory.csv', memory)
    for name in ('protocol.json', 'selection.json', 'status.json', 'experiment.py', 'resume.py'):
        shutil.copy2(SOURCE / name, OUT / name)
    for model, variant in {**winners, 'qwen-code': 'qwen-mtp4'}.items():
        path = next(p for p in reversed(groups) if json.loads((p / 'requests.json').read_text())[0]['variant'] == variant)
        shutil.copy2(path / 'bootstrap.py', OUT / f'{model}-bootstrap.py')
        shutil.copy2(path / 'launch.json', OUT / f'{model}-launch.json')
    figure(summary, winners)
    files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != 'SHA256SUMS')
    (OUT / 'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + p.name + '\n' for p in files))


if __name__ == '__main__':
    main()

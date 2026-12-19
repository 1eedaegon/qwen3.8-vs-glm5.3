"""Headless PNG/SVG exports with restart ranges and explicit incomplete coverage."""
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path

from .matrix import RECIPES
from .records import atomic_json, distribution, successful_cases
from .report_data import condition_rows, memory_samples

COLORS = ('#2368a0', '#d97706', '#13856b')


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def save(figure, out, name, caption=''):
    if caption:
        figure.text(.02, .01, caption, fontsize=8)
    figure.tight_layout(rect=(0, .035, 1, .95))
    for extension in ('png', 'svg'):
        figure.savefig(out/f'{name}.{extension}', dpi=160, bbox_inches='tight')
    plotting().close(figure)


def csv_file(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ['status'])
        writer.writeheader()
        writer.writerows(rows)


def curve(axis, rows, xs, predicate, xkey, metric, label, color):
    points = []
    for position, x in enumerate(xs):
        values = [r[metric] for r in rows if r['status'] == 'ok' and predicate(r)
                  and r[xkey] == x and r[metric] is not None]
        stats = distribution(values)
        if values:
            points = points + [(position, stats)]
    if not points:
        return False
    axis.errorbar([p for p, _ in points], [s['median'] for _, s in points],
                  yerr=[[s['median']-s['min'] for _, s in points],
                        [s['max']-s['median'] for _, s in points]],
                  marker='o', capsize=3, label=label, color=color)
    return True


def decorate(axis, title, xs, ylabel, plotted):
    axis.set_title(title)
    axis.set_xticks(range(len(xs)), list(map(str, xs)))
    axis.set_ylabel(ylabel)
    axis.grid(axis='y', alpha=.2)
    if plotted:
        axis.legend(fontsize=8)
    else:
        axis.text(.5, .5, 'No successful observations', transform=axis.transAxes,
                  ha='center', va='center', fontsize=9)


def plot_mixed(rows, out, caption='', metric='gap_median_s'):
    name, ylabel = {'gap_median_s': ('mixed-gap', 'Max short-stream gap (s)'),
                    'long_ttft_median_s': ('mixed-long-ttft', 'New long-request TTFT (s)'),
                    'wall_median_s': ('mixed-completion', 'All requests completed (s)')}[metric]
    plt = plotting()
    fig, axes = plt.subplots(4, 2, figsize=(11, 13), squeeze=False)
    for axis, (count, delay, phase) in zip(axes.flat, product((2, 4), (1, 3), ('fresh', 'warm'))):
        drawn = False
        for recipe, color in zip(('m3-b8192', 'm3-b4096'), COLORS):
            predicate = lambda r: (r['family'] == 'mixed' and r['recipe'] == recipe
                                  and r['concurrency'] == count and r['arrival_s'] == delay and r['phase'] == phase)
            drawn = curve(axis, rows, [8192, 32768, 131072], predicate, 'input_tokens',
                          metric, recipe, color) or drawn
        decorate(axis, f'C{count}, arrival {delay}s, {phase}', ['8K', '32K', '128K'],
                 ylabel, drawn)
    fig.suptitle('Mixed input interference — medians across restarts; whiskers = range, not CI')
    save(fig, out, name, caption)


def plot_mtp(rows, out, caption=''):
    plt = plotting()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, kind in zip(axes, ('dialogue', 'code')):
        drawn = False
        for recipe, color in zip(('m3-b8192', 'm4-b8192'), COLORS):
            predicate = lambda r: r['family'] == 'mtp' and r['recipe'] == recipe and r['trace'] == kind
            drawn = curve(axis, rows, [1, 2, 4], predicate, 'concurrency', 'aggregate_tps', recipe, color) or drawn
        decorate(axis, kind, [1, 2, 4], 'Aggregate output tokens / wall second', drawn)
        axis.set_xlabel('Concurrent requests')
    fig.suptitle('MTP — medians across restarts; whiskers = range, not CI')
    save(fig, out, 'mtp-throughput', caption)


def plot_prefix(rows, out, caption=''):
    plt = plotting()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    augmented = [{**r, 'position': f'C{r["concurrency"]}-{r["serialization"]}'} for r in rows]
    xs = ['C1-original', 'C1-stable', 'C4-original', 'C4-stable']
    for axis, kind in zip(axes, ('dialogue', 'code')):
        drawn = False
        for recipe, label, color in zip(('m3-b8192', 'm3-b8192-nocache'), ('cache on', 'cache off'), COLORS):
            predicate = lambda r: r['family'] == 'prefix' and r['recipe'] == recipe and r['trace'] == kind
            drawn = curve(axis, augmented, xs, predicate, 'position', 'prefix_replay_ttft_s', label, color) or drawn
        decorate(axis, kind, xs, 'Replay TTFT (s), excludes first/followup', drawn)
        axis.tick_params(axis='x', labelrotation=15)
    fig.suptitle('Prefix replay — medians across restarts; inspect trace source in CSV')
    save(fig, out, 'prefix-ttft', caption)


def plot_memory(out, state, report, caption=''):
    plt = plotting()
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), squeeze=False)
    valid = successful_cases(state)
    for axis, (recipe, load) in zip(axes.flat, product(tuple(RECIPES)[:3], ('short', 'mixed'))):
        drawn = False
        for row in valid:
            if row['family'] != 'stability' or row['recipe'] != recipe or row['load'] != load:
                continue
            samples = memory_samples(out, row.get('directory'), row['started_at'], row['finished_at'])
            if samples:
                axis.plot([x for x, _ in samples], [v for _, v in samples], label=f'restart{row["restart"]}')
                drawn = True
        if drawn:
            axis.axhline(8, color='#bd2c2c', linestyle='--', label='8GiB guard')
            axis.legend(fontsize=8)
        else:
            axis.text(.5, .5, 'No successful observations', transform=axis.transAxes, ha='center')
        axis.set(title=f'{recipe}, {load}', xlabel='Seconds since condition start', ylabel='MemAvailable (GiB)')
    fig.suptitle('Sustained load memory — host available memory, not dedicated VRAM usage')
    save(fig, report, 'stability-memory', caption)


def generate(out):
    out = Path(out).resolve()
    manifest, state = [json.loads((out/name).read_text()) for name in ('manifest.json', 'state.json')]
    rows = condition_rows(out, manifest, state)
    report = out/'report'
    report.mkdir(exist_ok=True)
    csv_file(report/'conditions.csv', rows)
    status = {'campaign_status': state['status'], 'expected_condition_runs': len(rows),
              'source_fingerprint': manifest.get('fingerprint'),
              'state_sha256': hashlib.sha256((out/'state.json').read_bytes()).hexdigest(),
              'successful_condition_runs': sum(r['status'] == 'ok' for r in rows),
              'status_counts': dict(Counter(r['status'] for r in rows)),
              'trace_source': manifest['contract']['trace']['source'],
              'execution_mode': manifest['contract'].get('environment', {}).get('mode', 'unverified/offline'),
              'requested_restarts': manifest['contract']['restarts'],
              'note': 'No automatic promotion. Small-sample p95 is withheld. Missing/failed observations are not zero.'}
    atomic_json(report/'summary.json', status)
    caption = (f"Backend: {status['execution_mode']} | Trace: {status['trace_source']} | "
               f"Successful condition runs: {status['successful_condition_runs']}/{len(rows)}")
    for metric in ('gap_median_s', 'long_ttft_median_s', 'wall_median_s'):
        plot_mixed(rows, report, caption, metric)
    plot_mtp(rows, report, caption)
    plot_prefix(rows, report, caption)
    plot_memory(out, state, report, caption)
    report.joinpath('README.md').write_text(
        '# Thor validation report\n\n```json\n'+json.dumps(status, ensure_ascii=False, indent=2)+'\n```\n\n'
        '[All conditions and statuses](conditions.csv) · [Machine summary](summary.json)\n\n'
        '![Mixed stream gaps](mixed-gap.png)\n\n![MTP throughput](mtp-throughput.png)\n\n'
        '![Long input TTFT](mixed-long-ttft.png)\n\n![Mixed completion](mixed-completion.png)\n\n'
        '![Prefix TTFT](prefix-ttft.png)\n\n![Memory](stability-memory.png)\n\n'
        'SVG versions are alongside PNG. Whiskers show restart range, not confidence intervals. '
        'Fresh means first workload on a fresh server; compiler caches are retained. '
        'Request raw files and launch/cleanup evidence remain under invocations/.\n')
    return status


def plot_exploration(source, out):
    source, out = Path(source), Path(out)
    data = json.loads(source.read_text())
    rows = [r for r in data['variants'] if r['fixed']['valid']]
    if not rows:
        raise ValueError('no valid prior exploration rows')
    out.mkdir(parents=True, exist_ok=True)
    table = [{'name': r['name'], 'fixed_tps': r['fixed']['e2e_tps'],
              **{f'C{c}_tps': r['concurrency_tps'][str(c)] for c in (1, 2, 4)},
              'mixed_gap_s': r['mixed']['short_gap_median_s']['True'],
              'long_ttft_s': r['mixed']['long_ttft_median_s']} for r in rows]
    for key in table[0]:
        if key != 'name':
            distribution([r[key] for r in table])
    csv_file(out/'exploration-summary.csv', table)
    legacy_figures(table, out)
    atomic_json(out/'provenance.json', {'input': str(source.resolve()),
                'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'valid_variants': len(rows), 'excluded_variants': len(data['variants'])-len(rows),
                'scope': 'prior exploration; not82-condition validation'})


def legacy_figures(rows, out):
    plt = plotting()
    names = [r['name'].replace('-', '\n') for r in rows]
    for name, metrics in [('throughput', ('fixed_tps', 'C1_tps', 'C2_tps', 'C4_tps')),
                          ('interference', ('mixed_gap_s', 'long_ttft_s'))]:
        fig, axes = plt.subplots(len(metrics), 1, figsize=(11, 3*len(metrics)), squeeze=False)
        for axis, metric in zip(axes.flat, metrics):
            values = [r[metric] for r in rows]
            axis.bar(names, values, color=[COLORS[0] if 'baseline' in r['name'] else COLORS[1] for r in rows])
            axis.set_ylabel('tok/s' if metric.endswith('tps') else 'seconds')
            axis.set_title(metric.replace('_', ' '))
            axis.grid(axis='y', alpha=.2)
            axis.bar_label(axis.containers[0], fmt='%.2f', padding=3)
            axis.margins(y=.18)
        fig.suptitle('Prior exploration — reported measurements, not82-condition validation')
        save(fig, out, 'exploration-'+name)

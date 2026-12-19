"""Reproduce the completed generation-relative comparison from its frozen CSV."""
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
METRICS = {
    'gap_median_s': 'Maximum short-stream gap (s)',
    'long_ttft_median_s': 'Long-request TTFT (s)',
    'wall_median_s': 'All-request completion (s)',
}


def aggregate(rows):
    if len(rows) != 18 or any(row['status'] != 'ok' for row in rows):
        raise ValueError('Expected 18 successful condition executions')
    result = []
    for recipe in ('m3-b8192', 'm3-b4096'):
        for length in (8192, 32768, 131072):
            selected = [row for row in rows if row['recipe'] == recipe
                        and int(row['input_tokens']) == length]
            if {row['restart'] for row in selected} != {'1', '2', '3'}:
                raise ValueError('Expected three independent restarts per condition')
            values = {key: [float(row[key]) for row in selected] for key in METRICS}
            result.append({'recipe': recipe, 'input_tokens': length, 'n': 3,
                           **{key: {'median': statistics.median(v), 'min': min(v),
                                    'max': max(v)} for key, v in values.items()}})
    return result


def plot(rows):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (metric, label) in zip(axes, METRICS.items()):
        for recipe in ('m3-b8192', 'm3-b4096'):
            selected = [row[metric] for row in rows if row['recipe'] == recipe]
            middle = [row['median'] for row in selected]
            error = [[row['median']-row['min'] for row in selected],
                     [row['max']-row['median'] for row in selected]]
            ax.errorbar(range(3), middle, yerr=error, marker='o', capsize=4,
                        label=recipe.removeprefix('m3-'))
        ax.set_xticks(range(3), ['8K', '32K', '128K'])
        ax.set_xlabel('Long input tokens')
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle('C4: long input 1s after ALL three short streams begin generation')
    fig.text(.02, .02, 'Warm only; median of 3 independent starts; whiskers=min–max, not CI. '
             'Synthetic input; Qwen FP4-Local MTP3; 18/18 valid.')
    fig.tight_layout(rect=(0, .06, 1, .92))
    for suffix in ('png', 'svg'):
        fig.savefig(ROOT/f'comparison.{suffix}', dpi=160)
    plt.close(fig)
    svg = ROOT/'comparison.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')


if __name__ == '__main__':
    with (ROOT/'conditions.csv').open() as handle:
        summary = aggregate(list(csv.DictReader(handle)))
    (ROOT/'comparison.json').write_text(json.dumps(summary, indent=2)+'\n')
    plot(summary)

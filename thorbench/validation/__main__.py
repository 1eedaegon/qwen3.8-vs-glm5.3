"""Plan, execute/resume, and render Thor validation campaigns."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys

from .campaign import contract, run_campaign
from .matrix import FAMILIES
from .records import atomic_json
from .traces import load_trace


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan', help='offline82-condition matrix, no GPU/service action')
    plan.add_argument('--families', default=','.join(FAMILIES))
    plan.add_argument('--restarts', type=int, default=3)
    plan.add_argument('--samples', type=int, default=3)
    plan.add_argument('--soak-seconds', type=float, default=300)
    plan.add_argument('--trace', type=Path)
    plan.add_argument('--groups', help='comma-separated group names; preserves fresh/warm pairs')
    plan.add_argument('--out', type=Path)
    run = commands.add_parser('run', help='execute a saved plan; temporarily pauses/restores services')
    run.add_argument('--plan', type=Path, required=True)
    run.add_argument('--out', type=Path, required=True)
    run.add_argument('--budget-minutes', type=float, default=120)
    run.add_argument('--resume', action='store_true')
    report = commands.add_parser('report', help='regenerate CSV/PNG/SVG offline, including partial runs')
    report.add_argument('--out', type=Path, required=True)
    prior = commands.add_parser('plot-exploration', help='plot prior exploration; does not fill82-condition results')
    prior.add_argument('--input', type=Path, required=True)
    prior.add_argument('--out', type=Path, required=True)
    return root


def load_plan(path):
    saved = json.loads(path.read_text())
    if not isinstance(saved, dict):
        raise ValueError('plan must be an object')
    rebuilt = contract(saved['families'], saved['restarts'], saved['samples'],
                       saved['soak_seconds'], saved['trace'], saved.get('selected_groups'))
    if rebuilt != saved:
        raise ValueError('plan differs from supported matrix; regenerate with plan command')
    return rebuilt


def plan_command(args):
    spec = contract(args.families.split(','), args.restarts, args.samples,
                    args.soak_seconds, load_trace(args.trace), args.groups.split(',') if args.groups else None)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        atomic_json(args.out/'plan.json', spec)
        atomic_json(args.out/'trace-template.json', spec['trace'])
    print(json.dumps({'conditions': spec['case_count'], 'server_starts': len(spec['groups']),
                      'condition_runs': sum(len(g['cases']) for g in spec['groups']),
                      'startup_floor_hours_at335s': round(len(spec['groups'])*335/3600, 2),
                      'trace_source': spec['trace']['source'],
                      'plan': str(args.out/'plan.json') if args.out else None}))
    return 0


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'received signal{signum}')


def run_command(args):
    spec = load_plan(args.plan)
    prior = signal.signal(signal.SIGTERM, interrupted)
    try:
        result = run_campaign(args.out, spec, resume=args.resume, budget_s=args.budget_minutes*60)
    finally:
        signal.signal(signal.SIGTERM, prior)
    print(json.dumps({'status': result['status'], 'report': str(args.out/'report/README.md')}))
    return {'complete': 0, 'interrupted': 130, 'budget-exhausted': 2}.get(result['status'], 1)


def main(argv=None):
    args = parser().parse_args(argv)
    previous_mask = os.umask(0o077)
    try:
        if args.command == 'plan':
            return plan_command(args)
        if args.command == 'run':
            return run_command(args)
        from .report import generate, plot_exploration
        if args.command == 'report':
            print(json.dumps(generate(args.out)))
        else:
            plot_exploration(args.input, args.out)
            print(json.dumps({'figures': str(args.out), 'scope': 'prior exploration'}))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        os.umask(previous_mask)


if __name__ == '__main__':
    raise SystemExit(main())

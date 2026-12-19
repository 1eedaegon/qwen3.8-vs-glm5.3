"""Append-only invocation history with fingerprint-checked, whole-group resume."""
import json
import math
from pathlib import Path
import time

from .matrix import cases, groups, select_cases
from .records import atomic_json, signature
from .traces import validate_trace
from .workloads import BudgetExhausted, Options


def contract(families, restarts, samples, soak_seconds, trace, group_names=None):
    if type(samples) is not int or not 1 <= samples <= 1000:
        raise ValueError('samples must be between1 and1000')
    if not math.isfinite(soak_seconds) or not 1 <= soak_seconds <= 86400:
        raise ValueError('soak-seconds must be between1 and86400')
    selected = select_cases(cases(), families)
    if group_names is not None:
        available = {c.group for c in selected}
        if not group_names or len(set(group_names)) != len(group_names) or set(group_names)-available:
            raise ValueError('groups must be distinct names within the selected families')
        selected = [c for c in selected if c.group in group_names]
    return {'schema_version': 1, 'families': list(families), 'restarts': restarts,
            'selected_groups': list(group_names) if group_names is not None else None,
            'samples': samples, 'soak_seconds': soak_seconds, 'trace': validate_trace(trace),
            'groups': groups(selected, restarts), 'case_count': len(selected),
            'thinking': 'off', 'request_timeout_s': 600,
            'cold_semantics': 'first workload on a fresh server; persistent compiler caches retained'}


def prepare_run(out, specification, resume):
    out = Path(out)
    fingerprint = signature(specification)
    if resume:
        saved = json.loads((out/'manifest.json').read_text())
        if saved['fingerprint'] != fingerprint:
            raise ValueError('resume fingerprint mismatch: code, trace, engine or options changed')
        return json.loads((out/'state.json').read_text())
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    atomic_json(out/'manifest.json', {'fingerprint': fingerprint, 'contract': specification})
    state = {'schema_version': 1, 'groups': {}, 'invocations': [], 'status': 'pending'}
    atomic_json(out/'state.json', state)
    return state


def update_group(out, state, group, status, **details):
    entry = {'id': group['id'], 'restart': group['restart'], 'status': status, **details}
    updated = {**state, 'groups': {**state['groups'], group['id']: entry}}
    atomic_json(out/'state.json', updated)
    return updated


def attempt_group(out, state, group, session, options, backend):
    state = update_group(out, state, group, 'running', invocation=session.name)
    try:
        data = backend.attempt(group, session, options)
        valid = (len(data['cases']) == len(group['cases'])
                 and all(c['valid'] for c in data['cases'])
                 and [c['id'] for c in data['cases']] == [c['id'] for c in group['cases']])
        status = 'ok' if valid else 'invalid'
        state = update_group(out, state, group, status, invocation=session.name, **data)
        atomic_json(session/(group['id']+'-result.json'), state['groups'][group['id']])
        return state, None
    except (Exception, KeyboardInterrupt) as exc:
        status = ('interrupted' if isinstance(exc, KeyboardInterrupt) else
                  'budget-exhausted' if isinstance(exc, BudgetExhausted) else 'failed')
        state = update_group(out, state, group, status, invocation=session.name,
                             error=f'{type(exc).__name__}: {exc}', cases=[])
        atomic_json(session/(group['id']+'-result.json'), state['groups'][group['id']])
        return state, status


def execute_pending(out, state, pending, session, options, backend, report):
    status = None
    with backend.paused(session):
        for group in pending:
            if options.deadline is not None and time.monotonic() >= options.deadline:
                return state, 'budget-exhausted'
            state, status = attempt_group(out, state, group, session, options, backend)
            print(json.dumps({'group': group['id'], 'status': state['groups'][group['id']]['status']}), flush=True)
            # Server cleanup completed before plotting; no competing GPU workload.
            report(out)
            if status is not None:
                break
    return state, status


def run_campaign(out, specification, *, resume=False, budget_s=7200, backend=None, report=None):
    if not math.isfinite(budget_s) or budget_s < 0:
        raise ValueError('budget must be finite and nonnegative')
    if backend is None:
        from .backend import ThorBackend
        backend = ThorBackend(specification['trace'])
    if report is None:
        from .report import generate
        report = generate
    out = Path(out).resolve()
    with backend.lock():
        environment = backend.preflight()
        state = prepare_run(out, {**specification, 'environment': environment}, resume)
        backend.validate_previous(out, state)
        pending = [g for g in specification['groups'] if state['groups'].get(g['id'], {}).get('status') != 'ok']
        if not pending or budget_s == 0:
            state = {**state, 'status': 'complete' if not pending else 'budget-exhausted'}
            atomic_json(out/'state.json', state)
            report(out)
            return state
        return run_invocation(out, specification, state, pending, budget_s, backend, report)


def run_invocation(out, specification, state, pending, budget_s, backend, report):
    name = f'{len(state["invocations"])+1:04}'
    session = out/'invocations'/name
    session.mkdir(parents=True, exist_ok=False, mode=0o700)
    state = {**state, 'invocations': [*state['invocations'], name], 'status': 'running'}
    atomic_json(out/'state.json', state)
    options = Options(specification['samples'], specification['soak_seconds'],
                      specification['request_timeout_s'], time.monotonic()+budget_s)
    try:
        state, status = execute_pending(out, state, pending, session, options, backend, report)
        complete = all(state['groups'].get(g['id'], {}).get('status') == 'ok' for g in specification['groups'])
        state = {**state, 'status': status or ('complete' if complete else 'invalid')}
    except (Exception, KeyboardInterrupt) as exc:
        # Read the last atomic state so completed attempts survive a restoration error.
        state = {**json.loads((out/'state.json').read_text()), 'status': 'failed',
                 'error': f'{type(exc).__name__}: {exc}'}
    finally:
        atomic_json(out/'state.json', state)
        atomic_json(session/'finished.json', {'status': state['status'], 'finished_at': time.time()})
        report(out)
    return state

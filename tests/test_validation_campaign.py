from contextlib import contextmanager
import json

import pytest

from thorbench.validation.campaign import contract, prepare_run, run_campaign
from thorbench.validation.traces import builtin_trace
from thorbench.validation.workloads import BudgetExhausted


class FakeBackend:
    def __init__(self, fail=None):
        self.fail = fail
        self.events = []

    def preflight(self):
        return {'mode': 'test', 'image': 'fake'}

    @contextmanager
    def lock(self):
        yield

    def validate_previous(self, out, state):
        return None

    @contextmanager
    def paused(self, session):
        self.events.append('pause')
        try:
            yield
        finally:
            self.events.append('restore')

    def attempt(self, group, session, options):
        self.events.append(group['id'])
        if self.fail:
            raise self.fail
        return {'directory': str(session/group['id']),
                'cases': [{**c, 'valid': True, 'waves': []} for c in group['cases']]}


def settings():
    return contract(['mtp'], 1, 1, 1, builtin_trace())


def test_resume_rejects_changed_inputs_before_any_service_action(tmp_path):
    out = tmp_path/'run'
    original = {**settings(), 'environment': {'mode': 'test'}}
    prepare_run(out, original, False)
    with pytest.raises(ValueError, match='fingerprint'):
        prepare_run(out, {**original, 'samples': 99}, True)


def test_completed_groups_are_not_repeated_on_resume(tmp_path):
    backend = FakeBackend()
    out = tmp_path/'run'
    result = run_campaign(out, settings(), backend=backend, report=lambda *_: None)
    assert result['status'] == 'complete'
    assert backend.events == ['pause', 'r1-mtp-k3', 'r1-mtp-k4', 'restore']
    backend.events = []
    run_campaign(out, settings(), resume=True, backend=backend, report=lambda *_: None)
    assert backend.events == []


@pytest.mark.parametrize('error,status', [(BudgetExhausted('budget'), 'budget-exhausted'),
                                        (KeyboardInterrupt(), 'interrupted'),
                                        (RuntimeError('engine failed'), 'failed')])
def test_interrupt_and_failure_restore_and_keep_failed_evidence(tmp_path, error, status):
    backend = FakeBackend(error)
    out = tmp_path/'run'
    result = run_campaign(out, settings(), backend=backend, report=lambda *_: None)
    assert result['status'] == status
    assert backend.events[-1] == 'restore'
    state = json.loads((out/'state.json').read_text())
    assert not any(g['status'] == 'ok' for g in state['groups'].values())
    resumed = FakeBackend()
    assert run_campaign(out, settings(), resume=True, backend=resumed,
                        report=lambda *_: None)['status'] == 'complete'
    assert len(list((out/'invocations').iterdir())) == 2


def test_empty_budget_never_pauses_services(tmp_path):
    backend = FakeBackend()
    result = run_campaign(tmp_path/'run', settings(), budget_s=0,
                          backend=backend, report=lambda *_: None)
    assert result['status'] == 'budget-exhausted'
    assert backend.events == []


def test_restoration_failure_preserves_completed_attempts(tmp_path):
    class FailsRestoration(FakeBackend):
        @contextmanager
        def paused(self, session):
            try:
                yield
            finally:
                raise RuntimeError('restoration failed')
    result = run_campaign(tmp_path/'run', settings(), backend=FailsRestoration(), report=lambda *_: None)
    assert result['status'] == 'failed' and 'restoration failed' in result['error']
    assert len(result['groups']) == 2 and all(r['status'] == 'ok' for r in result['groups'].values())

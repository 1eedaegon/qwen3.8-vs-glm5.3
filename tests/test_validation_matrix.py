from collections import Counter
from dataclasses import asdict

import pytest

from thorbench.validation.matrix import cases, groups, select_cases
from thorbench.validation.traces import builtin_trace, validate_trace, messages_for


def test_full_matrix_and_fresh_server_boundaries():
    matrix = cases()
    assert len({c.id for c in matrix}) == 82
    assert Counter(c.family for c in matrix) == dict(mixed=48, mtp=12, prefix=16, stability=6)
    batches = groups(matrix, 3)
    assert len(batches) == 93
    assert sum(len(g['cases']) for g in batches) == 246
    for group in batches:
        if group['cases'][0]['family'] == 'mixed':
            assert [c['phase'] for c in group['cases']] == ['fresh', 'warm']
            assert len({(c['input_tokens'], c['arrival_s'], c['concurrency']) for c in group['cases']}) == 1
    assert {g['restart'] for g in batches} == {1, 2, 3}


def test_selection_is_explicit_and_does_not_modify_matrix():
    matrix = cases()
    before = [asdict(c) for c in matrix]
    assert len(select_cases(matrix, ['mtp'])) == 12
    assert len(groups(select_cases(matrix, ['prefix']), 1)) == 2
    assert [asdict(c) for c in matrix] == before
    with pytest.raises(ValueError):
        select_cases(matrix, ['unknown'])
    with pytest.raises(ValueError):
        groups(matrix, 0)


def test_group_filter_preserves_fresh_warm_pairs():
    from thorbench.validation.campaign import contract
    selected = ['mix-b8192-p32768-d1-c2', 'mix-b4096-p32768-d1-c2']
    result = contract(['mixed'], 3, 3, 300, builtin_trace(), group_names=selected)
    assert result['case_count'] == 4 and len(result['groups']) == 6
    with pytest.raises(ValueError, match='group'):
        contract(['mtp'], 3, 3, 300, builtin_trace(), group_names=selected)


def test_stabilization_changes_only_declared_system_metadata():
    trace = builtin_trace()
    validate_trace(trace)
    snapshot = trace['traces']['dialogue'][1]
    original = messages_for(snapshot, 'original')
    stable = messages_for(snapshot, 'stable')
    assert original[1:] == stable[1:]
    assert original[0]['content'] != stable[0]['content']
    assert snapshot['messages'] == original
    assert trace['source'] == 'synthetic'


@pytest.mark.parametrize('change', [
    lambda t: {**t, 'version': 99},
    lambda t: {**t, 'source': 'real'},
    lambda t: {**t, 'traces': {'dialogue': []}},
])
def test_invalid_trace_rejected(change):
    with pytest.raises(ValueError):
        validate_trace(change(builtin_trace()))

import csv
import json

from thorbench.validation.campaign import contract, prepare_run
from thorbench.validation.records import atomic_json
from thorbench.validation.report import generate, plot_exploration
from thorbench.validation.traces import builtin_trace


def test_pending_report_does_not_invent_zero_performance(tmp_path):
    out = tmp_path/'run'
    prepare_run(out, contract(['mtp'], 1, 1, 1, builtin_trace()), False)
    result = generate(out)
    assert result['successful_condition_runs'] == 0 and result['expected_condition_runs'] == 12
    rows = list(csv.DictReader((out/'report/conditions.csv').open()))
    assert len(rows) == 12 and all(r['aggregate_tps'] == '' for r in rows)
    assert (out/'report/mtp-throughput.png').read_bytes().startswith(b'\x89PNG')
    assert 'No successful observations' in (out/'report/mtp-throughput.svg').read_text()


def test_legacy_plot_uses_real_input_and_keeps_provenance(tmp_path):
    row = {'name': 'baseline', 'fixed': {'valid': True, 'e2e_tps': 50},
           'concurrency_tps': {'1': 60, '2': 80, '4': 120},
           'mixed': {'short_gap_median_s': {'True': 2.5}, 'long_ttft_median_s': 11}}
    path = tmp_path/'input.json'
    atomic_json(path, {'variants': [row]})
    out = tmp_path/'figures'
    plot_exploration(path, out)
    assert (out/'exploration-throughput.png').read_bytes().startswith(b'\x89PNG')
    source = json.loads((out/'provenance.json').read_text())
    assert source['input_sha256'] and source['scope'] == 'prior exploration; not82-condition validation'


def test_successful_rows_export_memory_cache_and_matched_curves(tmp_path):
    from dataclasses import asdict
    from thorbench.validation.matrix import cases
    from thorbench.validation.records import distribution
    selected = [asdict(next(c for c in cases() if c.family == family))
                for family in ('mixed', 'mtp', 'prefix', 'stability')]
    spec = contract(['mtp'], 1, 1, 1, builtin_trace())
    group = {'id': 'mock', 'restart': 1, 'cases': selected}
    atomic_json(tmp_path/'manifest.json', {'contract': {**spec, 'groups': [group],
                                                     'environment': {'mode': 'test'}}})
    results = [{**case, 'valid': True, 'trace_source': 'synthetic', 'started_at': 10, 'finished_at': 20,
                'aggregate_tps': 50, 'ttft_s': distribution([.4]*100), 'gap_s': distribution([.05]),
                'long_ttft_s': distribution([1]), 'waves': [{'valid': True, 'stage': 'replay', 'wall_s': 1,
                    'ttft_s': [.3], 'cached_tokens': [2000], 'prompt_tokens': [3000]}]} for case in selected]
    for case in selected:
        directory = tmp_path/'cases'/case['id']
        directory.mkdir(parents=True)
        for phase, value in [('before', 1), ('after', 3)]:
            (directory/f'metrics-{phase}.txt').write_text(f'vllm:num_preemptions_total{{engine="0"}} {value}\n')
    (tmp_path/'memory.jsonl').write_text('{"time":12,"available_bytes":21474836480}\n')
    atomic_json(tmp_path/'state.json', {'status': 'complete', 'groups': {
        'mock': {'status': 'ok', 'restart': 1, 'cases': results, 'directory': str(tmp_path)}}})
    assert generate(tmp_path)['successful_condition_runs'] == 4
    rows = list(csv.DictReader((tmp_path/'report/conditions.csv').open()))
    assert all(float(r['min_available_gib']) == 20 and float(r['preemptions']) == 2 for r in rows)
    assert all(float(r['ttft_p95_s']) == .4 for r in rows)
    assert 'Backend: test' in (tmp_path/'report/mtp-throughput.svg').read_text()


def test_report_rejects_external_artifact_paths(tmp_path):
    import pytest
    from thorbench.validation.report_data import memory_samples
    with pytest.raises(ValueError, match='escapes'):
        memory_samples(tmp_path, '/etc', 0, 1)

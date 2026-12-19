import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / 'docs/analysis-assets/20261130-qwen-inkling-optimized/render.py'
SPEC = importlib.util.spec_from_file_location('optimized_report', PATH)
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


def row(restart, elapsed):
    return {'variant': 'qwen-mtp4', 'phase': 'natural', 'case': 'code',
            'restart': restart, 'elapsed_s': elapsed, 'valid': True,
            'answer_complete': True, 'usage': {'prompt_tokens': 118, 'completion_tokens': 100}}


def test_restart_medians_have_equal_weight_despite_unequal_samples():
    result = report.aggregate([row(1, 1), row(1, 2), row(1, 3), row(2, 20)])[0]
    assert result['elapsed_s']['median'] == 11
    assert result['elapsed_s']['restart_medians'] == [2, 20]
    assert result['ttft_content_s'] is None
    assert result['restarts'] == 2


def test_incomplete_campaign_cannot_export_final_result(tmp_path, monkeypatch):
    (tmp_path / 'status.json').write_text('{"status":"running"}')
    monkeypatch.setattr(report, 'SOURCE', tmp_path)
    with pytest.raises(RuntimeError, match='incomplete'):
        report.main()

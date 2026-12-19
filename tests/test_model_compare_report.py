"""Check that comparison artifacts are complete and exclude response text."""
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'docs/analysis-assets/20261126-qwen-inkling/render.py'
    spec = importlib.util.spec_from_file_location('compare_report', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source, output = tmp_path/'raw', tmp_path/'public'
    source.mkdir()
    output.mkdir()
    monkeypatch.setattr(module, 'SOURCE', source)
    monkeypatch.setattr(module, 'OUT', output)
    return module


def write_json(path, value):
    path.write_text(json.dumps(value))


def populate(report):
    write_json(report.SOURCE/'status.json', {'status':'complete'})
    for sequence, (model, restart) in enumerate(
            [('qwen',1),('inkling',1),('inkling',2),('qwen',2),('qwen',3),('inkling',3)], 1):
        path=report.SOURCE/f'{sequence:02}-{model}-r{restart}'
        path.mkdir()
        write_json(path/'ready.json', {'ready_at':10,'startup_s':100,'before_available_gib':80})
        write_json(path/'launch.json', {'model':model,'restart':restart})
        write_json(path/'shutdown.json', {'available_gib':40})
        (path/'server.log').write_text('Model loading took 18.37 GiB memory and 1.0 seconds')
        (path/'memory.jsonl').write_text(json.dumps({'time':11,'available_bytes':30*2**30})+'\n')
        rows=[{'model':model,'restart':restart,'case':case,'phase':'measurement','sample':index,
            'valid':True,'ttft_generation_s':.3,'ttft_content_s':None if model=='inkling' else .3,
            'decode_chunk_estimate_tps':50,'elapsed_s':6,'cached_tokens':0,
            'input_text_sha256':case,'usage':{'prompt_tokens':100,'completion_tokens':256},
            'content':'' if model=='inkling' else 'PRIVATE_RESPONSE','reasoning':'PRIVATE_REASONING'}
            for case in report.CASES for index in range(3)]
        write_json(path/'requests.json', rows)


def test_complete_report_exports_charts_and_text_free_csv(report):
    populate(report)
    report.main()
    assert (report.OUT/'comparison.png').stat().st_size > 1000
    assert (report.OUT/'comparison.svg').stat().st_size > 1000
    csv=(report.OUT/'requests.csv').read_text()
    assert len(csv.splitlines()) == 55
    assert 'PRIVATE_' not in csv
    assert len(json.loads((report.OUT/'summary.json').read_text())['timing']) == 6


def test_incomplete_campaign_cannot_publish_final_report(report):
    write_json(report.SOURCE/'status.json', {'status':'running'})
    with pytest.raises(RuntimeError, match='incomplete'):
        report.main()
    assert not list(report.OUT.iterdir())


def test_missing_loading_measurement_is_explicit(report):
    populate(report)
    path=next(report.SOURCE.glob('01-*'))
    (path/'server.log').write_text('startup without allocation measurement')
    with pytest.raises(ValueError, match='missing model loading'):
        report.memory_row(path)

import json

from thorbench.validation.__main__ import main, load_plan


def test_plan_exports_82_conditions_without_docker(tmp_path, capsys):
    assert main(['plan', '--out', str(tmp_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary['conditions'], summary['condition_runs'], summary['server_starts']) == (82, 246, 93)
    plan = load_plan(tmp_path/'plan.json')
    assert plan['trace']['source'] == 'synthetic'
    assert (tmp_path/'trace-template.json').exists()


def test_modified_plan_identifiers_cannot_escape_output(tmp_path):
    import pytest
    main(['plan', '--out', str(tmp_path)])
    path = tmp_path/'plan.json'
    data = json.loads(path.read_text())
    data['groups'][0]['id'] = '../../outside'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='regenerate'):
        load_plan(path)


def test_invalid_plan_options_fail_before_execution(tmp_path):
    assert main(['plan', '--samples', '0', '--out', str(tmp_path)]) == 1
    assert not (tmp_path/'plan.json').exists()


def test_run_exit_status_and_signal_handler_are_preserved(tmp_path, monkeypatch):
    import signal
    from thorbench.validation import __main__ as cli
    main(['plan', '--families', 'mtp', '--out', str(tmp_path)])
    prior = signal.getsignal(signal.SIGTERM)
    for status, expected in [('complete', 0), ('budget-exhausted', 2), ('interrupted', 130), ('failed', 1)]:
        monkeypatch.setattr(cli, 'run_campaign', lambda *a, **k: {'status': status})
        assert main(['run', '--plan', str(tmp_path/'plan.json'), '--out', str(tmp_path/'run')]) == expected
        assert signal.getsignal(signal.SIGTERM) == prior

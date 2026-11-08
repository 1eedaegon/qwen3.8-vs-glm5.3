"""CPU-only checks for the read-only comparison evidence auditor."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SPEC = importlib.util.spec_from_file_location("comparison_audit", HERE / "audit_data.py")
audit_data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit_data)


@pytest.fixture
def evidence(tmp_path):
    original = json.loads((HERE / "data/comparison.json").read_text())
    profile = copy.deepcopy(original["profiles"]["r6:qwen-off"])
    paths = {row["source_path"] for row in profile["screen_servers"]}
    paths |= {profile["coding"]["source_path"], profile["quality"]["source_path"]}
    sources = [row for row in original["sources"] if row["path"] in paths]
    for row in sources:
        destination = tmp_path / row["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / row["path"]).read_bytes())
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "screen_profiles.csv").write_text("profile_key\nr6:qwen-off\n")
    document = {"profiles": {"r6:qwen-off": profile}, "sources": sources,
                "verification": {"row_counts": {"screen_profiles": 1}}}
    (data_dir / "comparison.json").write_text(json.dumps(document))
    return tmp_path, data_dir, document


def change_document(evidence, change):
    root, directory, document = evidence
    changed = copy.deepcopy(document)
    change(changed)
    (directory / "comparison.json").write_text(json.dumps(changed))
    return root, directory


def test_accepts_source_backed_metrics_without_changing_files(evidence):
    root, directory, document = evidence
    before = (directory / "comparison.json").read_bytes()
    result = audit_data.audit(root, directory)
    assert result["status"] == "passed"
    assert result["profiles"] == 1 and result["sources"] == len(document["sources"])
    assert (directory / "comparison.json").read_bytes() == before


def test_detects_changed_source_bytes(evidence):
    root, directory, document = evidence
    (root / document["sources"][0]["path"]).write_text("{}")
    with pytest.raises(ValueError, match="source SHA"):
        audit_data.audit(root, directory)


@pytest.mark.parametrize("section,field", [
    ("screen", "e2e_tps_median"),
    ("screen", "mean_client_after_first_token_s"),
    ("coding", "elapsed_s"),
    ("quality", "quality_passed"),
])
def test_detects_changed_profile_aggregation(evidence, section, field):
    def alter(document):
        document["profiles"]["r6:qwen-off"][section][field] += 1
    root, directory = change_document(evidence, alter)
    with pytest.raises(ValueError, match="metric mismatch"):
        audit_data.audit(root, directory)


def test_detects_changed_csv_row_count(evidence):
    root, directory, _ = evidence
    (directory / "screen_profiles.csv").write_text("profile_key\n")
    with pytest.raises(ValueError, match="CSV row count"):
        audit_data.audit(root, directory)


def test_detects_changed_chart_csv_value(evidence):
    root, directory, _ = evidence
    (directory / "screen_profiles.csv").write_text(
        "profile_key,e2e_tps_median\nr6:qwen-off,999\n")
    with pytest.raises(ValueError, match="CSV value"):
        audit_data.audit(root, directory)


def test_rejects_source_path_outside_checkout(evidence):
    def alter(document):
        document["sources"][0]["path"] = "../outside.json"
    root, directory = change_document(evidence, alter)
    with pytest.raises(ValueError, match="escapes"):
        audit_data.audit(root, directory)


def test_cli_emits_machine_readable_receipt(evidence, capsys):
    root, directory, _ = evidence
    assert audit_data.main(["--root", str(root), "--data", str(directory)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "passed"

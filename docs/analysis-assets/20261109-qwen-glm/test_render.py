"""Audit the data boundaries and exercise the complete offline rendering path."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

import render


@pytest.mark.parametrize("value", ["nan", "inf", "bad", None])
def test_number_rejects_missing_or_nonfinite_values(value):
    with pytest.raises(ValueError):
        render.number(value)


def test_number_preserves_fractional_measurements():
    assert render.number("24.9833") == 24.9833


def test_one_rejects_missing_or_duplicate_profiles():
    rows = [{"profile_key": "a", "value": 1}]
    assert render.one(rows, "a")["value"] == 1
    for candidates, key in [(rows, "b"), (rows * 2, "a")]:
        with pytest.raises(ValueError):
            render.one(candidates, key)


def test_relative_change_uses_own_model_baseline():
    assert render.change(15, 10) == pytest.approx(50)
    assert render.change(5, 10) == pytest.approx(-50)
    with pytest.raises(ValueError):
        render.change(10, 0)


def test_source_check_detects_changed_files_and_path_escape(tmp_path):
    (tmp_path / "source.json").write_bytes(b"original")
    source = {"path": "source.json", "sha256": hashlib.sha256(b"original").hexdigest()}
    assert render.check_sources(tmp_path, [source]) == 1
    (tmp_path / "source.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        render.check_sources(tmp_path, [source])
    with pytest.raises(ValueError, match="outside"):
        render.check_sources(tmp_path, [{**source, "path": "../secret"}])


def test_actual_data_and_all_figures(tmp_path):
    data = render.read_data(Path(__file__).parent / "data")
    render.validate(data)
    paths = render.generate(data, tmp_path)
    assert len(paths) == 14
    assert {p.suffix for p in paths} == {".png", ".svg"}
    assert all(p.stat().st_size > 5000 for p in paths)
    for path in paths:
        if path.suffix == ".svg":
            assert ET.parse(path).getroot().tag == "{http://www.w3.org/2000/svg}svg"
            assert all(line == line.rstrip() for line in path.read_text().splitlines())


def test_validation_rejects_mixed_cohorts_and_bad_denominators():
    data = render.read_data(Path(__file__).parent / "data")
    bad_screen = [{**row, "cohort": "r7_qwen_target_only"} for row in data["screen"]]
    with pytest.raises(ValueError):
        render.validate({**data, "screen": bad_screen})
    bad_quality = [{**row, "quality_denominator": "0"} for row in data["quality"]]
    with pytest.raises(ValueError):
        render.validate({**data, "quality": bad_quality})


@pytest.mark.parametrize("field,value", [("server_count", "1"), ("draft_n_max", "4")])
def test_r7_captions_reject_incompatible_data(field, value):
    data = render.read_data(Path(__file__).parent / "data")
    rows = [{**row, field: value} if row["cohort"] == "r7_qwen_target_only" else row for row in data["screen"]]
    with pytest.raises(ValueError):
        render.validate({**data, "screen": rows})

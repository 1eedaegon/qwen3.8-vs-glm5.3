import importlib.util
import json
import os
from pathlib import Path
import signal

import pytest


SPEC = importlib.util.spec_from_file_location(
    "cpu_clock", Path(__file__).parents[1] / "runtime-analysis" / "cpu_clock.py")
clock = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(clock)


@pytest.fixture
def host(tmp_path, monkeypatch):
    root, state = tmp_path / "cpufreq", tmp_path / "state"
    root.mkdir()
    state.mkdir()
    boot = tmp_path / "boot_id"
    boot.write_text("fixture-boot")
    for name, minimum, maximum in [("policy0", 972000, 2601000), ("policy2", 800000, 2400000)]:
        policy = root / name
        policy.mkdir()
        values = {"scaling_min_freq": str(minimum), "scaling_max_freq": str(maximum),
                  "scaling_governor": "schedutil", "scaling_driver": "tegra264-cpufreq",
                  "related_cpus": "0 1" if name == "policy0" else "2 3"}
        for key, value in values.items():
            (policy / key).write_text(value + "\n")
    monkeypatch.setattr(clock, "CPU_ROOT", root)
    monkeypatch.setattr(clock, "STATE_ROOT", state)
    monkeypatch.setattr(clock, "BOOT_ID_PATH", boot)
    return root, state, boot


def value(host, policy, attribute="scaling_min_freq"):
    return (host[0] / policy / attribute).read_text().strip()


def replace(host, policy, attribute, data):
    (host[0] / policy / attribute).write_text(str(data) + "\n")


def test_snapshot_apply_restore_changes_only_min_and_preserves_backup(host):
    before = {str(p.relative_to(host[0])): p.read_bytes() for p in host[0].glob("*/*")}
    clock.snapshot()
    backup = (host[1] / "snapshot.json").read_bytes()
    applied = clock.apply()
    assert applied["ok"] and applied["phase"] == "applied"
    assert value(host, "policy0") == "2601000" and value(host, "policy2") == "2400000"
    for relative, contents in before.items():
        if not relative.endswith("scaling_min_freq"):
            assert (host[0] / relative).read_bytes() == contents
    restored = clock.restore()
    assert restored["ok"] and restored["phase"] == "restored"
    assert value(host, "policy0") == "972000" and value(host, "policy2") == "800000"
    assert clock.restore()["ok"]  # Recovery is safe to repeat.
    assert (host[1] / "snapshot.json").read_bytes() == backup


def test_snapshot_reuse_and_apply_reuse_are_rejected(host):
    clock.snapshot()
    with pytest.raises((FileExistsError, clock.ClockError)):
        clock.snapshot()
    clock.apply()
    clock.restore()
    with pytest.raises((FileExistsError, clock.ClockError)):
        clock.apply()
    assert value(host, "policy0") == "972000"


def test_snapshot_and_intent_are_durable_before_any_host_write(host, monkeypatch):
    clock.snapshot()
    original, seen = clock._write_min, []
    def inspect(policy, minimum):
        snapshot = json.loads((host[1] / "snapshot.json").read_text())
        journal = json.loads((host[1] / "journal.json").read_text())
        assert snapshot["policies"][policy]["min_khz"] < minimum
        assert policy in journal["attempted"] and journal["phase"] == "applying"
        seen.append(policy)
        original(policy, minimum)
    monkeypatch.setattr(clock, "_write_min", inspect)
    assert clock.apply()["ok"]
    assert seen == ["policy0", "policy2"]


@pytest.mark.parametrize("attribute,new_value", [("scaling_min_freq", 1000000),
    ("scaling_max_freq", 2000000), ("scaling_governor", "performance")])
def test_baseline_change_before_apply_prevents_all_writes(host, monkeypatch, attribute, new_value):
    clock.snapshot()
    replace(host, "policy2", attribute, new_value)
    calls = []
    monkeypatch.setattr(clock, "_write_min", lambda *args: calls.append(args))
    with pytest.raises(clock.ClockError):
        clock.apply()
    assert calls == [] and value(host, "policy0") == "972000"


@pytest.mark.parametrize("error", [OSError("write failed"), KeyboardInterrupt()])
def test_partial_apply_failure_restores_prior_minima(host, monkeypatch, error):
    clock.snapshot()
    original = clock._write_min
    def fail_second(policy, minimum):
        if policy == "policy2" and minimum == 2400000:
            raise error
        original(policy, minimum)
    monkeypatch.setattr(clock, "_write_min", fail_second)
    expected = KeyboardInterrupt if isinstance(error, KeyboardInterrupt) else clock.ClockError
    with pytest.raises(expected):
        clock.apply()
    assert value(host, "policy0") == "972000" and value(host, "policy2") == "800000"
    assert json.loads((host[1] / "journal.json").read_text())["phase"] == "apply_failed"


def test_write_success_then_readback_failure_is_rolled_back(host, monkeypatch):
    clock.snapshot()
    original = clock._write_min
    def ignored_write(policy, minimum):
        if minimum == 2400000:
            return
        original(policy, minimum)
    monkeypatch.setattr(clock, "_write_min", ignored_write)
    with pytest.raises(clock.ClockError, match="readback"):
        clock.apply()
    assert value(host, "policy0") == "972000"


@pytest.mark.parametrize("attribute,new_value", [("scaling_max_freq", 2800000),
                                                   ("scaling_governor", "performance")])
def test_restore_own_min_but_reports_external_max_or_governor_change(host, attribute, new_value):
    clock.snapshot()
    clock.apply()
    replace(host, "policy0", attribute, new_value)
    result = clock.restore()
    assert not result["ok"] and result["issues"]
    assert value(host, "policy0") == "972000" and value(host, "policy2") == "800000"
    assert value(host, "policy0", attribute) == str(new_value)


def test_restore_does_not_overwrite_external_minimum(host):
    clock.snapshot()
    clock.apply()
    replace(host, "policy0", "scaling_min_freq", 1200000)
    result = clock.restore()
    assert not result["ok"] and value(host, "policy0") == "1200000"
    assert value(host, "policy2") == "800000"


def test_restore_continues_other_policies_after_one_write_fails(host, monkeypatch):
    clock.snapshot()
    clock.apply()
    original = clock._write_min
    def fail_one(policy, minimum):
        if policy == "policy0":
            raise OSError("restore denied")
        original(policy, minimum)
    monkeypatch.setattr(clock, "_write_min", fail_one)
    result = clock.restore()
    assert not result["ok"] and value(host, "policy2") == "800000"
    assert any("restore denied" in issue for issue in result["issues"])


def test_changed_boot_refuses_stale_restore(host):
    clock.snapshot()
    clock.apply()
    host[2].write_text("different-boot")
    with pytest.raises(clock.ClockError, match="boot"):
        clock.restore()
    assert value(host, "policy0") == "2601000"


def test_policy_set_change_blocks_apply(host):
    clock.snapshot()
    (host[0] / "policy9").mkdir()
    with pytest.raises(clock.ClockError):
        clock.apply()
    assert value(host, "policy0") == "972000"


@pytest.mark.parametrize("which", ["policy", "leaf", "root"])
def test_symlink_paths_cannot_escape_fixed_root(host, tmp_path, monkeypatch, which):
    if which == "policy":
        source = host[0] / "policy0"
        target = tmp_path / "outside"
        source.rename(target)
        source.symlink_to(target, target_is_directory=True)
    elif which == "leaf":
        source = host[0] / "policy0" / "scaling_min_freq"
        target = tmp_path / "outside.txt"
        source.rename(target)
        source.symlink_to(target)
    else:
        source = tmp_path / "root-link"
        source.symlink_to(host[0], target_is_directory=True)
        monkeypatch.setattr(clock, "CPU_ROOT", source)
    with pytest.raises((OSError, clock.ClockError)):
        clock.snapshot()


def test_snapshot_policy_traversal_is_rejected_without_any_write(host, monkeypatch):
    clock.snapshot()
    path = host[1] / "snapshot.json"
    data = json.loads(path.read_text())
    data = {**data, "policies": {"../../outside": next(iter(data["policies"].values()))}}
    path.write_text(json.dumps(data))
    calls = []
    monkeypatch.setattr(clock, "_write_min", lambda *args: calls.append(args))
    with pytest.raises(clock.ClockError):
        clock.apply()
    assert calls == []


def test_snapshot_storage_failure_prevents_host_write(host, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("storage full")
    monkeypatch.setattr(clock, "_persist", fail)
    with pytest.raises(OSError, match="storage full"):
        clock.snapshot()
    assert value(host, "policy0") == "972000"


def test_journal_storage_failure_prevents_next_write_and_rolls_back(host, monkeypatch):
    clock.snapshot()
    original = clock._persist
    def fail(name, data, **kwargs):
        if name == "journal.json" and data.get("phase") == "applying" and len(data.get("attempted", [])) == 2:
            raise OSError("journal full")
        return original(name, data, **kwargs)
    monkeypatch.setattr(clock, "_persist", fail)
    with pytest.raises(clock.ClockError):
        clock.apply()
    assert value(host, "policy0") == "972000" and value(host, "policy2") == "800000"


def test_restore_after_interrupted_process_uses_persisted_intent(host):
    clock.snapshot()
    snapshot = json.loads((host[1] / "snapshot.json").read_text())
    journal = {"phase": "applying", "attempted": ["policy0"], "snapshot_sha256": clock._digest(snapshot)}
    (host[1] / "journal.json").write_text(json.dumps(journal))
    replace(host, "policy0", "scaling_min_freq", 2601000)
    assert clock.restore()["ok"] and value(host, "policy0") == "972000"


def test_cli_reports_failed_readback_and_restores_signal_handler(host, capsys):
    before = signal.getsignal(signal.SIGTERM)
    assert clock.main(["snapshot"]) == 0
    assert clock.main(["apply"]) == 0
    replace(host, "policy0", "scaling_governor", "performance")
    assert clock.main(["restore"]) == 1
    assert signal.getsignal(signal.SIGTERM) == before
    assert '"ok": false' in capsys.readouterr().out


def test_cli_status_is_read_only_and_errors_are_json(host, capsys):
    assert clock.main(["status"]) == 1
    assert '"error"' in capsys.readouterr().out
    clock.snapshot()
    assert clock.main(["status"]) == 0
    assert value(host, "policy0") == "972000"


def test_cli_signal_interrupt_returns_130(host, monkeypatch):
    monkeypatch.setattr(clock, "apply", lambda: clock.interrupted(signal.SIGTERM, None))
    assert clock.main(["apply"]) == 130


def test_external_change_before_second_policy_is_never_claimed_for_rollback(host, monkeypatch):
    clock.snapshot()
    original = clock._write_min
    def concurrent_change(policy, minimum):
        original(policy, minimum)
        if policy == "policy0" and minimum == 2601000:
            replace(host, "policy2", "scaling_min_freq", 2400000)
    monkeypatch.setattr(clock, "_write_min", concurrent_change)
    with pytest.raises(clock.ClockError):
        clock.apply()
    assert value(host, "policy0") == "972000"
    assert value(host, "policy2") == "2400000"  # A different actor wrote this minimum.


@pytest.mark.parametrize("bad", [[], {"phase": "arbitrary", "attempted": []}, {"phase": {}, "attempted": []}])
def test_malformed_journal_is_rejected_without_writes(host, bad):
    clock.snapshot()
    snapshot = json.loads((host[1] / "snapshot.json").read_text())
    data = {**bad, "snapshot_sha256": clock._digest(snapshot)} if isinstance(bad, dict) else bad
    (host[1] / "journal.json").write_text(json.dumps(data))
    with pytest.raises(clock.ClockError):
        clock.restore()
    assert value(host, "policy0") == "972000"


def test_missing_journal_after_application_cannot_claim_success(host):
    clock.snapshot()
    clock.apply()
    (host[1] / "journal.json").unlink()
    with pytest.raises(clock.ClockError, match="journal"):
        clock.restore()
    assert value(host, "policy0") == "2601000"


def test_state_snapshot_symlink_is_rejected(host, tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text("do not touch")
    (host[1] / "snapshot.json").symlink_to(outside)
    with pytest.raises((OSError, clock.ClockError)):
        clock.snapshot()
    with pytest.raises((OSError, clock.ClockError)):
        clock.apply()
    assert outside.read_text() == "do not touch"


def test_restore_refuses_changed_policy_driver_but_recovers_others(host):
    clock.snapshot()
    clock.apply()
    replace(host, "policy0", "scaling_driver", "other-driver")
    result = clock.restore()
    assert not result["ok"] and value(host, "policy0") == "2601000"
    assert value(host, "policy2") == "800000"


def test_invalid_frequency_and_empty_policy_set_prevent_snapshot(host):
    replace(host, "policy0", "scaling_min_freq", -1)
    with pytest.raises(clock.ClockError):
        clock.snapshot()
    for name in ("policy0", "policy2"):
        (host[0] / name).rename(host[0] / ("unused-" + name))
    with pytest.raises(clock.ClockError, match="no policy"):
        clock.snapshot()


def test_missing_once_marker_never_overwrites_existing_recovery_intent(host):
    clock.snapshot()
    clock.apply()
    before = (host[1] / "journal.json").read_bytes()
    (host[1] / "apply-once.json").unlink()
    with pytest.raises(clock.ClockError):
        clock.apply()
    assert (host[1] / "journal.json").read_bytes() == before
    assert clock.restore()["ok"] and value(host, "policy0") == "972000"


def test_apply_never_overwrites_malformed_existing_journal(host):
    clock.snapshot()
    journal = host[1] / "journal.json"
    journal.write_text("broken recovery evidence")
    with pytest.raises(clock.ClockError):
        clock.apply()
    assert journal.read_text() == "broken recovery evidence"
    assert value(host, "policy0") == "972000"


@pytest.mark.parametrize("name", ["apply-once.json", "journal.json"])
def test_snapshot_requires_state_without_prior_transaction_artifacts(host, name):
    (host[1] / name).write_text("old transaction")
    with pytest.raises(clock.ClockError):
        clock.snapshot()
    assert not (host[1] / "snapshot.json").exists()


def test_nonregular_attribute_is_rejected_without_blocking_on_open(host, monkeypatch):
    minimum = host[0] / "policy0" / "scaling_min_freq"
    minimum.unlink()
    os.mkfifo(minimum)
    original = os.open
    def checked_open(path, flags, *args, **kwargs):
        if path == "scaling_min_freq":
            assert flags & os.O_NONBLOCK, "must not block before regular-file validation"
        return original(path, flags, *args, **kwargs)
    monkeypatch.setattr(clock.os, "open", checked_open)
    with pytest.raises(clock.ClockError, match="regular"):
        clock.snapshot()


@pytest.mark.parametrize("phase,attempted", [("applied", []), ("snapshot", ["policy0"])])
def test_inconsistent_phase_cannot_report_success(host, phase, attempted):
    clock.snapshot()
    clock.apply()
    path = host[1] / "journal.json"
    data = json.loads(path.read_text())
    path.write_text(json.dumps({**data, "phase": phase, "attempted": attempted}))
    with pytest.raises(clock.ClockError):
        clock.status()
    with pytest.raises(clock.ClockError):
        clock.restore()
    assert value(host, "policy0") == "2601000"


@pytest.mark.parametrize("marker", [{"snapshot_sha256": "wrong"}, []])
def test_existing_once_marker_must_match_recovery_snapshot(host, marker):
    clock.snapshot()
    clock.apply()
    (host[1] / "apply-once.json").write_text(json.dumps(marker))
    with pytest.raises(clock.ClockError, match="marker"):
        clock.restore()
    assert value(host, "policy0") == "2601000"


@pytest.fixture
def poll_clock(monkeypatch):
    elapsed = [0.0]
    sleeps = []
    def sleep(seconds):
        sleeps.append(seconds)
        elapsed[0] += seconds
    monkeypatch.setattr(clock.time, "monotonic", lambda: elapsed[0])
    monkeypatch.setattr(clock.time, "sleep", sleep)
    return sleeps


@pytest.mark.parametrize("action", ["apply", "restore"])
def test_delayed_policy_readback_succeeds_with_one_write_per_policy(host, monkeypatch, poll_clock, action):
    clock.snapshot()
    if action == "restore":
        clock.apply()
    read, write = clock._read_policy, clock._write_min
    pending, writes = {}, []
    def delayed_write(name, minimum):
        pending[name] = [read(name), 3]
        writes.append((name, minimum))
        write(name, minimum)
    def delayed_read(name):
        if name in pending and pending[name][1]:
            pending[name][1] -= 1
            return dict(pending[name][0])
        return read(name)
    monkeypatch.setattr(clock, "_write_min", delayed_write)
    monkeypatch.setattr(clock, "_read_policy", delayed_read)
    assert getattr(clock, action)()["ok"]
    assert len(writes) == 2 and len({name for name, _ in writes}) == 2
    assert len(poll_clock) == 6


@pytest.mark.parametrize("action", ["apply", "restore"])
def test_readback_timeout_does_not_repeat_write_and_restore_keeps_other_policies(host, monkeypatch, poll_clock, action):
    clock.snapshot()
    if action == "restore":
        clock.apply()
    write, writes = clock._write_min, []
    def ignored_first(name, minimum):
        writes.append((name, minimum))
        if name != "policy0":
            write(name, minimum)
    monkeypatch.setattr(clock, "_write_min", ignored_first)
    if action == "apply":
        with pytest.raises(clock.ClockError, match="readback.*timed out"):
            clock.apply()
    else:
        result = clock.restore()
        assert not result["ok"] and any("timed out" in x for x in result["issues"])
        assert value(host, "policy2") == "800000"
    first_policy_writes = [minimum for name, minimum in writes if name == "policy0"]
    assert first_policy_writes == ([2601000, 972000] if action == "apply" else [972000])
    assert poll_clock and sum(poll_clock) <= clock.READBACK_TIMEOUT_S + clock.READBACK_POLL_S


@pytest.mark.parametrize("key,new_value", [("min_khz", 1200000), ("max_khz", 2800000),
                                         ("governor", "performance"), ("driver", "foreign"),
                                         ("related_cpus", "0 2")])
@pytest.mark.parametrize("action", ["apply", "restore"])
def test_external_change_during_readback_is_not_polled_away(host, monkeypatch, poll_clock, key, new_value, action):
    clock.snapshot()
    if action == "restore":
        clock.apply()
    read, write, writes = clock._read_policy, clock._write_min, []
    def external_write(name, minimum):
        writes.append((name, minimum))
        write(name, minimum)
        if name == "policy0":
            replace(host, name, clock.FIELDS[key], new_value)
    monkeypatch.setattr(clock, "_write_min", external_write)
    if action == "apply":
        with pytest.raises(clock.ClockError, match="readback.*external"):
            clock.apply()
    else:
        result = clock.restore()
        assert not result["ok"] and any("external" in x for x in result["issues"])
    assert not poll_clock
    assert read("policy0")[key] == new_value


def test_interrupt_during_apply_readback_rolls_back_and_preserves_intent(host, monkeypatch):
    clock.snapshot()
    read, write = clock._read_policy, clock._write_min
    stale = {}
    def write_then_stale(name, minimum):
        prior = read(name)
        write(name, minimum)
        if minimum == 2601000:
            stale[name] = prior
    def read_once_stale(name):
        return stale.pop(name) if name in stale else read(name)
    monkeypatch.setattr(clock, "_write_min", write_then_stale)
    monkeypatch.setattr(clock, "_read_policy", read_once_stale)
    monkeypatch.setattr(clock.time, "sleep", lambda seconds: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        clock.apply()
    assert value(host, "policy0") == "972000"
    journal = json.loads((host[1] / "journal.json").read_text())
    assert journal["phase"] == "apply_failed" and journal["attempted"] == ["policy0"]


def test_interrupt_during_restore_readback_keeps_intent_for_idempotent_recovery(host, monkeypatch):
    clock.snapshot()
    clock.apply()
    read, write = clock._read_policy, clock._write_min
    stale = {}
    def write_then_stale(name, minimum):
        stale[name] = read(name)
        write(name, minimum)
    def read_once_stale(name):
        return stale.pop(name) if name in stale else read(name)
    monkeypatch.setattr(clock, "_write_min", write_then_stale)
    monkeypatch.setattr(clock, "_read_policy", read_once_stale)
    monkeypatch.setattr(clock.time, "sleep", lambda seconds: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        clock.restore()
    journal = json.loads((host[1] / "journal.json").read_text())
    assert journal["phase"] == "applied" and len(journal["attempted"]) == 2
    monkeypatch.setattr(clock, "_write_min", write)
    assert clock.restore()["ok"]


def test_timed_out_pending_apply_is_replaced_by_one_original_minimum_write(host, monkeypatch, poll_clock):
    clock.snapshot()
    pending, writes = {}, []
    def queue_only(name, minimum):
        pending[name] = minimum
        writes.append((name, minimum))
    monkeypatch.setattr(clock, "_write_min", queue_only)
    with pytest.raises(clock.ClockError, match="readback.*timed out"):
        clock.apply()
    assert writes == [("policy0", 2601000), ("policy0", 972000)]
    assert pending == {"policy0": 972000}
    for name, minimum in pending.items():
        replace(host, name, "scaling_min_freq", minimum)
    assert clock.restore()["ok"] and value(host, "policy0") == "972000"


def test_unfinished_apply_intent_is_cancelled_even_if_original_minimum_is_visible(host, monkeypatch):
    clock.snapshot()
    snapshot = json.loads((host[1] / "snapshot.json").read_text())
    journal = {"phase": "applying", "attempted": ["policy0"], "snapshot_sha256": clock._digest(snapshot)}
    (host[1] / "journal.json").write_text(json.dumps(journal))
    writes = []
    monkeypatch.setattr(clock, "_write_min", lambda name, minimum: writes.append((name, minimum)))
    assert clock.restore()["ok"] and writes == [("policy0", 972000)]
    assert clock.restore()["ok"] and len(writes) == 1


def test_failed_compensation_preserves_pending_intent_for_next_restore(host, monkeypatch):
    clock.snapshot()
    snapshot = json.loads((host[1] / "snapshot.json").read_text())
    journal = {"phase": "applying", "attempted": ["policy0"], "snapshot_sha256": clock._digest(snapshot)}
    (host[1] / "journal.json").write_text(json.dumps(journal))
    pending, writes = {"policy0": 2601000}, []
    def fail_first_then_replace(name, minimum):
        writes.append((name, minimum))
        if len(writes) == 1:
            raise OSError("first compensation denied")
        pending[name] = minimum
    monkeypatch.setattr(clock, "_write_min", fail_first_then_replace)
    assert not clock.restore()["ok"]
    assert json.loads((host[1] / "journal.json").read_text())["phase"] == "restore_failed"
    assert clock.restore()["ok"]
    assert writes == [("policy0", 972000), ("policy0", 972000)]
    assert pending == {"policy0": 972000}
    for name, minimum in pending.items():
        replace(host, name, "scaling_min_freq", minimum)
    assert clock.status()["ok"] and value(host, "policy0") == "972000"


def test_only_confirmed_restored_phase_can_skip_original_minimum_write(host, monkeypatch):
    clock.snapshot()
    clock.apply()
    replace(host, "policy0", "scaling_min_freq", 972000)
    replace(host, "policy2", "scaling_min_freq", 800000)
    writes = []
    monkeypatch.setattr(clock, "_write_min", lambda name, minimum: writes.append((name, minimum)))
    assert clock.restore()["ok"]
    assert sorted(writes) == [("policy0", 972000), ("policy2", 800000)]
    assert clock.restore()["ok"] and len(writes) == 2

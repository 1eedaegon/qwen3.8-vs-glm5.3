"""Single-use CPU minimum-frequency transaction for an explicitly bound container.

Host /sys/devices/system/cpu/cpufreq must be bound at fixed /cpufreq; a fresh,
writable state directory must be bound at /state. Only scaling_min_freq is
written. No GPU, idle, governor, maximum, ownership, or permission changes.
Design and primary sources: runs/round3-20261107/cpu-clock-plan.md.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import time
import uuid


CPU_ROOT = Path("/cpufreq")
HOST_CPU_ROOT = "/sys/devices/system/cpu/cpufreq"
STATE_ROOT = Path("/state")
BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")
POLICY = re.compile(r"policy(?:0|[1-9][0-9]*)\Z")
FIELDS = {"min_khz": "scaling_min_freq", "max_khz": "scaling_max_freq",
          "governor": "scaling_governor", "driver": "scaling_driver", "related_cpus": "related_cpus"}
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
READBACK_TIMEOUT_S = 1.0
READBACK_POLL_S = 0.05


class ClockError(RuntimeError):
    pass


@contextlib.contextmanager
def _directory(path):
    descriptor = os.open(path, DIRECTORY_FLAGS)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def _locked():
    with _directory(STATE_ROOT) as directory:
        descriptor = os.open(".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
        finally:
            os.close(descriptor)


def _read_file(directory, name):
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ClockError(f"not a regular attribute: {name}")
        data = stream.read(1048577)
        if len(data) > 1048576:
            raise ClockError(f"file too large: {name}")
        return data.strip()


def _policy_names():
    with _directory(CPU_ROOT) as directory:
        names = tuple(name for name in os.listdir(directory) if POLICY.fullmatch(name))
    if not names:
        raise ClockError("no policyN directories at fixed /cpufreq root")
    return tuple(sorted(names, key=lambda name: int(name[6:])))


@contextlib.contextmanager
def _policy_directory(name):
    if not isinstance(name, str) or not POLICY.fullmatch(name):
        raise ClockError("invalid policy name")
    with _directory(CPU_ROOT) as root:
        descriptor = os.open(name, DIRECTORY_FLAGS, dir_fd=root)
        try:
            yield descriptor
        finally:
            os.close(descriptor)


def _validate_record(record):
    if not isinstance(record, dict) or set(record) != set(FIELDS):
        raise ClockError("invalid policy record fields")
    low, high = record["min_khz"], record["max_khz"]
    if type(low) is not int or type(high) is not int or not 0 <= low <= high or high <= 0:
        raise ClockError("invalid min/max frequency")
    for key in ("governor", "driver"):
        if not isinstance(record[key], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", record[key]):
            raise ClockError(f"invalid {key}")
    if not isinstance(record["related_cpus"], str) or not re.fullmatch(r"[0-9]+(?: [0-9]+)*", record["related_cpus"]):
        raise ClockError("invalid related_cpus")
    return record


def _read_policy(name):
    with _policy_directory(name) as directory:
        values = {key: _read_file(directory, filename) for key, filename in FIELDS.items()}
    return _validate_record({**values, "min_khz": int(values["min_khz"]), "max_khz": int(values["max_khz"])})


def _write_min(name, minimum):
    if type(minimum) is not int or minimum < 0:
        raise ClockError("minimum must be a nonnegative integer")
    with _policy_directory(name) as directory:
        descriptor = os.open("scaling_min_freq", os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW, dir_fd=directory)
        with os.fdopen(descriptor, "w", encoding="ascii") as stream:
            stream.write(f"{minimum}\n")


def _wait_min(name, before, minimum):
    """Read only: tolerate the previous minimum briefly, never external changes."""
    deadline = time.monotonic() + READBACK_TIMEOUT_S
    while True:
        current = _read_policy(name)
        changed = [key for key in FIELDS if key != "min_khz" and current[key] != before[key]]
        if changed or current["min_khz"] not in (before["min_khz"], minimum):
            raise ClockError(f"{name}: readback external policy change: {current}")
        if current["min_khz"] == minimum:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ClockError(f"{name}: readback timed out expecting minimum {minimum}, got {current['min_khz']}")
        time.sleep(min(READBACK_POLL_S, remaining))


def _canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def _digest(data):
    return hashlib.sha256(_canonical(data)).hexdigest()


def _persist(name, data, *, exclusive=False):
    if name not in ("snapshot.json", "apply-once.json", "journal.json"):
        raise ClockError("invalid state filename")
    temporary = name if exclusive else f".journal-{uuid.uuid4().hex}.tmp"
    with _directory(STATE_ROOT) as directory:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(_canonical(data) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            if not exclusive:
                os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
            os.fsync(directory)
        finally:
            if not exclusive:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(temporary, dir_fd=directory)


def _unique_object(pairs):
    if len({key for key, _ in pairs}) != len(pairs):
        raise ClockError("duplicate state key")
    return dict(pairs)


def _load(name):
    with _directory(STATE_ROOT) as directory:
        data = json.loads(_read_file(directory, name), object_pairs_hook=_unique_object)
    _canonical(data)  # Reject nonfinite JSON.
    return data


def _load_snapshot():
    data = _load("snapshot.json")
    if (not isinstance(data, dict) or data.get("schema") != 1
            or data.get("host_root") != HOST_CPU_ROOT or data.get("container_root") != str(CPU_ROOT)):
        raise ClockError("invalid snapshot identity")
    if data.get("boot_id") != BOOT_ID_PATH.read_text().strip():
        raise ClockError("snapshot belongs to a different boot")
    policies = data.get("policies")
    if not isinstance(policies, dict) or not policies:
        raise ClockError("missing policy snapshot")
    for name, record in policies.items():
        if not POLICY.fullmatch(name):
            raise ClockError("invalid snapshot policy name")
        _validate_record(record)
    return data


def _validate_marker(snapshot):
    try:
        marker = _load("apply-once.json")
    except FileNotFoundError:
        return  # A surviving valid journal still permits recovery after marker loss.
    if not isinstance(marker, dict) or marker.get("snapshot_sha256") != _digest(snapshot):
        raise ClockError("apply-once marker does not match snapshot")


def _journal(snapshot):
    try:
        data = _load("journal.json")
    except FileNotFoundError:
        try:
            _load("apply-once.json")
        except FileNotFoundError:
            return {"phase": "snapshot", "attempted": [], "snapshot_sha256": _digest(snapshot)}
        raise ClockError("journal missing after application was claimed")
    attempted = data.get("attempted") if isinstance(data, dict) else None
    phases = {"snapshot", "applying", "applied", "apply_failed", "restored", "restore_failed"}
    if (not isinstance(data, dict) or not isinstance(data.get("phase"), str) or data["phase"] not in phases
            or data.get("snapshot_sha256") != _digest(snapshot) or not isinstance(attempted, list)
            or any(not isinstance(name, str) or name not in snapshot["policies"] for name in attempted)
            or len(set(attempted)) != len(attempted)):
        raise ClockError("invalid journal or changed snapshot")
    if ((data["phase"] == "applied" and set(attempted) != set(snapshot["policies"]))
            or (data["phase"] == "snapshot" and attempted)):
        raise ClockError("journal phase and attempted policies are inconsistent")
    _validate_marker(snapshot)
    return data


def _ensure_unused():
    with _directory(STATE_ROOT) as directory:
        for name in ("apply-once.json", "journal.json"):
            try:
                os.stat(name, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                continue
            raise ClockError(f"existing {name}; preserve recovery evidence and use restore")


def _readback(snapshot, *, applied=False):
    policies, issues = {}, []
    try:
        if set(_policy_names()) != set(snapshot["policies"]):
            issues = issues + ["policy set changed"]
    except (OSError, ValueError, ClockError) as exc:
        issues = issues + [f"policy discovery: {exc}"]
    for name, original in snapshot["policies"].items():
        try:
            current = _read_policy(name)
            policies = {**policies, name: current}
            expected = {**original, "min_khz": original["max_khz"]} if applied else original
            issues = issues + [f"{name}: {key} readback expected {expected[key]}, got {current[key]}"
                               for key in FIELDS if current[key] != expected[key]]
        except (OSError, ValueError, ClockError) as exc:
            issues = issues + [f"{name}: readback error: {exc}"]
    return {"policies": policies, "issues": issues}


def snapshot():
    with _locked():
        _ensure_unused()
        data = {"schema": 1, "host_root": HOST_CPU_ROOT, "container_root": str(CPU_ROOT),
                "boot_id": BOOT_ID_PATH.read_text().strip(), "created_at": time.time(),
                "policies": {name: _read_policy(name) for name in _policy_names()}}
        _persist("snapshot.json", data, exclusive=True)
        return {"ok": True, "phase": "snapshot", **data}


def _restore_policy(name, original, *, cancel_pending=False):
    current = _read_policy(name)
    if any(current[key] != original[key] for key in ("driver", "related_cpus")):
        raise ClockError("policy ownership changed")
    if current["min_khz"] == original["min_khz"] and not cancel_pending:
        return
    if current["min_khz"] not in (original["min_khz"], original["max_khz"]):
        raise ClockError("external minimum change; refusing to overwrite")
    if original["min_khz"] > current["max_khz"]:
        raise ClockError("original minimum exceeds current maximum")
    _write_min(name, original["min_khz"])
    _wait_min(name, current, original["min_khz"])


def _restore(snapshot, journal):
    failures = []
    # An unfinished apply may still have an accepted, not-yet-visible target.
    # One compensating original-minimum write replaces that intent; no retry loop.
    cancel_pending = journal["phase"] != "restored"
    for name in journal["attempted"]:
        try:
            _restore_policy(name, snapshot["policies"][name], cancel_pending=cancel_pending)
        except (OSError, ValueError, ClockError) as exc:
            failures = failures + [f"{name}: restore error: {exc}"]
    verification = _readback(snapshot)
    issues = failures + verification["issues"]
    return {"ok": not issues, "phase": "restore_failed" if issues else "restored",
            "policies": verification["policies"], "issues": issues}


def _apply_policy(snapshot, name):
    original = snapshot["policies"][name]
    _write_min(name, original["max_khz"])
    _wait_min(name, original, original["max_khz"])


def _apply(snapshot, journal):
    try:
        before = _readback(snapshot)
        if before["issues"]:
            raise ClockError("baseline changed: " + "; ".join(before["issues"]))
        for name in snapshot["policies"]:
            if _read_policy(name) != snapshot["policies"][name]:
                raise ClockError(f"{name}: baseline changed before write")
            # Keep recovery intent in memory before the persistence or write can fail.
            journal = {**journal, "attempted": journal["attempted"] + [name]}
            _persist("journal.json", journal)
            _apply_policy(snapshot, name)
        verification = _readback(snapshot, applied=True)
        if verification["issues"]:
            raise ClockError("final apply readback: " + "; ".join(verification["issues"]))
        result = {"ok": True, "phase": "applied", **verification}
        _persist("journal.json", {**journal, **result})
        return result
    except BaseException as exc:
        recovery = _restore(snapshot, journal)
        evidence = {**journal, "phase": "apply_failed", "error": f"{type(exc).__name__}: {exc}", "recovery": recovery}
        try:
            _persist("journal.json", evidence)
        except OSError as save_error:
            exc.add_note(f"recovery evidence could not be saved: {save_error}; recovery={recovery}")
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise ClockError(f"apply failed: {exc}; recovery={recovery}") from exc


def apply():
    with _locked():
        _ensure_unused()
        data = _load_snapshot()
        digest = _digest(data)
        _persist("apply-once.json", {"snapshot_sha256": digest}, exclusive=True)
        journal = {"phase": "applying", "attempted": [], "snapshot_sha256": digest}
        _persist("journal.json", journal, exclusive=True)
        return _apply(data, journal)


def restore():
    with _locked():
        data = _load_snapshot()
        journal = _journal(data)
        result = _restore(data, journal)
        _persist("journal.json", {**journal, **result})
        return result


def status():
    with _locked():
        data = _load_snapshot()
        journal = _journal(data)
        result = _readback(data, applied=journal["phase"] == "applied")
        return {"ok": not result["issues"], "phase": journal["phase"], **result}


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "apply", "restore", "status"))
    args = parser.parse_args(argv)
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        result = {"snapshot": snapshot, "apply": apply, "restore": restore, "status": status}[args.action]()
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0 if result["ok"] else 1
    except KeyboardInterrupt:
        print(json.dumps({"ok": False, "error": "interrupted; inspect persisted recovery journal"}))
        return 130
    except (OSError, ValueError, ClockError) as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())

import hashlib

import pytest

from thorbench import inkling_patches as p


def test_thor_fallback_is_only_used_for_missing_thor_bandwidth():
    namespace = {}
    exec('class Device:\n' + p.AFTER, namespace)
    cls = namespace['Device']
    for bandwidth, sm, name, expected in [(0, 110, 'NVIDIA Thor', 273.0),
            (270.0, 110, 'NVIDIA Thor', 270.0), (0, 121, 'NVIDIA GB10', 0),
            (0, 110, 'other', 0)]:
        device = cls()
        device._get_value = lambda: type('Info', (), {'memory_bandwidth_gbps': bandwidth})()
        device.sm_version, device.name = sm, name
        assert device.memory_bandwidth_gbps == expected


def test_patch_hash_guard_and_idempotency(tmp_path, monkeypatch):
    source = 'class Device:\n' + p.BEFORE
    monkeypatch.setattr(p, 'BEFORE_SHA', hashlib.sha256(source.encode()).hexdigest())
    target = tmp_path/'device.py'
    target.write_text(source)
    first = p.patch_file(target)
    assert p.AFTER in target.read_text()
    assert p.patch_file(target) == first
    target.write_text(source+'# unexpected upstream change\n')
    with pytest.raises(ValueError, match='SHA256'):
        p.patch_file(target)


def test_install_resolves_package_without_host_specific_path(tmp_path, monkeypatch):
    root = tmp_path/'humming';root.mkdir()
    (root/'device.py').write_text('class Device:\n'+p.BEFORE)
    monkeypatch.setattr(p, 'BEFORE_SHA', hashlib.sha256((root/'device.py').read_bytes()).hexdigest())
    monkeypatch.setattr(p.importlib.util, 'find_spec', lambda _: type('Spec', (), {'origin':str(root/'__init__.py')})())
    assert p.install()['patch'] == 'thor-humming-bandwidth-fallback'


def test_install_rejects_missing_package(monkeypatch):
    monkeypatch.setattr(p.importlib.util, 'find_spec', lambda _: None)
    with pytest.raises(RuntimeError, match='humming'):
        p.install()

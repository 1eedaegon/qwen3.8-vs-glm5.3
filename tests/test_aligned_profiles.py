import pytest

from thorbench import aligned_profiles as profiles


def test_same_checkpoint_and_explicit_text_only_across_engines(monkeypatch):
    monkeypatch.setattr(profiles, 'command', lambda args: 'sha256:fixed\n')
    monkeypatch.setattr(profiles, 'overlay_mounts', lambda: {})
    plans = [profiles.plan(name, name+'-r1') for name in profiles.VARIANTS]
    assert len({p['model'] for p in plans}) == len({p['model_revision'] for p in plans}) == 1
    for plan in plans:
        assert plan['vision'] is False
        assert plan['argv'][plan['argv'].index(plan['model_flag'])+1] == plan['model']
        if plan['variant'] != 'sglang-off':
            assert '--language-model-only' in plan['argv']
    off, mtp3, mtp4 = plans[1:]
    assert '--speculative-config' not in off['argv']
    assert '"num_speculative_tokens": 3' in mtp3['argv'][-1]
    assert '"num_speculative_tokens": 4' in mtp4['argv'][-1]


def test_unvalidated_capacity_is_rejected():
    with pytest.raises(ValueError, match='capacity'):
        profiles.plan('sglang-off', 'sglang-r1', context=262144)


def test_overlay_mapping_refuses_ambiguous_duplicate_targets(tmp_path, monkeypatch):
    first = tmp_path/'loader-overlay/vllm'
    second = tmp_path/'overlays/extension/vllm'
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    (first/'module.py').write_text('# first')
    monkeypatch.setattr(profiles, 'PREP', tmp_path)
    assert profiles.overlay_mounts() == {'/usr/local/lib/python3.12/dist-packages/vllm/module.py': str(first/'module.py')}
    (second/'module.py').write_text('# second')
    with pytest.raises(ValueError, match='duplicate'):
        profiles.overlay_mounts()


@pytest.mark.parametrize('variant,identifier,slots', [('r8b-off','bad/name',4), ('unknown','valid',4), ('r8b-off','valid',2)])
def test_invalid_launch_parameters_fail_before_docker(variant, identifier, slots):
    with pytest.raises(ValueError):
        profiles.plan(variant, identifier, slots)

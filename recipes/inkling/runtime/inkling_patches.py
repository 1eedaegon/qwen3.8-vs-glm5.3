"""Hash-guarded, container-local workaround for Thor's zero bandwidth report."""
import hashlib
import importlib.util
from pathlib import Path

BEFORE_SHA = '76157b39ef2cdfa12eb3146023d8a7753d7a68d3a5eb8ac14f6f46db3a7aabb1'
BEFORE = '''    @property
    def memory_bandwidth_gbps(self) -> float:
        return self._get_value().memory_bandwidth_gbps
'''
AFTER = '''    @property
    def memory_bandwidth_gbps(self) -> float:
        bandwidth = self._get_value().memory_bandwidth_gbps
        if bandwidth <= 0 and self.sm_version == 110 and "Thor" in self.name:
            # NVIDIA Thor LPDDR5X specification, not measured throughput.
            # Only Humming's tuning heuristic uses this fallback.
            return 273.0
        return bandwidth
'''


def patch_file(path):
    path = Path(path)
    source = path.read_text()
    original = source.replace(AFTER, BEFORE) if source.count(AFTER) == 1 else source
    if hashlib.sha256(original.encode()).hexdigest() != BEFORE_SHA:
        raise ValueError('unexpected Humming device.py SHA256; refusing patch')
    if original.count(BEFORE) != 1:
        raise ValueError('expected one Humming bandwidth property')
    patched = original.replace(BEFORE, AFTER)
    if patched != source:
        path.write_text(patched)
    return hashlib.sha256(patched.encode()).hexdigest()


def install():
    spec = importlib.util.find_spec('humming')
    if spec is None or not spec.origin:
        raise RuntimeError('humming package not found')
    digest = patch_file(Path(spec.origin).parent/'device.py')
    return {'patch': 'thor-humming-bandwidth-fallback', 'source_sha256': BEFORE_SHA,
            'patched_sha256': digest, 'fallback_gbps': 273.0,
            'scope': 'only zero/negative reports on SM110 devices named Thor'}

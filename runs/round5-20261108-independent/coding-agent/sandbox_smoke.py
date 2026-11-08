"""Root-executed real CPU Docker checks. No model endpoint is contacted.

Run only after the GPU benchmark has released. Requires a trusted local pinned
image with stdlib Python3. No image pull, permission escalation or host code exec.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import signal
import time

from coding_agent import fixtures, safety, sandbox
from coding_agent.evaluator import save

ROOT = Path(__file__).resolve().parent
VALIDATION_SHA256 = "5df5610817fe59513fdbdca4e6aacf661a418c56d91e675795aebeb184497ff3"
SOLUTIONS = {
    "stats-bugfix": {"stats.py": """def summarize(values):
    values = list(values)
    if not values:
        return dict(count=0, mean=None, min=None, max=None)
    return dict(count=len(values), mean=sum(values)/len(values), min=min(values), max=max(values))
"""},
    "korean-slug-feature": {"text_utils.py": """import re
import unicodedata

def slugify(text, max_length=48):
    if type(max_length) is not int or max_length <= 0:
        raise ValueError('max_length must be a positive integer')
    text = unicodedata.normalize('NFKC', text).lower()
    chars = [('-' if ch.isspace() or ch == '_' else ch) for ch in text]
    kept = ''.join(ch for ch in chars if ch.isalnum() or ch == '-')
    return re.sub('-+', '-', kept).strip('-')[:max_length].rstrip('-')
"""},
    "cart-multifile": {
        "pricing.py": """def line_total(unit_cents, quantity):
    if any(type(value) is not int or value < 0 for value in (unit_cents, quantity)):
        raise ValueError('nonnegative integer cents and quantity required')
    return unit_cents * quantity
""",
        "cart.py": """from pricing import line_total

def checkout(items, discount_percent=0):
    if type(discount_percent) is not int or not 0 <= discount_percent <= 100:
        raise ValueError('discount must be an integer in 0..100')
    subtotal = sum(line_total(row['unit_cents'], row['quantity']) for row in items)
    discount = subtotal * discount_percent // 100
    net = subtotal - discount
    shipping = 500 if 0 < net < 5000 else 0
    return dict(subtotal=subtotal, discount=discount, shipping=shipping, total=net+shipping)
"""},
}
ISOLATION_TESTS = """import glob, json, os, pathlib, platform, sys, unittest
metadata = {'python': sys.version, 'implementation': platform.python_implementation(),
            'machine': platform.machine(), 'uid': os.getuid(), 'gid': os.getgid(),
            'nvidia_visible_devices': os.environ.get('NVIDIA_VISIBLE_DEVICES')}
print('SANDBOX_METADATA=' + json.dumps(metadata), flush=True)
def mount_options(where):
    lines = pathlib.Path('/proc/self/mountinfo').read_text().splitlines()
    return set(next(line.split()[5] for line in lines if line.split()[4] == where).split(','))
class Tests(unittest.TestCase):
    def test_python(self): self.assertGreaterEqual(sys.version_info[:2], (3, 11))
    def test_nonroot(self): self.assertEqual((os.getuid(),os.getgid()), (65534,65534))
    def test_no_gpu(self):
        self.assertEqual(glob.glob('/dev/nvidia*'), [])
        self.assertEqual(os.environ.get('NVIDIA_VISIBLE_DEVICES'), 'void')
    def test_no_docker_socket(self): self.assertFalse(pathlib.Path('/var/run/docker.sock').exists())
    def test_readonly(self):
        self.assertIn('ro', mount_options('/'))
        self.assertIn('ro', mount_options('/workspace'))
    def test_tmpfs_limits(self): self.assertTrue({'noexec','nosuid','nodev'} <= mount_options('/tmp'))
    def test_network_none(self): self.assertEqual(sorted(os.listdir('/sys/class/net')), ['lo'])
    def test_privileges(self):
        status = dict(line.split(':',1) for line in pathlib.Path('/proc/self/status').read_text().splitlines() if ':' in line)
        self.assertEqual(int(status['CapEff'].strip(),16), 0)
        self.assertEqual(status['NoNewPrivs'].strip(), '1')
"""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_sources():
    path = ROOT / "validation.json"
    if digest(path) != VALIDATION_SHA256:
        raise ValueError("frozen validation evidence changed")
    value = json.loads(path.read_text())
    modules = {Path(p).name: sha for p, sha in value["source_sha256"].items()
               if Path(p).parent.name == "coding_agent"}
    if set(modules) != {p.name for p in (ROOT / "coding_agent").glob("*.py")}:
        raise ValueError("frozen module set changed")
    if any(digest(ROOT / "coding_agent" / name) != sha for name, sha in modules.items()):
        raise ValueError("frozen package source hash mismatch")
    if fixtures.digest() != value["fixture_sha256"]:
        raise ValueError("frozen fixture hash mismatch")
    return {"module_sha256": modules, "fixture_sha256": value["fixture_sha256"]}


async def inspect_image(image, out):
    template = ('{"Id":{{json .Id}},"RepoDigests":{{json (index . "RepoDigests")}},'
                '"Architecture":{{json .Architecture}},"Os":{{json .Os}},'
                '"Volumes":{{json (index .Config "Volumes")}},"User":{{json (index .Config "User")}},'
                '"Entrypoint":{{json (index .Config "Entrypoint")}}}')
    argv = ["docker", "image", "inspect", "--format", template, image]
    result = await sandbox.process(argv, timeout=20)
    save(out / "image-inspect.json", {"argv": argv, **result})
    if result["returncode"] or result.get("timed_out") or result.get("output_truncated"):
        raise RuntimeError("sandbox image inspection did not complete")
    info = json.loads(result["stdout"])
    sandbox.validate_image(info["Id"])
    if image != info["Id"] and image not in (info.get("RepoDigests") or []):
        raise ValueError("image ID/digest does not match requested pin")
    if info.get("Os") != "linux" or info.get("Architecture") != "arm64":
        raise ValueError("this Thor smoke requires a Linux arm64 image")
    if info.get("Volumes"):
        raise ValueError("image declares writable volumes; task-only mount contract cannot be assumed")
    return info


def prepare_checks(out):
    tasks = out / "tasks"; tasks.mkdir(mode=0o700)
    isolation = safety.Workspace(tasks / "isolation", fixtures.TASKS[0])
    checks = [{"id": "isolation", "workspace": isolation, "tests": ISOLATION_TESTS,
               "expected_count": 8, "expected_pass": True}]
    for task in fixtures.TASKS:
        directory = tasks / task["id"]; directory.mkdir(mode=0o700)
        workspace = safety.Workspace(directory / "initial", task)
        checks = checks + [{"id": task["id"] + "-initial-public", "workspace": workspace,
                  "tests": task["public_tests"], "expected_count": task["public_count"], "expected_pass": False}]
    for task in fixtures.TASKS:
        workspace = safety.Workspace(tasks / task["id"] / "correct", task)
        for name, content in SOLUTIONS[task["id"]].items():
            workspace.write(name, content)
        checks = checks + [{"id": task["id"] + "-correct-" + kind, "workspace": workspace,
                  "tests": task[kind + "_tests"], "expected_count": task[kind + "_count"], "expected_pass": True}
                  for kind in ("public", "hidden")]
    return checks


async def run_checks(checks, image, out, records):
    engine = sandbox.DockerSandbox(image)
    for number, check in enumerate(checks, 1):
        workspace = check["workspace"]
        before = workspace.hashes()
        try:
            result = await engine.run(workspace.root, check["tests"], check["expected_count"])
        except BaseException as exc:
            save(out / f"check-{number:02}-error.json", {"id": check["id"],
                 "error": f"{type(exc).__name__}: {exc}", "sandbox_evidence": getattr(exc, "evidence", None)})
            raise
        row = {"id": check["id"], "expected_pass": check["expected_pass"], "expected_count": check["expected_count"],
               "source_before": before, "source_after": workspace.hashes(), "result": result}
        save(out / f"check-{number:02}.json", row)
        if (not result["execution_complete"] or result["passed"] is not check["expected_pass"]
                or result.get("tests_run") != check["expected_count"] or result.get("load_error")):
            raise RuntimeError("unexpected test outcome for " + check["id"])
        if row["source_after"] != before:
            raise RuntimeError("read-only source changed in " + check["id"])
        records = records + [row]
        save(out / "progress.json", {"checks": records, "completed_checks": len(records), "ok": False})
    return records


def load_records(out):
    path = out / "progress.json"
    return json.loads(path.read_text())["checks"] if path.exists() else []


def metadata(records):
    if not records:
        return None
    lines = records[0]["result"]["stdout"].splitlines()
    values = [json.loads(line.removeprefix("SANDBOX_METADATA=")) for line in lines if line.startswith("SANDBOX_METADATA=")]
    if len(values) != 1:
        raise ValueError("sandbox Python/runtime metadata is missing or ambiguous")
    return values[0]


async def run(image, out):
    sandbox.validate_image(image)
    sources = verify_sources()
    out = Path(out).absolute(); out.mkdir(mode=0o700, parents=False, exist_ok=False)
    started, error, info, records = time.perf_counter(), None, None, []
    source_unchanged = None
    try:
        info = await inspect_image(image, out)
        checks = prepare_checks(out)
        records = await run_checks(checks, info["Id"], out, records)
        runtime_metadata = metadata(records)
        if verify_sources() != sources:
            raise RuntimeError("frozen source changed during smoke")
        source_unchanged = True
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        records, runtime_metadata = load_records(out), None
        if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
            raise
    finally:
        result = {"ok": error is None and len(records) == 10, "error": error, "requested_image": image,
                  "image_inspect": info, "sandbox_metadata": runtime_metadata, "checks": records,
                  "completed_checks": len(records), "expected_checks": 10,
                  "source_unchanged": source_unchanged, "frozen_source": sources,
                  "helper_sha256": digest(__file__), "elapsed_s": time.perf_counter() - started,
                  "scope": "real CPU Docker sandbox controls only; no model API or GPU work"}
        save(out / "completion.json", result)
    return result


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="already-local immutable image ID or digest")
    parser.add_argument("--out", type=Path, required=True, help="fresh output directory, existing parent")
    args = parser.parse_args(argv)
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        return 0 if asyncio.run(run(args.image, args.out))["ok"] else 1
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())

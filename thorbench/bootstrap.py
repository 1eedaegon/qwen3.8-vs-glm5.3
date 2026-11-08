"""Driver gates and pinned CUDA container preparation; never repairs the host."""
import asyncio
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .assets import download_candidate, tiny_metadata
from .client import measure_workload
from .containers import clean_environment
from .config import GIB
from .runner import write_json
from .runtime import Server, available_memory, capture, ensure_released


def host_gate():
    if platform.machine() != "aarch64":
        raise RuntimeError("automatic runtime is built for aarch64 Jetson Thor only")
    gpu = capture(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"])
    if gpu.get("returncode") != 0 or "Thor" not in gpu.get("output", ""):
        raise RuntimeError(f"Thor driver not healthy: {gpu}")
    fields = gpu["output"].strip().splitlines()[0].split(",")
    if fields[-1].strip() != "11.0" or int(fields[1].strip().split(".")[0]) < 580:
        raise RuntimeError("expected Thor SM11.0 and driver >=580 for pinned CUDA13.0")
    info = capture(["docker", "info", "--format", '{{json .Runtimes}}'])
    if info.get("returncode") != 0 or "nvidia" not in json.loads(info["output"]):
        raise RuntimeError("Docker NVIDIA runtime unavailable; no host driver/daemon changes attempted")
    return {"gpu": gpu, "docker_runtimes": json.loads(info["output"])}


def logged_command(command, log, timeout=3600):
    with Path(log).open("w") as output:
        proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                env=clean_environment(os.environ), start_new_session=True)
        deadline = time.monotonic() + timeout
        try:
            while proc.poll() is None:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"command timed out; see {log}")
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    print(f"Still running; log: {log}", flush=True)
            if proc.returncode:
                raise RuntimeError(f"command exited {proc.returncode}; see {log}")
        finally:
            if proc.poll() is None:
                from .runtime import stop_group
                stop_group(proc, 5)


def image_id(tag):
    result = capture(["docker", "image", "inspect", tag, "--format", "{{.Id}}"])
    return result["output"].strip() if result.get("returncode") == 0 else None


def build_image(target, out, folder="runtime"):
    source = Path(__file__).resolve().parents[1] / folder
    fingerprint = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(source.iterdir()) if p.is_file())).hexdigest()
    tag = f"thorbench-{target}:{fingerprint[:12]}"
    existing = image_id(tag)
    if existing:
        return existing
    root = capture(["docker", "info", "--format", "{{.DockerRootDir}}"])
    disk_root = Path(root.get("output", "/").strip())
    while not os.access(disk_root, os.R_OK) and disk_root != disk_root.parent:
        disk_root = disk_root.parent
    if shutil.disk_usage(disk_root).free < 30 * GIB:
        raise RuntimeError("Docker filesystem needs at least 30 GiB free for the CUDA build")
    logged_command(["docker", "build", "--target", target, "-t", tag, str(source)],
                   out / f"build-{target}.log", timeout=7200)
    result = image_id(tag)
    if not result:
        raise RuntimeError("built container has no inspectable image ID")
    return result


def launcher(image, store):
    return [sys.executable, "-m", "thorbench.containers", "--image", image, "--store", str(store)]


def verify_gpu(store, out):
    """Host driver gate plus a real CUDA kernel/allocation/copy in the pinned image."""
    write_json(out / "driver-check.json", host_gate())
    probe = build_image("probe", out)
    logged_command(launcher(probe, store), out / "cuda-probe.log", timeout=120)
    text = (out / "cuda-probe.log").read_text()
    if "PASS GPU=" not in text or "answer=42" not in text:
        raise RuntimeError("CUDA kernel/allocation/copy probe did not pass")
    return probe


def build_server(store, out):
    server = build_image("server", out)
    write_json(out / "runtime.json", {"server_image": server})
    return launcher(server, store)


def tiny_gate(command, store, out, port):
    metadata_file = out / "tiny-model.json"
    item = json.loads(metadata_file.read_text()) if metadata_file.exists() else tiny_metadata()
    write_json(metadata_file, item)
    model = download_candidate(item, store)
    command = command + ["--model", model, "--alias", "smoke", "--host", "127.0.0.1",
        "--port", str(port), "--gpu-layers", "999", "--fit", "off", "--log-verbosity", "4", "--ctx-size", "1024",
        "--parallel", "1", "--flash-attn", "on", "--no-context-shift"]
    before = available_memory()
    with Server(command, {}, port, out / "tiny", startup_timeout=180, stop_timeout=45,
                min_available_bytes=4 * GIB) as server:
        result = asyncio.run(measure_workload(server.url,
            {"input_tokens": 64, "output_tokens": 32, "concurrency": 1},
            warmups=1, requests_per_slot=2, timeout=60, seed=7))
        log = (out / "tiny" / "server.log").read_text(errors="replace")
        if not re.search(r"offloaded [1-9]\d*/\d+ layers to GPU", log):
            raise RuntimeError("tiny-model test has no evidence of GPU layer offload")
        if not result["summary"]["valid"]:
            raise RuntimeError("tiny-model output/token validation failed")
    result = {**result, "release": ensure_released(before, 3 * GIB, 300)}
    write_json(out / "tiny-result.json", result)
    return result

"""Real-clock kernel timeline of the NemoClaw vLLM recipe (docs/ANALYSIS.md).

The exact benchmark launch (engines.command) is wrapped in Nsight Systems. Capture is
limited to one measured request with vLLM's CUDA profiler hooks (/start_profile ->
cudaProfilerStart), after two warm-up requests that trigger the Triton JIT compiles the
server logs report. nsys ends the server when the capture stops (stop-shutdown), then the
report is exported to CSV with the analysis image. Runs as one campaign step, between
servers, so it never overlaps a benchmark.
"""
import asyncio
import json
import subprocess
import time
from pathlib import Path

import httpx

from . import engines
from .runtime import GpuError, Server, available_memory, gpu_healthy, recover_memory

ANALYSIS_IMAGE = "thorbench-analysis:13ec8f6-nsys"
NSYS_IN_IMAGE = "/opt/nvidia/nsight-systems"
PORT = 18190
NSYS_ARGS = ["profile", "-t", "cuda,nvtx", "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
             "--capture-range-end=stop-shutdown", "--force-overwrite", "true"]
SHUTDOWN_TIMEOUT_S = 900
FRACTION = 0.85  # What the benchmark runs of these cases used (server logs: 0.85 / 0.847).
REQUIRED_GIB = 77 + 6  # Resident checkpoint + reserve, as the benchmark preflight.


def nsys_tree(store):
    """Copy Nsight Systems from the analysis image into the read-only model store mount."""
    target = Path(store) / "models" / "tools" / "nsight-systems"
    if not (target / "ok").exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        name = f"thorbench-nsys-copy-{int(time.time())}"
        subprocess.run(["docker", "create", "--name", name, ANALYSIS_IMAGE], check=True, capture_output=True)
        try:
            subprocess.run(["docker", "cp", f"{name}:{NSYS_IN_IMAGE}", str(target)], check=True)
        finally:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        (target / "ok").write_text("copied\n")
    binary = sorted(target.glob("*/bin/nsys"))
    if not binary:
        raise RuntimeError(f"nsys not found under {target}")
    return binary[0]


def wrap(argv, nsys, report):
    """engines.command argv (thorbench.containers ... --entrypoint vllm -- serve ...) ->
    the same container started as `nsys profile ... vllm serve ... --profiler-config cuda`."""
    at = argv.index("--entrypoint")
    split = argv.index("--")
    if argv[at + 1] != "vllm":
        raise ValueError("only vLLM launches can be wrapped")
    return (argv[:at] + ["--entrypoint", str(nsys)] + argv[at + 2:split + 1]
            + NSYS_ARGS + ["-o", report, "vllm"] + argv[split + 1:]
            + ["--profiler-config", json.dumps({"profiler": "cuda"})])


async def requests(url, model, path, seed):
    tok = engines.tokenizer(path)
    async with httpx.AsyncClient(base_url=url, timeout=1800, trust_env=False) as client:
        for warm in range(2):
            prompt = engines.token_prompt(tok, 512, f"warm-{seed}-{warm}")
            await engines.generate(client, model, prompt, 256, 1800, seed=seed)
        (await client.post("/start_profile")).raise_for_status()
        prompt = engines.token_prompt(tok, 512, f"profiled-{seed}")
        measured = await engines.generate(client, model, prompt, 256, 1800, seed=seed)
        try:  # --capture-range-end=stop-shutdown: nsys ends the server when capture stops,
            await client.post("/stop_profile")  # so this response usually never arrives.
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError, httpx.ReadTimeout):
            pass
    return measured


def export(out, label):
    """nsys-rep -> kernel and API trace CSVs (same layout as the llama.cpp traces)."""
    script = (f"cd /out && nsys stats -q --force-export=true --report cuda_gpu_trace --format csv -o {label}.k {label}.nsys-rep"
              f" && nsys stats -q --report cuda_api_trace --format csv -o {label}.a {label}.nsys-rep"
              f" && mv {label}.k_cuda_gpu_trace.csv {label}.kern.csv && mv {label}.a_cuda_api_trace.csv {label}.api.csv"
              f" && rm -f {label}.sqlite")
    subprocess.run(["docker", "run", "--rm", "--label", "thorbench.managed=true", "-v", f"{out}:/out",
                    "--entrypoint", "bash", ANALYSIS_IMAGE, "-c", script], check=True, timeout=3600)


def profile_case(ctx, case, path, label):
    """Reports and engine caches live under the store (root-owned files never land in the
    project tree, which nix reads); only the exported CSVs and records go to runs/analysis."""
    out = Path(ctx["out"]).resolve().parent / "analysis" / "vllm"
    cache = Path(ctx["store"]).resolve() / "engine-cache" / "vllm-nemoclaw-profile"
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    if (out / f"{label}.kern.csv").exists() and (out / f"{label}.json").exists():
        return json.loads((out / f"{label}.json").read_text())
    fraction, measured = FRACTION, None
    if not (cache / f"{label}.nsys-rep").exists():  # A finished report is reused, not re-profiled.
        recover_memory()
        if not gpu_healthy():
            raise GpuError("GPU unhealthy before vLLM profiling")
        if available_memory() < REQUIRED_GIB * 2**30:
            raise RuntimeError(f"memory gate: {available_memory() / 2**30:.1f} GiB < {REQUIRED_GIB} GiB")
        spec = engines.ENGINES[case["engine"]]
        argv = engines.command(spec, case, path, PORT, 512 + 256 + 256, 1, fraction, ctx["store"], cache)
        command = wrap(argv, nsys_tree(ctx["store"]), f"/root/.cache/{label}")
        (out / f"{label}.launch.json").write_text(json.dumps({"argv": command, "fraction": fraction}, indent=1))
        with Server(command, {}, PORT, out / label, startup_timeout=1800, stop_timeout=60,
                    min_available_bytes=4 * 2**30) as server:
            measured = asyncio.run(requests(server.url, case["model"], path, 0))
            deadline = time.monotonic() + SHUTDOWN_TIMEOUT_S
            while server.proc.poll() is None and time.monotonic() < deadline:
                time.sleep(2)  # nsys finalizes the report, then stops the server itself.
        recover_memory()
        if not gpu_healthy():
            raise GpuError("GPU unhealthy after vLLM profiling")
        if not (cache / f"{label}.nsys-rep").exists():
            raise RuntimeError(f"nsys report missing: {cache / label}.nsys-rep")
    export(cache, label)
    for suffix in ("kern.csv", "api.csv"):
        (cache / f"{label}.{suffix}").replace(out / f"{label}.{suffix}")
    record = {"label": label, "case": case, "fraction": fraction, "report": str(cache / f"{label}.nsys-rep"),
              "profiled_request": {k: measured.get(k) for k in ("output_tokens", "elapsed_s", "ttft_s")}
              if measured else None}
    (out / f"{label}.json").write_text(json.dumps(record, indent=1))
    return record


PROFILED = (("recipe-mtp0", "fp8hybrid", 0), ("recipe", "fp8hybrid", 3), ("original-mtp3", "original", 3))


def nemoclaw_profiles(ctx, artifacts):
    results = {}
    for label, artifact, mtp in PROFILED:
        case = {"model": "qwen", "engine": "vllm-nemoclaw", "artifact": artifact, "kv": "auto", "mtp": mtp,
                "resident_gib": 77, "id": f"qwen-radixark-vllm-nemoclaw-{label}"}
        results[label] = profile_case(ctx, case, artifacts[artifact], f"nemoclaw-{label}")
    return results

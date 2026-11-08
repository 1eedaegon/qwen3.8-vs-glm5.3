"""Per-run performance factors, recovered from the files each attempt leaves behind.

Everything that was checked or decided for a run (runtime, image, container
settings, load mode, actual GPU placement, host policy, memory state, download
overlap, engine evidence) becomes a column, so it can be compared against speed.
Works retroactively for runs made before this module existed.
"""
import json
import re
from pathlib import Path

from .runtime import parse_meminfo, unaccounted_bytes

GIB = 2**30
LLAMA_FLAGS = {"--load-mode": "load_mode", "--lazy-mode": "lazy_mode", "--cache-type-k": "kv",
               "--flash-attn": "flash_attn", "--ubatch-size": "ubatch", "--threads": "threads",
               "--n-cpu-moe": "n_cpu_moe", "--moe-cache-mib": "moe_cache_mib",
               "--spec-draft-n-max": "draft_tokens", "--kv-cache-dtype": "kv",
               "--gpu-memory-utilization": "gpu_mem_util", "--mem-fraction-static": "gpu_mem_util"}
# Engine log evidence: (factor, pattern). First match wins; value is the group.
EVIDENCE = [("ple_disk", r"(PLE[^\n]*(?:disk|mmap|offload)[^\n]*)"),
            ("moe_backend", r"[Uu]sing ([A-Za-z0-9_]+) (?:MoE|moe) (?:backend|kernel)"),
            ("attention_backend", r"[Uu]sing ([A-Za-z0-9_]+) (?:attention )?backend"),
            ("cuda_arch_fallback", r"(no kernel image is available[^\n]*|PTX JIT[^\n]*)"),
            ("cuda_graphs", r"(Graph capturing finished[^\n]*|cuda graph[^\n]*captured[^\n]*)"),
            ("cudagraph_sizes", r"'cudagraph_capture_sizes': (\[[0-9, ]+\])"),
            ("spec_accept_rate", r"Avg Draft acceptance rate: ([0-9.]+%)")]


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def argv_factors(argv):
    factors = {"engine": "llama.cpp"}
    if "--image" in argv:
        factors["image"] = argv[argv.index("--image") + 1][:19]
    if "--engine" in argv or "serve" in argv or "sglang.launch_server" in " ".join(argv):
        factors["engine"] = "sglang" if "sglang" in " ".join(argv) else "vllm"
        factors["container"] = "ipc=host,shm=16g"
    else:
        factors["container"] = "ipc=private,shm=1g"
    for flag, name in LLAMA_FLAGS.items():
        if flag in argv:
            factors[name] = argv[argv.index(flag) + 1]
    factors["cpu_moe"] = "--cpu-moe" in argv
    factors["mtp"] = any(a in argv for a in ("--spec-type", "--speculative-config", "--speculative-algorithm"))
    return factors


def host_factors(snapshot):
    if not snapshot.get("meminfo"):
        return {}
    info = parse_meminfo(snapshot["meminfo"])
    power = snapshot.get("nvpmodel", {}).get("output", "")
    mode = re.search(r"NV Power Mode: (\S+)", power)
    return {"mem_free_gib_before": round(info.get("MemFree", 0) / GIB, 1),
            "mem_available_gib_before": round(info.get("MemAvailable", 0) / GIB, 1),
            "driver_held_gib_before": round(unaccounted_bytes(info) / GIB, 1),
            "gpu_power_control": snapshot.get("gpu_power_control", "unrecorded"),
            "min_free_kbytes": snapshot.get("min_free_kbytes", "unrecorded"),
            "nvpmodel": mode[1] if mode else None,
            "swap_gib": round(info.get("SwapTotal", 0) / GIB, 1),
            "l4t": (re.search(r"R(\d+) \(release\), REVISION: ([\d.]+)", snapshot.get("jetpack", "")) or [None, None])[0]}


def log_factors(text):
    gpu = re.search(r"offloaded (\d+)/(\d+) layers to GPU", text)
    factors = {"gpu_layers": f"{gpu[1]}/{gpu[2]}" if gpu else None,
               "fa_on_cpu": "Flash Attention is assigned to device CPU" in text}
    for name, pattern in EVIDENCE:
        match = re.search(pattern, text)
        factors[name] = match[1][:120] if match else None
    return factors


def run_policy(directory):
    """Run-level policy record (<out>/policy.json) for attempts whose snapshot predates
    per-attempt policy fields. attempt dir = <out>/<stage>/attempts/<id>."""
    for parent in list(Path(directory).parents)[:4]:
        policy = read_json(parent / "policy.json")
        if policy:
            return policy
    return {}


def attempt_factors(directory):
    directory = Path(directory)
    launch, result = read_json(directory / "launch.json"), read_json(directory / "result.json")
    factors = argv_factors(launch.get("argv", []))
    factors.update(host_factors(read_json(directory / "host-before.json")))
    if launch.get("engine_image"):
        factors["image"] = str(launch["engine_image"])[:19]
        factors["gpu_mem_util"] = launch.get("gpu_memory_fraction")
    probe = next((read_json(p / "engine.json") for p in list(directory.parents)[:3]
                  if (p / "engine.json").is_file()), {})
    if probe:
        factors.update({"engine_name": probe.get("engine"), "engine_tag": probe.get("tag"),
                        "engine_probe_ok": probe.get("ok"), "engine_torch": probe.get("torch"),
                        "engine_cuda": probe.get("cuda"), "engine_vllm": probe.get("vllm"),
                        "engine_sglang": probe.get("sglang"),
                        "engine_sm110_kernels": any("110" in a for a in probe.get("arch_list") or [])})
    policy = run_policy(directory)
    for key in ("gpu_power_control", "min_free_kbytes"):
        if factors.get(key) in (None, "unrecorded") and key in policy:
            factors[key] = f"{policy[key]} (run-level)"
    try:
        factors.update(log_factors((directory / "server.log").read_text(errors="replace")))
    except OSError:
        pass
    try:
        samples = [json.loads(line)["available_bytes"] for line in (directory / "memory.jsonl").open()]
        factors["min_available_gib"] = round(min(samples) / GIB, 1) if samples else None
    except (OSError, ValueError, KeyError):
        factors["min_available_gib"] = None
    release = result.get("release") or {}
    factors["driver_held_gib_after"] = (round(release["driver_held_bytes"] / GIB, 1)
                                        if release.get("driver_held_bytes") else None)
    factors["concurrent_download"] = bool(result.get("concurrent_download"))
    stage_config = next((read_json(p / "manifest.json").get("config", {}) for p in list(directory.parents)[:3]
                         if (p / "manifest.json").is_file()), {})
    case = result.get("case", {})
    for key in ("ple_dtype", "converter_patch", "gguf_mtp", "resident_gib", "artifact", "server_args"):  # Declared per case.
        if key in case:
            factors[key] = case[key]
    factors["http_keepalive"] = not (case.get("client_fresh") or
                                     stage_config.get("benchmark", {}).get("fresh_connections", False))
    factors["client_keepalive_s"] = case.get("client_keepalive_s", 5.0)
    factors["client_timeout_s"] = case.get("client_timeout_s", stage_config.get("limits", {}).get("request_timeout_s"))
    argv = launch.get("argv", [])
    factors["server_timeout_s"] = argv[argv.index("--timeout") + 1] if "--timeout" in argv else "3600 (default)"
    factors["sse_ping_s"] = argv[argv.index("--sse-ping-interval") + 1] if "--sse-ping-interval" in argv else "30 (default)"
    factors["threads_http"] = argv[argv.index("--threads-http") + 1] if "--threads-http" in argv else "auto"
    factors["startup_s"] = round(result["startup_s"], 1) if result.get("startup_s") else None
    for note in sorted(directory.glob("note-*.txt")):
        factors[note.stem] = note.read_text().strip()[:200]
    return factors

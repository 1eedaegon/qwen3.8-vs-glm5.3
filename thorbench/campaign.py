"""After the one-shot: phase B (Qwen NVFP4 + Q4_K_XL, GLM IQ2_XXS) and one regression pass.

Plan and numbers: docs/EXPERIMENTS.md. One GPU server at a time; the GGUF
conversion runs between servers. Disk is freed only by deleting artifacts this
harness downloaded under the store (all re-downloadable). Rerun to resume.
"""
import argparse
import contextlib
import json
import os
import shutil
import shlex
import signal
import statistics
import sys
from pathlib import Path

from .assets import (DISK_RESERVE, GIB, artifact_root, candidate, download_candidate, file_metadata,
                     safe_path)
from .bootstrap import build_image, build_server, logged_command, verify_gpu
from .matrix import MTP_DRAFT_TOKENS, VARIANTS, experiments
from .oneshot import make_config
from .report import load_records, report
from .runner import write_json
from .runner import run as run_cases
from .runtime import (GpuError, GpuKeepalive, MemoryPolicy, ReleaseError, capture, clear_orphans,
                      parse_meminfo, unaccounted_bytes, with_recovery)

# NVFP4 checkpoints converted to GGUF NVFP4 with the pinned llama.cpp converter.
# qwen: official NVIDIA checkpoint; 123.6 GiB on disk, but the FP8 PLE (50 GiB)
#   is read lazily, so ~67 GiB stays resident (experts 56 + BF16 10).
# glm: the full NVFP4 (190 GiB, no PLE) cannot fit one Thor. REAP50 keeps 128/256
#   experts (157B total, 12.5B active), 94.6 GiB, published as a Jetson Thor build.
NVFP4 = {
    "qwen": {"repo": "nvidia/Qwen3.8-Flash-Next-NVFP4", "quant": "nvfp4",
             "file": "Qwen3.8-Flash-Next-NVFP4.gguf", "prefix": "qwen-nvfp4",
             # NVIDIA stores the MTP layer's FP8 experts in model-fp8-mtp-ple.safetensors under
             # names the converter's expert merge does not find (KeyError layer 48): the
             # target GGUF excludes the MTP head; mtp3 uses the separate unsloth draft.
             "convert_args": ["--no-mtp"],
             "overrides": {"lazy": "on", "resident_gib": 70, "ple_dtype": "fp8_e4m3 (preserved)",
                           "converter_patch": "gguf-py F8_E4M3 passthrough",
                           "gguf_mtp": "excluded (--no-mtp); MTP via separate draft GGUF"},
             "skip": ("no-mmap",)},
    "glm": {"repo": "patrickbdevaney/GLM-5.3-Flash-REAP50-NVFP4-v2", "quant": "reap50-nvfp4",
            "file": "GLM-5.3-Flash-REAP50-NVFP4.gguf", "prefix": "glm-reap50-nvfp4",
            "overrides": {"converter_patch": "gguf-py F8_E4M3 passthrough"}, "skip": ()},
}
NVFP4_RESIDENT_GIB = NVFP4["qwen"]["overrides"]["resident_gib"]
CONVERT_MEMORY = "48g"  # cgroup cap so conversion can never starve the GPU driver


def option_cases(model, artifact, prefix, overrides=None, skip=()):
    base = {"model": model, "artifact": artifact, "kv": "f16", "load": "mmap", "lazy": "off",
            "flash": "on", "moe": "gpu", "ubatch": 512, "threads": os.cpu_count() or 8, "mtp": 0,
            **(overrides or {})}
    cases = [{**base, **changes, "id": f"{prefix}-{name}"} for name, changes in VARIANTS if name not in skip]
    return cases + [{**base, "mtp": MTP_DRAFT_TOKENS, "id": f"{prefix}-mtp{MTP_DRAFT_TOKENS}"}]


def nvfp4_cases(model="qwen"):
    """Full option set incl. MoE offload on the NVFP4 model. Qwen keeps its PLE on
    disk (--lazy-mode on) in every case; resident-everything (117 GiB) and no-mmap
    (lazy needs mmap) cannot fit and are left out. GLM REAP50 loads via DirectIO."""
    spec = NVFP4[model]
    return option_cases(model, spec["quant"], spec["prefix"], spec["overrides"], skip=spec["skip"])


def pair_cases(model, artifact):
    return [c for c in option_cases(model, artifact, f"{model}-{artifact}")
            if c["id"].endswith(("-baseline", f"-mtp{MTP_DRAFT_TOKENS}"))]


def owned(store, path):
    """Only paths under <store>/models may ever be deleted."""
    root = (Path(store) / "models").resolve()
    target = Path(path).resolve()
    return target != root and target.is_relative_to(root)


def delete_tree(store, path):
    if not owned(store, path):
        raise ValueError(f"refusing to delete outside the model store: {path}")
    if Path(path).exists():
        shutil.rmtree(path)
        print(f"Deleted {path}", flush=True)


@contextlib.contextmanager
def removed_after(store, path):
    """Delete an artifact after the block finishes or fails, but never when the run is
    stopped (Ctrl-C/SIGTERM): a resumed run must find what it already downloaded.
    (A stop during the NemoClaw block once deleted its 126 GiB checkpoint.)"""
    try:
        yield
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:
        delete_tree(store, path)
        raise
    delete_tree(store, path)


def ensure_disk(store, needed):
    free = shutil.disk_usage(store).free
    if free < needed + DISK_RESERVE:
        raise RuntimeError(f"disk: need {needed / GIB:.0f} GiB + {DISK_RESERVE / GIB:.0f} GiB reserve, "
                           f"free {free / GIB:.0f} GiB")


def fetch(ctx, item):
    ensure_disk(ctx["store"], item["bytes"])
    return download_candidate(item, ctx["store"])


def nvfp4_source(model, api=None):
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    info = api.model_info(NVFP4[model]["repo"], files_metadata=True)
    # Root checkpoint only: some repos carry extra variants in subfolders
    # (GLM REAP50 ships a second 96 GiB checkpoint under pass3-hope/).
    files = [file_metadata(s) for s in info.siblings
             if "/" not in s.rfilename and s.rfilename not in (".gitattributes", "README.md")
             and s.size and not s.rfilename.endswith((".gguf", ".png", ".jpg", ".md"))]
    return candidate(model, f"{NVFP4[model]['quant']}-src", info, files)


def fp4_local_source(api=None, *, revision=None, fetch_index=None):
    """Select the pinned index's shards, including the FP4-Local tensors/ layout."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    info = api.model_info(QWEN_FP4_LOCAL, files_metadata=True, revision=revision)
    siblings = {s.rfilename: s for s in info.siblings}
    index_name = "model.safetensors.index.json"
    if index_name not in siblings:
        raise ValueError(f"missing checkpoint index: {index_name}")
    if fetch_index is None:
        from huggingface_hub import hf_hub_download
        fetch_index = hf_hub_download
    index_path = fetch_index(repo_id=info.id, filename=index_name, revision=info.sha)
    index = json.loads(Path(index_path).read_text())
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if (not isinstance(weight_map, dict) or not weight_map
            or any(not isinstance(k, str) or not k for k in weight_map)):
        raise ValueError("checkpoint index requires a nonempty weight_map")
    for name in weight_map.values():
        if (not isinstance(name, str) or "\\" in name or ":" in name
                or any(part in ("", ".", "..") for part in name.split("/"))
                or not name.endswith(".safetensors")):
            raise ValueError(f"invalid checkpoint shard path: {name!r}")
    shards = set(weight_map.values())
    required = shards | {index_name, "config.json", "tokenizer.json"}
    missing = required - siblings.keys()
    if missing:
        raise ValueError(f"missing checkpoint files: {', '.join(sorted(missing))}")
    metadata_suffixes = (".json", ".jinja", ".txt", ".model", ".tiktoken", ".py")
    selected = required | {name for name in siblings
                           if "/" not in name and name.endswith(metadata_suffixes)}
    for name in selected:
        safe_path("/__thorbench_metadata__", name)
        if "\\" in name or ":" in name:
            raise ValueError(f"invalid checkpoint shard path: {name!r}")
    files = [file_metadata(siblings[name]) for name in sorted(selected)]
    return candidate("qwen", "fp4-local", info, files)


def convert_nvfp4(ctx, model):
    """Download an NVFP4 checkpoint, convert to GGUF, delete the safetensors."""
    source = ctx["nvfp4_sources"][model]
    spec = NVFP4[model]
    target_dir = safe_path(ctx["store"], f"models/{model}/{spec['quant']}/{source['revision']}")
    target = target_dir / spec["file"]
    marker = target_dir / "converted.json"
    if marker.exists() and target.is_file():
        return str(target)
    target_dir.mkdir(parents=True, exist_ok=True)
    fetch(ctx, source)
    image = build_image("convert", ctx["out"], folder="runtime-convert")
    name = f"thorbench-convert-{os.getpid()}"
    store = str(Path(ctx["store"]).resolve())
    # The NVFP4 repack is eager and was OOM-killed at the 48 GiB cap (exit 137) holding
    # repacked experts in RAM; --use-temp-file spills tensor data to disk instead. That
    # path has no quantizer branch for preserved F8_E4M3 (NotImplementedError on the
    # Qwen PLE table); runtime-convert/Dockerfile patches gguf-py to pass those FP8
    # bytes through, so the PLE stays FP8 as in the checkpoint. (--fp8-as-q8 was tried:
    # it dequantized the PLE to BF16 and broke the FP8 MTP experts with a KeyError.)
    spill = Path(store) / "models" / "convert-tmp"
    spill.mkdir(parents=True, exist_ok=True)
    ensure_disk(ctx["store"], 2 * source["bytes"])  # GGUF output + temp spill
    try:
        logged_command(["docker", "run", "--rm", "--name", name, "--label", "thorbench.convert=true",
                        "--memory", CONVERT_MEMORY, "--mount", f"type=bind,src={store},dst={store}",
                        "--env", f"TMPDIR={spill}", image, str(artifact_root(ctx["store"], source)),
                        "--outfile", str(target), "--outtype", "auto", "--use-temp-file",
                        *spec.get("convert_args", [])],
                       ctx["out"] / f"convert-{spec['quant']}.log", timeout=10 * 3600)
    finally:
        capture(["docker", "rm", "-f", name], timeout=60)
        delete_tree(ctx["store"], spill)
    if not target.is_file() or target.stat().st_size < 50 * GIB:
        raise RuntimeError(f"conversion produced no plausible GGUF: {target}")
    write_json(marker, {"source": source["repo"], "revision": source["revision"],
                        "bytes": target.stat().st_size,
                        "flags": ["--outtype", "auto", "--use-temp-file", *spec.get("convert_args", [])],
                        "converter_patch": "gguf-py F8_E4M3 passthrough (runtime-convert/Dockerfile)"})
    return str(target)  # Source kept for the vLLM/SGLang runs; phase_b deletes it.


def config_for(ctx, model, artifacts, repeats=None):
    config = make_config(model, artifacts, ctx["command"], next(iter(artifacts)), ctx["idle"], ctx["drop"])
    # New HTTP connection per request in all campaign stages (see runner.fresh_measure).
    config = {**config, "benchmark": {**config["benchmark"], "fresh_connections": True}}
    if repeats:
        config = {**config, "benchmark": {**config["benchmark"], "repeats": repeats}}
    return config


def stage(ctx, config, name, cases, suite="screen", select="*"):
    destination = ctx["out"] / name
    records = run_cases(config, destination, suite=suite, select=select, port=ctx["port"],
                        resume=(destination / "manifest.json").exists(), cases=cases)
    report(destination)
    ctx["stages"].append(str(destination))
    return records


def best_case(records, baseline_id):
    scores = {}
    for case_id in {r["case"]["id"] for r in records}:
        group = [r for r in records if r["case"]["id"] == case_id]
        if len(group) >= 3 and all(r["status"] == "ok" and r["summary"]["valid"] for r in group):
            scores[case_id] = statistics.median(r["summary"]["e2e_tps_median"] for r in group)
    if not scores:
        return []
    return list(dict.fromkeys(([baseline_id] if baseline_id in scores else []) + [max(scores, key=scores.get)]))


def path_of(ctx, model, quant):
    item = ctx["catalog"][(model, quant)]
    return str(safe_path(artifact_root(ctx["store"], item), item["files"][0]["path"]))


def isolated(ctx, label, step):
    """Run one step; record ordinary failures and continue. GPU/release errors and
    interrupts stop the campaign (never start a server on a broken GPU)."""
    try:
        return with_recovery(step, label)
    except (GpuError, ReleaseError, KeyboardInterrupt):
        raise
    except Exception as exc:  # Third failure: record and move on.
        ctx["errors"][label] = f"{type(exc).__name__}: {exc}"
        write_json(ctx["out"] / "errors.json", ctx["errors"])
        print(f"{label} failed, continuing: {exc}", flush=True)
        return None


QWEN_FP4_LOCAL = "nvidia/Qwen3.8-Flash-Next-FP4-Local"
# Resident memory per engine checkpoint (GiB). Upstream engines keep the Qwen PLE
# (50 GiB FP8) in memory -> 117 GiB, which the memory gate will refuse and record.
ENGINE_BLOCKS = {
    "qwen": [("vllm", "nvfp4-src", 117), ("sglang", "nvfp4-src", 117)],
    "glm": [("vllm", "reap50-nvfp4-src", 95), ("sglang", "reap50-nvfp4-src", 95)],
}


def probe_engine(ctx, name):
    """Pull the pinned image and check it can run a CUDA kernel on this Thor.
    Saved as engine.json; every run of that engine carries it as factors."""
    from . import engines
    cached = ctx["probes"].get(name)
    if cached:
        return cached
    spec = {**engines.ENGINES, **ctx.get("extra_engines", {})}[name]
    if not spec.get("local"):
        logged_command(["docker", "pull", spec["image"]], ctx["out"] / f"engine-{name}-pull.log", timeout=3 * 3600)
    inspected = capture(["docker", "image", "inspect", spec["image"], "--format", "{{.Id}}"])
    image = inspected.get("output", "").strip() if inspected.get("returncode") == 0 else ""
    if not image:
        result = {"ok": False, "engine": name, "tag": spec["image"], "image": None,
                  "reason": "image not available (pull/build failed)"}
        write_json(ctx["out"] / f"engine-{name}.json", result)
        ctx["probes"][name] = result
        return result
    probe_log = ctx["out"] / f"engine-{name}-probe.log"
    try:
        logged_command([sys.executable, "-m", "thorbench.containers", "--image", image, "--store",
                        str(ctx["store"]), "--engine", "--entrypoint", "python3", "--", "-c", engines.PROBE],
                       probe_log, timeout=600)
        line = next(l for l in probe_log.read_text().splitlines() if l.startswith("PROBE "))
        result = {"ok": True, **json.loads(line[6:])}
    except Exception as exc:
        result = {"ok": False, "reason": f"{type(exc).__name__}: {exc}",
                  "log_tail": probe_log.read_text(errors="replace")[-1500:] if probe_log.exists() else ""}
    result = {**result, "engine": name, "tag": spec["image"], "image": image,
              "ok": result["ok"] and bool(result.get("kernel_ok"))}
    write_json(ctx["out"] / f"engine-{name}.json", result)
    ctx["probes"][name] = result
    return result


def engine_stage(ctx, model, name, artifact, path, resident_gib, repeats=None, folder="", artifacts=None,
                 cases=None, suffix=""):
    from . import engines
    probe = probe_engine(ctx, name)
    stage_name = f"{folder}{model}-{artifact}-{name}{suffix}"
    destination = ctx["out"] / stage_name
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "engine.json", probe)  # Per-run factors read this.
    if not probe["ok"]:
        raise RuntimeError(f"{name} cannot run CUDA kernels on this Thor: {probe.get('reason') or probe}")
    spec = {**engines.ENGINES, **ctx.get("extra_engines", {})}[name]
    config = config_for(ctx, model, artifacts or {artifact: path}, repeats=repeats)
    config = {**config, "engines": {name: {**spec, "image": probe["image"]}},
              "engine_store": str(ctx["store"]), "engine_cache": str(ctx["store"] / "engine-cache")}
    cases = cases or engines.engine_cases(name, model, artifact, f"{model}-{artifact}", resident_gib)
    return stage(ctx, config, stage_name, cases)


def run_nvfp4(ctx, model, path):
    spec = NVFP4[model]
    config = config_for(ctx, model, {spec["quant"]: path, "mtp": path_of(ctx, model, "mtp")})
    records = stage(ctx, config, f"{spec['prefix']}-1-options", nvfp4_cases(model))
    for case_id in best_case(records, f"{spec['prefix']}-baseline"):
        stage(ctx, config, f"{spec['prefix']}-3-full-{case_id}", nvfp4_cases(model),
              suite="full", select=[case_id])


CONNECTION_DIAG = [  # One change at a time against the control (GLM IQ1_S, moe-cpu, ~75 s per request).
    ("control", {}),
    ("server-timeout-7200", {"server_args": ["--timeout", "7200"], "client_timeout_s": 1200}),
    ("sse-ping-off", {"server_args": ["--sse-ping-interval", "-1"]}),
    ("client-keepalive-600", {"client_keepalive_s": 600}),
    ("threads-http-4", {"server_args": ["--threads-http", "4"]}),
    ("fresh-connection", {"client_fresh": True}),
]


def connection_diagnosis(ctx):
    """Why do long CPU-MoE requests lose their connection? Same case, one transport or
    timeout setting changed per variant; keep-alive reuse is the default here."""
    base = next(c for c in experiments(config_for(ctx, "glm", {"iq1": path_of(ctx, "glm", "iq1")}))
                if c["id"] == "glm-gguf-moe-cpu")
    cases = [{**base, **changes, "id": f"glm-conn-{name}"} for name, changes in CONNECTION_DIAG]
    config = config_for(ctx, "glm", {"iq1": path_of(ctx, "glm", "iq1")}, repeats=2)
    config = {**config, "benchmark": {**config["benchmark"], "fresh_connections": False}}
    stage(ctx, config, "diag-connection-glm-moe-cpu", cases)


EXTENDED_DIAG = ("control", "client-keepalive-600", "server-timeout-7200", "threads-http-4", "fresh-connection")


def connection_diagnosis_extended(ctx, repeats=6):
    """The drop is intermittent (control passed 1/1 in the first pass, failed 8/9 in
    the one-shot): compare failure rates with enough repeats per variant. Every
    attempt, including retries, is kept in attempts/ for the rate."""
    base = next(c for c in experiments(config_for(ctx, "glm", {"iq1": path_of(ctx, "glm", "iq1")}))
                if c["id"] == "glm-gguf-moe-cpu")
    cases = [{**base, **changes, "id": f"glm-conn-{name}"} for name, changes in CONNECTION_DIAG
             if name in EXTENDED_DIAG]
    config = config_for(ctx, "glm", {"iq1": path_of(ctx, "glm", "iq1")}, repeats=repeats)
    config = {**config, "benchmark": {**config["benchmark"], "fresh_connections": False}}
    stage(ctx, config, "diag-connection-extended", cases)


def attempt_rates(directory):
    """Per case: failed / total attempts, counting every retry (not only final states)."""
    rates = {}
    for result in sorted(Path(directory).glob("attempts/*/result.json")):
        record = json.loads(result.read_text())
        ok, total = rates.get(record["case"]["id"], (0, 0))
        rates[record["case"]["id"]] = (ok + (record["status"] == "ok"), total + (record["status"] in ("ok", "failed")))
    return rates


def phase_b(ctx):
    isolated(ctx, "diag-connection", lambda: connection_diagnosis(ctx))
    for item in ctx["selected"]:  # Comparison quants: their one-shot stages are done.
        if item["role"] == "alternative":
            delete_tree(ctx["store"], artifact_root(ctx["store"], item))
    converted = {}
    for model in NVFP4:  # Sequential: one conversion, then its benchmarks, then the next.
        source = ctx["nvfp4_sources"][model]
        path = isolated(ctx, f"{model}-nvfp4-convert", lambda model=model: convert_nvfp4(ctx, model))
        if path:
            converted[model] = path
            isolated(ctx, f"{model}-nvfp4-bench", lambda model=model, path=path: run_nvfp4(ctx, model, path))
        source_dir = artifact_root(ctx["store"], source)
        if source_dir.is_dir():
            for engine, artifact, resident in ENGINE_BLOCKS[model]:  # Same checkpoint, other runtimes.
                isolated(ctx, f"{model}-{engine}", lambda m=model, e=engine, a=artifact, r=resident:
                         engine_stage(ctx, m, e, a, str(source_dir), r))
            isolated(ctx, f"{model}-edgellm", lambda m=model: edgellm_block(ctx, m, str(source_dir)))
        delete_tree(ctx["store"], source_dir)
        if model == "qwen":
            isolated(ctx, "qwen-nemoclaw-thor", lambda: nemoclaw_block(ctx))
    isolated(ctx, "qwen-fp4-local-vllm-b12x", lambda: fp4_local_block(ctx))
    isolated(ctx, "qwen-strata", lambda: strata_qwen_block(ctx))
    isolated(ctx, "glm-strata", lambda: strata_glm_block(ctx))
    for model, quant in (("qwen", "q4"), ("glm", "iq2")):
        def pair(model=model, quant=quant):
            item = ctx["catalog"][(model, quant)]
            fetch(ctx, item)
            config = config_for(ctx, model, {quant: path_of(ctx, model, quant), "mtp": path_of(ctx, model, "mtp")})
            # Re-downloaded for the regression pass; frees ~100 GiB meanwhile.
            with removed_after(ctx["store"], artifact_root(ctx["store"], item)):
                stage(ctx, config, f"{model}-{quant}-pair", pair_cases(model, quant))
        isolated(ctx, f"{model}-{quant}-pair", pair)
    return converted


NEMOCLAW = ("https://github.com/pastoriomarco/NemoClaw-Thor.git", "dd07dcc2f5650916e18e2c706144c6fd1f8bf13c")
NEMOCLAW_BASE_REV = "7b719225242aacd3dbd3f9407468c2ee9a9d2594"


def nemoclaw_block(ctx, repeats=None, folder=""):
    """NemoClaw-Thor's Qwen3.8-Flash-Next fast-v3 recipe (reported 46.7 tok/s C1 on Thor):
    its pinned build/download/prepare scripts as a verification ladder, then the same
    image, env and vLLM args launched by this harness (labelled, released, measured)."""
    from . import engines
    from .verify import run_ladder
    url, sha = NEMOCLAW
    root = Path(ctx["store"]) / "models" / "qwen" / "nemoclaw"
    repo, hf = root / "repo", root / "hf"
    env = ["env", f"FLASHNEXT_SOURCE={root / 'vllm-src'}", f"HF_CACHE={hf}"]
    snapshots = hf / "hub" / "models--RadixArk--Qwen3.8-Flash-Next-NVFP4" / "snapshots"
    if not (snapshots / NEMOCLAW_BASE_REV / "config.json").exists():
        ensure_disk(ctx["store"], 145 * GIB)  # 126 GiB checkpoint + 13 GiB FP8 delta + margin
    steps = [("clone", ["bash", "-lc", f"rm -rf {repo} && git clone -q {url} {repo} && "
                                     f"git -C {repo} checkout -q {sha} && git -C {repo} rev-parse HEAD"], 1800, sha[:12]),
             ("build-images", env + ["bash", str(repo / "serving/build-qwen38-flash-next-fast.sh")], 10 * 3600,
              r"Built nemoclaw-thor"),
             ("download-checkpoint", env + ["bash", str(repo / "serving/download-qwen38-flash-next.sh")], 10 * 3600,
              r"checkpoint"),
             ("prepare-fp8-hybrid", env + ["bash", str(repo / "serving/prepare-qwen38-flash-next-fp8-hybrid.sh")],
              4 * 3600, None)]
    name = f"{folder.strip('/') or 'phase-b'}-nemoclaw-thor-qwen38"
    forget_steps_without(ctx["out"], name, snapshots / NEMOCLAW_BASE_REV / "config.json",
                         ("download-checkpoint", "prepare-fp8-hybrid"))
    record = run_ladder(ctx["out"], name, steps)
    if not record["ok"]:
        raise RuntimeError(f"NemoClaw-Thor recipe stopped at {record['steps'][-1]['step']}")
    artifacts = {"fp8hybrid": str(snapshots / f"{NEMOCLAW_BASE_REV}-fp8hybrid"),
                 "original": str(snapshots / NEMOCLAW_BASE_REV)}
    cases = engines.engine_cases("vllm-nemoclaw", "qwen", "fp8hybrid", "qwen-radixark", 77)
    with removed_after(ctx["store"], hf):  # Checkpoint + delta; the built images stay for regression.
        engine_stage(ctx, "qwen", "vllm-nemoclaw", "radixark", artifacts["fp8hybrid"], 77, repeats=repeats,
                     folder=folder, artifacts=artifacts, cases=cases)
        if not folder:  # MTP draft length x CUDA graph sizes, with per-request step cost (docs/ANALYSIS.md 6.1).
            # The earlier "-tuning" stage (e2e only) stays on disk as the first, noisier pass.
            study = engines.engine_cases("vllm-nemoclaw", "qwen", "fp8hybrid", "qwen-radixark", 77,
                                         options=engines.NEMOCLAW_STEP_STUDY)
            isolated(ctx, "qwen-nemoclaw-steps", lambda: engine_stage(
                ctx, "qwen", "vllm-nemoclaw", "radixark", artifacts["fp8hybrid"], 77,
                artifacts=artifacts, cases=study, suffix="-steps"))
        if not folder:  # Kernel timeline of the recipe cases (why 39 tok/s): nsys, one request each.
            from .profile_vllm import nemoclaw_profiles
            isolated(ctx, "qwen-nemoclaw-nsys", lambda: nemoclaw_profiles(ctx, artifacts))
        if not folder:  # Edge-LLM on Qwen while an NVFP4 checkpoint is on disk (RadixArk; factor artifact).
            isolated(ctx, "qwen-edgellm-radixark", lambda: edgellm_block(ctx, "qwen", artifacts["original"]))


def forget_steps_without(out, ladder, required, steps):
    """A ladder's 'ok' download/prepare steps are void once their files are gone."""
    record_file = Path(out) / "verify" / f"{ladder}.json"
    if Path(required).exists() or not record_file.exists():
        return
    record = json.loads(record_file.read_text())
    record["steps"] = [s for s in record["steps"] if s["step"] not in steps]
    write_json(record_file, record)


def edgellm_block(ctx, model, checkpoint):
    """TensorRT Edge-LLM, verified on this Thor rather than judged from its model list."""
    from .verify import EDGE_IMAGE, edgellm_ladder
    record = edgellm_ladder({**ctx, "out": ctx["out"]}, {model: checkpoint}, name=f"tensorrt-edge-llm-{model}")
    if not record["ok"]:
        raise RuntimeError(f"Edge-LLM stopped at {record['steps'][-1]['step']}: {record['steps'][-1]['detail']}")
    ctx.setdefault("extra_engines", {})["edgellm"] = {
        "image": EDGE_IMAGE, "kind": "shell", "api": "chat", "tokenizer": checkpoint, "local": True,
        "cache": str(Path(ctx["store"]) / "models" / "edgellm-root"),
        "serve": "/root/.cache/edgellm-venv/bin/trtedge serve /root/.cache/edgellm/engines/{model} "
                 "--host 127.0.0.1 --port {port}"}
    from . import engines
    cases = [c for c in engines.engine_cases("edgellm", model, "edge", f"{model}-edge", 95) if c["id"].endswith("baseline")]
    with removed_after(ctx["store"], Path(ctx["store"]) / "models" / "edgellm-root" / "edgellm" / "engines" / model):
        engine_stage(ctx, model, "edgellm", "edge", checkpoint, 95, cases=cases)


def strata_qwen_block(ctx, repeats=None, folder=""):
    from .verify import strata_qwen_ladder, with_python
    record = strata_qwen_ladder(ctx, ctx["probe_image"])
    if not record["ok"]:
        raise RuntimeError(f"Strata (Qwen) stopped at {record['steps'][-1]['step']}: {record['steps'][-1]['detail']}")
    script = record["steps"][-1]["log_tail"].strip().splitlines()[-1].strip()
    tokenizer_dir = ctx["fp4_local_tokenizer"]
    ctx.setdefault("extra_engines", {})["strata"] = {
        "image": ctx["probe_image"], "kind": "shell", "api": "chat", "tokenizer": tokenizer_dir, "local": True,
        "cache": str(Path(ctx["store"]) / "models" / "strata-qwen-root"),
        "serve": with_python(f"bash {shlex.quote(script)}")}
    from . import engines
    cases = [c for c in engines.engine_cases("strata", "qwen", "strata-nvfp4", "qwen-strata", 69)
             if c["id"].endswith("baseline")]
    with removed_after(ctx["store"], Path(ctx["store"]) / "models" / "strata-qwen-root" / "models"):
        engine_stage(ctx, "qwen", "strata", "strata-nvfp4", tokenizer_dir, 69, repeats=repeats, folder=folder,
                     cases=cases)


def strata_glm_block(ctx):
    from .verify import self_reported_speed, strata_glm_ladder
    record = strata_glm_ladder(ctx, ctx["probe_image"])
    write_json(ctx["out"] / "verify" / "strata-glm-speed.json",
               {"self_reported_decode_tps": self_reported_speed(record), "note": "printed by strata-glm-decode "
                "itself, not measured by this harness; not comparable with the tables above"})
    delete_tree(ctx["store"], Path(ctx["store"]) / "models" / "strata-glm-root" / "models")
    if not record["ok"]:
        raise RuntimeError(f"Strata (GLM) stopped at {record['steps'][-1]['step']}: {record['steps'][-1]['detail']}")


def fp4_local_block(ctx, repeats=None, folder=""):
    """NVIDIA's FP4-Local with the PLE table on disk (VLLM_PLE_TABLE_MEMORY=disk) in
    the community vLLM build its card prescribes; the checkpoint is deleted after."""
    source = ctx["fp4_local_source"]
    fetch(ctx, source)
    root = artifact_root(ctx["store"], source)
    keep = Path(ctx["store"]) / "models" / "qwen" / "tokenizer"
    keep.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        if (root / name).exists():
            shutil.copy2(root / name, keep / name)
    ctx["fp4_local_tokenizer"] = str(keep)
    with removed_after(ctx["store"], root):
        engine_stage(ctx, "qwen", "vllm-b12x", "fp4-local", str(root), 70, repeats=repeats, folder=folder)


def regression(ctx, nvfp4):
    """One more pass (1 repeat, short workload) over every experiment, including the
    ones lost to the mid-run stops. Comparison quants are re-downloaded one at a
    time and deleted again after their run."""
    # (name, model, artifacts, selection, fetch first, delete after). Q4_K_XL and
    # IQ2_XXS are deleted after their pass so the comparison quants fit on disk.
    units = [("qwen-iq3-options", "qwen", {"iq3": ("qwen", "iq3"), "mtp": ("qwen", "mtp")}, None, None, None),
             ("glm-iq1-options", "glm", {"iq1": ("glm", "iq1"), "mtp": ("glm", "mtp")}, None, None, None),
             ("qwen-q4-pair", "qwen", {"q4": ("qwen", "q4"), "mtp": ("qwen", "mtp")}, "pair", ("qwen", "q4"),
              ("qwen", "q4")),
             ("glm-iq2-pair", "glm", {"iq2": ("glm", "iq2"), "mtp": ("glm", "mtp")}, "pair", ("glm", "iq2"),
              ("glm", "iq2"))]
    units += [(f"{m}-{q}", m, {b: (m, b), q: (m, q)}, [f"{m}-gguf-{q}"], (m, q), (m, q))
              for m, q, b in (("qwen", "q2", "iq3"), ("qwen", "iq4", "iq3"), ("glm", "iq1m", "iq1"))]
    for model, path in (nvfp4 or {}).items():
        spec = NVFP4[model]
        isolated(ctx, f"regression/{spec['prefix']}", lambda model=model, path=path, spec=spec: stage(
            ctx, config_for(ctx, model, {spec["quant"]: path, "mtp": path_of(ctx, model, "mtp")}, repeats=1),
            f"regression/{spec['prefix']}-options", nvfp4_cases(model)))
    for model, spec in NVFP4.items():
        ran = [e for e, _, _ in ENGINE_BLOCKS[model]
               if any(r["status"] == "ok" for r in stage_records(ctx, f"{model}-{spec['quant']}-src-{e}"))]
        if ran:
            def engines_again(model=model, ran=ran, spec=spec):
                source = ctx["nvfp4_sources"][model]
                fetch(ctx, source)
                root = artifact_root(ctx["store"], source)
                with removed_after(ctx["store"], root):
                    for engine in ran:
                        resident = next(r for e, _, r in ENGINE_BLOCKS[model] if e == engine)
                        isolated(ctx, f"regression/{model}-{engine}", lambda e=engine, r=resident: engine_stage(
                            ctx, model, e, f"{spec['quant']}-src", str(root), r, repeats=1, folder="regression/"))
            isolated(ctx, f"regression/{model}-engines", engines_again)
    if any(r["status"] == "ok" for r in stage_records(ctx, "qwen-radixark-vllm-nemoclaw")):
        isolated(ctx, "regression/qwen-nemoclaw-thor", lambda: nemoclaw_block(ctx, repeats=1, folder="regression/"))
    if any(r["status"] == "ok" for r in stage_records(ctx, "qwen-strata-nvfp4-strata")):
        isolated(ctx, "regression/qwen-strata", lambda: strata_qwen_block(ctx, repeats=1, folder="regression/"))
    if any(r["status"] == "ok" for r in stage_records(ctx, "qwen-fp4-local-vllm-b12x")):
        isolated(ctx, "regression/qwen-fp4-local-vllm-b12x",
                 lambda: fp4_local_block(ctx, repeats=1, folder="regression/"))
    for name, model, needs, select, needed, disposable in units:
        def unit(name=name, model=model, needs=needs, select=select, needed=needed):
            if needed:
                fetch(ctx, ctx["catalog"][needed])  # No-op when already verified on disk.
            config = config_for(ctx, model, {k: path_of(ctx, *v) for k, v in needs.items()}, repeats=1)
            quant = next(k for k in needs if k != "mtp")
            cases = pair_cases(model, quant) if select == "pair" else experiments(config)
            stage(ctx, config, f"regression/{name}", cases, select=select if isinstance(select, list) else "*")
        isolated(ctx, f"regression/{name}", unit)
        if disposable:  # Free disk for the next unit even if this one failed.
            delete_tree(ctx["store"], artifact_root(ctx["store"], ctx["catalog"][disposable]))


def stage_records(ctx, name):
    directory = ctx["out"] / name
    return load_records(directory) if (directory / "state").is_dir() else []


def medians(directories):
    groups = {}
    for directory in directories:
        for record in load_records(directory) if (Path(directory) / "state").is_dir() else []:
            if record["status"] == "ok" and record["workload"]["id"] == "p512-o256-c1":
                groups.setdefault(record["case"]["id"], []).append(record["summary"]["e2e_tps_median"])
    return {case: statistics.median(values) for case, values in groups.items()}


# Kept for reference only; every runtime below is verified by an actual ladder run.
RUNTIME_CHECKS_HISTORY = {
    "TensorRT Edge-LLM": "unsupported: model_type qwen4_exp / glm5_next absent from NVIDIA/TensorRT-Edge-LLM "
                         "main 03605a6 (source tree + supported-models.md, 2026-11-05); Qwen3.8 support is "
                         "dense 27B only.",
    "Strata (sergqwer/strata-nvfp4, lighttransport/Strata)": "not run: releases are Windows x64 only, no "
                         "aarch64/Thor build documented; design targets discrete GPU + host RAM.",
    "nvidia *-FP4-Local on upstream vLLM": "not run upstream: new scale-factor format needs the community "
                         "container; covered by the vllm-b12x engine instead.",
}


def factor_table(rows, key):
    """Median e2e tok/s (p512-o256-c1, ok runs) grouped by one factor."""
    groups = {}
    for row in rows:
        groups.setdefault(row.get(key) or "-", []).append(row["e2e"])
    return [f"| {k} | {len(v)} | {statistics.median(v):.1f} | {max(v):.1f} |"
            for k, v in sorted(groups.items(), key=lambda x: -statistics.median(x[1]))]


def factor_rows(directories):
    from .factors import attempt_factors
    rows = []
    for directory in directories:
        for record in load_records(directory) if (Path(directory) / "state").is_dir() else []:
            if record["status"] != "ok" or record["workload"]["id"] != "p512-o256-c1":
                continue
            case = record["case"]
            factors = attempt_factors(record.get("directory", ""))
            rows.append({"e2e": record["summary"]["e2e_tps_median"],
                         "engine": case.get("engine") or "llama.cpp",
                         "setting": case["id"].rsplit("-", 1)[-1] if case.get("engine") else
                         case["id"].split("-gguf-")[-1] if "-gguf-" in case["id"] else case["id"].split("-", 2)[-1],
                         "model": case.get("model", case["id"].split("-")[0]),
                         "artifact": case.get("artifact", "-"),
                         "load_mode": factors.get("load_mode"), "moe": case.get("moe", "-"),
                         "mtp": bool(case.get("mtp"))})
    return rows


def qualified_cases(directories):
    """Never promote a median or one regression run over failed restarts."""
    from .metrics import qualify
    qualified = set()
    for directory in directories:
        records = [r for r in load_records(directory) if r["workload"]["id"] == "p512-o256-c1"]
        for case in {r["case"]["id"] for r in records}:
            group = [r for r in records if r["case"]["id"] == case]
            if (len({r.get("repeat") for r in group}) >= 3 and
                    all(r["status"] == "ok" for r in group) and
                    qualify([r["summary"] for r in group], "e2e", 40)):
                qualified = qualified | {case}
    return qualified


def write_report(ctx, main_out):
    main_dirs = [p for p in Path(main_out).iterdir() if p.is_dir() and (p / "state").is_dir()]
    campaign_dirs = [p for p in ctx["out"].iterdir() if p.is_dir() and (p / "state").is_dir()]
    regression_dirs = [p for p in (ctx["out"] / "regression").iterdir()
                       if (p / "state").is_dir()] if (ctx["out"] / "regression").is_dir() else []
    main, again = medians(main_dirs + campaign_dirs), medians(regression_dirs)
    qualified = qualified_cases(main_dirs + campaign_dirs + regression_dirs)
    lines = ["# Campaign: phase B + regression", "",
             "e2e tok/s, p512-o256-c1. main = median over recorded restarts; regression = 1 restart.",
             "YES requires at least 3 distinct restarts in one stage, all valid and individually >=40. N/A = unmeasured.", "",
             "| case | main | regression | change | 40 tok/s |", "|---|---:|---:|---:|---|"]
    for case in sorted(set(main) | set(again), key=lambda c: -(main.get(c) or again.get(c) or 0)):
        old, new = main.get(case), again.get(case)
        change = f"{(new - old) / old * 100:+.0f}%" if old and new else "-"
        old_text = f"{old:.1f}" if old is not None else "N/A"
        new_text = f"{new:.1f}" if new is not None else "N/A"
        lines.append(f"| {case} | {old_text} | {new_text} | {change} | {'YES' if case in qualified else 'no'} |")
    rows = factor_rows(main_dirs + campaign_dirs)
    for title, key in (("engine", "engine"), ("model / checkpoint", "artifact"), ("setting", "setting"),
                       ("load mode", "load_mode"), ("MoE placement", "moe"), ("MTP", "mtp")):
        lines += ["", f"### By {title} (median e2e tok/s over cases)", "",
                  f"| {title} | runs | median | best |", "|---|---:|---:|---:|"] + factor_table(rows, key)
    probes = sorted(ctx["out"].glob("engine-*.json"))
    lines += ["", "### Runtime availability on this Thor", "", "| runtime | result |", "|---|---|"]
    for path in probes:
        probe = json.loads(path.read_text())
        detail = (f"ok: torch {probe.get('torch')}, CUDA {probe.get('cuda')}, vllm {probe.get('vllm')}, "
                  f"sglang {probe.get('sglang')}, sm110 kernels {any('110' in a for a in probe.get('arch_list') or [])}"
                  if probe.get("ok") else f"failed: {str(probe.get('reason'))[:160]}")
        lines.append(f"| {probe.get('engine')} ({probe.get('tag')}) | {detail} |")
    for folder in ("diag-connection-glm-moe-cpu", "diag-connection-extended"):
        rates = attempt_rates(ctx["out"] / folder) if (ctx["out"] / folder).is_dir() else {}
        if rates:
            lines += ["", f"### Connection drops per attempt ({folder}, every retry counted)", "",
                      "| variant | ok attempts / attempts | drop rate |", "|---|---:|---:|"]
            lines += [f"| {case.removeprefix('glm-conn-')} | {ok} / {total} | {(total - ok) / total:.0%} |"
                      for case, (ok, total) in sorted(rates.items()) if total]
    diag = stage_records(ctx, "diag-connection-glm-moe-cpu")
    if diag:
        lines += ["", "### Connection-drop diagnosis (GLM IQ1_S moe-cpu, one change per variant)", "",
                  "| variant | ok / runs | failure reasons |", "|---|---:|---|"]
        for name, _ in CONNECTION_DIAG:
            group = [r for r in diag if r["case"]["id"] == f"glm-conn-{name}"]
            reasons = sorted({(r.get("reason") or "")[:60] for r in group if r["status"] != "ok"})
            lines.append(f"| {name} | {sum(r['status'] == 'ok' for r in group)} / {len(group)} | "
                         f"{'; '.join(reasons) or '-'} |")
    ladders = sorted((ctx["out"] / "verify").glob("*.json")) if (ctx["out"] / "verify").is_dir() else []
    lines += ["", "### Runtime verification ladders (actually run on this Thor)", "",
              "| runtime | result | steps (status, seconds) |", "|---|---|---|"]
    for path in ladders:
        record = json.loads(path.read_text())
        if "steps" not in record:
            lines.append(f"| {path.stem} | {json.dumps(record)[:200]} | |")
            continue
        last = record["steps"][-1] if record["steps"] else {}
        result = "ok" if record.get("ok") else f"stopped at {last.get('step')}: {str(last.get('detail'))[:120]}"
        steps = ", ".join(f"{s['step']} {s['status']} {s['seconds']}s" for s in record["steps"])
        lines.append(f"| {record['runtime']} | {result} | {steps} |")
    errors = [f"- {k}: {v}" for k, v in ctx["errors"].items()] or ["- none"]
    lines += ["", "Errors (step skipped, campaign continued):"] + errors
    lines += ["", "Missing cells were skipped or failed: see each stage's report.md.", "",
              "Stages:"] + [f"- {Path(s).relative_to(ctx['out'])}" for s in ctx["stages"]]
    (ctx["out"] / "report.md").write_text("\n".join(lines) + "\n")


def load_context(args):
    main = args.main.resolve()
    if not (main / "report.md").is_file() or (main / "failure.json").exists():
        raise RuntimeError(f"one-shot in {main} has not finished cleanly; resume it first")
    selection = json.loads((main / "selection.json").read_text())
    catalog = {(c["model"], c["quant"]): c for c in json.loads((main / "catalog.json").read_text())}
    source_file = args.out / "nvfp4-sources.json"
    sources = (json.loads(source_file.read_text()) if source_file.exists()
               else {model: nvfp4_source(model) for model in NVFP4})
    write_json(source_file, sources)
    local_file = args.out / "fp4-local-source.json"
    local = json.loads(local_file.read_text()) if local_file.exists() else fp4_local_source()
    write_json(local_file, local)
    return {"out": args.out, "store": args.store, "port": args.port, "selected": selection["selected"],
            "catalog": catalog, "nvfp4_sources": sources, "fp4_local_source": local, "probes": {},
            "stages": [], "errors": {},
            "idle": unaccounted_bytes(parse_meminfo(selection["host"]["meminfo"]))}


def campaign(args):
    args.out, args.store = args.out.resolve(), args.store.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = load_context(args)
    with MemoryPolicy() as policy:
        ctx["drop"] = policy.sudo_ok
        clear_orphans()
        probe = verify_gpu(args.store, args.out)
        ctx["probe_image"] = probe
        ctx.setdefault("fp4_local_tokenizer", str(args.store / "models" / "qwen" / "tokenizer"))
        keepalive = GpuKeepalive(probe, args.out / "gpu-keepalive.log") if not policy.sudo_ok else None
        if keepalive:
            keepalive.__enter__()
        try:
            ctx["command"] = build_server(args.store, args.out)
            nvfp4 = phase_b(ctx)
            from .profile_llama import llama_profiles  # Analysis: cost of flash-off / CPU experts / mmap.
            isolated(ctx, "llama-profiles", lambda: llama_profiles(ctx))
            regression(ctx, nvfp4)
        finally:
            if keepalive:
                keepalive.__exit__()
            write_report(ctx, args.main)
    print(f"Done. Report: {args.out / 'report.md'}", flush=True)
    return 0


def diag_only(args):
    """Run only the extended connection diagnosis (queued after the campaign)."""
    args.out, args.store = args.out.resolve(), args.store.resolve()
    ctx = load_context(args)
    with MemoryPolicy() as policy:
        ctx["drop"] = policy.sudo_ok
        clear_orphans()
        ctx["probe_image"] = verify_gpu(args.store, args.out)
        ctx["command"] = build_server(args.store, args.out)
        isolated(ctx, "diag-connection-extended", lambda: connection_diagnosis_extended(ctx))
        write_report(ctx, args.main)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=Path("runs/oneshot"))
    parser.add_argument("--out", type=Path, default=Path("runs/campaign"))
    parser.add_argument("--store", type=Path, default=Path.home() / ".cache/thorbench")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--diag-only", action="store_true", help="extended connection diagnosis only")
    args = parser.parse_args(argv)

    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
        signal.signal(signal.SIGHUP, interrupt)
    try:
        return diag_only(args) if args.diag_only else campaign(args)
    except KeyboardInterrupt:
        print("Interrupted. Rerun the same command to resume.", file=sys.stderr)
        return 130
    except (GpuError, ReleaseError, RuntimeError, ValueError, OSError) as exc:
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "failure.json", {"type": type(exc).__name__, "reason": str(exc)})
        print(f"Campaign stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

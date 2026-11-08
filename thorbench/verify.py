"""Runtime verification ladders: actually install / build / load / serve each runtime
on this Thor and record every step, instead of judging support from documents.

A ladder stops at its first failing step. verify/<runtime>.json holds each step's
status, exit code, duration and log tail; the report and per-run factors read it.
Builds and downloads run between servers (the campaign is sequential).
"""
import json
import re
import shlex
import time
from pathlib import Path

from .assets import DISK_RESERVE
from .bootstrap import logged_command
from .runner import write_json

EDGE_IMAGE = "nvcr.io/nvidia/tensorrt:25.10-py3"   # CUDA 13.0 + TensorRT 10.13 (Thor support matrix)
EDGE_VERSION = "0.11.1"
STRATA_QWEN = ("https://github.com/sergqwer/strata-nvfp4.git", "586dc5e4611b")
STRATA_GLM = ("https://github.com/lighttransport/Strata.git", "232f89a9e0eb")
STRATA_GLM_MODEL = ("lte-ai/GLM-5.3-Flash-Strata-Q2Q3-Experts", "reap50/GLM-5.3-Flash-REAP50-Q23-FP8-assembled.gguf")
# Sum of NVFP4_REPOS[QWEN_NV_REPO] in the pinned Strata setup.py (vision=no).
STRATA_QWEN_MODEL_BYTES = 128_784_901_767


def container(store, cache, image, script, timeout_note=""):
    """bash -lc inside a GPU container: store read-only, cache read-write at /root/.cache."""
    import sys
    return [sys.executable, "-m", "thorbench.containers", "--image", image, "--store", str(store),
            "--engine", "--cache", str(cache), "--entrypoint", "bash", "--", "-lc", script]


def with_python(script):
    """Install Python prerequisites as root inside each disposable Ubuntu container.

    CUDA images may lack Python entirely; Ubuntu can also ship venv without
    ensurepip. A cached venv cannot repair either missing image-level dependency.
    """
    return ("set -e\n"
            "if ! python3 -c 'import ensurepip, venv' >/dev/null 2>&1; then\n"
            "  apt-get update -qq\n"
            "  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
            "python3 python3-venv python3-pip >/dev/null\n"
            "fi\n" + script)


def edge_install_script(venv):
    """Complete a partially created venv while retaining its installed packages."""
    root = shlex.quote(venv)
    python = shlex.quote(f"{venv}/bin/python")
    executable = shlex.quote(f"{venv}/bin/trtedge")
    return with_python(f"python3 -m venv --system-site-packages {root}\n"
                       f"{python} -m pip install -q 'tensorrt-edgellm[server]=={EDGE_VERSION}'\n"
                       f"{executable} --version")


def strata_qwen_disk_code():
    """Conservative initial-download gate; setup also validates its missing files."""
    return ("import shutil\n"
            f"needed = {STRATA_QWEN_MODEL_BYTES + DISK_RESERVE}\n"
            "free = shutil.disk_usage('/root/.cache').free\n"
            "if free < needed:\n"
            "    raise RuntimeError(f'disk: need {needed} bytes including reserve; free {free}')\n"
            "print('DISK_GATE_OK', free, needed)\n")


def strata_glm_download_code():
    """Fetch only after checking exact Hub size; pin download to the inspected revision."""
    repo, filename = STRATA_GLM_MODEL
    return ("import shutil\n"
            "from huggingface_hub import HfApi, hf_hub_download\n"
            f"repo, filename = {repo!r}, {filename!r}\n"
            "info = HfApi().model_info(repo, files_metadata=True)\n"
            "size = next((f.size for f in info.siblings if f.rfilename == filename), None)\n"
            "if type(size) is not int or size <= 0 or not info.sha:\n"
            "    raise RuntimeError('missing model size or revision; refusing download')\n"
            f"needed = size + {DISK_RESERVE}\n"
            "free = shutil.disk_usage('/root/.cache').free\n"
            "if free < needed:\n"
            "    raise RuntimeError(f'disk: need {needed} bytes including reserve; free {free}')\n"
            "print('DISK_GATE_OK', free, needed, info.sha, flush=True)\n"
            "print(hf_hub_download(repo, filename, revision=info.sha, local_dir='/root/.cache/models'))\n")


def ladder_scope(steps, stop_after):
    if stop_after is None:
        return steps
    names = [step[0] for step in steps]
    if stop_after not in names:
        raise ValueError(f"unknown stop_after step: {stop_after!r}")
    return steps[:names.index(stop_after) + 1]


def run_ladder(out, name, steps, stop_after=None):
    """Run through a named step. Partial success is phase_ok, never full-runtime ok."""
    planned = ladder_scope(steps, stop_after)
    folder = Path(out) / "verify" / name
    folder.mkdir(parents=True, exist_ok=True)
    record_file = Path(out) / "verify" / f"{name}.json"
    record = json.loads(record_file.read_text()) if record_file.exists() else {"runtime": name, "steps": []}
    done = {s["step"]: s for s in record["steps"] if s["status"] == "ok"}
    results = []
    for step, argv, timeout, required in planned:
        if step in done:
            results.append(done[step])
            continue
        log = folder / f"{len(results) + 1:02d}-{step}.log"
        start = time.monotonic()
        status, detail = "ok", ""
        try:
            logged_command(argv, log, timeout=timeout)
            text = log.read_text(errors="replace")
            if required and not re.search(required, text):
                status, detail = "failed", f"expected output /{required}/ not found"
        except Exception as exc:
            status, detail = "failed", f"{type(exc).__name__}: {exc}"
        tail = log.read_text(errors="replace")[-2000:] if log.exists() else ""
        results.append({"step": step, "status": status, "detail": detail, "seconds": round(time.monotonic() - start, 1),
                        "log": str(log), "log_tail": tail, "argv": argv})
        record = {"runtime": name, "steps": results, "reached": step if status == "ok" else
                  (results[-2]["step"] if len(results) > 1 else None),
                  "ok": False, "complete": False, "phase_ok": False, "stop_after": stop_after}
        write_json(record_file, record)
        if status != "ok":
            return record
    complete = len(planned) == len(steps)
    record = {"runtime": name, "steps": results, "reached": results[-1]["step"] if results else None,
              "ok": complete, "complete": complete, "phase_ok": True, "stop_after": stop_after}
    write_json(record_file, record)
    return record


def edgellm_ladder(ctx, checkpoints, name="tensorrt-edge-llm"):
    """checkpoints: {model: checkpoint dir}. Engines go to the writable cache mount.
    NemoClaw-Thor's notes (TRT-EDGE-LLM-NOTES.md): concurrent requests crash the
    engine context, so only single-request serving is attempted."""
    cache = Path(ctx["store"]) / "models" / "edgellm-root"  # Under the store: engines are deletable.
    venv = "/root/.cache/edgellm-venv"
    run = lambda script: container(ctx["store"], cache, EDGE_IMAGE, script)
    steps = [("pull-image", ["docker", "pull", EDGE_IMAGE], 3 * 3600, None),
             ("install-wheel", run(edge_install_script(venv)), 3600, None),
             ("runtime-load", run(f"{venv}/bin/python -c \"import tensorrt as t; from tensorrt_edgellm import "
                                  f"runtime; runtime.load(); print('LOADED', t.__version__)\""), 600, r"LOADED"),
             ("cli-help", run(f"{venv}/bin/trtedge build --help; {venv}/bin/trtedge serve --help"), 600, None)]
    for model, path in checkpoints.items():
        steps.append((f"build-{model}", run(f"{venv}/bin/trtedge build --model-dir {shlex.quote(str(path))} "
                                            f"--engine-dir {shlex.quote('/root/.cache/edgellm/engines/' + model)}"),
                      6 * 3600, None))
    return run_ladder(ctx["out"], name, steps)


def strata_qwen_ladder(ctx, image):
    """Build from source for sm_110 and prepare NVIDIA's NVFP4 (converted) without starting."""
    url, sha = STRATA_QWEN
    cache = Path(ctx["store"]) / "models" / "strata-qwen-root"  # Deletable: under the model store.
    src = "/root/.cache/src"
    run = lambda script: container(ctx["store"], cache, image, with_python(script))
    setup = (f"python3 -c {shlex.quote(strata_qwen_disk_code())}\n"
             f"cd {src} && ./setup.sh --yes --family qwen-nvidia-nvfp4 --build --no-start --vision no "
             f"--uncensored off --context 4096 --port {ctx['port']} --models-dir /root/.cache/models")
    steps = [("clone", run(f"rm -rf {src} && git clone -q {url} {src} && cd {src} && git checkout -q {sha} && "
                           "git rev-parse HEAD"), 1800, sha),
             ("self-check", run(f"cd {src} && ./setup.sh --check"), 1800, None),
             ("dry-run", run(f"cd {src} && ./setup.sh --yes --family qwen-nvidia-nvfp4 --build --dry-run"), 1800, None),
             ("build-and-prepare", run(setup), 8 * 3600, None),
             ("locate-run-script", run(f"ls {src}/run-*.sh"), 120, r"run-.*\.sh")]
    scope = {"stop_after": ctx["stop_after"]} if "stop_after" in ctx else {}
    return run_ladder(ctx["out"], "strata-qwen", steps, **scope)


def strata_glm_ladder(ctx, image):
    url, sha = STRATA_GLM
    cache = Path(ctx["store"]) / "models" / "strata-glm-root"
    src = "/root/.cache/src"
    python = "/root/.cache/strata-tools/bin/python"
    _, model = STRATA_GLM_MODEL
    run = lambda script: container(ctx["store"], cache, image, with_python(script))
    steps = [("clone", run(f"rm -rf {src} && git clone -q -b glm53f {url} {src} && cd {src} && git checkout -q {sha} && "
                           "git rev-parse HEAD"), 1800, sha),
             ("build-sm110", run(f"cd {src} && cmake -S . -B build-glm -DCMAKE_BUILD_TYPE=Release "
                                 "-DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=110 -DSTRATA_BUILD_TESTS=OFF "
                                 '-DPython3_EXECUTABLE="$(command -v python3)" && '
                                 "cmake --build build-glm -j 8 --target strata-glm-decode strata-glm-gpu-worker "
                                 "strata-model-inspect"), 4 * 3600, None),
             # This pinned CLI prints usage and returns 2 for --help; do not hide
             # arbitrary failures behind find's successful directory traversal.
             ("decode-help", run(f"test -x {src}/build-glm/strata-glm-decode\n"
                                 f"set +e\n{src}/build-glm/strata-glm-decode --help\n"
                                 'help_status=$?\nset -e\ntest "$help_status" -eq 2'),
              600, "usage: strata-glm-decode"),
             ("download-reap50-q23", run("python3 -m venv /root/.cache/strata-tools\n"
                                         f"{python} -m pip install -q -r {src}/requirements.txt huggingface_hub\n"
                                         f"{python} -c {shlex.quote(strata_glm_download_code())}"),
              6 * 3600, r"\.gguf"),
             # The decoder consumes positional token IDs, not --model/--prompt.
             # Use its own tokenizer/chat-template frontend for a real text request.
             ("decode-run", run(f"cd {src} && {python} tools/glm_generate.py /root/.cache/models/{model} "
                                "'Explain memory bandwidth in detail.' --decoder build-glm/strata-glm-decode "
                                "--tokens 256"), 3600, r"tok/s|tok_s")]
    scope = {"stop_after": ctx["stop_after"]} if "stop_after" in ctx else {}
    return run_ladder(ctx["out"], "strata-glm", steps, **scope)


def self_reported_speed(record):
    """Decode tok/s printed by a runtime's own tool (not harness-measured)."""
    for step in reversed(record.get("steps", [])):
        tail = step.get("log_tail", "")
        match = re.findall(r"^(?:DECODE|SPECULATIVE)\b[^\n]*\btok_s=(\d+(?:\.\d+)?)", tail, re.MULTILINE)
        match = match or re.findall(r"(\d+(?:\.\d+)?)\s*tok/s", tail)
        if match:
            return float(match[-1])
    return None

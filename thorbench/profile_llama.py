"""nsys timelines of llama.cpp option variants whose cost is not explained by the
baseline breakdown (docs/ANALYSIS.md section 7): flash attention off, experts on CPU,
mmap vs no-mmap. Same llama.cpp build as the benchmark (analysis image), llama-bench tg,
one variant at a time with memory recovery between; runs as a campaign step."""
import json
import subprocess
from pathlib import Path

from .analysis import token_summary
from .runtime import GpuError, available_memory, gpu_healthy, recover_memory

IMAGE = "thorbench-analysis:13ec8f6-nsys"
# label -> (model, quant, load mode, extra llama-bench args)
VARIANTS = {
    "qwen-iq3-base": ("qwen", "iq3", "none", []),
    "qwen-iq3-mmap": ("qwen", "iq3", "mmap", []),
    "qwen-iq3-fa0": ("qwen", "iq3", "none", ["-fa", "0"]),
    "qwen-iq3-cpumoe": ("qwen", "iq3", "none", ["-ncmoe", "99"]),
    "glm-iq1-base": ("glm", "iq1", "dio", []),
    "glm-iq1-fa0": ("glm", "iq1", "dio", ["-fa", "0"]),
}
REQUIRED_GIB = {"qwen": 60, "glm": 95}


def argv(store, out, model_path, load_mode, extra, label):
    bench = ["/src/build/bin/llama-bench", "-m", model_path, "-ngl", "99", "-fa", "1", "-lm", load_mode,
             "-p", "0", "-n", "32", "-o", "jsonl"] + extra
    if "-fa" in extra:  # Variant overrides the default flash-attention flag.
        at = bench.index("-fa")
        bench = bench[:at] + bench[at + 2:]
    script = (f"nsys profile -t cuda --sample=none --cuda-graph-trace=node -o /out/{label} --force-overwrite true "
              f"{' '.join(bench)} > /out/{label}.bench.jsonl"
              f" && nsys stats -q --force-export=true --report cuda_gpu_trace --format csv -o /out/{label}.k /out/{label}.nsys-rep"
              f" && mv /out/{label}.k_cuda_gpu_trace.csv /out/{label}.kern.csv && rm -f /out/{label}.sqlite")
    return ["docker", "run", "--rm", "--runtime=nvidia", "--cap-add=SYS_ADMIN", "--label", "thorbench.managed=true",
            "--shm-size=1g", "-v", f"{store}:{store}:ro", "-v", f"{out}:/out", "--entrypoint", "bash", IMAGE,
            "-c", script]


def run_variant(ctx, label, out):
    model, quant, load_mode, extra = VARIANTS[label]
    summary_file = out / f"{label}.summary.json"
    if summary_file.exists():
        return json.loads(summary_file.read_text())
    item = ctx["catalog"][(model, quant)]
    from .assets import artifact_path
    path = artifact_path(ctx["store"], item)
    if not Path(path).exists():
        raise RuntimeError(f"missing artifact for {label}: {path}")
    recover_memory()
    if not gpu_healthy():
        raise GpuError(f"GPU unhealthy before {label}")
    if available_memory() < REQUIRED_GIB[model] * 2**30:
        raise RuntimeError(f"memory gate for {label}: {available_memory() / 2**30:.1f} GiB")
    with (out / f"{label}.log").open("w") as log:
        subprocess.run(argv(str(Path(ctx["store"]).resolve()), str(out), path, load_mode, extra, label),
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600)
    recover_memory()
    if not gpu_healthy():
        raise GpuError(f"GPU unhealthy after {label}")
    bench = [json.loads(line) for line in (out / f"{label}.bench.jsonl").read_text().splitlines() if line.strip()]
    result = {"label": label, "variant": VARIANTS[label], "bench_tps": bench[-1]["avg_ts"] if bench else None,
              **token_summary(out / f"{label}.kern.csv", label)}
    summary_file.write_text(json.dumps(result, indent=1))
    return result


def llama_profiles(ctx):
    out = Path(ctx["out"]).resolve().parent / "analysis" / "llama"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for label in VARIANTS:
        try:
            results[label] = run_variant(ctx, label, out)
        except GpuError:
            raise
        except Exception as exc:  # One variant failing must not hide the others.
            results[label] = {"error": f"{type(exc).__name__}: {exc}"}
            recover_memory()
    (out / "index.json").write_text(json.dumps(results, indent=1))
    return results

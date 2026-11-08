"""Explicit, fail-fast FP8 block correctness probe; default CLI is CPU-only dry-run."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path


WEIGHT_SHAPES = ((16384, 2560), (2560, 6144), (1280, 2560),
                 (2560, 640), (13312, 2560))
BATCH_SIZES = (1, 4, 5, 8, 20, 512)
RELATIVE_MAE_LIMIT = 0.001  # Upstream test_w8a8_block_fp8_matmul criterion.
POINTWISE_RTOL = POINTWISE_ATOL = 0.015625  # Additional check: 2 * BF16 epsilon.
HELPER = Path("/vllm-workspace/benchmarks/kernels/benchmark_w8a8_block_fp8.py")
HELPER_SHA256 = "f9dc7a266da6ea0b94e57ddec9e7994193ac314ca3a84b14a3803ed90efa7d30"
DEFAULT_CONFIG = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128,
                  "GROUP_SIZE_M": 32, "num_warps": 4, "num_stages": 2}


def make_shapes():
    return ((1, 128, 256),) + tuple((m, n, k) for m in BATCH_SIZES for n, k in WEIGHT_SHAPES)


def metrics_pass(metrics):
    numbers = (metrics.get("relative_mean_abs_error"), metrics.get("max_abs_error"))
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in numbers):
        return False
    return numbers[0] < RELATIVE_MAE_LIMIT and all(
        metrics.get(key) is True for key in ("actual_finite", "reference_finite", "allclose"))


def verify_helper(path=HELPER):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != HELPER_SHA256:
        raise ValueError(f"exact-image helper hash mismatch: {digest}")
    return digest


def run_probe(evaluate, emit):
    records = ()
    for shape in make_shapes():
        emit({"event": "case_start", "shape_mnk": shape})
        try:
            metrics = evaluate(shape)
            failed = [name for name in ("triton", "cutlass") if not metrics_pass(metrics[name])]
            record = {"shape_mnk": shape, "status": "failed" if failed else "ok",
                      "metrics": metrics}
            failure = "numerical gate failed: " + ", ".join(failed) if failed else None
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            record = {"shape_mnk": shape, "status": "error", "error": failure}
        records = (*records, record)
        emit({"event": "case_result", **record})
        if failure:
            return {"ok": False, "cases": records, "failure": failure}
    return {"ok": True, "cases": records, "failure": None}


def _finite_number(value):
    number = float(value)
    return number if math.isfinite(number) else None


def tensor_metrics(torch, actual, reference):
    actual_f32, reference_f32 = actual.float(), reference.float()
    difference = (actual_f32 - reference_f32).abs()
    denominator = reference_f32.abs().mean()
    relative = difference.mean() / denominator if float(denominator) > 0 else difference.mean()
    return {
        "relative_mean_abs_error": _finite_number(relative),
        "max_abs_error": _finite_number(difference.max()),
        "actual_finite": bool(torch.isfinite(actual).all()),
        "reference_finite": bool(torch.isfinite(reference).all()),
        "allclose": bool(torch.allclose(actual_f32, reference_f32,
                                         rtol=POINTWISE_RTOL, atol=POINTWISE_ATOL)),
        "relative_mae_limit": RELATIVE_MAE_LIMIT,
        "pointwise_rtol": POINTWISE_RTOL, "pointwise_atol": POINTWISE_ATOL,
    }


def fp32_reference(torch, a, b, a_scale, b_scale):
    """Dequantize independently of either kernel, with TF32 disabled by caller."""
    k, n = a.shape[1], b.shape[0]
    a_dequantized = a.float() * a_scale.repeat_interleave(128, dim=1)[:, :k]
    b_scales = b_scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    b_dequantized = b.float() * b_scales[:n, :k]
    return (a_dequantized @ b_dequantized.T).to(torch.bfloat16)


def cuda_evaluator(seed):
    verify_helper()
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.kernels.linear.scaled_mm.cutlass import cutlass_scaled_mm

    capability = torch.cuda.get_device_capability(0)
    if capability != (11, 0):
        raise RuntimeError(f"probe requires actual SM110, got {capability}")
    if not ops.cutlass_scaled_mm_supports_block_fp8(110):
        raise RuntimeError("pinned native extension rejects SM110 block FP8")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = importlib.util.spec_from_file_location("pinned_fp8_benchmark", HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    def evaluate(shape):
        m, n, k = shape
        torch.manual_seed(seed)
        fp8 = torch.float8_e4m3fn
        bound = torch.finfo(fp8).max
        a = ((torch.rand((m, k), device="cuda") - 0.5) * (2 * bound)).to(fp8)
        b = ((torch.rand((n, k), device="cuda") - 0.5) * (2 * bound)).to(fp8)
        # Production CUTLASS requests column-major activation-scale storage.
        a_scale = (0.001 + torch.rand((k // 128, m), device="cuda") * 0.009).T
        b_scale = 0.001 + torch.rand((n // 128, k // 128), device="cuda") * 0.009
        reference = fp32_reference(torch, a, b, a_scale, b_scale)
        torch.cuda.synchronize()
        triton_output = helper.w8a8_block_matmul(
            a, b, a_scale, b_scale, [128, 128], dict(DEFAULT_CONFIG), torch.bfloat16)
        torch.cuda.synchronize()
        triton_metrics = tensor_metrics(torch, triton_output, reference)
        if not metrics_pass(triton_metrics):
            return {"triton": triton_metrics, "cutlass": {"skipped": "control failed"}}
        cutlass_output = cutlass_scaled_mm(a, b, a_scale, b_scale, [128, 128], torch.bfloat16)
        torch.cuda.synchronize()
        return {"triton": triton_metrics,
                "cutlass": tensor_metrics(torch, cutlass_output, reference)}

    return evaluate


def emit_json(record):
    print(json.dumps(record, allow_nan=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run GPU correctness checks explicitly")
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if not args.execute:
        emit_json({"event": "dry_plan", "shapes": make_shapes(), "seed": args.seed,
                   "helper": str(HELPER), "helper_sha256": HELPER_SHA256})
        return 0
    try:
        evaluate = cuda_evaluator(args.seed)
        result = run_probe(evaluate, emit_json)
    except Exception as exc:
        result = {"ok": False, "cases": (), "failure": f"{type(exc).__name__}: {exc}"}
    emit_json({"event": "probe_result", **result})
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

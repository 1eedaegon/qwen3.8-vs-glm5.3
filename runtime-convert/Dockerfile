# NVFP4 safetensors -> GGUF converter, same llama.cpp commit as runtime/Dockerfile.
# Separate folder so the server image fingerprint (runtime/) does not change.
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:38c2598ded0fd3ed2b0b13351543fde493faba43ae580f81f0a9ab58d76fdd2d AS convert
RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates python3 python3-venv && rm -rf /var/lib/apt/lists/*
ARG LLAMA_COMMIT=13ec8f614cfef964fe97bbf872bc436dbc484a1f
RUN git init /src && cd /src && \
    git remote add origin https://github.com/ggml-org/llama.cpp.git && \
    git fetch --depth 1 origin "$LLAMA_COMMIT" && git checkout --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "$LLAMA_COMMIT"
RUN python3 -m venv /venv && /venv/bin/pip install --no-cache-dir \
    -r /src/requirements/requirements-convert_hf_to_gguf.txt
ENTRYPOINT ["/venv/bin/python", "/src/convert_hf_to_gguf.py"]
# Patch (recorded as factor converter_patch): gguf-py's quantize() has no branch for
# F8_E4M3, so tensors the converter *preserves* as FP8 (the Qwen3.8 PLE table) raise
# NotImplementedError when written. Chunks arrive as FP8 bytes or as values decoded
# from FP8 (numpy has no fp8); bytes pass through, values are re-encoded (exact).
RUN python3 - <<'PY'
from pathlib import Path
p = Path("/src/gguf-py/gguf/quants.py")
s = p.read_text()
old = "    elif (q := _type_traits.get(qtype)) is not None:\n        return q.quantize(data)\n"
new = ("    elif qtype.name == \"F8_E4M3\":\n"
       "        if data.dtype.itemsize == 1:\n"
       "            return data.view(np.uint8)  # already FP8 E4M3 bytes\n"
       "        import torch  # values decoded from FP8: re-encoding is exact\n"
       "        src = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))\n"
       "        enc = src.to(torch.float8_e4m3fn)\n"
       "        if not torch.equal(enc.float(), src):  # not FP8 codes (e.g. scaled): refuse, never round silently\n"
       "            raise QuantError('F8_E4M3 passthrough: values are not exact FP8 codes')\n"
       "        return enc.view(torch.uint8).numpy()\n"
       + old)
assert old in s, "quantize() layout changed"
p.write_text(s.replace(old, new, 1))
print("patched", p)
PY

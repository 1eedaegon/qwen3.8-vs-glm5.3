FROM lmsysorg/sglang:nightly-dev-cu13-20261103-797af717
COPY sglang-fp4local.patch /tmp/sglang-fp4local.patch
WORKDIR /sgl-workspace/sglang
RUN test "$(git rev-parse HEAD)" = "797af7170f34dd4cb9e397e0038c52371ef5e050" && git apply --check /tmp/sglang-fp4local.patch && git apply /tmp/sglang-fp4local.patch && python3 -m compileall -q python/sglang/srt/layers/quantization/nvfp4_csf.py

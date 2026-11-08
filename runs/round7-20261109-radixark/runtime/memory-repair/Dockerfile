# Local tag verified against sha256:926f850547287dc42334a4f8803ce5a48a98b1f8d9d8f938b0ad30184a8862ff before build.
FROM thorbench-sglang:797af717-fp4local-r7
COPY sglang-cutlass-deferred-scales.patch /tmp/sglang-cutlass-deferred-scales.patch
RUN cd /sgl-workspace/sglang && \
    echo 'f929de144a5819e6ffe30a9eb01c89d87f7b44c5883bb690092f60a4d18bc96b  python/sglang/srt/layers/quantization/modelopt_quant.py' | sha256sum -c - && \
    git apply --check /tmp/sglang-cutlass-deferred-scales.patch && \
    git apply /tmp/sglang-cutlass-deferred-scales.patch && \
    echo '980390cf028ea22e630916d6b528f92ca9a17ba6f35105f74e650dbebb5a329d  python/sglang/srt/layers/quantization/modelopt_quant.py' | sha256sum -c -
LABEL thorbench.round="7" thorbench.repair="defer-cutlass-nvfp4-swizzled-scales"

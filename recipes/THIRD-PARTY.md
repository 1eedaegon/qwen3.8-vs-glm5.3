# Provenance and third-party components

These recipes assemble public inference components. They do not represent new model training or original CUDA acceleration kernels.

- **vLLM:** [upstream](https://github.com/vllm-project/vllm), Apache-2.0. Images are pinned in each launcher. Qwen's launcher downloads fixed upstream/NemoClaw changes and checks their hashes before applying them.
- **Qwen Thor patches:** [NemoClaw-Thor](https://github.com/pastoriomarco/NemoClaw-Thor). Exact revisions, source URLs and hashes are embedded in `qwen/run.sh`; the bootstrap also retains the upstream license in the container. See the corresponding source revision for license terms.
- **Inkling Thor patches and image:** [Mjolnir release 2026.11.25](https://github.com/GoBrrr-ai/mjolnir/releases/tag/release-2026.11.25), revision `3d9c0f1b89f212767a9300f101bf9aec82742d0a`. Image labels declare Apache-2.0 AND BSD-3-Clause. The image contains the upstream patch notices under `/usr/share/doc/mjolnir/patches`. This bundle references that image and does not redistribute its binaries.
- **Inkling checkpoint:** [Thinking Machines model repository](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0 as declared in the pinned model card. Original model/license terms govern downloaded weights.
- **Qwen checkpoint:** [NVIDIA model repository](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local). Consult the model card and referenced original-model license before redistribution. This bundle downloads weights directly from the provider; it does not include them.
- **CUDA / NVIDIA libraries:** proprietary components supplied through the upstream containers; NVIDIA's terms apply. These recipes do not modify host drivers.
- **Humming:** [upstream](https://github.com/vllm-project/humming). The additional container-local patch only supplies a Thor specification fallback when the device-info bandwidth is nonpositive; source and patched hashes are recorded. Related prior unified-memory reporting issue: [vLLM#49554](https://github.com/vllm-project/vllm/issues/49554). The current patch targets a newer CUDA device-info path, not the old NVML implementation from that issue.

References: [vLLM Inkling recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini), [SM110 kernel support PR](https://github.com/vllm-project/vllm/pull/69167), [CUDA minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).

The recipe/bootstrap code in this publication bundle uses [Apache-2.0](LICENSE). This applies to this bundle's glue code and documentation; it does not relicense downloaded models, upstream patches, container images or proprietary NVIDIA libraries. Their own licenses remain applicable.

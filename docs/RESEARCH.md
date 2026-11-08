# 조사 기록 (2026-11-04)

구현 전 GitHub repo/code search, 공식 런타임 문서, PyPI httpx 목록을 확인했다.
모델 런타임 자체를 재구현하거나 외부 레시피 코드를 복사하지 않고 httpx transport를 채택했다.

| 출처 | 설계에 반영한 내용 |
|---|---|
| [Qwen 공식 repository](https://github.com/QwenLM/Qwen3.8-Flash-Next) | 125B 본체 + 51B n-gram, 활성 6B, hybrid attention |
| [vLLM Qwen recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next) | NVFP4, MTP, FP8 KV, 대형 GPU용 공식 예시와 Thor 구분 |
| [NVIDIA Qwen NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | prequantized checkpoint 제공; GGUF와 별도 artifact |
| [Z.ai GLM model](https://huggingface.co/zai-org/GLM-5.3-Flash) | 정확한 공식 모델명/아키텍처 식별 |
| [SGLang GLM cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx) | 320B/18B active, hybrid KDA/MLA/DSA, MTP, GPU별 recipe |
| [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | native tokenize/completion, timings, load-mode/lazy-mode, MoE cache, draft-mtp |
| [vLLM CLI](https://docs.vllm.ai/en/latest/cli/serve/) | disable-prefix-caching, MoE backend, hybrid-state cache 구분 |
| [Spark PLE recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark) | 구현 작성자 사례: mmap 패치, prepared PLE, engram cpu_offload, mp executor. Thor 검증 근거는 아님 |
| [Thor power guide](https://docs.nvidia.com/jetson/archives/r38.2/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonThor.html) | 전원 모드/클럭 기록 |
| [NVIDIA Thor inference blog](https://developer.nvidia.com/blog/unlock-faster-smarter-edge-models-with-7x-gen-ai-performance-on-nvidia-jetson-agx-thor/) | NVFP4 하드웨어와 실제 모델/런타임 성능 구분 |
| [TensorRT Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM) | 새 MoE 아키텍처 지원은 별도 확인 필요 |
| [Qwen GGUF files](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main) | README의 파일 크기는 HF tree API `size` 합계 |
| [GLM GGUF files](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/tree/main) | 동일 방식; 실제 mixed-bit 파일 크기가 단순 parameter×bits보다 큼 |

수치 해석: 320e9 × 4/8 / 2^30 ≈149 GiB는 GLM의 이상적인 raw 4bit 하한이다.
scales, 일부 고정밀 tensor, vision/MTP, runtime을 포함하는 GGUF 크기와는 다르다.
Spark에서 보고된 처리량을 Thor 예상 실측값으로 옮겨 쓰지 않았다.

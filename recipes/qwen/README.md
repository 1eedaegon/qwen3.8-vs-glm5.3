# Qwen on Thor

```sh
sh run.sh
```

Endpoint: `http://localhost:18090/v1`, model alias: `qwen`.

This uses the public vLLM image at digest `sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e`. The container downloads and verifies pinned public patches, then applies them at startup. No image build is performed. Runtime preparation is required; this is not an unmodified upstream vLLM command.

Model: `nvidia/Qwen3.8-Flash-Next-FP4-Local`, revision `b9ce18a6887e18c089fdea8509a33e63429a3300`. About95.24GiB of model files, about 24.48GiB local image size, plus download reserve and compilation cache. The original model weights are not fine-tuned or re-quantized by this recipe.

`balanced` uses MTP3/batch 8192; `THOR_PROFILE=responsive sh run.sh` selects batch 4096. Both use 8GiB KV and 0.5GiB PLE offload. The configuration is text-only. To disable thinking, set `chat_template_kwargs.enable_thinking=false` per request.

```sh
curl http://localhost:18090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"한국어로 짧게 인사해줘."}],"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

The underlying launcher passed actual Thor GPU startup, conversation history, four-turn file-read/edit/test tool integration, shutdown and memory recovery on 2026-11-21. Startup with prepared weights and cached compilation took 306.67s in one observation; this is not TTFT or a fresh-download measurement. The separate portable image had a cold compilation startup of 815.73s. These different runs must not be presented as one benchmark.

The public wrapper adds configurable container name, bind address, port and data directory; its embedded runtime preparation payload is unchanged from that validated launcher. The complete 95GiB download was not repeated from an empty disk, and this was not tested on a second factory-new Thor. [Verification summary](validation.json).

[Shared usage](../README.md) · [Sources](../THIRD-PARTY.md)

# Qwen and Inkling recipes for Jetson AGX Thor

Two standalone Docker launchers for a 128GB Jetson AGX Thor with NVIDIA Container Runtime installed. No host Python, Nix, repository mount, or local image build is required. Copy the relevant `run.sh`, or copy its entire Docker command including the Python heredoc into a shell. A short `sh` command requires that file to have been downloaded first.

| Recipe | Model | Defaults | Validation |
|---|---|---|---|
| [Qwen](qwen/README.md) | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | MTP3, batch 8192, KV8GiB, text-only | GPU chat/tool integration passed 2026-11-21; prepared weights reused |
| [Inkling](inkling/README.md) | `thinkingmachines/Inkling-2-Mini` | 32K context, C1, batch 2048, KV8GiB, text-only | Baseline and DSpark GPU chat/tool integration passed 2026-11-26; shutdown memory caveat below |

Run one server at a time. These scripts do not stop other services for you.

```sh
sh qwen/run.sh
# Or, after stopping Qwen:
sh inkling/run.sh
```

The default data directories are relative to your current working directory, not the script directory. Downloads and compilation caches survive container removal. Images and model revisions are pinned; model files are checked against SHA256. Model preparation requires the remaining download size plus 10GiB of free space; Docker image storage is additional.

By default, ports bind to the host loopback interface. To connect from another machine on your trusted LAN:

```sh
THOR_BIND=0.0.0.0 sh inkling/run.sh
```

The API has no authentication in these local recipes. Use a protected network or authenticated reverse proxy before exposing it beyond your trusted LAN. Both servers listen on `0.0.0.0:8000` inside their containers.

| Variable | Qwen default | Inkling default |
|---|---|---|
| `THOR_NAME` | `thor-qwen` | `thor-inkling` |
| `THOR_PORT` | `18090` | `18091` |
| `THOR_BIND` | `127.0.0.1` | `127.0.0.1` |
| `THOR_DATA` | `$PWD/qwen-data` | `$PWD/inkling-data` |
| `THOR_PROFILE` | `balanced` | `baseline` |

Stop with `docker stop --time 120 thor-qwen` or `docker stop --time 120 thor-inkling`. The launchers monitor host `MemAvailable` and stop their own server if it falls below 8GiB. This is a polling guard, not a guarantee against every allocation spike. Unified memory measurements are host-wide and should not be reported as model-only VRAM.

**Inkling shutdown caveat:** the test container and inference processes were removed, but host available memory did not return to its pre-experiment level within45s. It remained around83–84GiB, compared with about111GiB before model experiments. The final baseline restart still had about79.7GiB available at its lowest startup point. The cause of the retained host memory is unresolved; this is not a verified claim of complete memory recovery or production endurance. ComfyUI remained running throughout and was not reconfigured.

This directory is prepared for separate publication under Apache-2.0. It contains no model weights or private experiment logs. No new public repository or image registry has been created by this packaging step. See [provenance and third-party notices](THIRD-PARTY.md). Verify the packaged files with `sha256sum -c SHA256SUMS` before use.

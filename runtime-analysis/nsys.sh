#!/usr/bin/env bash
# Real-clock kernel timeline for llama.cpp decode (tg) and a 4-token step (pp4 ~ MTP verify).
# Same safety as profile.sh: campaign paused, one model at a time, caches dropped, GPU checked.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); OUT=$ROOT/runs/analysis/nsys; mkdir -p "$OUT"
PY=$(cat $ROOT/runs/campaign/campaign.pid)
resume() { kill -CONT "$PY" 2>/dev/null; echo "resumed campaign pid=$PY $(date -Is)"; }
trap resume EXIT
kill -STOP "$PY" && echo "paused campaign pid=$PY $(date -Is)"
# Never overlap a benchmark server: only the checkpoint download and the agent-app may be running.
busy=$(docker ps --no-trunc --format '{{.Names}} {{.Command}}' | grep -v -E '^agent-app |snapshot_download' || true)
[ -n "$busy" ] && { echo "refusing: containers running: $busy"; exit 3; }
STORE=$HOME/.cache/thorbench/models
QWEN=$(ls $STORE/qwen/iq3/*/UD-IQ3_XXS/*00001-of-*.gguf); GLM=$(ls $STORE/glm/iq1/*/UD-IQ1_S/*00001-of-*.gguf)
dock() { env -u LD_LIBRARY_PATH docker run --rm --runtime=nvidia --cap-add=SYS_ADMIN --label thorbench.managed=true \
           --shm-size=1g -v $STORE:$STORE:ro -v $OUT:/out --entrypoint "$1" thorbench-analysis:13ec8f6-nsys "${@:2}"; }
settle() { sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; sleep 20; grep MemAvailable /proc/meminfo; nvidia-smi -L >/dev/null || { echo "GPU unhealthy"; exit 2; }; }
for spec in "qwen:$QWEN:none" "glm:$GLM:dio"; do
  IFS=: read -r name model lm <<<"$spec"
  for shape in "tg:-p 0 -n 32" "pp4:-p 4 -n 0 -r 8"; do
    IFS=: read -r tag args <<<"$shape"
    [ -s "$OUT/$name-$tag.kern.csv" ] && continue
    settle; echo "== $name nsys $tag"
    dock bash -c "nsys profile -t cuda --cuda-graph-trace=node -o /out/$name-$tag --force-overwrite true \
        /src/build/bin/llama-bench -m $model -ngl 99 -fa 1 -lm $lm $args -o jsonl > /out/$name-$tag.bench.jsonl \
      && nsys stats -q --report cuda_gpu_trace --format csv -o /out/$name-$tag.kern /out/$name-$tag.nsys-rep \
      && nsys stats -q --report cuda_api_trace --format csv -o /out/$name-$tag.api /out/$name-$tag.nsys-rep \
      && mv /out/$name-$tag.kern_cuda_gpu_trace.csv /out/$name-$tag.kern.csv && mv /out/$name-$tag.api_cuda_api_trace.csv /out/$name-$tag.api.csv \
      && rm -f /out/$name-$tag.sqlite" > "$OUT/$name-$tag.log" 2>&1; echo "exit $?"
  done
done
echo "done $(date -Is)"

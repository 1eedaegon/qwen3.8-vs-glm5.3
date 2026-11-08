#!/usr/bin/env bash
# Decomposition measurements for llama.cpp decode (docs/ANALYSIS.md):
#  A. step time vs tokens per step (llama-bench pp1/2/4/8, tg)  -> MTP verify cost, fixed cost
#  B. per-kernel GPU time for decode steps (ncu)               -> kernel count, weight vs small kernels, gaps
# The campaign orchestrator is paused (SIGSTOP; its download container keeps running) so no
# benchmark server overlaps; it is always resumed on exit. One model at a time; caches dropped between.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); OUT=$ROOT/runs/analysis/profile; mkdir -p "$OUT"
PY=$(cat $ROOT/runs/campaign/campaign.pid)
resume() { [ -n "${PY:-}" ] && kill -CONT "$PY" 2>/dev/null; echo "resumed campaign pid=$PY $(date -Is)"; }
trap resume EXIT
[ -n "$PY" ] && kill -STOP "$PY" && echo "paused campaign pid=$PY $(date -Is)"
STORE=$HOME/.cache/thorbench/models
QWEN=$(ls $STORE/qwen/iq3/*/UD-IQ3_XXS/*00001-of-*.gguf); GLM=$(ls $STORE/glm/iq1/*/UD-IQ1_S/*00001-of-*.gguf)
dock() { env -u LD_LIBRARY_PATH docker run --rm --runtime=nvidia --cap-add=SYS_ADMIN --label thorbench.managed=true \
           --shm-size=1g -v $STORE:$STORE:ro -v $OUT:/out --entrypoint "$1" thorbench-analysis:13ec8f6 "${@:2}"; }
settle() { sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; sleep 20; grep MemAvailable /proc/meminfo; nvidia-smi -L >/dev/null || { echo "GPU unhealthy"; exit 2; }; }
for spec in "qwen:$QWEN:none" "glm:$GLM:dio"; do
  IFS=: read -r name model lm <<<"$spec"; settle
  if [ ! -s "$OUT/$name-steps.jsonl" ]; then echo "== $name A step-time"; dock /src/build/bin/llama-bench -m "$model" -ngl 99 -fa 1 -lm "$lm" -p 1,2,4,8 -n 0 -r 5 -o jsonl > "$OUT/$name-steps.jsonl" 2> "$OUT/$name-steps.err"; echo "exit $?"
  dock /src/build/bin/llama-bench -m "$model" -ngl 99 -fa 1 -lm "$lm" -p 0 -n 64 -r 3 -o jsonl >> "$OUT/$name-steps.jsonl" 2>> "$OUT/$name-steps.err"; echo "exit $?"
  settle; fi
  for shape in "tg:-p 0 -n 3" "pp4:-p 4 -n 0"; do
    IFS=: read -r tag args <<<"$shape"
    [ -s "$OUT/$name-ncu-$tag.csv" ] && grep -q gpu__time_duration "$OUT/$name-ncu-$tag.csv" && continue
    echo "== $name B ncu $tag"
    dock timeout 2400 ncu --clock-control none --cache-control none --metrics gpu__time_duration.sum --csv --print-units base \
      /src/build/bin/llama-bench -m "$model" -ngl 99 -fa 1 -lm "$lm" $args -r 1 --no-warmup -o jsonl \
      > "$OUT/$name-ncu-$tag.csv" 2> "$OUT/$name-ncu-$tag.err"; echo "exit $?"
    settle
  done
done
echo "done $(date -Is)"

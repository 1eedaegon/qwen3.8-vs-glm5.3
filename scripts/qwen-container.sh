#!/bin/sh
set -eu
recipe_root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
export PYTHONPATH="$recipe_root${PYTHONPATH:+:$PYTHONPATH}"
if [ "$#" -eq 0 ]; then
    set -- balanced
fi
exec "${THORBENCH_PYTHON:-python3}" -m thorbench.packaged_qwen "$@"

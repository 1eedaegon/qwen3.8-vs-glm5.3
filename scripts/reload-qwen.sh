#!/bin/sh
set -eu
THOR_ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
export PYTHONPATH="$THOR_ROOT"
exec python3 -m thorbench.local_model reload qwen "$@"

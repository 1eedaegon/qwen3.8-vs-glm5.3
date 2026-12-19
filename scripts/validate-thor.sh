#!/usr/bin/env bash
set -euo pipefail
validation_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$validation_root${PYTHONPATH:+:$PYTHONPATH}"
exec "${THORBENCH_PYTHON:-python3}" -m thorbench.validation "$@"

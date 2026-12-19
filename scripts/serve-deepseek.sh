#!/bin/sh
# Start the locally validated DeepSeek profile; Ctrl+C releases memory.
set -eu
SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(dirname -- "$SCRIPT_DIR")
exec python3 - "$ROOT" "$@" <<'PY'
import json
import os
from pathlib import Path
import sys

root=Path(sys.argv[1])
base=root/'runs/deepseek-opt-20261110'
if not (base/'selected-profile.json').is_file():
    raise SystemExit('DeepSeek profile is not selected yet; finish the local benchmark first.')
reference=root/'runs/round6-20261108-dflash/configs/qwen-dflash-q8-n2.config.json'
python=json.loads(reference.read_text())['runtimes']['llama']['command'][0]
command=[python,str(base/'harness/serve.py'),*sys.argv[2:]]
os.execve(python,command,{**os.environ,'PYTHONPATH':str(root)})
PY

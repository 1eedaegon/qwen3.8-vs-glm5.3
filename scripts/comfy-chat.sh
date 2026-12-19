#!/bin/sh
set -eu
THOR_ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
THOR_PYTHON=/nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python
cd "$THOR_ROOT"
exec "$THOR_PYTHON" -m thorbench.comfy_gateway "$@"

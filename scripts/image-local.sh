#!/bin/sh
set -eu
THOR_ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
export PYTHONPATH="$THOR_ROOT"
exec /nix/store/jfx4azjqw2faq3fqdxn18nz6llbcj5pf-python3-3.13.12-env/bin/python \
    -m thorbench.image_local "$@"

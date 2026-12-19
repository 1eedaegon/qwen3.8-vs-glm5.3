#!/bin/sh
set -eu
THOR_ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
THOR_CHAT_CACHE="$HOME/.cache/thorbench/browser-chat"
THOR_CHAT_HASH=75ee8d2f0b70c2338af2cfced9587e41357aaec78f2aa0452d5ad688edf96382
if [ ! -f "$THOR_CHAT_CACHE/$THOR_CHAT_HASH/index.html" ] ||
   [ ! -f "$THOR_CHAT_CACHE/runtime/node_modules/vite/bin/vite.js" ]; then
    echo 'Browser chat assets are missing; see docs/BROWSER-CHAT.md.' >&2
    exit 1
fi
if [ "$#" -ne 0 ]; then
    echo 'Usage: sh scripts/browser-chat.sh' >&2
    exit 1
fi
echo 'Qwen browser chat: listening on 127.0.0.1:18780; open http://127.0.0.1:18780'
exec node "$THOR_CHAT_CACHE/runtime/node_modules/vite/bin/vite.js" preview \
    --config "$THOR_ROOT/scripts/browser-chat.config.mjs"

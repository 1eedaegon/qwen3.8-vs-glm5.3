#!/usr/bin/env bash
# Thor one-shot benchmark launcher. The full run takes many hours, so `start`
# detaches it from the terminal (setsid + nohup); closing SSH does not stop it.
#
#   scripts/oneshot.sh plan          # quant selection only (no GPU, no download)
#   scripts/oneshot.sh smoke         # GPU probe + server build + tiny model (foreground)
#   scripts/oneshot.sh start         # full run in background; rerun to resume
#   scripts/oneshot.sh status        # alive?, downloads, last log lines
#   scripts/oneshot.sh logs          # follow the log
#   scripts/oneshot.sh stop          # graceful stop (servers/containers cleaned up)
#   scripts/oneshot.sh campaign      # after the one-shot: NVFP4/Q4/IQ2 + one regression pass
#
# Extra arguments are passed to the pipeline, e.g. `start --skip-full`.
# THORBENCH_OUT overrides the result directory (default: runs/oneshot).
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
out="${THORBENCH_OUT:-$project/runs/oneshot}"
pidfile="$out/oneshot.pid"
log="$out/oneshot.log"
action="${1:-status}"
shift || true

running() {
    [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null
}

case "$action" in
    plan)
        exec nix run "$project#oneshot" -- --plan-only --out "$out-plan" "$@" ;;
    smoke)
        exec nix run "$project#oneshot" -- --smoke-only --out "$out-smoke" "$@" ;;
    start)
        if running; then
            echo "already running (pid $(cat "$pidfile")); use: $0 status" >&2
            exit 1
        fi
        mkdir -p "$out"
        printf '\n=== start %s ===\n' "$(date -Is)" >>"$log"
        setsid nohup nix run "$project#oneshot" -- --out "$out" "$@" >>"$log" 2>&1 </dev/null &
        echo $! >"$pidfile"
        echo "started pid $! ; log: $log ; report at the end: $out/report.md" ;;
    campaign)
        # Phase B + regression (docs/EXPERIMENTS.md). Waits for the running one-shot
        # to finish, then starts detached; rerun to resume.
        camp="$project/runs/campaign"
        mkdir -p "$camp"
        if [[ -f "$camp/campaign.pid" ]] && kill -0 "$(cat "$camp/campaign.pid")" 2>/dev/null; then
            echo "campaign already queued/running (pid $(cat "$camp/campaign.pid"))" >&2
            exit 1
        fi
        printf '\n=== queued %s ===\n' "$(date -Is)" >>"$camp/campaign.log"
        setsid nohup bash -c '
            while [[ -f "$1" ]] && kill -0 "$(cat "$1")" 2>/dev/null; do sleep 60; done
            echo "=== start $(date -Is) ==="
            exec nix run "$2#campaign" -- --main "$3" --out "$4"
        ' _ "$pidfile" "$project" "$out" "$camp" >>"$camp/campaign.log" 2>&1 </dev/null &
        echo $! >"$camp/campaign.pid"
        echo "campaign queued (pid $!); starts when the one-shot finishes; log: $camp/campaign.log" ;;
    diag)
        # Extended connection-drop diagnosis; waits for a running campaign first.
        camp="$project/runs/campaign"
        printf '\n=== diag queued %s ===\n' "$(date -Is)" >>"$camp/campaign.log"
        setsid nohup bash -c '
            while [[ -f "$1" ]] && kill -0 "$(cat "$1")" 2>/dev/null; do sleep 60; done
            echo "=== diag start $(date -Is) ==="
            exec nix run "$2#campaign" -- --main "$3" --out "$4" --diag-only
        ' _ "$camp/campaign.pid" "$project" "$out" "$camp" >>"$camp/campaign.log" 2>&1 </dev/null &
        echo "diag queued (pid $!) after the campaign" ;;
    status)
        if running; then echo "RUNNING pid $(cat "$pidfile")"; else echo "NOT RUNNING"; fi
        [[ -f "$out/downloads.json" ]] && { echo "--- downloads"; cat "$out/downloads.json"; }
        [[ -f "$out/failure.json" ]] && { echo "--- failure"; cat "$out/failure.json"; }
        [[ -f "$log" ]] && { echo "--- log tail"; tail -n 15 "$log"; } ;;
    logs)
        exec tail -n 50 -f "$log" ;;
    stop)
        if running; then
            kill -TERM "$(cat "$pidfile")"
            echo "SIGTERM sent; the current server is stopped and its container removed."
        else
            echo "not running"
        fi ;;
    *)
        sed -n '2,13p' "$0"
        exit 2 ;;
esac

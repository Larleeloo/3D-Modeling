#!/bin/bash
# restart.sh [states=...] [items=...] [max=3] [renders=2]
#
# Start whatever of the pixel-art pipeline is not running - the cloth bakes
# (resuming: only the caches that are not whole) and the scheduler (renders
# and draws, resuming from the files) - detached, so it carries on after this
# shell ends. Run it again after a container restart, which stops them all.
# Logs: $WORK/logs (default /tmp/pixel_work/logs): pipeline.log, bakeN.log,
# render/<item>.log, draw/<items>.log. Settings: see tools/pipeline.py.
HERE=$(cd "$(dirname "$0")" && pwd)
BPY=${BPY:-/opt/bpy52/bin/python}
export WORK=${WORK:-/tmp/pixel_work}
mkdir -p "$WORK/logs"
"$BPY" "$HERE/pipeline.py" bake "$@" >> "$WORK/logs/pipeline.log" 2>&1
if ! ps -eo args | grep -v grep | grep -q "pipeline.py run"; then
  setsid nohup "$BPY" "$HERE/pipeline.py" run "$@" < /dev/null >> "$WORK/logs/pipeline.log" 2>&1 &
  echo "scheduler started (log: $WORK/logs/pipeline.log)"
else
  echo "scheduler already running"
fi

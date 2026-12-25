#!/bin/bash
# Runs one card job: card_run.sh eth|plain TIMEOUT-SECONDS LOG SCRIPT ARGS... Ends it with TERM as soon as TT_FATAL or a hang shows up in the log.
R=$(cd "$(dirname "$0")/.." && pwd); cd $R; M=$1 T=$2 LOG=$3; shift 3
source tools/run_env.sh $M || exit 1; . tools/python.sh
timeout -s TERM $T $PY -B "$@" > "$LOG" 2>&1 & P=$!
while kill -0 $P 2>/dev/null; do
  if grep -qE 'TT_FATAL|is hung|board should be reset' "$LOG"; then echo "fatal error, stopping"; grep -m3 -E 'TT_FATAL|is hung|board should be reset' "$LOG" | cut -c1-250; kill -TERM $P; break; fi; sleep 0.5; done
wait $P; E=$?; [ $E = 0 ] || echo "exit $E"; exit $E

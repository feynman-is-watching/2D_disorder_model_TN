#!/usr/bin/env bash
# Record the peak resident memory (VmHWM, kB) of every bond-disorder run_peps process every 5 minutes until none is left.
# Run on karax from the repository root: nohup scripts/pilot_rss_sampler.sh >> data/peps_bond/logs/pilot_rss.log 2>&1 &
PATTERN='python scripts/run_peps.py --L [0-9]* --bond-W'
while pgrep -f "$PATTERN" > /dev/null; do
  for pid in $(pgrep -f "$PATTERN"); do
    a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--L ([0-9]+) --bond-W ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/L\1 W\2 r\3 D\4/')
    h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
    [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
  done
  sleep 300
done

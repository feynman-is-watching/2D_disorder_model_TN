#!/usr/bin/env bash
# Stop the step-D pilot (scripts/pilot_D.sh) and its follow-up (scripts/pilot_D_followup.sh) on this host: the drivers, their xargs, and the 6x6/8x8 run_peps processes.
# Finished NPZ files are kept; re-running scripts/pilot_D.sh resumes (finished files are skipped).
pkill -f 'scripts/pilot_D.sh' && echo "stopped pilot_D.sh driver"
pkill -f 'scripts/pilot_D_followup.sh' && echo "stopped pilot_D_followup.sh (FAIL redo + 6x6 eta 1.5, 3 refinement, 2026-11-09)"
pkill -f 'xargs -P .* run_peps' 2>/dev/null
pkill -f 'run_peps.py --L [68] ' && echo "stopped run_peps 6x6/8x8 processes"
sleep 1
ps -eo pid,etime,args | grep -E 'run_peps|pilot_D' | grep -v grep || echo "no pilot processes left"

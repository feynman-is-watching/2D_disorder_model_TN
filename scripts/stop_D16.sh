#!/usr/bin/env bash
# User-run stop for the D = 16 part of the 4x4 step-D benchmark on karax (the chain data/peps/run_D_full.sh
# starts it automatically after the D <= 8 runs). Completed files are kept; re-running bench_D_L4.sh skips them.
#   ssh karax 'bash -lc "~/projects/TN_entanglement/scripts/stop_D16.sh"'
pkill -f "run_D_full.sh" 2>/dev/null
pkill -f "bench_D_L4.sh" 2>/dev/null
pkill -f "run_peps.py --L 4 .*--D 16" 2>/dev/null
sleep 1
echo "remaining D=16 processes: $(pgrep -fc 'run_peps.py --L 4 .*--D 16')"

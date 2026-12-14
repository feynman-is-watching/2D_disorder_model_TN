#!/usr/bin/env bash
# Stop the bond-disorder runs started by scripts/pilot_bond.sh or scripts/bench_D_bond.sh on this host (user runs it).
# Finished NPZ files are kept; rerunning the driver resumes (finished files are skipped).
pkill -f 'scripts/queue_rerun_bond_L5.sh' && echo "stopped the queued rerun of the 5x5 W = 1, r = 0 run"
pkill -f 'scripts/queue_bench_D_bond_L5.sh' && echo "stopped the 5x5 queue (it would otherwise start the 5x5 benchmark when the GPU is free)"
pkill -f 'scripts/pilot_bond.sh' && echo "stopped pilot_bond.sh driver"
pkill -f 'scripts/bench_D_bond.sh' && echo "stopped bench_D_bond.sh driver"
pkill -f 'xargs -P .*--bond-W' 2>/dev/null   # only the xargs of the bond-disorder drivers
pkill -f 'run_peps.py --L [0-9]* --bond-W' && echo "stopped bond-disorder run_peps processes"
pkill -f 'run_exact.py --L [0-9]* --hx [0-9.]* --bond-W' && echo "stopped bond-disorder run_exact processes"
sleep 1
ps -eo pid,etime,args | grep -E 'bond-W|pilot_bond|bench_D_bond|queue_bench_D_bond|queue_rerun_bond' | grep -v grep || echo "no bond-disorder processes left"

#!/usr/bin/env bash
# Stop the 5x5 new-landscape benchmark started by scripts/bench_D_mix_L5b.sh on this host (the user runs it on karax).
# Finished NPZ files are kept; rerunning the driver resumes (finished files are skipped).
pkill -f 'scripts/bench_D_mix_L5b.sh' && echo "stopped the bench_D_mix_L5b.sh driver (and its exact queue and memory sampler)"
pkill -f 'xargs -P [0-9]* -n 3 bash -c peps_job' 2>/dev/null
pkill -f 'run_peps.py --L 5 --bond-W [0-9.]* --eta [0-9.]* .*--out data/peps_mix' && echo "stopped the 5x5 run_peps processes of this benchmark"
pkill -f 'run_exact.py --L 5 --hx [0-9.]* --bond-W [0-9.]* .*--out data/exact_mix' && echo "stopped the 5x5 run_exact process of this benchmark"
sleep 1
ps -eo pid,etime,args | grep -E 'bench_D_mix_L5b|run_peps.py --L 5 --bond-W|run_exact.py --L 5 --hx' | grep -v grep || echo "no processes of this benchmark left"

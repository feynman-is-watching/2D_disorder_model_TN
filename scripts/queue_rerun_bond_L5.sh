#!/usr/bin/env bash
# Rerun of the one 5x5 bond-disorder PEPS run that was killed on 2026-11-10 about 16:27Z (W = 1, r = 0, D = 8).
# Cause (kernel log not readable, so inferred): out of memory. The three W = 1 runs did their t = 0.5 dense conversion at the same
# time and each needed about 100 GB instead of the usual 36 GB, because with W = 1 a few couplings are close to zero, those bonds
# are still below D = 8 at t = 0.5-1.0, and quimb's default greedy path for psi.to_dense() is worse for the uneven bond sizes
# (dry run: scratch/diag_dense_mem.py; peak resident memory of the two surviving runs 101-102 GB, data/peps_bond/logs/pilot_rss.log).
# This script waits for the first driver (scripts/queue_bench_D_bond_L5.sh) to finish and then runs the same driver for the missing
# run alone (finished files are skipped; the comparison step is repeated for every 5x5 file). One process, about 100 GB at its
# t = 0.5 and 1.0 dense conversions and 36 GB afterwards, about 1.5-2 h.
# Run on karax from the repository root:  nohup scripts/queue_rerun_bond_L5.sh > data/peps_bond/logs/L5_rerun_queue.log 2>&1 &
# Done marker: scratch/bench_D_bond_L5_rerun.done. Stop: scripts/stop_pilot_bond.sh (user runs it) and kill this script.
set -uo pipefail
cd "$(dirname "$0")/.."
echo "[$(date -u +%FT%TZ)] waiting for scratch/bench_D_bond_L5.done"
while [ ! -f scratch/bench_D_bond_L5.done ]; do sleep 60; done
echo "[$(date -u +%FT%TZ)] first driver finished ($(cat scratch/bench_D_bond_L5.done)); starting the rerun of W = 1, r = 0 alone"
( sleep 120; scripts/pilot_rss_sampler.sh >> data/peps_bond/logs/pilot_rss.log 2>&1 ) &
L=5 RS="0" DS="8" WS="1" DENSE_EVERY=10 P=1 PX=1 BACKEND=cupy XARGS="--m-max 40 --tol 1e-10" THREADS=4 scripts/bench_D_bond.sh > data/peps_bond/logs/L5_rerun.log 2>&1
status=$?
echo "exit $status $(date -u +%FT%TZ)" > scratch/bench_D_bond_L5_rerun.done
echo "[$(date -u +%FT%TZ)] rerun finished with status $status"

#!/usr/bin/env bash
# Queue the 5x5 bond-disorder benchmark behind another GPU job (the exact 5x5 runs need about 25 GB of the 48 GB card, so two
# cannot share it): wait until no 5x5 exact run is active and the GPU is nearly empty at 3 consecutive checks 60 s apart, then run
# scripts/bench_D_bond.sh with the 5x5 settings of report/D_bond_plan.md (W in {0.25, 0.5, 1}, r 0..2, D = 8, dense every 0.5).
# Run on karax from the repository root (user approval 2026-11-10):
#   nohup scripts/queue_bench_D_bond_L5.sh > data/peps_bond/logs/L5_queue.log 2>&1 &
# Memory: 3 PEPS runs of about 36 GB each in parallel (P=3). Stop: scripts/stop_pilot_bond.sh (user runs it) and kill this script.
# Finished files are skipped by the drivers, so rerunning resumes. Done marker: scratch/bench_D_bond_L5.done
set -uo pipefail
cd "$(dirname "$0")/.."
FREE=${GPU_FREE_MIB:-2000}
ok=0
echo "[$(date -u +%FT%TZ)] waiting for the GPU: need < $FREE MiB used and no 'run_exact.py --L 5' process at 3 checks in a row"
while [ "$ok" -lt 3 ]; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  busy=$(pgrep -f 'run_exact.py --L 5' | wc -l)
  if [ "${used:-99999}" -lt "$FREE" ] && [ "$busy" -eq 0 ]; then ok=$((ok + 1)); else ok=0; fi
  sleep 60
done
echo "[$(date -u +%FT%TZ)] GPU free; starting the 5x5 bond benchmark (log data/peps_bond/logs/L5.log)"
L=5 RS="0 1 2" DS="8" WS="0.25 0.5 1" DENSE_EVERY=10 P=3 PX=1 BACKEND=cupy XARGS="--m-max 40 --tol 1e-10" THREADS=4 scripts/bench_D_bond.sh > data/peps_bond/logs/L5.log 2>&1
status=$?
echo "exit $status $(date -u +%FT%TZ)" > scratch/bench_D_bond_L5.done
echo "[$(date -u +%FT%TZ)] 5x5 bond benchmark finished with status $status"

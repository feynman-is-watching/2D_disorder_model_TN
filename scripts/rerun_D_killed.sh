#!/usr/bin/env bash
# Re-run the 5x5 D=8 step-D benchmark pieces that the OOM killer removed on 2026-11-07 (completed files are skipped).
# Memory: a 5x5 D=8 run peaks at ~36 GB during the dense contraction -> P=3 stays near 110 GB with the GPU job.
# (The 4x4 D=16 batch was stopped for good: with loop <= 8 corrections one run grows to ~84 GB and never fits in parallel.)
# Run on karax:  nohup scripts/rerun_D_killed.sh > data/peps/logs/rerun.log 2>&1 &
cd ~/projects/TN_entanglement
echo "[$(date -u +%FT%TZ)] rerun start"
RS="0 1 2" DS="8" ETAS="4 16" GLOOPS=8 DENSE_EVERY=10 P=3 scripts/bench_D_L5.sh
echo "[$(date -u +%FT%TZ)] rerun done"

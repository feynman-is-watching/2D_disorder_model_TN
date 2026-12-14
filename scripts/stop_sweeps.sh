#!/usr/bin/env bash
# Stop every TN_entanglement sweep / post-processing process on this machine (safe: all steps are
# restartable, finished realisations are kept, only in-flight runs are lost).
#   ssh karax '~/projects/TN_entanglement/scripts/stop_sweeps.sh'
# Resume later from the repo root with:
#   nohup scripts/sweep_C_L5.sh      > data/exact/logs/L5.log 2>&1 &     # 5x5 (GPU), skips finished files
#   nohup scripts/sweep_C_L4_post.sh > data/exact/logs/L4_post.log 2>&1 & # 4x4 eta=0.5 fill-in, GMN, aggregates
set -u
cd "$(dirname "$0")/.." || exit 1
pkill -f "[s]weep_C_L4_post.sh"; pkill -f "[s]weep_C_L5.sh"; pkill -f "[s]weep_C_L4.sh"; pkill -f "[s]weep_C_L4_fill.sh"
pkill -f "scripts/[s]weep.sh"; pkill -f "[x]args -P"
sleep 1
pkill -f "scripts/[r]un_exact.py"; pkill -f "scripts/[c]ompute_gmn.py"
sleep 5
echo "remaining project processes: $(ps -eo command | grep -cE '[s]weep_C|scripts/[r]un_exact|scripts/[c]ompute_gmn|scripts/[s]weep.sh')"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null
for d in data/exact/L4_*/ data/exact/L5_*/; do echo "$d $(ls "$d" | grep -c npz)"; done
echo "[$(date -u +%FT%TZ)] PAUSED (stop_sweeps.sh); resume: nohup scripts/sweep_C_L5.sh / nohup scripts/sweep_C_L4_post.sh" >> data/exact/SWEEP_C.md

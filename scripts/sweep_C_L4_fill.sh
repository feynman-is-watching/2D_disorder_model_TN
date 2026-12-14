#!/usr/bin/env bash
# Fill-in for eta = 0.5 after the filename bug (run after sweep_C_L4.sh has finished):
#   nohup scripts/sweep_C_L4_fill.sh > data/exact/logs/L4_fill.log 2>&1 &
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
P=${WORKERS:-30}
OUT=data/exact
until grep -q "L4 ALL DONE" "$OUT/logs/L4.log"; do sleep 120; done
echo "[$(date -u +%FT%TZ)] fill-in start"
export PYTHON="$PY"
scripts/sweep.sh 4 0.5 Phi+ 100 "$P" "$OUT" 0.5
scripts/sweep.sh 4 0.5 none 100 "$P" "$OUT" 0.5
scripts/sweep.sh 4 0.5 Psi+ 20 "$P" "$OUT" 0.5
scripts/sweep.sh 4 0.5 Phi- 20 "$P" "$OUT" 0.5
scripts/sweep.sh 4 0 Phi+ 1 1 "$OUT" 0.5
scripts/sweep.sh 4 0 none 1 1 "$OUT" 0.5
echo "[$(date -u +%FT%TZ)] fill-in sweeps done"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" scripts/compute_gmn.py "$OUT/L4_*/eta0.5_r*.npz" --every 5 --workers "$P" > "$OUT/logs/L4_fill_gmn.log" 2>&1
for d in "$OUT"/L4_*/; do
  n=$(basename "$d"); "$PY" scripts/aggregate.py "$d" --out "$OUT/agg_${n}.npz"
done
echo "[$(date -u +%FT%TZ)] L4 FILL DONE"

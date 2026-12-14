#!/usr/bin/env bash
# Step C sweep, 4x4 (CPU). Run on karax from the repo root:  nohup scripts/sweep_C_L4.sh > data/exact/logs/L4.log 2>&1 &
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
P=${WORKERS:-30}
OUT=data/exact
mkdir -p "$OUT/logs"
echo "[$(date -u +%FT%TZ)] L4 sweep start on $(hostname), workers $P"
# header once (avoid duplicate headers from parallel appends)
if [ ! -f "$OUT/summary.csv" ]; then
  echo "L,hx,J,bell,eta,r,master_seed,C_ab_pi4,C_ab_pi2,fef_ab_pi2,C_ab_min,C_ab_tmax,residual_a_pi4,S_half_max,S_half_tmax,norm_dev_max,krylov_max_dim,krylov_halvings,wall_seconds,host,file" > "$OUT/summary.csv"
fi
export PYTHON="$PY"
scripts/sweep.sh 4 0.5 Phi+ 100 "$P" "$OUT" 0 0.5 1 2 4 8 16
echo "[$(date -u +%FT%TZ)] L4 Phi+ done"
scripts/sweep.sh 4 0.5 none 100 "$P" "$OUT" 0 0.5 1 2 4 8 16
echo "[$(date -u +%FT%TZ)] L4 control done"
scripts/sweep.sh 4 0.5 Psi+ 20 "$P" "$OUT" 0 0.5 1 2 4 8 16
scripts/sweep.sh 4 0.5 Phi- 20 "$P" "$OUT" 0 0.5 1 2 4 8 16
echo "[$(date -u +%FT%TZ)] L4 robustness (Psi+, Phi-) done"
scripts/sweep.sh 4 0 Phi+ 1 7 "$OUT" 0 0.5 1 2 4 8 16
scripts/sweep.sh 4 0 none 1 7 "$OUT" 0 0.5 1 2 4 8 16
echo "[$(date -u +%FT%TZ)] L4 hx=0 checks done"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" scripts/compute_gmn.py "$OUT/L4_*/eta*_r*.npz" --every 5 --workers "$P" > "$OUT/logs/L4_gmn.log" 2>&1
echo "[$(date -u +%FT%TZ)] L4 GMN post-processing done"
for d in "$OUT"/L4_*/; do
  n=$(basename "$d"); "$PY" scripts/aggregate.py "$d" --out "$OUT/agg_${n}.npz"
done
echo "[$(date -u +%FT%TZ)] L4 ALL DONE"

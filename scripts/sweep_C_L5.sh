#!/usr/bin/env bash
# Step C sweep, 5x5 (GPU, sequential). Run on karax:  nohup scripts/sweep_C_L5.sh > data/exact/logs/L5.log 2>&1 &
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
OUT=data/exact
mkdir -p "$OUT/logs"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
echo "[$(date -u +%FT%TZ)] L5 sweep start on $(hostname)"
"$PY" scripts/run_exact.py --L 5 --hx 0.5 --bell Phi+ --eta 0 1 4 16 --nreal 20 --backend cupy --m-max 40 --tol 1e-10 --out "$OUT" 2>&1 | grep -E "^(done|skip)"
echo "[$(date -u +%FT%TZ)] L5 Phi+ done"
"$PY" scripts/run_exact.py --L 5 --hx 0.5 --bell none --eta 0 4 16 --nreal 10 --backend cupy --m-max 40 --tol 1e-10 --out "$OUT" 2>&1 | grep -E "^(done|skip)"
echo "[$(date -u +%FT%TZ)] L5 control done"
"$PY" scripts/run_exact.py --L 5 --hx 0 --bell Phi+ --eta 0 4 16 --nreal 1 --backend cupy --out "$OUT" 2>&1 | grep -E "^(done|skip)"
echo "[$(date -u +%FT%TZ)] L5 hx=0 checks done"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" scripts/compute_gmn.py "$OUT/L5_*/eta*_r*.npz" --every 5 --workers 10 > "$OUT/logs/L5_gmn.log" 2>&1
for d in "$OUT"/L5_*/; do
  n=$(basename "$d"); "$PY" scripts/aggregate.py "$d" --out "$OUT/agg_${n}.npz"
done
echo "[$(date -u +%FT%TZ)] L5 ALL DONE"

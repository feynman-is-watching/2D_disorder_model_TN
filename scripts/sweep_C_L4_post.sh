#!/usr/bin/env bash
# Post-processing for the 4x4 sweep: eta=0.5 fill-in (filename bug), GMN with PPT pre-screen, aggregation.
#   nohup scripts/sweep_C_L4_post.sh > data/exact/logs/L4_post.log 2>&1 &
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
P=${WORKERS:-30}
OUT=data/exact
until grep -q "L4 ALL DONE" "$OUT/logs/L4.log"; do sleep 30; done
echo "[$(date -u +%FT%TZ)] post start"
export PYTHON="$PY"
scripts/sweep.sh 4 0.5 Phi+ 100 "$P" "$OUT" 0.5
scripts/sweep.sh 4 0.5 none 100 "$P" "$OUT" 0.5
scripts/sweep.sh 4 0.5 Psi+ 20 "$P" "$OUT" 0.5
scripts/sweep.sh 4 0.5 Phi- 20 "$P" "$OUT" 0.5
scripts/sweep.sh 4 0 Phi+ 1 1 "$OUT" 0.5
scripts/sweep.sh 4 0 none 1 1 "$OUT" 0.5
echo "[$(date -u +%FT%TZ)] eta=0.5 fill-in sweeps done"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
"$PY" scripts/compute_gmn.py "$OUT/L4_*/eta*_r*.npz" --every 5 --workers 40 > "$OUT/logs/L4_gmn2.log" 2>&1
echo "[$(date -u +%FT%TZ)] GMN (pre-screened) done: $(grep -c updated "$OUT/logs/L4_gmn2.log") updated, $(grep -c skipped "$OUT/logs/L4_gmn2.log") skipped"
for d in "$OUT"/L4_*/; do
  n=$(basename "$d"); "$PY" scripts/aggregate.py "$d" --out "$OUT/agg_${n}.npz"
done
"$PY" scripts/resonance.py "$OUT/L4_hx0.5_J1_Phi+/eta*_r*.npz" --out "$OUT/resonance_L4_hx0.5_Phi+.csv"
"$PY" scripts/resonance.py "$OUT/L4_hx0.5_J1_none/eta*_r*.npz" --out "$OUT/resonance_L4_hx0.5_none.csv"
"$PY" scripts/verify_hx0.py "$OUT" --out "$OUT/verify_hx0.csv"
"$PY" scripts/table_C.py "$OUT" --out "$OUT/table_C.csv"
echo "[$(date -u +%FT%TZ)] L4 POST DONE"

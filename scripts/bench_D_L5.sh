#!/usr/bin/env bash
# Step D benchmark, 5x5 (CPU): PEPS simple update + BP/loop series vs the exact step-C 5x5 data of the same realisations.
# Run on karax:  nohup scripts/bench_D_L5.sh > data/peps/logs/L5.log 2>&1 &
# Env overrides: RS="0 1 2" DS="4 8" ETAS="0 1 4 16" DT=0.025 GLOOPS=8 DENSE_EVERY=10 (dense every 0.5) P=6 (each dense 5x5 D=8 run needs several GB and ~4 min per dense contraction)
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
P=${P:-6}
RS=${RS:-"0 1 2"}; DS=${DS:-"4 8"}; ETAS=${ETAS:-"0 1 4 16"}; DT=${DT:-0.025}; GLOOPS=${GLOOPS:-8}; DENSE_EVERY=${DENSE_EVERY:-10}
OUT=data/peps
EX=data/exact/L5_hx0.5_J1_Phi+
mkdir -p "$OUT/logs" "$OUT/compare"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "[$(date -u +%FT%TZ)] D bench L5 start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); RS=$RS DS=$DS ETAS=$ETAS DT=$DT GLOOPS=$GLOOPS DENSE_EVERY=$DENSE_EVERY P=$P"
for D in $DS; do for ETA in $ETAS; do for R in $RS; do echo "$D $ETA $R"; done; done; done |
  xargs -P "$P" -n 3 sh -c "$PY scripts/run_peps.py --L 5 --eta \$1 --nreal 1 --r0 \$2 --D \$0 --dt $DT --gloops $GLOOPS --dense --dense-every $DENSE_EVERY --times-from $EX/eta\$1_r\$(printf %04d \$2).npz --out $OUT 2>&1 | grep -E '^(done|skip)'"
echo "[$(date -u +%FT%TZ)] L5 runs done; comparing"
for f in "$OUT"/L5_*/eta*_r*.npz; do
  d=$(basename "$(dirname "$f")"); b=$(basename "$f" .npz)
  "$PY" scripts/compare_peps_exact.py "$f" "$EX/$b.npz" --out "$OUT/compare/${d}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
done
echo "[$(date -u +%FT%TZ)] L5 ALL DONE"

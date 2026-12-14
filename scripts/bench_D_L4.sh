#!/usr/bin/env bash
# Step D benchmark, 4x4 (CPU): PEPS simple update + BP/loop series vs the exact step-C data of the same realisations.
# Run on karax after the exact files exist:  nohup scripts/bench_D_L4.sh > data/peps/logs/L4.log 2>&1 &
# Grid: eta {0,0.5,1,2,4,8,16} x r 0..4 x D {2,4,8,16} at dt 0.025; dt study {0.05,0.0125} at D 8 for eta {0,4,16}.
# Env overrides: RS="0 1" DS="2 4 8" ETAS="0 4 16" DTS="0.05 0.0125" (dt study; empty to skip) GLOOPS=8 P=20
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
P=${P:-24}
RS=${RS:-"0 1 2 3 4"}; DS=${DS:-"2 4 8 16"}; ETAS=${ETAS:-"0 0.5 1 2 4 8 16"}; DTS=${DTS-"0.05 0.0125"}; GLOOPS=${GLOOPS:-8}
OUT=data/peps
EX=data/exact/L4_hx0.5_J1_Phi+
mkdir -p "$OUT/logs" "$OUT/compare"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] D bench L4 start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); RS=$RS DS=$DS ETAS=$ETAS DTS=$DTS GLOOPS=$GLOOPS P=$P"
{
  for D in $DS; do for ETA in $ETAS; do for R in $RS; do echo "$D 0.025 $ETA $R"; done; done; done
  for DT in $DTS; do for ETA in 0 4 16; do for R in $RS; do echo "8 $DT $ETA $R"; done; done; done
} | xargs -P "$P" -n 4 sh -c "$PY scripts/run_peps.py --L 4 --eta \$2 --nreal 1 --r0 \$3 --D \$0 --dt \$1 --gloops $GLOOPS --dense --times-from $EX/eta\$2_r\$(printf %04d \$3).npz --out $OUT 2>&1 | grep -E '^(done|skip)'"
echo "[$(date -u +%FT%TZ)] L4 runs done; comparing"
for f in "$OUT"/L4_*/eta*_r*.npz; do
  d=$(basename "$(dirname "$f")"); b=$(basename "$f" .npz)
  "$PY" scripts/compare_peps_exact.py "$f" "$EX/$b.npz" --out "$OUT/compare/${d}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
done
echo "[$(date -u +%FT%TZ)] L4 ALL DONE"

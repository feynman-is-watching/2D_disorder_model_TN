#!/usr/bin/env bash
# Bond-disorder benchmark (report/D_bond_plan.md): J_ij = 1 + W u_ij, eta = 0. For every (W, r):
#   exact h_x = 0.5 (reference) and exact h_x = 0 (per-realisation commuting baseline S0),
#   PEPS simple update + BP / loop series for D in DS with dense comparison, then compare_peps_exact.
# Run on karax from the repository root:  nohup scripts/bench_D_bond.sh > data/peps_bond/logs/L4.log 2>&1 &
# Env overrides: L=4 RS="0 1 2 3 4" DS="2 4 8" WS="0.1 0.25 0.5 1" DT=0.025 GLOOPS=8 DENSE_EVERY=1 P=30 PX=20
#   5x5: L=5 RS="0 1 2" DS="8" WS="0.25 0.5 1" DENSE_EVERY=10 P=2 PX=1 BACKEND=cupy XARGS="--m-max 40 --tol 1e-10" THREADS=4
#   (5x5 D=8 dense runs need about 36 GB each; exact 5x5 runs on the GPU one at a time).
# Finished files are skipped, so rerunning resumes.
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
L=${L:-4}; P=${P:-30}; PX=${PX:-20}
RS=${RS:-"0 1 2 3 4"}; DS=${DS:-"2 4 8"}; WS=${WS:-"0.1 0.25 0.5 1"}; DT=${DT:-0.025}; GLOOPS=${GLOOPS:-8}; DENSE_EVERY=${DENSE_EVERY:-1}
BACKEND=${BACKEND:-numpy}; XARGS=${XARGS:-""}; THREADS=${THREADS:-1}
OUTX=data/exact_bond
OUTP=data/peps_bond
mkdir -p "$OUTX/logs" "$OUTP/logs" "$OUTP/compare"
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
echo "[$(date -u +%FT%TZ)] bond bench L$L start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); RS=$RS DS=$DS WS=$WS DT=$DT GLOOPS=$GLOOPS DENSE_EVERY=$DENSE_EVERY P=$P PX=$PX BACKEND=$BACKEND"
# 1) exact references: h_x = 0.5 and the commuting baseline h_x = 0
for HX in 0.5 0; do for W in $WS; do for R in $RS; do echo "$HX $W $R"; done; done; done |
  xargs -P "$PX" -n 3 sh -c "$PY scripts/run_exact.py --L $L --hx \$0 --bond-W \$1 --eta 0 --nreal 1 --r0 \$2 --backend $BACKEND $XARGS --out $OUTX 2>&1 | grep -E '^(done|skip)'"
echo "[$(date -u +%FT%TZ)] L$L exact done"
# 2) PEPS runs on the output grid of the exact reference
for D in $DS; do for W in $WS; do for R in $RS; do echo "$D $W $R"; done; done; done |
  xargs -P "$P" -n 3 sh -c "$PY scripts/run_peps.py --L $L --bond-W \$1 --eta 0 --nreal 1 --r0 \$2 --D \$0 --dt $DT --gloops $GLOOPS --dense --dense-every $DENSE_EVERY --times-from $OUTX/L${L}_hx0.5_J1_Phi+_W\$1/eta0_r\$(printf %04d \$2).npz --out $OUTP 2>&1 | grep -E '^(done|skip)'"
echo "[$(date -u +%FT%TZ)] L$L PEPS runs done; comparing"
# 3) comparison with the exact reference of the same (W, r)
for f in "$OUTP"/L${L}_*/eta*_r*.npz; do
  d=$(basename "$(dirname "$f")"); b=$(basename "$f" .npz)
  W=$(echo "$d" | sed -E 's/.*_W([0-9.]+)_D.*/\1/')
  "$PY" scripts/compare_peps_exact.py "$f" "$OUTX/L${L}_hx0.5_J1_Phi+_W$W/$b.npz" --out "$OUTP/compare/${d}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
done
echo "[$(date -u +%FT%TZ)] L$L ALL DONE"

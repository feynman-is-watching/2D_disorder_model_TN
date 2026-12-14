#!/usr/bin/env bash
# Bond-disorder runs on lattices without an exact reference (6x6, 8x8, 10x10): PEPS simple update + BP/loop series,
# pair observables, internal indicators and bond spectra; no dense contraction. Plan: report/D_bond_plan.md section 5.
# J_ij = 1 + W u_ij (eta = 0), same bond landscape for every L and W (common random numbers).
# Run on karax from the repository root (after user approval):
#   nohup scripts/pilot_bond.sh > data/peps_bond/logs/pilot_bond.log 2>&1 &
# Env overrides: LS="6 8 10" DS="8" WS="0.25 0.5 1" RS="0 1 ... 9" GLOOPS=8 P=30 OUT=data/peps_bond
# Stop: scripts/stop_pilot_bond.sh (user runs it). Finished NPZ files are skipped, so rerunning resumes or extends RS.
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
P=${P:-30}
LS=${LS:-"6 8 10"}; DS=${DS:-"8"}; WS=${WS:-"0.25 0.5 1"}; RS=${RS:-"$(seq -s ' ' 0 9)"}; GLOOPS=${GLOOPS:-8}
OUT=${OUT:-data/peps_bond}
LOGDIR=$OUT/logs/pilot
mkdir -p "$LOGDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PY OUT GLOOPS LOGDIR
echo "[$(date -u +%FT%TZ)] bond pilot start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); LS=$LS DS=$DS WS=$WS RS=$RS GLOOPS=$GLOOPS P=$P"
# realisation is the outermost loop so that every (L, W) has r = 0..k complete early on; the largest lattice goes first within a realisation
for R in $RS; do for L in $(echo $LS | tr ' ' '\n' | sort -rn); do for D in $DS; do for W in $WS; do echo "$L $D $W $R"; done; done; done; done |
  xargs -P "$P" -n 4 sh -c '
    log="$LOGDIR/L$0_D$1_W$2_r$3.log"
    "$PY" scripts/run_peps.py --L "$0" --bond-W "$2" --eta 0 --nreal 1 --r0 "$3" --D "$1" --dt 0.025 --gloops "$GLOOPS" --out "$OUT" > "$log" 2>&1
    status=$?
    line=$(grep -E "^(done|skip)" "$log" | tail -1)
    if [ "$status" -eq 0 ] && [ -n "$line" ]; then
      echo "[$(date -u +%FT%TZ)] L=$0 D=$1 W=$2 r=$3 $line"
    else
      echo "[$(date -u +%FT%TZ)] FAIL L=$0 D=$1 W=$2 r=$3 exit=$status (see $log)"
    fi'
n_npz=$(ls "$OUT"/L{6,8,10}_hx*_W*_D*_dt0.025_g${GLOOPS}/eta0_r*.npz 2>/dev/null | wc -l)
echo "[$(date -u +%FT%TZ)] bond pilot runs done; $n_npz NPZ files present"

#!/usr/bin/env bash
# Step D pilot on lattices without an exact reference (6x6, 8x8): PEPS simple update + BP/loop-series, pair observables,
# internal indicators (trusted time by the section-5 pair rule of report/D_report.md). No dense contraction.
# Spec and pre-registration: data/peps/PILOT_D.md.  Stop: scripts/stop_pilot.sh (user runs it).
# Run on karax:  nohup scripts/pilot_D.sh > data/peps/logs/pilot.log 2>&1 &
# Env overrides: LS="6 8" DS="8" ETAS="0 1 2 4 16" RS="0 1 ... 49" GLOOPS=8 P=30 OUT=data/peps
# Each run ~0.6 GB RSS; ~20-30 min per run (karax, measured with 4 threads, data/peps/timing_pilot.csv).
# Finished NPZ files are skipped, so the script can be re-run to resume or to extend RS.
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
P=${P:-30}
LS=${LS:-"6 8"}; DS=${DS:-"8"}; ETAS=${ETAS:-"0 1 2 4 16"}; RS=${RS:-"$(seq -s ' ' 0 49)"}; GLOOPS=${GLOOPS:-8}
OUT=${OUT:-data/peps}
LOGDIR=$OUT/logs/pilot
mkdir -p "$LOGDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PY OUT GLOOPS LOGDIR
echo "[$(date -u +%FT%TZ)] pilot start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); LS=$LS DS=$DS ETAS=$ETAS RS=$RS GLOOPS=$GLOOPS P=$P"
# realisation is the outermost loop so that every (L, eta) has r = 0..k complete early on
for R in $RS; do for L in $LS; do for D in $DS; do for ETA in $ETAS; do echo "$L $D $ETA $R"; done; done; done; done |
  xargs -P "$P" -n 4 sh -c '
    log="$LOGDIR/L$0_D$1_eta$2_r$3.log"
    "$PY" scripts/run_peps.py --L "$0" --eta "$2" --nreal 1 --r0 "$3" --D "$1" --dt 0.025 --gloops "$GLOOPS" --revival-times --out "$OUT" > "$log" 2>&1
    status=$?
    line=$(grep -E "^(done|skip)" "$log" | tail -1)
    if [ "$status" -eq 0 ] && [ -n "$line" ]; then
      echo "[$(date -u +%FT%TZ)] L=$0 D=$1 eta=$2 r=$3 $line"
    else
      echo "[$(date -u +%FT%TZ)] FAIL L=$0 D=$1 eta=$2 r=$3 exit=$status (see $log)"
    fi'
n_npz=0
for L in $LS; do for D in $DS; do
  d=$(ls -d "$OUT"/L${L}_hx*_D${D}_dt0.025_g${GLOOPS} 2>/dev/null | head -1)
  [ -n "$d" ] && n_npz=$((n_npz + $(ls "$d"/eta*_r*.npz 2>/dev/null | wc -l)))
done; done
echo "[$(date -u +%FT%TZ)] pilot runs done; $n_npz NPZ files present for LS=$LS DS=$DS"

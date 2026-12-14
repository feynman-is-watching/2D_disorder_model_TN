#!/usr/bin/env bash
# The pair-only read-outs on larger lattices, conditions with disorder (report/D_sizepulse_plan.md): PEPS, bond dimension 8, end time 4.
#   (setsid nohup scripts/bench_sizepulse.sh > /dev/null 2>&1 &)        (from the repository root, on karax)
# env: PX (processes, 30), OUTX (output root, data/peps_sizepulse), JX (coupling, 1), TMAX (4), DX (bond dimension, 8),
#      MARK (scratch/bench_sizepulse.done), LS (lattices, "20 16 10 8 6": the long jobs first), RS (realisations), DRY=1 (print the job list only)
# A job is "L BELL W HZ ETA R".  Conditions: (d) random field eta = 8; (e) coupling disorder W = 2 with the uniform field 4.62 -
# each with the Bell pair and as the control.  The run script (scripts/run_peps_pulse.py) is the one of 2026-11-25, unchanged.
# Finished files are skipped by the run script, so a rerun resumes.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/tn-ent/bin/python}
PX=${PX:-30}; OUTX=${OUTX:-data/peps_sizepulse}; JX=${JX:-1}; TMAX=${TMAX:-4}; DX=${DX:-8}; MARK=${MARK:-scratch/bench_sizepulse.done}
LS=${LS:-"20 16 10 8 6"}; RS=${RS:-"0 1 2 3 4 5 6 7 8 9"}
LOGD=$OUTX/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOGD/run.log"; }

JOBS=$(mktemp)
for lv in $LS; do
  for bl in Phi+ none; do
    for rv in $RS; do echo "$lv $bl 2 4.62 0 $rv"; done            # (e) coupling disorder W = 2 + uniform field 4.62
    for rv in $RS; do echo "$lv $bl 0 0 8 $rv"; done               # (d) random field eta = 8
  done
done >> "$JOBS"
if [ "${DRY:-0}" = "1" ]; then cat "$JOBS"; rm -f "$JOBS"; exit 0; fi          # DRY=1: print the job list and stop
mkdir -p "$LOGD/runs" scratch; rm -f "$MARK"
NJ=$(wc -l < "$JOBS"); ND=$(sort "$JOBS" | uniq -d | wc -l)
log "start: $NJ jobs ($ND duplicated lines), PX=$PX OUTX=$OUTX JX=$JX TMAX=$TMAX DX=$DX LS='$LS' RS='$RS' host=$(hostname)"
md5sum src/tnent/peps_pulse.py src/tnent/peps.py src/tnent/measures.py src/tnent/lattice.py src/tnent/disorder.py src/tnent/exact.py scripts/run_peps_pulse.py scripts/bench_sizepulse.sh > "$LOGD/code_md5.txt" 2>/dev/null

( while [ ! -f "$MARK" ]; do
    ts=$(date -u +%H:%M:%S); n=0; mx=0
    for p in $(pgrep -f "run_peps_pulse.py" 2>/dev/null); do
      v=$(awk '/VmHWM/ {print $2}' /proc/$p/status 2>/dev/null); [ -n "${v:-}" ] && { n=$((n+1)); [ "$v" -gt "$mx" ] && mx=$v; }
    done
    echo "$ts procs $n max_VmHWM_kB $mx MemAvailable_kB $(awk '/MemAvailable/ {print $2}' /proc/meminfo)" >> "$LOGD/rss.log"; sleep 60
  done ) &
MON=$!

one() {
  set -- $1; lv=$1; bl=$2; w=$3; hz=$4; e=$5; r=$6
  tag="L${lv}_${bl}_W${w}_hz${hz}_eta${e}_r${r}"
  "$PY" scripts/run_peps_pulse.py --L "$lv" --bell "$bl" --J "$JX" --bond-W "$w" --hz "$hz" --eta "$e" --r "$r" --tmax "$TMAX" --D "$DX" --out "$OUTX" > "$LOGD/runs/$tag.log" 2>&1
  rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$rc $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-220)" >> "$LOGD/run.log"
}
export -f one; export PY OUTX JX TMAX DX LOGD
xargs -a "$JOBS" -d '\n' -P "$PX" -I{} bash -c 'one "{}"'
FAIL=$(grep -c "rc=[1-9]" "$LOGD/run.log" || true); NPZ=$(find "$OUTX" -name "eta*_r*.npz" | wc -l)
log "end: npz files $NPZ, failed jobs $FAIL"
( cd "$OUTX" && find . -name "eta*_r*.npz" -o -name "eta*_r*.json" | LC_ALL=C sort | xargs md5sum > logs/md5_karax.txt )
touch "$MARK"; kill $MON 2>/dev/null; rm -f "$JOBS"

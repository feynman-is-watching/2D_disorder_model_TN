#!/usr/bin/env bash
# Pair-only read-out with pi pulses on the pair (report/D_pulse_plan.md): 134 exact 4x4 runs on karax.
#   (setsid nohup scripts/bench_pulse.sh > /dev/null 2>&1 &)        (from the repository root)
# env: PX (processes, 30), OUTX (output root, data/exact_pulse), JX (coupling, 1), TMAX (10), MARK (scratch/bench_pulse.done)
#      HZS (uniform fields of the runs without disorder), ETAS, WS, HZC (uniform field added to the coupling disorder), RS (realisations),
#      STAGES ("e4 rf cd cdf check"), DRY=1 (print the job list only)
# A job is "BELL HX W HZ ETA R E4".  The longest jobs (four pulses) are started first.  Finished files are skipped, so a rerun resumes.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/tn-ent/bin/python}
PX=${PX:-30}; OUTX=${OUTX:-data/exact_pulse}; JX=${JX:-1}; TMAX=${TMAX:-10}; MARK=${MARK:-scratch/bench_pulse.done}
HZS=${HZS:-"0 1.15 2.31 3.46 4.62"}; ETAS=${ETAS:-"4 8"}; WS=${WS:-"0.5 2"}; HZC=${HZC:-4.62}; RS=${RS:-"0 1 2 3 4 5 6 7 8 9"}; STAGES=${STAGES:-"e4 rf cd cdf check"}
LOGD=$OUTX/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOGD/run.log"; }

JOBS=$(mktemp)
for st in $STAGES; do
  case $st in
    e4)    for bl in Phi+ none; do for hzv in $HZS; do echo "$bl 0.5 0 $hzv 0 0 1"; done; done ;;
    rf)    for bl in Phi+ none; do for ev in $ETAS; do for rv in $RS; do echo "$bl 0.5 0 0 $ev $rv 0"; done; done; done ;;
    cd)    for bl in Phi+ none; do for wv in $WS; do for rv in $RS; do echo "$bl 0.5 $wv 0 0 $rv 0"; done; done; done ;;
    cdf)   for bl in Phi+ none; do for wv in $WS; do for rv in $RS; do echo "$bl 0.5 $wv $HZC 0 $rv 0"; done; done; done ;;
    check) echo "Phi+ 0 0 0 0 0 0"; echo "Phi+ 0 0 0 4 0 0"; echo "Phi+ 0 2 $HZC 0 0 0"; echo "none 0 0 0 0 0 0" ;;
  esac
done >> "$JOBS"
if [ "${DRY:-0}" = "1" ]; then cat "$JOBS"; rm -f "$JOBS"; exit 0; fi          # DRY=1: print the job list and stop
mkdir -p "$LOGD/runs" scratch; rm -f "$MARK"
NJ=$(wc -l < "$JOBS"); ND=$(sort "$JOBS" | uniq -d | wc -l)
log "start: $NJ jobs ($ND duplicated lines), PX=$PX OUTX=$OUTX JX=$JX TMAX=$TMAX stages='$STAGES' host=$(hostname)"
md5sum src/tnent/pulse.py src/tnent/localize.py src/tnent/exact.py src/tnent/measures.py src/tnent/lattice.py src/tnent/disorder.py scripts/run_pulse.py scripts/bench_pulse.sh > "$LOGD/code_md5.txt" 2>/dev/null

( while [ ! -f "$MARK" ]; do
    ts=$(date -u +%H:%M:%S); n=0; mx=0
    for p in $(pgrep -f "run_pulse.py" 2>/dev/null); do
      v=$(awk '/VmHWM/ {print $2}' /proc/$p/status 2>/dev/null); [ -n "${v:-}" ] && { n=$((n+1)); [ "$v" -gt "$mx" ] && mx=$v; }
    done
    echo "$ts procs $n max_VmHWM_kB $mx MemAvailable_kB $(awk '/MemAvailable/ {print $2}' /proc/meminfo)" >> "$LOGD/rss.log"; sleep 60
  done ) &
MON=$!

one() {
  set -- $1; bl=$1; hx=$2; w=$3; hz=$4; e=$5; r=$6; e4=$7
  tag="${bl}_hx${hx}_W${w}_hz${hz}_eta${e}_r${r}"; extra=""; [ "$e4" = "1" ] && extra="--cpmg4"
  "$PY" scripts/run_pulse.py --bell "$bl" --hx "$hx" --J "$JX" --bond-W "$w" --hz "$hz" --eta "$e" --r "$r" --tmax "$TMAX" $extra --out "$OUTX" > "$LOGD/runs/$tag.log" 2>&1
  rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$rc $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-200)" >> "$LOGD/run.log"
}
export -f one; export PY OUTX JX TMAX LOGD
xargs -a "$JOBS" -d '\n' -P "$PX" -I{} bash -c 'one "{}"'
FAIL=$(grep -c "rc=[1-9]" "$LOGD/run.log" || true); NPZ=$(find "$OUTX" -name "eta*_r*.npz" | wc -l)
log "end: npz files $NPZ, failed jobs $FAIL"
( cd "$OUTX" && find . -name "eta*_r*.npz" -o -name "eta*_r*.json" | LC_ALL=C sort | xargs md5sum > logs/md5_karax.txt )
touch "$MARK"; kill $MON 2>/dev/null; rm -f "$JOBS"

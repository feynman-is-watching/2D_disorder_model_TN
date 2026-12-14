#!/usr/bin/env bash
# Two probes outside the lattice (report/D_twoprobe_plan.md): 62 exact 4x4 runs on karax.
#   nohup scripts/bench_twoprobe.sh > /dev/null 2>&1 &        (from the repository root)
# env: PX (processes, 30), OUTX (output root, data/exact_twoprobe), JX (coupling, 1), TMAX (10), NVEC (16), MARK (scratch/bench_twoprobe.done)
#      HZS, RSQ, RSB, RSI (field values / realisations of the three random-field groups), STAGES ("rich inf std check"), DRY=1 (print the job list only)
# A job is "STATE HX HZ ETA R RICH".  The longest jobs are started first.  Finished files are skipped, so a rerun resumes.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/tn-ent/bin/python}
PX=${PX:-30}; OUTX=${OUTX:-data/exact_twoprobe}; JX=${JX:-1}; TMAX=${TMAX:-10}; NVEC=${NVEC:-16}; MARK=${MARK:-scratch/bench_twoprobe.done}
HZS=${HZS:-"0 0.5 1 1.5 2 2.31 2.5 3 3.46 4 4.5 4.62 6"}; RSQ=${RSQ:-"0 1 2 3 4 5 6 7 8 9"}; RSB=${RSB:-"0 1 2 3 4"}; RSI=${RSI:-"0 1 2 3 4"}; STAGES=${STAGES:-"rich inf std check"}
RICH_HZ="0 2.31 4.62"
LOGD=$OUTX/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOGD/run.log"; }
is_rich() { local x; for x in $RICH_HZ; do [ "$1" = "$x" ] && return 0; done; return 1; }   # local: the callers loop over h

JOBS=$(mktemp)
for st in $STAGES; do
  case $st in
    rich) for s in plus Phi+; do for h in $RICH_HZ; do echo "$s 0.5 $h 0 0 1"; done; done ;;
    inf)  for h in $RICH_HZ; do echo "inf 0.5 $h 0 0 0"; done; for e in 4 8; do for r in $RSI; do echo "inf 0.5 0 $e $r 0"; done; done ;;
    std)  for h in $HZS; do is_rich "$h" || echo "plus 0.5 $h 0 0 0"; done
          for e in 4 8; do for r in $RSQ; do echo "plus 0.5 0 $e $r 0"; done; done
          for e in 4 8; do for r in $RSB; do echo "Phi+ 0.5 0 $e $r 0"; done; done ;;
    check) echo "plus 0 0 0 0 0"; echo "Phi+ 0 0 0 0 0"; echo "plus 0 0 4 0 0" ;;
  esac
done >> "$JOBS"
if [ "${DRY:-0}" = "1" ]; then cat "$JOBS"; rm -f "$JOBS"; exit 0; fi          # DRY=1: print the job list and stop
mkdir -p "$LOGD/runs" scratch; rm -f "$MARK"
NJ=$(wc -l < "$JOBS"); log "start: $NJ jobs, PX=$PX OUTX=$OUTX JX=$JX TMAX=$TMAX NVEC=$NVEC stages='$STAGES' host=$(hostname)"
md5sum src/tnent/twoprobe.py src/tnent/exact.py src/tnent/lattice.py src/tnent/disorder.py scripts/run_twoprobe.py scripts/bench_twoprobe.sh > "$LOGD/code_md5.txt" 2>/dev/null

( while [ ! -f "$MARK" ]; do
    ts=$(date -u +%H:%M:%S); n=0; mx=0
    for p in $(pgrep -f "run_twoprobe.py" 2>/dev/null); do
      v=$(awk '/VmHWM/ {print $2}' /proc/$p/status 2>/dev/null); [ -n "${v:-}" ] && { n=$((n+1)); [ "$v" -gt "$mx" ] && mx=$v; }
    done
    echo "$ts procs $n max_VmHWM_kB $mx MemAvailable_kB $(awk '/MemAvailable/ {print $2}' /proc/meminfo)" >> "$LOGD/rss.log"; sleep 60
  done ) &
MON=$!

one() {
  set -- $1; s=$1; hx=$2; hz=$3; e=$4; r=$5; rich=$6
  tag="${s}_hx${hx}_hz${hz}_eta${e}_r${r}"; extra=""; [ "$rich" = "1" ] && extra="--rich"
  "$PY" scripts/run_twoprobe.py --state "$s" --hx "$hx" --J "$JX" --hz "$hz" --eta "$e" --r "$r" --tmax "$TMAX" --nvec "$NVEC" $extra --out "$OUTX" > "$LOGD/runs/$tag.log" 2>&1
  rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$rc $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-160)" >> "$LOGD/run.log"
}
export -f one; export PY OUTX JX TMAX NVEC LOGD
xargs -a "$JOBS" -d '\n' -P "$PX" -I{} bash -c 'one "{}"'
FAIL=$(grep -c "rc=[1-9]" "$LOGD/run.log" || true); NPZ=$(find "$OUTX" -name "eta*_r*.npz" | wc -l)
log "end: npz files $NPZ, failed jobs $FAIL"
( cd "$OUTX" && find . -name "eta*_r*.npz" -o -name "eta*_r*.json" | sort | xargs md5sum > logs/md5_karax.txt )
touch "$MARK"; kill $MON 2>/dev/null; rm -f "$JOBS"

#!/usr/bin/env bash
# Order of the disorder average in the pair read-out (report/D_noiseavg_plan.md): exact 4x4 runs of scripts/run_pulse.py on karax.
#   (setsid nohup scripts/bench_noiseavg.sh > /dev/null 2>&1 &)        (from the repository root)
# env: PX (processes, 30), OUTX (output root, data/exact_noiseavg), JX (coupling, 1), TMAX (10), MARK (scratch/bench_noiseavg.done)
#      ETAS ("16 8 4 2 1": the longest runs first), RP (realisations of the runs with the pair, 10..99), RC (controls, 10..29),
#      REG (1: rerun r = 0 with the pair into $OUTX/regress for the regression check), DRY=1 (print the job list only)
# A job is "BELL ETA R SUB" with SUB = main | regress.  Finished files are skipped, so a rerun resumes.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/tn-ent/bin/python}
PX=${PX:-30}; OUTX=${OUTX:-data/exact_noiseavg}; JX=${JX:-1}; TMAX=${TMAX:-10}; MARK=${MARK:-scratch/bench_noiseavg.done}
ETAS=${ETAS:-"16 8 4 2 1"}; RP=${RP:-"$(seq -s ' ' 10 99)"}; RC=${RC:-"$(seq -s ' ' 10 29)"}; REG=${REG:-1}
LOGD=$OUTX/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOGD/run.log"; }

JOBS=$(mktemp)
{
  if [ "$REG" = "1" ]; then for ev in $ETAS; do echo "Phi+ $ev 0 regress"; done; fi
  for ev in $ETAS; do for rv in $RP; do echo "Phi+ $ev $rv main"; done; done
  for ev in $ETAS; do for rv in $RC; do echo "none $ev $rv main"; done; done
} >> "$JOBS"
if [ "${DRY:-0}" = "1" ]; then cat "$JOBS"; rm -f "$JOBS"; exit 0; fi          # DRY=1: print the job list and stop
mkdir -p "$LOGD/runs" scratch; rm -f "$MARK"
NJ=$(wc -l < "$JOBS"); ND=$(sort "$JOBS" | uniq -d | wc -l)
log "start: $NJ jobs ($ND duplicated lines), PX=$PX OUTX=$OUTX JX=$JX TMAX=$TMAX etas='$ETAS' host=$(hostname)"
md5sum src/tnent/pulse.py src/tnent/localize.py src/tnent/exact.py src/tnent/measures.py src/tnent/lattice.py src/tnent/disorder.py scripts/run_pulse.py scripts/bench_noiseavg.sh > "$LOGD/code_md5.txt" 2>/dev/null

( while [ ! -f "$MARK" ]; do
    ts=$(date -u +%H:%M:%S); n=0; mx=0
    for p in $(pgrep -f "run_pulse[.]py" 2>/dev/null); do
      v=$(awk '/VmHWM/ {print $2}' /proc/$p/status 2>/dev/null); [ -n "${v:-}" ] && { n=$((n+1)); [ "$v" -gt "$mx" ] && mx=$v; }
    done
    echo "$ts procs $n max_VmHWM_kB $mx MemAvailable_kB $(awk '/MemAvailable/ {print $2}' /proc/meminfo)" >> "$LOGD/rss.log"; sleep 60
  done ) &
MON=$!

one() {
  local bl ev rv sub out tag rc
  set -- $1; bl=$1; ev=$2; rv=$3; sub=$4
  out="$OUTX"; [ "$sub" = "regress" ] && out="$OUTX/regress"
  tag="${sub}_${bl}_eta${ev}_r${rv}"
  "$PY" scripts/run_pulse.py --bell "$bl" --hx 0.5 --J "$JX" --eta "$ev" --r "$rv" --tmax "$TMAX" --out "$out" > "$LOGD/runs/$tag.log" 2>&1
  rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$rc $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-200)" >> "$LOGD/run.log"
}
export -f one; export PY OUTX JX TMAX LOGD
xargs -a "$JOBS" -d '\n' -P "$PX" -I{} bash -c 'one "{}"'
FAIL=$(grep -c "rc=[1-9]" "$LOGD/run.log" || true); NPZ=$(find "$OUTX" -name "eta*_r*.npz" | wc -l)
log "end: npz files $NPZ, failed jobs $FAIL"
( cd "$OUTX" && find . \( -path './L*' -o -path './regress/L*' \) \( -name "eta*_r*.npz" -o -name "eta*_r*.json" \) | LC_ALL=C sort | xargs md5sum > logs/md5_karax.txt )
touch "$MARK"; kill $MON 2>/dev/null; rm -f "$JOBS"

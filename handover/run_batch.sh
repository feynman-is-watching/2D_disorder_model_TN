#!/usr/bin/env bash
# Run a list of PEPS jobs, NPROC at a time, one thread each.  Finished jobs are skipped, so the same command resumes a batch.
#
#   bash handover/run_batch.sh JOBFILE OUTDIR [NPROC]
#
#   JOBFILE   one job per line:  L BELL ETA R TMAX DENSE     (lines starting with # are ignored)
#   OUTDIR    where the results go (created); logs in OUTDIR/logs
#   NPROC     how many jobs run at the same time (default 1); needs NPROC cores and 4 GiB of memory per job
#
#   PY=/path/to/python   the Python of the environment (default: python)
#
# Do not change the options below: every run must be made with exactly these.
set -u
[ $# -ge 2 ] || { sed -n '2,12p' "$0"; exit 2; }
JOBS=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); NP=${3:-1}; PY=${PY:-python}
mkdir -p "$2"; OUT=$(cd "$2" && pwd)
cd "$(dirname "$0")/.." || exit 2
[ -f scripts/run_peps_pulse.py ] || { echo "scripts/run_peps_pulse.py not found: run this from the unpacked bundle"; exit 2; }
mkdir -p "$OUT/logs/runs"; LOG="$OUT/logs/run.log"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# environment and code must be the ones the reference runs were made with
"$PY" handover/check_env.py > "$OUT/logs/env.txt" 2>&1; rc=$?
cat "$OUT/logs/env.txt"
[ $rc -eq 0 ] || { echo "environment or code differs (see above): not starting.  Ask before going on."; exit 3; }

# a time command that also reports the peak memory, where there is one
if /usr/bin/time -v true > /dev/null 2>&1; then TIMEV="/usr/bin/time -v"
elif /usr/bin/time -l true > /dev/null 2>&1; then TIMEV="/usr/bin/time -l"
else TIMEV=""; fi

one() {
  set -- $1
  [ $# -eq 6 ] || { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) BAD LINE: $*" >> "$LOG"; return; }
  local L=$1 bell=$2 eta=$3 r=$4 tmax=$5 dense=$6 tag npz extra="" t0 rc
  tag="L${L}_${bell}_eta${eta}_r${r}"
  npz="$OUT/L${L}_hx0.5_J1_${bell}_D8/eta${eta}_r$(printf %04d "$r").npz"
  # a run is finished when its .json exists (it is written after the .npz)
  if [ -f "$npz" ] && [ -f "${npz%.npz}.json" ]; then echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $tag skipped (result exists)" >> "$LOG"; return; fi
  # anything else left by an earlier attempt is kept under another name, never deleted
  [ -f "$npz" ] && mv "$npz" "$OUT/logs/runs/$tag.partial.$(date +%s).npz"
  [ -f "$OUT/logs/runs/$tag.log" ] && mv "$OUT/logs/runs/$tag.log" "$OUT/logs/runs/$tag.attempt.$(date +%s).log"
  [ "$dense" = "1" ] && extra="--dense"
  t0=$(date +%s)
  $TIMEV "$PY" scripts/run_peps_pulse.py --L "$L" --bell "$bell" --J 1 --eta "$eta" --r "$r" --tmax "$tmax" --D 8 $extra --out "$OUT" > "$OUT/logs/runs/$tag.log" 2>&1
  rc=$?
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $tag rc=$rc sec=$(( $(date +%s) - t0 )) $(grep -E '^done ' "$OUT/logs/runs/$tag.log" | tail -n 1 | cut -c1-200)" >> "$LOG"
}
export -f one; export PY OUT LOG TIMEV

n=$(grep -v '^[[:space:]]*#' "$JOBS" | grep -c -v '^[[:space:]]*$')
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) start: $n jobs from $JOBS, $NP at a time, host $(hostname)" | tee -a "$LOG"
grep -v '^[[:space:]]*#' "$JOBS" | grep -v '^[[:space:]]*$' | xargs -P "$NP" -I{} bash -c 'one "{}"'
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) end of this pass: $(find "$OUT" -name 'eta*_r*.json' -not -path '*/logs/*' | wc -l | tr -d ' ') results on disk" | tee -a "$LOG"
echo "now run:  $PY handover/check_batch.py $JOBS $OUT"

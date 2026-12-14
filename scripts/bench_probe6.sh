#!/usr/bin/env bash
# Contraction-error probe on 6x6 at D = 4 (report/D_probe6_plan.md): the loop-corrected reduced density matrices against the exact
# contraction of the same PEPS, at t = 0, 0.25, ..., 6, for the pair and the 2x2 region. h_x = 0.5, landscapes r 0..4.
#   no disorder (1), detuning eta = 1, 4, 16 (15), coupling disorder W = 0.5, 2 (10)                                   26 runs
# No exact state vector is involved (none exists on 6x6). Output: data/peps_probe6.
# Run on karax from the repository root:
#   mkdir -p data/peps_probe6/logs && nohup scripts/bench_probe6.sh > data/peps_probe6/logs/L6.log 2>&1 < /dev/null &
# Env overrides: P (runs at once, default 6) THREADS (BLAS threads per run, default 4) MINFREE_GB (default 80). Finished files are skipped.
# Done marker: scratch/bench_probe6.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
P=${P:-6}
TH=${THREADS:-4}
export MINFREE=${MINFREE_GB:-80}
export OUTP=data/peps_probe6
mkdir -p "$OUTP/logs/runs" scratch
rm -f scratch/bench_probe6.done
export OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH MKL_NUM_THREADS=$TH
echo "[$(date -u +%FT%TZ)] contraction probe L6 D4 start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); P=$P THREADS=$TH MINFREE_GB=$MINFREE; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/probe_contract.py scripts/bench_probe6.sh > "$OUTP/logs/code_md5.txt"

# job = "W ETA R"
jobs_list() {
  echo "0 0 0"
  for R in 0 1 2 3 4; do echo "0 4 $R"; echo "2 0 $R"; echo "0 1 $R"; echo "0.5 0 $R"; echo "0 16 $R"; done
}
probe_job() {  # W ETA R
  local log="$OUTP/logs/runs/L6_W$1_eta$2_r$3.log"
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  "$PY" scripts/probe_contract.py --L 6 --D 4 --hx 0.5 --J 1 --bond-W "$1" --eta "$2" --r0 "$3" --tmax 6 --every 0.25 --dt 0.025 --gloops 8 --regions plaq --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "L6 W$1 eta$2 r$3: $m"; else echo "FAILED probe L6 W$1 eta$2 r$3"; fi
}
export -f probe_job
PAT="python scripts/probe_contract.py --L 6 .*--out $OUTP"
( sleep 20
  while pgrep -f "$PAT" > /dev/null; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--bond-W ([0-9.]+) --eta ([0-9.]+) --r0 ([0-9]+) .*/W\1 eta\2 r\3/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 30
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) probe jobs"
jobs_list | xargs -P "$P" -n 3 bash -c 'probe_job "$@"' _
echo "[$(date -u +%FT%TZ)] L6 D4 ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_probe6.done

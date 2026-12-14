#!/usr/bin/env bash
# Does the abrupt failure episode occur on 5x5 at small bond dimension? (report/D_hzl5_plan.md): 5x5, h_x = 0.5, uniform coupling 1, no
# disorder, Phi+ pair, t <= 10, Trotter step 0.025; uniform field 3.46 4 4.5 4.62 at bond dimension 4 5 6 7 (16 PEPS runs, no dense state).
# Exact references: 3.46 and 4.62 exist (data/exact_hzrob); 4 and 4.5 are computed here on the GPU, one at a time (data/exact_hzl5).
# Steps: (0) the exact queue starts on the GPU in the background; (1) PEPS (single thread, loops <= 8, output grid taken from an existing 5x5
# exact file); (2) when the exact queue has finished: comparison. Everything is written to data/exact_hzl5 and data/peps_hzl5; existing
# directories are only read.
# Run on karax from the repository root:
#   mkdir -p data/peps_hzl5/logs && (setsid nohup scripts/bench_hzl5.sh > data/peps_hzl5/logs/run.log 2>&1 < /dev/null &)
# Env overrides: P (runs at once, default 16) MINFREE_GB (default 60) OUTX OUTP MARK JOBS (all|trial|timing) TMAX_TIMING (default 1.5).
# JOBS=trial: one full run at bond dimension 3, field 2.31, with comparison (no cell of the plan). JOBS=timing: one run at bond dimension 7,
# field 2.31, up to t = TMAX_TIMING only, no comparison (measures the cost of the most expensive setting; no cell of the plan).
# Finished files are skipped, so rerunning resumes. Done marker: scratch/bench_hzl5.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export GLOOPS=8 DT=0.025
P=${P:-16}
export MINFREE=${MINFREE_GB:-60}
export OUTX=${OUTX:-data/exact_hzl5} OUTP=${OUTP:-data/peps_hzl5}
export MARK=${MARK:-scratch/bench_hzl5.done}
export JOBS=${JOBS:-all} TMAX_TIMING=${TMAX_TIMING:-1.5}
export TIMES=data/exact_hzrob/L5_hx0.5_J1_Phi+_hz4.62/eta0_r0000.npz     # the output grid (201 times, step 0.05) of an existing 5x5 exact file
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f "$MARK" "$MARK.exact"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] hzl5 start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); DT=$DT GLOOPS=$GLOOPS P=$P MINFREE_GB=$MINFREE JOBS=$JOBS; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_hzl5.sh > "$OUTP/logs/code_md5.txt"

# job = "D HZ"; the largest bond dimension first (the longest runs)
jobs_list() {
  if [ "$JOBS" = "trial" ]; then echo "3 2.31"; return; fi
  if [ "$JOBS" = "timing" ]; then echo "7 2.31"; return; fi
  for D in 7 6 5 4; do for HZ in 4.62 4.5 4 3.46; do echo "$D $HZ"; done; done
}
new_exact() { if [ "$JOBS" = "all" ]; then echo "4.5"; echo "4"; fi; }     # fields whose 5x5 exact reference is computed here
exact_ref() {  # HZ -> path of the 5x5 exact reference (.npz)
  case "$1" in 4|4.5) echo "$OUTX/L5_hx0.5_J1_Phi+_hz$1/eta0_r0000.npz";; *) echo "data/exact_hzrob/L5_hx0.5_J1_Phi+_hz$1/eta0_r0000.npz";; esac
}
export -f exact_ref
exact_job() {  # HZ   (5x5, GPU, one at a time; the options of the existing 5x5 exact runs)
  local log="$OUTX/logs/L5_hz$1.log"
  "$PY" scripts/run_exact.py --L 5 --hx 0.5 --J 1 --hz "$1" --bell Phi+ --eta 0 --nreal 1 --r0 0 --tmax 10 --backend cupy --m-max 40 --tol 1e-10 --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ] && [ -f "$(exact_ref "$1")" ]; then echo "exact L5 hz$1: $m"; else echo "FAILED exact L5 hz$1"; fi
}
peps_job() {  # D HZ
  local log="$OUTP/logs/runs/D$1_hz$2.log"
  # do not start a new run while less than MINFREE GiB is available (running jobs are never touched)
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  echo "[$(date -u +%FT%TZ)] start peps D$1 hz$2"
  if [ "$JOBS" = "timing" ]; then
    "$PY" scripts/run_peps.py --L 5 --J 1 --hz "$2" --bell Phi+ --eta 0 --nreal 1 --r0 0 --D "$1" --dt "$DT" --gloops "$GLOOPS" --tmax "$TMAX_TIMING" --out "$OUTP" > "$log" 2>&1
  else
    "$PY" scripts/run_peps.py --L 5 --J 1 --hz "$2" --bell Phi+ --eta 0 --nreal 1 --r0 0 --D "$1" --dt "$DT" --gloops "$GLOOPS" --times-from "$TIMES" --out "$OUTP" > "$log" 2>&1
  fi
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$1 hz$2: $m"; else echo "FAILED peps D$1 hz$2"; fi
}
compare_job() {  # D HZ
  local dir f x; dir="L5_hx0.5_J1_Phi+_hz$2_D$1_dt${DT}_g${GLOOPS}"; f="$OUTP/$dir/eta0_r0000.npz"; x=$(exact_ref "$2")
  if [ ! -f "$f" ]; then echo "missing PEPS file: $f"; return; fi
  if [ ! -f "$x" ]; then echo "missing exact file: $x"; return; fi
  "$PY" scripts/compare_peps_exact.py "$f" "$x" --out "$OUTP/compare/${dir}_eta0_r0000.csv" > /dev/null 2>&1
  [ -s "$OUTP/compare/${dir}_eta0_r0000.csv" ] || echo "compare failed: $f"
}
export -f exact_job peps_job compare_job

# 0) exact queue on the GPU in the background
( new_exact | while read -r HZ; do exact_job "$HZ"; done
  echo "[$(date -u +%FT%TZ)] L5 exact done"; touch "$MARK.exact" ) &
EXACT_PID=$!
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every minute
PAT="python scripts/run_peps.py --L 5 --J 1 --hz [0-9.]* --bell [A-Za-z+]* --eta 0 .*--out $OUTP"
( while [ ! -f "$MARK" ]; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--hz ([0-9.]+) --bell [A-Za-z+]+ --eta 0 .*--D ([0-9]+).*/D\2 hz\1/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}'); s=$(grep VmRSS /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmRSS_kB ${s:-0} VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &

# 1) PEPS
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
jobs_list | xargs -P "$P" -n 2 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] PEPS runs done"
# 2) comparison, once the exact queue has finished
wait "$EXACT_PID"
if [ "$JOBS" != "timing" ]; then
  echo "[$(date -u +%FT%TZ)] comparing"
  jobs_list | xargs -P "$P" -n 2 bash -c 'compare_job "$@"' _
fi
echo "[$(date -u +%FT%TZ)] ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > "$MARK"

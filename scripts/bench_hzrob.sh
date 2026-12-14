#!/usr/bin/env bash
# Robustness of the uniform-field result (report/D_hzrob_plan.md): h_x = 0.5, uniform coupling 1, Phi+ pair, t <= 10, Trotter step 0.025.
#   A  4x4, D = 4: uniform field 0.5 0.58 1 1.15 1.5 2 2.31 2.5 3 3.46 4 4.5 4.62 (no disorder)       13 PEPS runs
#                  random field eta = 6 (detuning only), landscapes r 0..9                             10 PEPS runs
#      The exact references exist (data/exact_hz, data/exact_hzscan); no new exact calculation.
#   B  5x5, D = 8: uniform field 0.58 2.31 3.46 4.62 (no disorder)                                      4 PEPS runs, 4 exact runs (GPU)
# Steps: (0) the exact queue of part B starts on the GPU in the background, one run at a time; (1) part A: PEPS (single thread, dense state at
# every output time) and comparison; (2) part B: PEPS (4 threads each, dense state every 10th output time, at most PB at once; a run starts
# when its own exact reference exists and at least MINFREE_GB of memory is available; running jobs are never touched) and comparison.
# Everything is written to data/exact_hzrob and data/peps_hzrob; existing directories are only read.
# Run on karax from the repository root:
#   mkdir -p data/peps_hzrob/logs && nohup scripts/bench_hzrob.sh > data/peps_hzrob/logs/run.log 2>&1 < /dev/null &
# Env overrides: PA (part A at once, default 23) PB (part B at once, default 4) MINFREE_GB (default 60) OUTX OUTP TMAX MARK JOBS (all|trial).
# Finished files are skipped, so rerunning resumes. Done marker: scratch/bench_hzrob.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export GLOOPS=8 DT=0.025
PA=${PA:-23}; PB=${PB:-4}
export MINFREE=${MINFREE_GB:-60}
export OUTX=${OUTX:-data/exact_hzrob} OUTP=${OUTP:-data/peps_hzrob} TMAX=${TMAX:-10}
export MARK=${MARK:-scratch/bench_hzrob.done}
JOBS=${JOBS:-all}
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f "$MARK" "$MARK.exact"
echo "[$(date -u +%FT%TZ)] hzrob start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); DT=$DT GLOOPS=$GLOOPS TMAX=$TMAX PA=$PA PB=$PB MINFREE_GB=$MINFREE JOBS=$JOBS; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_hzrob.sh > "$OUTP/logs/code_md5.txt"

# job = "L D HZ ETA R"  (HZ: uniform field; ETA: strength of the random field eta * u_i, 0 = none; R: landscape)
jobs_A() {
  if [ "$JOBS" = "trial" ]; then echo "4 2 3.46 0 0"; echo "4 2 0 6 3"; return; fi     # trial at bond dimension 2: no run of the plan is produced
  for HZ in 0.5 0.58 1 1.15 1.5 2 2.31 2.5 3 3.46 4 4.5 4.62; do echo "4 4 $HZ 0 0"; done
  for R in 0 1 2 3 4 5 6 7 8 9; do echo "4 4 0 6 $R"; done
}
jobs_B() {
  if [ "$JOBS" = "trial" ]; then echo "5 8 2.31 0 0"; return; fi
  for HZ in 2.31 0.58 3.46 4.62; do echo "5 8 $HZ 0 0"; done      # the cell with the larger random group first
}
# arguments that select the model, in one fixed order (the memory monitor parses them): --J --hz --bell --eta
model_args() { echo "--J 1 --hz $1 --bell Phi+ --eta $2"; }                                   # HZ ETA
dir_tag() { if [ "$1" = "0" ]; then echo "J1_Phi+"; else echo "J1_Phi+_hz$1"; fi; }           # HZ -> as the run scripts name the directories
exact_ref() {  # L HZ ETA R -> path of the exact reference (.npz)
  local b; b="eta$3_r$(printf %04d "$4").npz"
  if [ "$1" = "5" ]; then echo "$OUTX/L5_hx0.5_$(dir_tag "$2")/$b"; return; fi
  if [ "$3" != "0" ]; then echo "data/exact_hzscan/L4_hx0.5_J1_Phi+/$b"; return; fi
  case "$2" in 0.5|2.31|4.62) echo "data/exact_hz/L4_hx0.5_$(dir_tag "$2")/$b";; *) echo "data/exact_hzscan/L4_hx0.5_$(dir_tag "$2")/$b";; esac
}
export -f model_args dir_tag exact_ref
exact_job() {  # HZ   (5x5, GPU, one at a time)
  local log="$OUTX/logs/L5_hz$1.log"
  # shellcheck disable=SC2046
  "$PY" scripts/run_exact.py --L 5 --hx 0.5 $(model_args "$1" 0) --nreal 1 --r0 0 --tmax "$TMAX" --backend cupy --m-max 40 --tol 1e-10 --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ] && [ -f "$(exact_ref 5 "$1" 0 0)" ]; then echo "exact L5 hz$1: $m"; else echo "FAILED exact L5 hz$1"; fi
}
peps_job() {  # L D HZ ETA R
  local log="$OUTP/logs/runs/L$1_D$2_hz$3_eta$4_r$5.log" tf every
  tf=$(exact_ref "$1" "$3" "$4" "$5")
  if [ "$1" = "5" ]; then
    every=10
    while [ ! -f "${tf%.npz}.json" ]; do   # wait for the exact reference of this run (the .json is written after the .npz)
      if [ -f "$MARK.exact" ] && [ ! -f "${tf%.npz}.json" ]; then echo "FAILED peps L$1 D$2 hz$3 eta$4 r$5 (no exact reference)"; return; fi
      sleep 20
    done
  else
    every=1
    if [ ! -f "$tf" ]; then echo "FAILED peps L$1 D$2 hz$3 eta$4 r$5 (no exact reference $tf)"; return; fi
  fi
  # do not start a new run while less than MINFREE GiB is available (running jobs are never touched)
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  echo "[$(date -u +%FT%TZ)] start peps L$1 D$2 hz$3 eta$4 r$5"
  # shellcheck disable=SC2046
  "$PY" scripts/run_peps.py --L "$1" $(model_args "$3" "$4") --nreal 1 --r0 "$5" --D "$2" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every "$every" --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "L$1 D$2 hz$3 eta$4 r$5: $m"; else echo "FAILED peps L$1 D$2 hz$3 eta$4 r$5"; fi
}
compare_job() {  # L D HZ ETA R
  local dir b f; dir="L$1_hx0.5_$(dir_tag "$3")_D$2_dt${DT}_g${GLOOPS}"; b="eta$4_r$(printf %04d "$5")"; f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$1" "$3" "$4" "$5")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f exact_job peps_job compare_job

# 0) exact queue of part B on the GPU in the background, in the order of the PEPS queue
( jobs_B | while read -r _L _D HZ _E _R; do exact_job "$HZ"; done
  echo "[$(date -u +%FT%TZ)] L5 exact done"; touch "$MARK.exact" ) &
EXACT_PID=$!
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every minute
PAT="python scripts/run_peps.py --L [45] --J 1 --hz [0-9.]* --bell [A-Za-z+]* --eta [0-9.]* .*--out $OUTP"     # the + of Phi+ must sit inside a bracket (extended regex)
( while [ ! -f "$MARK" ]; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--L ([0-9]+) --J 1 --hz ([0-9.]+) --bell [A-Za-z+]+ --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/L\1 hz\2 eta\3 r\4 D\5/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}'); s=$(grep VmRSS /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmRSS_kB ${s:-0} VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &

# 1) part A: 4x4, D = 4, single thread
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] part A: $(jobs_A | wc -l) PEPS jobs (4x4, D = 4)"
jobs_A | xargs -P "$PA" -n 5 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] part A PEPS runs done; comparing"
jobs_A | xargs -P "$PA" -n 5 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] part A done"

# 2) part B: 5x5, D = 8, four threads each
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "[$(date -u +%FT%TZ)] part B: $(jobs_B | wc -l) PEPS jobs (5x5, D = 8)"
jobs_B | xargs -P "$PB" -n 5 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] part B PEPS runs done"
wait "$EXACT_PID"
jobs_B | xargs -P "$PB" -n 5 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > "$MARK"

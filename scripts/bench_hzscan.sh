#!/usr/bin/env bash
# Uniform longitudinal field in the lattice without disorder (report/D_hzscan_plan.md): 4x4, D = 8, h_x = 0.5, Phi+, t <= 10, Trotter step 0.025.
#   A  uniform coupling 1,    uniform field 0.58 1 1.15 1.5 2 2.5 3 3.46 4 4.5      10 runs
#   B  uniform coupling 2.45, uniform field 1.225 2.45 3.675 4.9 6.125              5 runs
#   R  uniform coupling 1, random field eta = 6 (detuning only), landscapes r 0..9  10 runs
# Steps: exact references at h_x = 0.5 (the h_x = 0 baselines exist: a longitudinal field changes no entanglement there), PEPS (D = 8,
# loops <= 8, dense states at every output time), comparison. Everything is written to data/exact_hzscan and data/peps_hzscan; existing
# directories are not touched.
# Run on karax from the repository root:
#   mkdir -p data/peps_hzscan/logs && nohup scripts/bench_hzscan.sh > data/peps_hzscan/logs/L4.log 2>&1 < /dev/null &
# Env overrides: P (PEPS at once, default 25) PX (exact at once, default 30) MINFREE_GB (default 60) OUTX OUTP TMAX (short trial runs) JOBS (all|trial).
# Finished files are skipped, so rerunning resumes. Done marker: scratch/bench_hzscan.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=8 GLOOPS=8 DT=0.025
P=${P:-25}
PX=${PX:-30}
export MINFREE=${MINFREE_GB:-60}
export OUTX=${OUTX:-data/exact_hzscan} OUTP=${OUTP:-data/peps_hzscan} TMAX=${TMAX:-10}
MARK=${MARK:-scratch/bench_hzscan.done}
JOBS=${JOBS:-all}
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f "$MARK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] uniform-field scan L$L D$D DT=$DT TMAX=$TMAX start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); GLOOPS=$GLOOPS P=$P PX=$PX MINFREE_GB=$MINFREE JOBS=$JOBS; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_hzscan.sh > "$OUTP/logs/code_md5.txt"

# job = "J HZ ETA R"  (J: uniform coupling; HZ: uniform field; ETA: strength of the random field eta * u_i, 0 = none; R: landscape)
jobs_list() {
  if [ "$JOBS" = "trial" ]; then echo "1 3.46 0 0"; echo "2.45 1.225 0 0"; echo "1 0 6 3"; return; fi
  for HZ in 0.58 1 1.15 1.5 2 2.5 3 3.46 4 4.5; do echo "1 $HZ 0 0"; done
  for HZ in 1.225 2.45 3.675 4.9 6.125; do echo "2.45 $HZ 0 0"; done
  for R in 0 1 2 3 4 5 6 7 8 9; do echo "1 0 6 $R"; done
}
# arguments that select the model, in one fixed order (the memory monitor parses them): --J --hz --bell --eta
model_args() { echo "--J $1 --hz $2 --bell Phi+ --eta $3"; }                                   # J HZ ETA
dir_tag() { if [ "$2" = "0" ]; then echo "J$1_Phi+"; else echo "J$1_Phi+_hz$2"; fi; }          # J HZ -> as the run scripts name the directories
exact_ref() { echo "$OUTX/L${L}_hx0.5_$(dir_tag "$1" "$2")/eta$3_r$(printf %04d "$4").npz"; }   # J HZ ETA R
export -f model_args dir_tag exact_ref
exact_job() {  # J HZ ETA R
  local log="$OUTX/logs/J$1_hz$2_eta$3_r$4.log"
  # shellcheck disable=SC2046
  "$PY" scripts/run_exact.py --L "$L" --hx 0.5 $(model_args "$1" "$2" "$3") --nreal 1 --r0 "$4" --tmax "$TMAX" --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ] && [ -f "$(exact_ref "$1" "$2" "$3" "$4")" ]; then echo "exact J$1 hz$2 eta$3 r$4: $m"; else echo "FAILED exact J$1 hz$2 eta$3 r$4"; fi
}
peps_job() {  # J HZ ETA R
  local log="$OUTP/logs/runs/D${D}_J$1_hz$2_eta$3_r$4.log" tf
  tf=$(exact_ref "$1" "$2" "$3" "$4")
  if [ ! -f "$tf" ]; then echo "FAILED peps J$1 hz$2 eta$3 r$4 (no exact reference $tf)"; return; fi
  # do not start a new run while less than MINFREE GiB is available (running jobs are never touched)
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  # shellcheck disable=SC2046
  "$PY" scripts/run_peps.py --L "$L" $(model_args "$1" "$2" "$3") --nreal 1 --r0 "$4" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$D J$1 hz$2 eta$3 r$4: $m"; else echo "FAILED peps D$D J$1 hz$2 eta$3 r$4"; fi
}
compare_job() {  # J HZ ETA R
  local dir b f; dir="L${L}_hx0.5_$(dir_tag "$1" "$2")_D${D}_dt${DT}_g${GLOOPS}"; b="eta$3_r$(printf %04d "$4")"; f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$1" "$2" "$3" "$4")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f exact_job peps_job compare_job

# 1) exact references at h_x = 0.5
jobs_list | xargs -P "$PX" -n 4 bash -c 'exact_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L exact done"
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every minute
PAT="python scripts/run_peps.py --L $L --J [0-9.]* --hz [0-9.]* --bell [A-Za-z+]* --eta [0-9.]* .*--out $OUTP"
( sleep 30
  while pgrep -f "$PAT" > /dev/null; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--J ([0-9.]+) --hz ([0-9.]+) --bell ([A-Za-z+]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/J\1 hz\2 \3 eta\4 r\5 D\6/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
# 2) PEPS
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
jobs_list | xargs -P "$P" -n 4 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D PEPS runs done; comparing"
# 3) comparison with the exact references, in parallel
jobs_list | xargs -P "$P" -n 4 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > "$MARK"

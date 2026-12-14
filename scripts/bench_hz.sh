#!/usr/bin/env bash
# Uniform longitudinal field on strong coupling disorder (report/D_hz_plan.md): 4x4, D = 8, h_x = 0.5, Phi+, t <= 10,
# bond landscapes r 0..9 of the existing coupling-only runs, W = 2 and 4, no random on-site field.
#   small uniform field h_z = 0.5 (W = 2 and 4)                                   20 runs
#   uniform field with the rms of the matched random field: 2.31 (W = 2), 4.62 (W = 4)   20 runs
#   no disorder: (uniform coupling, field) = (1, 0.5) (1, 2.31) (1, 4.62) (1.48, 0.5) (1.48, 2.31) (2.45, 0.5) (2.45, 4.62)   7 runs
# Steps: exact references at h_x = 0.5 (the h_x = 0 baselines exist: a longitudinal field changes no entanglement there), PEPS (D = 8,
# loops <= 8, dense states at every output time), comparison. Everything is written to data/exact_hz and data/peps_hz; existing
# directories are not touched.
# Run on karax from the repository root:
#   mkdir -p data/peps_hz/logs && nohup scripts/bench_hz.sh > data/peps_hz/logs/L4.log 2>&1 < /dev/null &
# Env overrides: P (PEPS at once, default 25) PX (exact at once, default 30) MINFREE_GB (default 60) OUTX OUTP TMAX (short trial runs).
# Finished files are skipped, so rerunning resumes. Done marker: scratch/bench_hz.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=8 GLOOPS=8 DT=0.025
P=${P:-25}
PX=${PX:-30}
export MINFREE=${MINFREE_GB:-60}
export OUTX=${OUTX:-data/exact_hz} OUTP=${OUTP:-data/peps_hz} TMAX=${TMAX:-10}
MARK=${MARK:-scratch/bench_hz.done}
JOBS=${JOBS:-all}
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f "$MARK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] uniform-field control L$L D$D DT=$DT TMAX=$TMAX start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); GLOOPS=$GLOOPS P=$P PX=$PX MINFREE_GB=$MINFREE JOBS=$JOBS; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_hz.sh > "$OUTP/logs/code_md5.txt"

# job = "J W HZ R"  (J: uniform part of the couplings; W: coupling disorder, 0 = none)
jobs_list() {
  if [ "$JOBS" = "trial" ]; then echo "1 2 0.5 0"; echo "1.48 0 2.31 0"; return; fi
  for HZ in 0.5 2.31 4.62; do echo "1 0 $HZ 0"; done
  for HZ in 0.5 2.31; do echo "1.48 0 $HZ 0"; done
  for HZ in 0.5 4.62; do echo "2.45 0 $HZ 0"; done
  for W in 2 4; do for R in 0 1 2 3 4 5 6 7 8 9; do echo "1 $W 0.5 $R"; done; done
  for R in 0 1 2 3 4 5 6 7 8 9; do echo "1 2 2.31 $R"; done
  for R in 0 1 2 3 4 5 6 7 8 9; do echo "1 4 4.62 $R"; done
}
# arguments that select the model, in one fixed order (the memory monitor parses them): --J --bond-W --hz --bell
model_args() { echo "--J $1 --bond-W $2 --hz $3 --bell Phi+"; }                               # J W HZ
dir_tag() { if [ "$2" = "0" ]; then echo "J$1_Phi+_hz$3"; else echo "J$1_Phi+_W$2_hz$3"; fi; }  # J W HZ -> as the run scripts name the directories
exact_ref() { echo "$OUTX/L${L}_hx0.5_$(dir_tag "$1" "$2" "$3")/eta0_r$(printf %04d "$4").npz"; }   # J W HZ R
export -f model_args dir_tag exact_ref
exact_job() {  # J W HZ R
  local log="$OUTX/logs/J$1_W$2_hz$3_r$4.log"
  # shellcheck disable=SC2046
  "$PY" scripts/run_exact.py --L "$L" --hx 0.5 $(model_args "$1" "$2" "$3") --eta 0 --nreal 1 --r0 "$4" --tmax "$TMAX" --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ] && [ -f "$(exact_ref "$1" "$2" "$3" "$4")" ]; then echo "exact J$1 W$2 hz$3 r$4: $m"; else echo "FAILED exact J$1 W$2 hz$3 r$4"; fi
}
peps_job() {  # J W HZ R
  local log="$OUTP/logs/runs/D${D}_J$1_W$2_hz$3_r$4.log" tf
  tf=$(exact_ref "$1" "$2" "$3" "$4")
  if [ ! -f "$tf" ]; then echo "FAILED peps J$1 W$2 hz$3 r$4 (no exact reference $tf)"; return; fi
  # do not start a new run while less than MINFREE GiB is available (running jobs are never touched)
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  # shellcheck disable=SC2046
  "$PY" scripts/run_peps.py --L "$L" $(model_args "$1" "$2" "$3") --eta 0 --nreal 1 --r0 "$4" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$D J$1 W$2 hz$3 r$4: $m"; else echo "FAILED peps D$D J$1 W$2 hz$3 r$4"; fi
}
compare_job() {  # J W HZ R
  local dir b f; dir="L${L}_hx0.5_$(dir_tag "$1" "$2" "$3")_D${D}_dt${DT}_g${GLOOPS}"; b="eta0_r$(printf %04d "$4")"; f="$OUTP/$dir/$b.npz"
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
PAT="python scripts/run_peps.py --L $L --J [0-9.]* --bond-W [0-9.]* --hz [0-9.]* .*--out $OUTP"
( sleep 30
  while pgrep -f "$PAT" > /dev/null; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--J ([0-9.]+) --bond-W ([0-9.]+) --hz ([0-9.]+) --bell ([A-Za-z+]+) .*--r0 ([0-9]+) --D ([0-9]+).*/J\1 W\2 hz\3 \4 r\5 D\6/')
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

#!/usr/bin/env bash
# Does the abrupt failure episode appear at bond dimension 5 to 8 when the Trotter step is halved? (report/D_hzdt_plan.md): 4x4, h_x = 0.5,
# uniform coupling 1, no disorder, Phi+ pair, t <= 10, Trotter step 0.0125; uniform field 3.46 4 4.5 4.62 at bond dimension 4 5 6 7 8 (20 PEPS
# runs). The exact references exist (data/exact_hz, data/exact_hzscan); no new exact calculation. Steps: PEPS (single thread, dense state at
# every output time, loops <= 8), comparison. Everything is written to data/peps_hzdt; existing directories are only read.
# Run on karax from the repository root:
#   mkdir -p data/peps_hzdt/logs && (setsid nohup scripts/bench_hzdt.sh > data/peps_hzdt/logs/run.log 2>&1 < /dev/null &)
# Env overrides: P (runs at once, default 20) MINFREE_GB (default 60) OUTP MARK JOBS (all|trial). Finished files are skipped, so rerunning resumes.
# Done marker: scratch/bench_hzdt.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export GLOOPS=8 DT=0.0125
P=${P:-20}
export MINFREE=${MINFREE_GB:-60}
export OUTP=${OUTP:-data/peps_hzdt}
export MARK=${MARK:-scratch/bench_hzdt.done}
JOBS=${JOBS:-all}
mkdir -p "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f "$MARK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] hzdt start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); DT=$DT GLOOPS=$GLOOPS P=$P MINFREE_GB=$MINFREE JOBS=$JOBS; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_hzdt.sh > "$OUTP/logs/code_md5.txt"

# job = "D HZ"; the largest bond dimension first (the longest runs)
jobs_list() {
  if [ "$JOBS" = "trial" ]; then echo "3 2"; return; fi        # trial at bond dimension 3 and field 2: no run of the plan is produced
  for D in 8 7 6 5 4; do for HZ in 4.62 4.5 4 3.46; do echo "$D $HZ"; done; done
}
exact_ref() {  # HZ -> path of the exact reference (.npz)
  case "$1" in 0.5|2.31|4.62) echo "data/exact_hz/L4_hx0.5_J1_Phi+_hz$1/eta0_r0000.npz";; *) echo "data/exact_hzscan/L4_hx0.5_J1_Phi+_hz$1/eta0_r0000.npz";; esac
}
export -f exact_ref
peps_job() {  # D HZ
  local log="$OUTP/logs/runs/D$1_hz$2.log" tf
  tf=$(exact_ref "$2")
  if [ ! -f "$tf" ]; then echo "FAILED peps D$1 hz$2 (no exact reference $tf)"; return; fi
  # do not start a new run while less than MINFREE GiB is available (running jobs are never touched)
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  echo "[$(date -u +%FT%TZ)] start peps D$1 hz$2"
  "$PY" scripts/run_peps.py --L 4 --J 1 --hz "$2" --bell Phi+ --eta 0 --nreal 1 --r0 0 --D "$1" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$1 hz$2: $m"; else echo "FAILED peps D$1 hz$2"; fi
}
compare_job() {  # D HZ
  local dir f; dir="L4_hx0.5_J1_Phi+_hz$2_D$1_dt${DT}_g${GLOOPS}"; f="$OUTP/$dir/eta0_r0000.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$2")" --out "$OUTP/compare/${dir}_eta0_r0000.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f peps_job compare_job
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every minute
PAT="python scripts/run_peps.py --L 4 --J 1 --hz [0-9.]* --bell [A-Za-z+]* --eta 0 .*--out $OUTP"
( while [ ! -f "$MARK" ]; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--hz ([0-9.]+) --bell [A-Za-z+]+ --eta 0 .*--D ([0-9]+).*/D\2 hz\1/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}'); s=$(grep VmRSS /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmRSS_kB ${s:-0} VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
jobs_list | xargs -P "$P" -n 2 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] PEPS runs done; comparing"
jobs_list | xargs -P "$P" -n 2 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > "$MARK"

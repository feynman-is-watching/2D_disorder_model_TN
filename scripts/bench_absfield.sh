#!/usr/bin/env bash
# Longitudinal field with the sizes of the landscape and one sign (report/D_absfield_plan.md): 4x4, h_x = 0.5, J = 1, t <= 10.
#   abs   h_i = ETA |u_i|  (u: site landscape of realisation R; option --eta-mode abs)
#   uni   uniform field h_i = HZ on a lattice without disorder (option --hz), for the 'independent sites' curve
#   exact abs: ETA = 4 8  x  R 0..99  x  Bell pair Phi+ and none      400 runs
#         uni: HZ = 5 6 7 8, Phi+                                        4 runs
#   PEPS  D = 8, Trotter step 0.025, loops <= 8, dense state at every output time
#         abs: ETA = 4 8  x  R 0..9 (Phi+)                              20 runs
# Steps: 1) the exact references of the PEPS runs, 2) the other exact runs, 3) PEPS, 4) comparison with the exact references.
# Everything is written to data/exact_absfield and data/peps_absfield; existing directories are not touched.
# Run on karax from the repository root:
#   mkdir -p data/peps_absfield/logs && (setsid nohup scripts/bench_absfield.sh > data/peps_absfield/logs/run.log 2>&1 < /dev/null &)
# Env overrides: P (PEPS at once, default 20) PX (exact at once, default 30) MINFREE_GB (default 60) OUTX OUTP TMAX (short trial runs)
#                JOBS (all|trial) STAGES (default "exact peps"; "exact" stops after step 2).
# Finished files are skipped, so rerunning resumes. Markers: scratch/bench_absfield.exact.done (after step 2), scratch/bench_absfield.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=8 GLOOPS=8 DT=0.025
P=${P:-20}
PX=${PX:-30}
export MINFREE=${MINFREE_GB:-60}
export OUTX=${OUTX:-data/exact_absfield} OUTP=${OUTP:-data/peps_absfield} TMAX=${TMAX:-10}
MARK=${MARK:-scratch/bench_absfield.done}
MARKX=${MARKX:-scratch/bench_absfield.exact.done}
JOBS=${JOBS:-all}
STAGES=${STAGES:-exact peps}
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f "$MARK" "$MARKX"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] size-random field L$L D$D DT=$DT TMAX=$TMAX start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); GLOOPS=$GLOOPS P=$P PX=$PX MINFREE_GB=$MINFREE JOBS=$JOBS STAGES=$STAGES; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_absfield.sh > "$OUTP/logs/code_md5.txt"

ETAS="4 8"
HZS="5 6 7 8"
# job = "KIND X R BELL"   (KIND: abs -> X is eta;  uni -> X is the uniform field, R = 0)
jobs_peps() {
  if [ "$JOBS" = "trial" ]; then echo "abs 8 3 Phi+"; echo "abs 4 20 Phi+"; return; fi
  for E in $ETAS; do for R in 0 1 2 3 4 5 6 7 8 9; do echo "abs $E $R Phi+"; done; done
}
jobs_exact_all() {
  if [ "$JOBS" = "trial" ]; then jobs_peps; echo "abs 8 3 none"; echo "uni 6 0 Phi+"; return; fi
  for E in $ETAS; do for R in $(seq 0 99); do for B in Phi+ none; do echo "abs $E $R $B"; done; done; done
  for H in $HZS; do echo "uni $H 0 Phi+"; done
}
jobs_exact_rest() { jobs_exact_all | grep -v -x -F -f <(jobs_peps); }
# arguments that select the model, in one fixed order (the memory monitor parses them)
model_args() { if [ "$1" = "abs" ]; then echo "--J 1 --eta-mode abs --bell $4 --eta $2"; else echo "--J 1 --hz $2 --bell $4 --eta 0"; fi; }                 # KIND X R BELL
dir_tag() { if [ "$1" = "abs" ]; then echo "J1_$4_etaabs"; else echo "J1_$4_hz$2"; fi; }                                                                   # as the run scripts name the directories
stem() { if [ "$1" = "abs" ]; then echo "eta$2_r$(printf %04d "$3")"; else echo "eta0_r$(printf %04d "$3")"; fi; }
exact_ref() { echo "$OUTX/L${L}_hx0.5_$(dir_tag "$@")/$(stem "$@").npz"; }
export -f model_args dir_tag stem exact_ref
exact_job() {  # KIND X R BELL
  local log="$OUTX/logs/$1_$2_r$3_$4.log"
  # shellcheck disable=SC2046
  "$PY" scripts/run_exact.py --L "$L" --hx 0.5 $(model_args "$@") --nreal 1 --r0 "$3" --tmax "$TMAX" --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ] && [ -f "$(exact_ref "$@")" ]; then echo "exact $1 $2 r$3 $4: $m"; else echo "FAILED exact $1 $2 r$3 $4"; fi
}
peps_job() {  # KIND X R BELL
  local log="$OUTP/logs/runs/D${D}_$1_$2_r$3.log" tf
  tf=$(exact_ref "$@")
  if [ ! -f "$tf" ]; then echo "FAILED peps $1 $2 r$3 (no exact reference $tf)"; return; fi
  # do not start a new run while less than MINFREE GiB is available (running jobs are never touched)
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  # shellcheck disable=SC2046
  "$PY" scripts/run_peps.py --L "$L" $(model_args "$@") --nreal 1 --r0 "$3" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$D $1 $2 r$3: $m"; else echo "FAILED peps D$D $1 $2 r$3"; fi
}
compare_job() {  # KIND X R BELL
  local dir b f; dir="L${L}_hx0.5_$(dir_tag "$@")_D${D}_dt${DT}_g${GLOOPS}"; b=$(stem "$@"); f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$@")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f exact_job peps_job compare_job

# 1) exact references of the PEPS runs, 2) the other exact runs
echo "[$(date -u +%FT%TZ)] $(jobs_peps | wc -l) exact references of the PEPS runs"
jobs_peps | xargs -P "$PX" -n 4 bash -c 'exact_job "$@"' _
echo "[$(date -u +%FT%TZ)] $(jobs_exact_rest | wc -l) further exact runs"
jobs_exact_rest | xargs -P "$PX" -n 4 bash -c 'exact_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L exact done: $(find "$OUTX" -name 'eta*_r*.npz' | wc -l) files"
echo "exit 0 $(date -u +%FT%TZ)" > "$MARKX"
case " $STAGES " in *" peps "*) ;; *) echo "[$(date -u +%FT%TZ)] STAGES=$STAGES: stopping after the exact runs"; exit 0;; esac

# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every minute
PAT="scripts/run_peps.py --L $L .*--out $OUTP"
( sleep 30
  while pgrep -f "$PAT" > /dev/null; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/abs eta\1 r\2 D\3/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
# 3) PEPS
echo "[$(date -u +%FT%TZ)] $(jobs_peps | wc -l) PEPS jobs"
jobs_peps | xargs -P "$P" -n 4 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D PEPS runs done; comparing"
# 4) comparison with the exact references, in parallel
jobs_peps | xargs -P "$P" -n 4 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > "$MARK"

#!/usr/bin/env bash
# Longitudinal field of constant size with a random sign (report/D_binary_plan.md): 4x4, h_x = 0.5, J = 1, t <= 10.
#   h_i = H s_i,  s_i = -1 where u_i < 2P - 1 (u: site landscape of realisation R), or one of the fixed patterns only_b | pair | staggered
#   exact  H = 2.31 4.62  x  P = 0.125 0.25 0.5  x  R 0..99  x  Bell pair Phi+ and none      1200 runs
#          fixed patterns x H x (Phi+, none)                                                    12 runs
#   PEPS   D = 8, Trotter step 0.025, loops <= 8, dense state at every output time
#          H x P = 0.25 0.5 x R 0..9 (Phi+)                                                     40 runs
#          fixed patterns x H (Phi+)                                                             6 runs
# Steps: 1) the exact references of the PEPS runs, 2) the other exact runs, 3) PEPS, 4) comparison with the exact references.
# Everything is written to data/exact_binary and data/peps_binary; existing directories are not touched.
# Run on karax from the repository root:
#   mkdir -p data/peps_binary/logs && (setsid nohup scripts/bench_binary.sh > data/peps_binary/logs/run.log 2>&1 < /dev/null &)
# Env overrides: P (PEPS at once, default 25) PX (exact at once, default 30) MINFREE_GB (default 60) OUTX OUTP TMAX (short trial runs)
#                JOBS (all|trial) STAGES (default "exact peps"; "exact" stops after step 2).
# Finished files are skipped, so rerunning resumes. Markers: scratch/bench_binary.exact.done (after step 2), scratch/bench_binary.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=8 GLOOPS=8 DT=0.025
P=${P:-25}
PX=${PX:-30}
export MINFREE=${MINFREE_GB:-60}
export OUTX=${OUTX:-data/exact_binary} OUTP=${OUTP:-data/peps_binary} TMAX=${TMAX:-10}
MARK=${MARK:-scratch/bench_binary.done}
MARKX=${MARKX:-scratch/bench_binary.exact.done}
JOBS=${JOBS:-all}
STAGES=${STAGES:-exact peps}
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f "$MARK" "$MARKX"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] sign-random field L$L D$D DT=$DT TMAX=$TMAX start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); GLOOPS=$GLOOPS P=$P PX=$PX MINFREE_GB=$MINFREE JOBS=$JOBS STAGES=$STAGES; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_binary.sh > "$OUTP/logs/code_md5.txt"

HS="2.31 4.62"
FIXED="only_b pair staggered"
# job = "H PAT P R BELL"   (PAT: landscape | only_b | pair | staggered;  P: probability of a flip, 0.5 as a dummy for the fixed patterns)
jobs_peps() {
  if [ "$JOBS" = "trial" ]; then echo "4.62 landscape 0.5 3 Phi+"; echo "2.31 staggered 0.5 0 Phi+"; return; fi
  for H in $HS; do
    for PP in 0.25 0.5; do for R in 0 1 2 3 4 5 6 7 8 9; do echo "$H landscape $PP $R Phi+"; done; done
    for PAT in $FIXED; do echo "$H $PAT 0.5 0 Phi+"; done
  done
}
jobs_exact_all() {
  if [ "$JOBS" = "trial" ]; then jobs_peps; echo "4.62 landscape 0.5 3 none"; echo "2.31 landscape 0.125 12 Phi+"; return; fi
  for H in $HS; do
    for PP in 0.125 0.25 0.5; do for R in $(seq 0 99); do for B in Phi+ none; do echo "$H landscape $PP $R $B"; done; done; done
    for PAT in $FIXED; do for B in Phi+ none; do echo "$H $PAT 0.5 0 $B"; done; done
  done
}
jobs_exact_rest() { jobs_exact_all | grep -v -x -F -f <(jobs_peps); }
# arguments that select the model, in one fixed order (the memory monitor parses them)
model_args() { echo "--J 1 --hs $1 --hs-p $3 --hs-pattern $2 --bell $5 --eta 0"; }                                             # H PAT P R BELL
dir_tag() { if [ "$2" = "landscape" ]; then echo "J1_$5_hs$1p$3"; else echo "J1_$5_hs$1$2"; fi; }                              # as the run scripts name the directories
exact_ref() { echo "$OUTX/L${L}_hx0.5_$(dir_tag "$@")/eta0_r$(printf %04d "$4").npz"; }
export -f model_args dir_tag exact_ref
exact_job() {  # H PAT P R BELL
  local log="$OUTX/logs/hs$1_$2_p$3_r$4_$5.log"
  # shellcheck disable=SC2046
  "$PY" scripts/run_exact.py --L "$L" --hx 0.5 $(model_args "$@") --nreal 1 --r0 "$4" --tmax "$TMAX" --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ] && [ -f "$(exact_ref "$@")" ]; then echo "exact hs$1 $2 p$3 r$4 $5: $m"; else echo "FAILED exact hs$1 $2 p$3 r$4 $5"; fi
}
peps_job() {  # H PAT P R BELL
  local log="$OUTP/logs/runs/D${D}_hs$1_$2_p$3_r$4.log" tf
  tf=$(exact_ref "$@")
  if [ ! -f "$tf" ]; then echo "FAILED peps hs$1 $2 p$3 r$4 (no exact reference $tf)"; return; fi
  # do not start a new run while less than MINFREE GiB is available (running jobs are never touched)
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  # shellcheck disable=SC2046
  "$PY" scripts/run_peps.py --L "$L" $(model_args "$@") --nreal 1 --r0 "$4" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$D hs$1 $2 p$3 r$4: $m"; else echo "FAILED peps D$D hs$1 $2 p$3 r$4"; fi
}
compare_job() {  # H PAT P R BELL
  local dir b f; dir="L${L}_hx0.5_$(dir_tag "$@")_D${D}_dt${DT}_g${GLOOPS}"; b="eta0_r$(printf %04d "$4")"; f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$@")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f exact_job peps_job compare_job

# 1) exact references of the PEPS runs, 2) the other exact runs
echo "[$(date -u +%FT%TZ)] $(jobs_peps | wc -l) exact references of the PEPS runs"
jobs_peps | xargs -P "$PX" -n 5 bash -c 'exact_job "$@"' _
echo "[$(date -u +%FT%TZ)] $(jobs_exact_rest | wc -l) further exact runs"
jobs_exact_rest | xargs -P "$PX" -n 5 bash -c 'exact_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L exact done: $(find "$OUTX" -name 'eta0_r*.npz' | wc -l) files"
echo "exit 0 $(date -u +%FT%TZ)" > "$MARKX"
case " $STAGES " in *" peps "*) ;; *) echo "[$(date -u +%FT%TZ)] STAGES=$STAGES: stopping after the exact runs"; exit 0;; esac

# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every minute
PAT="scripts/run_peps.py --L $L .*--out $OUTP"
( sleep 30
  while pgrep -f "$PAT" > /dev/null; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--hs ([0-9.]+) --hs-p ([0-9.]+) --hs-pattern ([a-z_]+) .*--r0 ([0-9]+) --D ([0-9]+).*/hs\1 p\2 \3 r\4 D\5/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
# 3) PEPS
echo "[$(date -u +%FT%TZ)] $(jobs_peps | wc -l) PEPS jobs"
jobs_peps | xargs -P "$P" -n 5 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D PEPS runs done; comparing"
# 4) comparison with the exact references, in parallel
jobs_peps | xargs -P "$P" -n 5 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > "$MARK"

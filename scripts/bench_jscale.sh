#!/usr/bin/env bash
# Coupling-size control (report/D_jscale_plan.md): on-site disorder only, with the uniform coupling J_u enlarged to the size of the
# disordered couplings of the coupling-only runs.  4x4, D = 8, h_x = 0.5, Phi+ pair, t <= 10.
#   a1: J_u 1.48, eta 4, r 0..9      a2: J_u 1.22, eta 4, r 0..9
#   b1: J_u 2.45, eta 8, r 0..9      b2: J_u 2.07, eta 8, r 0..9
#   b0: J 1,     eta 8, r 5..9  (baseline to ten landscapes; exact references of step C in data/exact are read, not recomputed)
#   c0: J_u 1.22 1.48 2.07 2.45, eta 0  (no disorder)
# Steps: exact references at h_x = 0.5 (and one h_x = 0 run per J_u for the baseline), PEPS (D = 8, loops <= 8, dense states),
# comparison.  Everything is written to data/exact_jscale and data/peps_jscale; data/exact is only read.
# Run on karax from the repository root:
#   mkdir -p data/peps_jscale/logs && nohup scripts/bench_jscale.sh > data/peps_jscale/logs/L4.log 2>&1 < /dev/null &
# Env overrides: P (PEPS at once, default 25) PX (exact at once, default 30) MINFREE_GB (default 60) DT (Trotter step, default 0.025).
# Finished files are skipped, so rerunning resumes. Done marker: scratch/bench_jscale.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=8 GLOOPS=8
export DT=${DT:-0.025}
P=${P:-25}
PX=${PX:-30}
export MINFREE=${MINFREE_GB:-60}
export OUTX=data/exact_jscale OUTP=data/peps_jscale
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_jscale.done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] coupling-size control L$L D$D DT=$DT start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); GLOOPS=$GLOOPS P=$P PX=$PX MINFREE_GB=$MINFREE; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_jscale.sh > "$OUTP/logs/code_md5.txt"

# "J eta r" of every PEPS run; the two main bundles first
jobs_list() {
  for R in 0 1 2 3 4 5 6 7 8 9; do echo "1.48 4 $R"; done
  for R in 0 1 2 3 4 5 6 7 8 9; do echo "2.45 8 $R"; done
  for R in 0 1 2 3 4 5 6 7 8 9; do echo "1.22 4 $R"; done
  for R in 0 1 2 3 4 5 6 7 8 9; do echo "2.07 8 $R"; done
  for R in 5 6 7 8 9; do echo "1 8 $R"; done
  for J in 1.22 1.48 2.07 2.45; do echo "$J 0 0"; done
}
exact_ref() {  # J eta r
  if [ "$1" = "1" ]; then echo "data/exact/L${L}_hx0.5_J1_Phi+/eta$2_r$(printf %04d "$3").npz"
  else echo "$OUTX/L${L}_hx0.5_J$1_Phi+/eta$2_r$(printf %04d "$3").npz"; fi
}
export -f exact_ref
exact_job() {  # hx J eta r
  local log="$OUTX/logs/hx$1_J$2_eta$3_r$4.log"
  "$PY" scripts/run_exact.py --L "$L" --hx "$1" --J "$2" --eta "$3" --nreal 1 --r0 "$4" --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "hx$1 J$2 eta$3 r$4: $m"; else echo "FAILED exact hx$1 J$2 eta$3 r$4"; fi
}
export -f exact_job
peps_job() {  # J eta r
  local log="$OUTP/logs/runs/D${D}_dt${DT}_J$1_eta$2_r$3.log" tf
  tf=$(exact_ref "$1" "$2" "$3")
  if [ ! -f "$tf" ]; then echo "FAILED peps J$1 eta$2 r$3 (no exact reference $tf)"; return; fi
  # do not start a new run while less than MINFREE GiB is available (running jobs are never touched)
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  "$PY" scripts/run_peps.py --L "$L" --J "$1" --eta "$2" --nreal 1 --r0 "$3" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$D dt$DT J$1 eta$2 r$3: $m"; else echo "FAILED peps D$D dt$DT J$1 eta$2 r$3"; fi
}
export -f peps_job
compare_job() {  # J eta r
  local dir="L${L}_hx0.5_J$1_Phi+_D${D}_dt${DT}_g${GLOOPS}" b="eta$2_r$(printf %04d "$3")"
  local f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$1" "$2" "$3")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f compare_job

# 1) exact references: h_x = 0.5 for every run with J != 1, and h_x = 0 without disorder for every J_u (baseline of the entropies)
{ jobs_list | while read -r J E R; do [ "$J" = "1" ] || echo "0.5 $J $E $R"; done
  for J in 1.22 1.48 2.07 2.45; do echo "0 $J 0 0"; done; } | xargs -P "$PX" -n 4 bash -c 'exact_job "$@"' _
for R in 5 6 7 8 9; do f=$(exact_ref 1 8 "$R"); [ -f "$f" ] && echo "exact reference present: $f" || echo "MISSING exact reference: $f"; done
echo "[$(date -u +%FT%TZ)] L$L exact done"
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes), every minute
PAT="python scripts/run_peps.py --L $L --J [0-9.]* --eta [0-9.]* .*--out $OUTP"
( sleep 30
  while pgrep -f "$PAT" > /dev/null; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--L ([0-9]+) --J ([0-9.]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/L\1 J\2 eta\3 r\4 D\5/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
# 2) PEPS
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
jobs_list | xargs -P "$P" -n 3 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D PEPS runs done; comparing"
# 3) comparison with the exact references, in parallel
jobs_list | xargs -P "$P" -n 3 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_jscale.done

#!/usr/bin/env bash
# The combined-disorder map at bond dimension 4 (report/D_mix_plan4.md): 4x4, D = 4, 120 PEPS runs in one pool.
#   mixed points W in {0.25, 0.5, 1} x eta in {1, 4, 16} x r 0..9 (90), coupling only (eta = 0) x r 5..9 (15), on-site only (W = 0) x r 5..9 (15).
# No exact run: every reference exists (data/exact_mix for W > 0, the step-C tree data/exact for W = 0; both are only read).
# New files go to data/peps_mix (D4 directories and compare/); the pure-family trees are not touched.
# Run on karax from the repository root:  nohup scripts/bench_D_mix_D4.sh > data/peps_mix/logs/L4_D4.log 2>&1 &
# Env overrides: P=30 MINFREE_GB=60. Finished files are skipped, so rerunning resumes. Done marker: scratch/bench_D_mix_D4.done.
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=4 DT=0.025 GLOOPS=8
WS="0.25 0.5 1"; ETAS="1 4 16"; P=${P:-30}
export MINFREE=${MINFREE_GB:-60}
export OUTX=data/exact_mix OUTP=data/peps_mix OUTS=data/exact
mkdir -p "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_D_mix_D4.done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] mix bench D$D L$L start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); WS=$WS ETAS=$ETAS DT=$DT GLOOPS=$GLOOPS P=$P MINFREE_GB=$MINFREE; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_D_mix_D4.sh > "$OUTP/logs/code_md5_D4.txt"

exact_ref() {  # exact reference of (W, eta, r): the mix tree for W > 0, the step-C tree for W = 0
  if [ "$1" = "0" ]; then echo "$OUTS/L${L}_hx0.5_J1_Phi+/eta$2_r$(printf %04d "$3").npz"; else echo "$OUTX/L${L}_hx0.5_J1_Phi+_W$1/eta$2_r$(printf %04d "$3").npz"; fi
}
export -f exact_ref
peps_job() {  # W eta r
  local log="$OUTP/logs/runs/D${D}_W$1_eta$2_r$3.log" tf
  tf=$(exact_ref "$1" "$2" "$3")
  if [ ! -f "$tf" ]; then echo "FAILED peps D$D W$1 eta$2 r$3 (no exact reference $tf)"; return; fi
  # do not start a new run while less than MINFREE GiB is available (running jobs are never touched)
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  "$PY" scripts/run_peps.py --L "$L" --bond-W "$1" --eta "$2" --nreal 1 --r0 "$3" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$D W$1 eta$2 r$3: $m"; else echo "FAILED peps D$D W$1 eta$2 r$3"; fi
}
export -f peps_job

jobs_list() {  # realisations outermost so that the three families are interleaved
  for R in 0 1 2 3 4 5 6 7 8 9; do
    for W in $WS; do for E in $ETAS; do echo "$W $E $R"; done; done
    if [ "$R" -ge 5 ]; then
      for W in $WS; do echo "$W 0 $R"; done
      for E in $ETAS; do echo "0 $E $R"; done
    fi
  done
}
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
# peak resident memory of the PEPS processes of this driver (VmHWM in kB of 1024 bytes), every minute
( sleep 20
  while pgrep -f "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--D $D --dt .*--out $OUTP" > /dev/null; do
    for pid in $(pgrep -f "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--D $D --dt .*--out $OUTP"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--L ([0-9]+) --bond-W ([0-9.]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/L\1 W\2 eta\3 r\4 D\5/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--D $D --dt")"
    sleep 60
  done ) >> "$OUTP/logs/rss_D4.log" 2>&1 &
jobs_list | xargs -P "$P" -n 3 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D PEPS runs done; comparing"
jobs_list | while read -r W E R; do
  if [ "$W" = "0" ]; then dir="L${L}_hx0.5_J1_Phi+_D${D}_dt${DT}_g${GLOOPS}"; else dir="L${L}_hx0.5_J1_Phi+_W${W}_D${D}_dt${DT}_g${GLOOPS}"; fi
  b="eta${E}_r$(printf %04d "$R")"; f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$W" "$E" "$R")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
done
echo "[$(date -u +%FT%TZ)] L$L D$D ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_D_mix_D4.done

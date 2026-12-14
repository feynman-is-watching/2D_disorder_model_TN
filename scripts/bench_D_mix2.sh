#!/usr/bin/env bash
# New landscapes for the combined-disorder map (report/D_mix_plan2.md): r = 5..9 for the nine mixed points and for both pure edges
# (coupling only: eta = 0; on-site only: W = 0). 4x4, D = 8: 75 PEPS runs in one pool, 120 exact runs.
# All new files go to data/exact_mix and data/peps_mix; the pure-family trees (data/exact_bond, data/peps_bond, data/peps) are not
# touched and the on-site-only exact references of step C (data/exact) are only read. The logs of the first run (L4.log, rss.log,
# code_md5.txt) are left as they are: this driver writes L4_new.log, rss_new.log, code_md5_new.txt.
# Run on karax from the repository root:  nohup scripts/bench_D_mix2.sh > data/peps_mix/logs/L4_new.log 2>&1 &
# Env overrides: RS="5 6 7 8 9" P=38 PX=30 MINFREE_GB=60. Finished files are skipped, so rerunning resumes.
# Done marker: scratch/bench_D_mix2.done.
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=8 DT=0.025 GLOOPS=8
RS=${RS:-"5 6 7 8 9"}; WS="0.25 0.5 1"; ETAS="1 4 16"; P=${P:-38}; PX=${PX:-30}
export MINFREE=${MINFREE_GB:-60}
export OUTX=data/exact_mix OUTP=data/peps_mix OUTS=data/exact
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_D_mix2.done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] mix bench new landscapes L$L start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); RS=$RS D=$D WS=$WS ETAS=0 $ETAS (W>0), $ETAS (W=0) DT=$DT GLOOPS=$GLOOPS P=$P PX=$PX MINFREE_GB=$MINFREE"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_D_mix2.sh > "$OUTP/logs/code_md5_new.txt"

exact_ref() {  # exact reference of (W, eta, r): the mix tree for W > 0, the step-C tree for W = 0
  if [ "$1" = "0" ]; then echo "$OUTS/L${L}_hx0.5_J1_Phi+/eta$2_r$(printf %04d "$3").npz"; else echo "$OUTX/L${L}_hx0.5_J1_Phi+_W$1/eta$2_r$(printf %04d "$3").npz"; fi
}
export -f exact_ref
exact_job() {  # hx W eta r
  local log="$OUTX/logs/hx$1_W$2_eta$3_r$4.log"
  "$PY" scripts/run_exact.py --L "$L" --hx "$1" --bond-W "$2" --eta "$3" --nreal 1 --r0 "$4" --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "hx$1 W$2 eta$3 r$4: $m"; else echo "FAILED exact hx$1 W$2 eta$3 r$4"; fi
}
export -f exact_job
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

# 1) exact references for W > 0 (eta = 0, 1, 4, 16): h_x = 0.5 and the commuting limit h_x = 0
for HX in 0.5 0; do for W in $WS; do for E in 0 $ETAS; do for R in $RS; do echo "$HX $W $E $R"; done; done; done; done |
  xargs -P "$PX" -n 4 bash -c 'exact_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L exact done"
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes), every 2 minutes
( sleep 60
  while pgrep -f "scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--out $OUTP" > /dev/null; do
    for pid in $(pgrep -f "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--out $OUTP"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--L ([0-9]+) --bond-W ([0-9.]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/L\1 W\2 eta\3 r\4 D\5/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "python scripts/run_peps.py --L $L --bond-W")"
    sleep 120
  done ) >> "$OUTP/logs/rss_new.log" 2>&1 &
# 2) PEPS: one pool over the 75 jobs; realisations outermost so that the three families are interleaved
for R in $RS; do
  for W in $WS; do for E in 0 $ETAS; do echo "$W $E $R"; done; done
  for E in $ETAS; do echo "0 $E $R"; done
done | xargs -P "$P" -n 3 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L PEPS runs done; comparing"
# 3) comparison with the exact reference, new files only
for R in $RS; do
  for W in $WS 0; do
    if [ "$W" = "0" ]; then dir="L${L}_hx0.5_J1_Phi+_D${D}_dt${DT}_g${GLOOPS}"; es="$ETAS"; else dir="L${L}_hx0.5_J1_Phi+_W${W}_D${D}_dt${DT}_g${GLOOPS}"; es="0 $ETAS"; fi
    for E in $es; do
      b="eta${E}_r$(printf %04d "$R")"; f="$OUTP/$dir/$b.npz"
      if [ -f "$f" ]; then
        "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$W" "$E" "$R")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
      else
        echo "missing PEPS file: $f"
      fi
    done
  done
done
echo "[$(date -u +%FT%TZ)] L$L ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_D_mix2.done

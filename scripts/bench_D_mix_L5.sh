#!/usr/bin/env bash
# 5x5 check of the combined coupling + on-site disorder family (report/D_mix_plan3.md): W = 0.5, eta in {4, 16}, r = 0..2, D = 8.
# 12 exact runs on the GPU, one at a time (h_x = 0.5 for the six cases first, then the commuting limit h_x = 0), and 6 PEPS runs
# (dense conversion every 10th output time, 4 threads each), at most P at once; a PEPS run starts as soon as its own exact reference
# exists and at least MINFREE_GB of memory is available. Outputs go to data/exact_mix and data/peps_mix (L5 directories); the pure
# 5x5 families (data/peps, data/exact, data/peps_bond, data/exact_bond) are only read by the analysis.
# Run on karax from the repository root:  nohup scripts/bench_D_mix_L5.sh > data/peps_mix/logs/L5.log 2>&1 &
# Env overrides: RS="0 1 2" ETAS="4 16" W=0.5 P=3 MINFREE_GB=110. Finished files are skipped, so rerunning resumes.
# Done marker: scratch/bench_D_mix_L5.done.
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=5 D=8 DT=0.025 GLOOPS=8 DENSE_EVERY=10
export W=${W:-0.5}
RS=${RS:-"0 1 2"}; ETAS=${ETAS:-"4 16"}; P=${P:-3}
export MINFREE=${MINFREE_GB:-110}
export OUTX=data/exact_mix OUTP=data/peps_mix
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_D_mix_L5.done
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "[$(date -u +%FT%TZ)] mix bench L$L start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); W=$W ETAS=$ETAS RS=$RS D=$D DT=$DT GLOOPS=$GLOOPS DENSE_EVERY=$DENSE_EVERY P=$P MINFREE_GB=$MINFREE threads 4"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_D_mix_L5.sh > "$OUTP/logs/code_md5_L5.txt"

exact_job() {  # hx eta r   (GPU, one at a time)
  local log="$OUTX/logs/L${L}_hx$1_W${W}_eta$2_r$3.log"
  "$PY" scripts/run_exact.py --L "$L" --hx "$1" --bond-W "$W" --eta "$2" --nreal 1 --r0 "$3" --backend cupy --m-max 40 --tol 1e-10 --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "L$L hx$1 W$W eta$2 r$3: $m"; else echo "FAILED exact L$L hx$1 W$W eta$2 r$3"; fi
}
peps_job() {  # eta r
  local name; name="eta$1_r$(printf %04d "$2")"
  local ref="$OUTX/L${L}_hx0.5_J1_Phi+_W${W}/$name" log="$OUTP/logs/runs/L${L}_D${D}_W${W}_eta$1_r$2.log"
  # wait for the exact reference of this run (the .json is written after the .npz); give up if the exact queue has ended without it
  while [ ! -f "$ref.json" ]; do
    if [ -f scratch/bench_D_mix_L5.exact_done ] && [ ! -f "$ref.json" ]; then echo "FAILED peps L$L D$D W$W eta$1 r$2 (no exact reference)"; return; fi
    sleep 20
  done
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  echo "[$(date -u +%FT%TZ)] start peps L$L D$D W$W eta$1 r$2"
  "$PY" scripts/run_peps.py --L "$L" --bond-W "$W" --eta "$1" --nreal 1 --r0 "$2" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every "$DENSE_EVERY" --times-from "$ref.npz" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "L$L D$D W$W eta$1 r$2: $m"; else echo "FAILED peps L$L D$D W$W eta$1 r$2"; fi
}
export -f exact_job peps_job

# the order of the cases: both eta values in the first batch
CASES=""; for R in $RS; do for E in $ETAS; do CASES="$CASES $E:$R"; done; done
rm -f scratch/bench_D_mix_L5.exact_done
# 1) exact queue on the GPU in the background: h_x = 0.5 for all cases, then h_x = 0
( for HX in 0.5 0; do for c in $CASES; do exact_job "$HX" "${c%%:*}" "${c##*:}"; done; [ "$HX" = "0.5" ] && echo "[$(date -u +%FT%TZ)] L$L exact h_x = 0.5 done"; done
  echo "[$(date -u +%FT%TZ)] L$L exact done"; touch scratch/bench_D_mix_L5.exact_done ) &
EXACT_PID=$!
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every 2 minutes
( while [ ! -f scratch/bench_D_mix_L5.done ]; do
    for pid in $(pgrep -f "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--out $OUTP"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--L ([0-9]+) --bond-W ([0-9.]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/L\1 W\2 eta\3 r\4 D\5/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}'); s=$(grep VmRSS /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmRSS_kB ${s:-0} VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "python scripts/run_peps.py --L $L --bond-W")"
    sleep 120
  done ) >> "$OUTP/logs/rss_L5.log" 2>&1 &
# 2) PEPS pool
for c in $CASES; do echo "${c%%:*} ${c##*:}"; done | xargs -P "$P" -n 2 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L PEPS runs done"
wait "$EXACT_PID"
# 3) comparison with the exact reference
for c in $CASES; do
  E=${c%%:*}; R=${c##*:}; dir="L${L}_hx0.5_J1_Phi+_W${W}_D${D}_dt${DT}_g${GLOOPS}"; b="eta${E}_r$(printf %04d "$R")"; f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$OUTX/L${L}_hx0.5_J1_Phi+_W${W}/$b.npz" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
done
echo "[$(date -u +%FT%TZ)] L$L ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_D_mix_L5.done

#!/usr/bin/env bash
# 5x5, new landscapes of the combined coupling + on-site disorder comparison (report/D_mix_plan5.md): W = 0.5, eta in {4, 16}, D = 8,
# and BOTH pure edges on the same landscapes (on-site only eta = 4, 16; coupling only W = 0.5): 20 PEPS runs for r = 5..8.
# Exact references: 24 runs on the GPU, one at a time (W = 0.5, eta in {0, 4, 16}: h_x = 0.5 for all cases first, then the commuting
# limit h_x = 0); the on-site-only references are the step-C files in data/exact (only read).
# PEPS: dense conversion every 10th output time, 4 threads each, at most P at once. The on-site-only runs come first (their references
# exist); a run with W > 0 starts as soon as its own exact reference exists; no run starts while less than MINFREE_GB of memory is
# available (running jobs are never touched). New files go to data/exact_mix and data/peps_mix (L5 directories); the files of the
# earlier 5x5 check (r = 0..2) and the pure 5x5 families (data/peps, data/peps_bond, data/exact_bond) are not touched.
# Run on karax from the repository root:  nohup scripts/bench_D_mix_L5b.sh > data/peps_mix/logs/L5b.log 2>&1 &
# Env overrides: RS="5 6 7 8" ETAS="4 16" W=0.5 P=4 MINFREE_GB=70. Finished files are skipped, so rerunning resumes.
# Done marker: scratch/bench_D_mix_L5b.done. Stop (user): scripts/stop_D_mix_L5b.sh.
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=5 D=8 DT=0.025 GLOOPS=8 DENSE_EVERY=10
export W=${W:-0.5}
RS=${RS:-"5 6 7 8"}; ETAS=${ETAS:-"4 16"}; P=${P:-4}
export MINFREE=${MINFREE_GB:-70}
export OUTX=data/exact_mix OUTP=data/peps_mix OUTS=data/exact
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_D_mix_L5b.done scratch/bench_D_mix_L5b.exact_done
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "[$(date -u +%FT%TZ)] mix bench L$L new landscapes start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); W=$W ETAS=$ETAS RS=$RS D=$D DT=$DT GLOOPS=$GLOOPS DENSE_EVERY=$DENSE_EVERY P=$P MINFREE_GB=$MINFREE threads 4"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_D_mix_L5b.sh > "$OUTP/logs/code_md5_L5b.txt"

exact_ref() {  # W eta r -> path of the exact reference without extension (mix tree for W > 0, step-C tree for W = 0)
  if [ "$1" = "0" ]; then echo "$OUTS/L${L}_hx0.5_J1_Phi+/eta$2_r$(printf %04d "$3")"; else echo "$OUTX/L${L}_hx0.5_J1_Phi+_W$1/eta$2_r$(printf %04d "$3")"; fi
}
peps_dir() {   # W -> directory name of the PEPS runs
  if [ "$1" = "0" ]; then echo "L${L}_hx0.5_J1_Phi+_D${D}_dt${DT}_g${GLOOPS}"; else echo "L${L}_hx0.5_J1_Phi+_W$1_D${D}_dt${DT}_g${GLOOPS}"; fi
}
exact_job() {  # hx eta r   (GPU, one at a time; W fixed)
  local log="$OUTX/logs/L${L}_hx$1_W${W}_eta$2_r$3.log"
  "$PY" scripts/run_exact.py --L "$L" --hx "$1" --bond-W "$W" --eta "$2" --nreal 1 --r0 "$3" --backend cupy --m-max 40 --tol 1e-10 --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "L$L hx$1 W$W eta$2 r$3: $m"; else echo "FAILED exact L$L hx$1 W$W eta$2 r$3"; fi
}
peps_job() {  # W eta r
  local ref; ref=$(exact_ref "$1" "$2" "$3"); local log="$OUTP/logs/runs/L${L}_D${D}_W$1_eta$2_r$3.log"
  if [ "$1" = "0" ]; then
    if [ ! -f "$ref.npz" ]; then echo "FAILED peps L$L D$D W$1 eta$2 r$3 (no exact reference $ref.npz)"; return; fi
  else   # wait for the exact reference of this run (the .json is written after the .npz); give up if the exact queue has ended without it
    while [ ! -f "$ref.json" ]; do
      if [ -f scratch/bench_D_mix_L5b.exact_done ] && [ ! -f "$ref.json" ]; then echo "FAILED peps L$L D$D W$1 eta$2 r$3 (no exact reference)"; return; fi
      sleep 20
    done
  fi
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  echo "[$(date -u +%FT%TZ)] start peps L$L D$D W$1 eta$2 r$3"
  "$PY" scripts/run_peps.py --L "$L" --bond-W "$1" --eta "$2" --nreal 1 --r0 "$3" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every "$DENSE_EVERY" --times-from "$ref.npz" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "L$L D$D W$1 eta$2 r$3: $m"; else echo "FAILED peps L$L D$D W$1 eta$2 r$3"; fi
}
export -f exact_ref peps_dir exact_job peps_job

# 1) exact queue on the GPU in the background: h_x = 0.5 for all cases (coupling only first, then eta = 4, 16), then h_x = 0
( for HX in 0.5 0; do for R in $RS; do for E in 0 $ETAS; do exact_job "$HX" "$E" "$R"; done; done; [ "$HX" = "0.5" ] && echo "[$(date -u +%FT%TZ)] L$L exact h_x = 0.5 done"; done
  echo "[$(date -u +%FT%TZ)] L$L exact done"; touch scratch/bench_D_mix_L5b.exact_done ) &
EXACT_PID=$!
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every 2 minutes
( while [ ! -f scratch/bench_D_mix_L5b.done ]; do
    for pid in $(pgrep -f "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--out $OUTP"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--L ([0-9]+) --bond-W ([0-9.]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/L\1 W\2 eta\3 r\4 D\5/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}'); s=$(grep VmRSS /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmRSS_kB ${s:-0} VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "python scripts/run_peps.py --L $L --bond-W")"
    sleep 120
  done ) >> "$OUTP/logs/rss_L5b.log" 2>&1 &
# 2) PEPS pool: the on-site-only runs first, then per landscape coupling only and the two mixed points
{ for R in $RS; do for E in $ETAS; do echo "0 $E $R"; done; done
  for R in $RS; do echo "$W 0 $R"; for E in $ETAS; do echo "$W $E $R"; done; done; } | xargs -P "$P" -n 3 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L PEPS runs done"
wait "$EXACT_PID"
# 3) comparison with the exact reference, new files only
for R in $RS; do
  for c in "0:4" "0:16" "$W:0" "$W:4" "$W:16"; do
    WW=${c%%:*}; E=${c##*:}; dir=$(peps_dir "$WW"); b="eta${E}_r$(printf %04d "$R")"; f="$OUTP/$dir/$b.npz"
    case " $ETAS 0 " in *" $E "*) ;; *) continue ;; esac
    if [ -f "$f" ]; then
      "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$WW" "$E" "$R").npz" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
    else
      echo "missing PEPS file: $f"
    fi
  done
done
echo "[$(date -u +%FT%TZ)] L$L ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_D_mix_L5b.done

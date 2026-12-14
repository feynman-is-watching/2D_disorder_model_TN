#!/usr/bin/env bash
# Strong coupling disorder together with detuning of the same strength (report/D_mixs_plan.md): 4x4, D = 8, h_x = 0.5, t <= 10,
# landscapes r 0..9 (the bond landscapes of the coupling-only runs and the on-site landscapes of the detuning-only runs).
#   (W, eta) = (2, 4) and (4, 8)                                             20 runs
# Steps: exact references at h_x = 0.5 (the h_x = 0 baselines of the coupling-only runs are reused), PEPS (D = 8, loops <= 8, dense states
# at every output time), comparison. Output: data/exact_mixs and data/peps_mixs; existing directories are only read.
# Run on karax from the repository root:
#   mkdir -p data/peps_mixs/logs && nohup scripts/bench_mixs.sh > data/peps_mixs/logs/L4.log 2>&1 < /dev/null &
# Env overrides: P (PEPS at once, default 20) PX (exact at once, default 20) MINFREE_GB (default 60). Finished files are skipped.
# Done marker: scratch/bench_mixs.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=8 GLOOPS=8 DT=0.025
P=${P:-20}
PX=${PX:-20}
export MINFREE=${MINFREE_GB:-60}
export OUTX=data/exact_mixs OUTP=data/peps_mixs
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_mixs.done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] strong coupling disorder with detuning, L$L D$D DT=$DT start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); GLOOPS=$GLOOPS P=$P PX=$PX MINFREE_GB=$MINFREE; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_mixs.sh > "$OUTP/logs/code_md5.txt"

# job = "W ETA R"
jobs_list() { for R in 0 1 2 3 4 5 6 7 8 9; do echo "2 4 $R"; echo "4 8 $R"; done; }
exact_ref() { echo "$OUTX/L${L}_hx0.5_J1_Phi+_W$1/eta$2_r$(printf %04d "$3").npz"; }
export -f exact_ref
exact_job() {  # W ETA R
  local log="$OUTX/logs/hx0.5_W$1_eta$2_r$3.log"
  "$PY" scripts/run_exact.py --L "$L" --hx 0.5 --J 1 --bond-W "$1" --eta "$2" --nreal 1 --r0 "$3" --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ] && [ -f "$(exact_ref "$1" "$2" "$3")" ]; then echo "hx0.5 W$1 eta$2 r$3: $m"; else echo "FAILED exact W$1 eta$2 r$3"; fi
}
peps_job() {  # W ETA R
  local log="$OUTP/logs/runs/D${D}_W$1_eta$2_r$3.log" tf
  tf=$(exact_ref "$1" "$2" "$3")
  if [ ! -f "$tf" ]; then echo "FAILED peps W$1 eta$2 r$3 (no exact reference $tf)"; return; fi
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  "$PY" scripts/run_peps.py --L "$L" --J 1 --bond-W "$1" --eta "$2" --nreal 1 --r0 "$3" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$D W$1 eta$2 r$3: $m"; else echo "FAILED peps D$D W$1 eta$2 r$3"; fi
}
compare_job() {  # W ETA R
  local dir b f; dir="L${L}_hx0.5_J1_Phi+_W$1_D${D}_dt${DT}_g${GLOOPS}"; b="eta$2_r$(printf %04d "$3")"; f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$1" "$2" "$3")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f exact_job peps_job compare_job

jobs_list | xargs -P "$PX" -n 3 bash -c 'exact_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L exact done"
PAT="python scripts/run_peps.py --L $L --J 1 --bond-W [0-9.]* --eta [0-9.]* .*--D $D .*--out $OUTP"
( sleep 30
  while pgrep -f "$PAT" > /dev/null; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--bond-W ([0-9.]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/W\1 eta\2 r\3 D\4/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
jobs_list | xargs -P "$P" -n 3 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D PEPS runs done; comparing"
jobs_list | xargs -P "$P" -n 3 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_mixs.done

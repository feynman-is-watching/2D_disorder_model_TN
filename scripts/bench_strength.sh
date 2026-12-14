#!/usr/bin/env bash
# Strength-versus-kind test (report/D_strength_plan.md): coupling disorder with W > 1 (couplings change sign), no on-site field.
#   4x4, D = 8, W in WS (default "2 4"), landscapes RS (default 0..9):
#   exact references at h_x = 0.5 and h_x = 0 (commuting limit), then PEPS (D = 8, loops <= 8, dense states), then the comparison.
# Everything is written to data/exact_strength and data/peps_strength; no other directory is touched.
# Run on karax from the repository root:
#   mkdir -p data/peps_strength/logs && nohup scripts/bench_strength.sh > data/peps_strength/logs/L4.log 2>&1 < /dev/null &
# Env overrides: WS RS P (PEPS at once) PX (exact at once) MINFREE_GB DT (Trotter step, default 0.025).
# Finished files are skipped, so rerunning resumes. Done marker: scratch/bench_strength.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=8 GLOOPS=8
export DT=${DT:-0.025}
WS=${WS:-"2 4"}
RS=${RS:-"0 1 2 3 4 5 6 7 8 9"}
P=${P:-20}
PX=${PX:-20}
export MINFREE=${MINFREE_GB:-60}
export OUTX=data/exact_strength OUTP=data/peps_strength
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_strength.done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] strength test L$L D$D DT=$DT WS=($WS) RS=($RS) start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); GLOOPS=$GLOOPS P=$P PX=$PX MINFREE_GB=$MINFREE; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_strength.sh > "$OUTP/logs/code_md5.txt"

exact_ref() {  # W r
  echo "$OUTX/L${L}_hx0.5_J1_Phi+_W$1/eta0_r$(printf %04d "$2").npz"
}
export -f exact_ref
exact_job() {  # hx W r
  local log="$OUTX/logs/hx$1_W$2_r$3.log"
  "$PY" scripts/run_exact.py --L "$L" --hx "$1" --bond-W "$2" --eta 0 --nreal 1 --r0 "$3" --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "hx$1 W$2 r$3: $m"; else echo "FAILED exact hx$1 W$2 r$3"; fi
}
export -f exact_job
peps_job() {  # W r
  local log="$OUTP/logs/runs/D${D}_dt${DT}_W$1_r$2.log" tf
  tf=$(exact_ref "$1" "$2")
  if [ ! -f "$tf" ]; then echo "FAILED peps W$1 r$2 (no exact reference $tf)"; return; fi
  # do not start a new run while less than MINFREE GiB is available (running jobs are never touched)
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  "$PY" scripts/run_peps.py --L "$L" --bond-W "$1" --eta 0 --nreal 1 --r0 "$2" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$D dt$DT W$1 r$2: $m"; else echo "FAILED peps D$D dt$DT W$1 r$2"; fi
}
export -f peps_job
compare_job() {  # W r
  local dir="L${L}_hx0.5_J1_Phi+_W$1_D${D}_dt${DT}_g${GLOOPS}" b="eta0_r$(printf %04d "$2")"
  local f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$1" "$2")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f compare_job
jobs_list() { for W in $WS; do for R in $RS; do echo "$W $R"; done; done; }

# 1) exact references: h_x = 0.5 and the commuting limit h_x = 0
for HX in 0.5 0; do jobs_list | while read -r W R; do echo "$HX $W $R"; done; done | xargs -P "$PX" -n 3 bash -c 'exact_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L exact done"
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes), every minute
( sleep 30
  while pgrep -f "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta 0 .*--out $OUTP" > /dev/null; do
    for pid in $(pgrep -f "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta 0 .*--out $OUTP"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--L ([0-9]+) --bond-W ([0-9.]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/L\1 W\2 eta\3 r\4 D\5/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta 0 .*--out $OUTP")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
# 2) PEPS
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
jobs_list | xargs -P "$P" -n 2 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D PEPS runs done; comparing"
# 3) comparison with the exact references, in parallel
jobs_list | xargs -P "$P" -n 2 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_strength.done

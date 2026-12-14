#!/usr/bin/env bash
# Trotter-step check for the two new disorder families (report/D_trotter_plan.md): 4x4, D = 8, dt = 0.0125, ten PEPS runs:
#   coupling only W = 1 (eta = 0) x r 0..4  and  mixed W = 0.5, eta = 16 x r 0..4.
# No exact run: the references exist (coupling only r 0..4: data/exact_bond; mixed: data/exact_mix; both only read).
# New files go to data/peps_mix (dt0.0125 directories and compare/); nothing else is touched.
# Run on karax from the repository root:  nohup scripts/bench_trotter_mix.sh > data/peps_mix/logs/L4_dt.log 2>&1 < /dev/null &
# Env overrides: P=10 MINFREE_GB=60. Finished files are skipped, so rerunning resumes. Done marker: scratch/bench_trotter_mix.done.
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=8 DT=0.0125 GLOOPS=8
P=${P:-10}
export MINFREE=${MINFREE_GB:-60}
export OUTP=data/peps_mix
mkdir -p "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_trotter_mix.done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] trotter check L$L D$D DT=$DT start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); GLOOPS=$GLOOPS P=$P MINFREE_GB=$MINFREE; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_trotter_mix.sh > "$OUTP/logs/code_md5_dt.txt"

exact_ref() {  # W eta r
  if [ "$2" = "0" ]; then echo "data/exact_bond/L${L}_hx0.5_J1_Phi+_W$1/eta$2_r$(printf %04d "$3").npz"; else echo "data/exact_mix/L${L}_hx0.5_J1_Phi+_W$1/eta$2_r$(printf %04d "$3").npz"; fi
}
export -f exact_ref
peps_job() {  # W eta r
  local log="$OUTP/logs/runs/D${D}_dt${DT}_W$1_eta$2_r$3.log" tf
  tf=$(exact_ref "$1" "$2" "$3")
  if [ ! -f "$tf" ]; then echo "FAILED peps dt$DT W$1 eta$2 r$3 (no exact reference $tf)"; return; fi
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  "$PY" scripts/run_peps.py --L "$L" --bond-W "$1" --eta "$2" --nreal 1 --r0 "$3" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "dt$DT W$1 eta$2 r$3: $m"; else echo "FAILED peps dt$DT W$1 eta$2 r$3"; fi
}
export -f peps_job
compare_job() {  # W eta r
  local dir="L${L}_hx0.5_J1_Phi+_W$1_D${D}_dt${DT}_g${GLOOPS}" b="eta$2_r$(printf %04d "$3")"
  local f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$1" "$2" "$3")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f compare_job
jobs_list() { for R in 0 1 2 3 4; do echo "1 0 $R"; echo "0.5 16 $R"; done; }
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
( sleep 20
  while pgrep -f "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--D $D --dt $DT .*--out $OUTP" > /dev/null; do
    for pid in $(pgrep -f "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--D $D --dt $DT .*--out $OUTP"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--L ([0-9]+) --bond-W ([0-9.]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/L\1 W\2 eta\3 r\4 D\5/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--D $D --dt $DT ")"
    sleep 60
  done ) >> "$OUTP/logs/rss_dt.log" 2>&1 &
jobs_list | xargs -P "$P" -n 3 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D dt$DT PEPS runs done; comparing"
jobs_list | xargs -P "$P" -n 3 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D dt$DT ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_trotter_mix.done

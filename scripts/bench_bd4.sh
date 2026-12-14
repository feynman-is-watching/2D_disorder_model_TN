#!/usr/bin/env bash
# Bond dimension 4 (report/D_bd4_plan.md): 4x4, D = 4, h_x = 0.5, t <= 10, landscapes r 0..9. No new exact run: every reference exists.
#   C: coupling disorder only, W = 2 and 4                                   20 runs  (references: data/exact_strength)
#   O: detuning only eta = 8 at coupling 1                                   10 runs  (references: data/exact; r 0..4 repeat runs of the first benchmark)
#   U: detuning only with uniform coupling, (J_u, eta) = (1.48, 4), (2.45, 8) 20 runs  (references: data/exact_jscale)
#   clean: no disorder at J_u = 1.48 and 2.45                                 2 runs  (references: data/exact_jscale)
# Steps: PEPS (D = 4, loops <= 8, dense states at every output time), comparison. Output: data/peps_bd4; existing directories are only read.
# Run on karax from the repository root:
#   mkdir -p data/peps_bd4/logs && nohup scripts/bench_bd4.sh > data/peps_bd4/logs/L4.log 2>&1 < /dev/null &
# Env overrides: P (PEPS at once, default 30) MINFREE_GB (default 40). Finished files are skipped. Done marker: scratch/bench_bd4.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=4 GLOOPS=8 DT=0.025
P=${P:-30}
export MINFREE=${MINFREE_GB:-40}
export OUTP=data/peps_bd4
mkdir -p "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_bd4.done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] bond dimension 4, L$L D$D DT=$DT start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); GLOOPS=$GLOOPS P=$P MINFREE_GB=$MINFREE; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_bd4.sh > "$OUTP/logs/code_md5.txt"

# job = "J W ETA R"
jobs_list() {
  for W in 2 4; do for R in 0 1 2 3 4 5 6 7 8 9; do echo "1 $W 0 $R"; done; done
  for R in 0 1 2 3 4 5 6 7 8 9; do echo "1 0 8 $R"; done
  for R in 0 1 2 3 4 5 6 7 8 9; do echo "1.48 0 4 $R"; echo "2.45 0 8 $R"; done
  echo "1.48 0 0 0"; echo "2.45 0 0 0"
}
dir_tag() { if [ "$2" = "0" ]; then echo "J$1_Phi+"; else echo "J$1_Phi+_W$2"; fi; }       # J W
exact_ref() {  # J W ETA R
  local b; b="eta$3_r$(printf %04d "$4").npz"
  if [ "$2" != "0" ]; then echo "data/exact_strength/L${L}_hx0.5_J1_Phi+_W$2/$b"
  elif [ "$1" = "1" ]; then echo "data/exact/L${L}_hx0.5_J1_Phi+/$b"
  else echo "data/exact_jscale/L${L}_hx0.5_J$1_Phi+/$b"; fi
}
export -f dir_tag exact_ref
peps_job() {  # J W ETA R
  local log="$OUTP/logs/runs/D${D}_J$1_W$2_eta$3_r$4.log" tf
  tf=$(exact_ref "$1" "$2" "$3" "$4")
  if [ ! -f "$tf" ]; then echo "FAILED peps J$1 W$2 eta$3 r$4 (no exact reference $tf)"; return; fi
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  "$PY" scripts/run_peps.py --L "$L" --J "$1" --bond-W "$2" --eta "$3" --nreal 1 --r0 "$4" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$D J$1 W$2 eta$3 r$4: $m"; else echo "FAILED peps D$D J$1 W$2 eta$3 r$4"; fi
}
compare_job() {  # J W ETA R
  local dir b f; dir="L${L}_hx0.5_$(dir_tag "$1" "$2")_D${D}_dt${DT}_g${GLOOPS}"; b="eta$3_r$(printf %04d "$4")"; f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$1" "$2" "$3" "$4")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f peps_job compare_job

# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every 20 s
PAT="python scripts/run_peps.py --L $L --J [0-9.]* --bond-W [0-9.]* --eta [0-9.]* .*--D $D .*--out $OUTP"
( sleep 10
  while pgrep -f "$PAT" > /dev/null; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--J ([0-9.]+) --bond-W ([0-9.]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/J\1 W\2 eta\3 r\4 D\5/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 20
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
jobs_list | xargs -P "$P" -n 4 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D PEPS runs done; comparing"
jobs_list | xargs -P "$P" -n 4 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_bd4.done

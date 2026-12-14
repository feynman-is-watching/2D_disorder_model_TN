#!/usr/bin/env bash
# Other transverse fields (report/D_hx_plan.md): 4x4, D = 8, t <= 10, landscapes r 0..9 of the h_x = 0.5 runs.
#   h_x = 1:    no disorder (1), detuning eta = 4 and 8 (20), coupling disorder W = 2 and 4 (20), W = 2 with the frustration removed (10)   51 runs
#   h_x = 0.25: no disorder (1), detuning eta = 4 (10), coupling disorder W = 2 (10)                                                       21 runs
# Steps: exact references at the field of the run (the h_x = 0 baselines exist), PEPS (D = 8, loops <= 8, dense states at every output time),
# comparison. Output: data/exact_hx and data/peps_hx; existing directories are only read.
# Run on karax from the repository root:
#   mkdir -p data/peps_hx/logs && nohup scripts/bench_hx.sh > data/peps_hx/logs/L4.log 2>&1 < /dev/null &
# Env overrides: P (PEPS at once, default 25) PX (exact at once, default 30) MINFREE_GB (default 60). Finished files are skipped.
# Done marker: scratch/bench_hx.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=8 GLOOPS=8 DT=0.025
P=${P:-25}
PX=${PX:-30}
export MINFREE=${MINFREE_GB:-60}
export OUTX=data/exact_hx OUTP=data/peps_hx
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_hx.done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] other transverse fields, L$L D$D DT=$DT start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); GLOOPS=$GLOOPS P=$P PX=$PX MINFREE_GB=$MINFREE; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_hx.sh > "$OUTP/logs/code_md5.txt"

# job = "HX MODE W ETA BELL R"   (MODE: signed or abs; W = 0: uniform coupling 1)
jobs_list() {
  echo "1 signed 0 0 Phi+ 0"
  for R in 0 1 2 3 4 5 6 7 8 9; do
    echo "1 signed 0 4 Phi+ $R"; echo "1 signed 0 8 Phi+ $R"; echo "1 signed 2 0 Phi+ $R"; echo "1 signed 4 0 Phi+ $R"
    case " 0 2 4 5 " in *" $R "*) B=Psi+;; *) B=Phi+;; esac; echo "1 abs 2 0 $B $R"
  done
  echo "0.25 signed 0 0 Phi+ 0"
  for R in 0 1 2 3 4 5 6 7 8 9; do echo "0.25 signed 0 4 Phi+ $R"; echo "0.25 signed 2 0 Phi+ $R"; done
}
dir_tag() {  # MODE W BELL
  if [ "$2" = "0" ]; then echo "J1_$3"; elif [ "$1" = "abs" ]; then echo "J1_$3_W$2abs"; else echo "J1_$3_W$2"; fi
}
exact_ref() { echo "$OUTX/L${L}_hx$1_$(dir_tag "$2" "$3" "$5")/eta$4_r$(printf %04d "$6").npz"; }   # HX MODE W ETA BELL R
export -f dir_tag exact_ref
exact_job() {  # HX MODE W ETA BELL R
  local log="$OUTX/logs/hx$1_$2_W$3_eta$4_$5_r$6.log"
  "$PY" scripts/run_exact.py --L "$L" --hx "$1" --J 1 --bond-W "$3" --bond-mode "$2" --eta "$4" --bell "$5" --nreal 1 --r0 "$6" --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ] && [ -f "$(exact_ref "$@")" ]; then echo "exact hx$1 $2 W$3 eta$4 $5 r$6: $m"; else echo "FAILED exact hx$1 $2 W$3 eta$4 $5 r$6"; fi
}
peps_job() {  # HX MODE W ETA BELL R
  local log="$OUTP/logs/runs/D${D}_hx$1_$2_W$3_eta$4_$5_r$6.log" tf
  tf=$(exact_ref "$@")
  if [ ! -f "$tf" ]; then echo "FAILED peps hx$1 $2 W$3 eta$4 $5 r$6 (no exact reference $tf)"; return; fi
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  "$PY" scripts/run_peps.py --L "$L" --hx "$1" --J 1 --bond-W "$3" --bond-mode "$2" --eta "$4" --bell "$5" --nreal 1 --r0 "$6" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$D hx$1 $2 W$3 eta$4 $5 r$6: $m"; else echo "FAILED peps D$D hx$1 $2 W$3 eta$4 $5 r$6"; fi
}
compare_job() {  # HX MODE W ETA BELL R
  local dir b f; dir="L${L}_hx$1_$(dir_tag "$2" "$3" "$5")_D${D}_dt${DT}_g${GLOOPS}"; b="eta$4_r$(printf %04d "$6")"; f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref "$@")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f exact_job peps_job compare_job

jobs_list | xargs -P "$PX" -n 6 bash -c 'exact_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L exact done"
PAT="python scripts/run_peps.py --L $L --hx [0-9.]* --J 1 --bond-W [0-9.]* .*--D $D .*--out $OUTP"
( sleep 30
  while pgrep -f "$PAT" > /dev/null; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--hx ([0-9.]+) --J 1 --bond-W ([0-9.]+) --bond-mode ([a-z]+) --eta ([0-9.]+) --bell ([A-Za-z+]+) .*--r0 ([0-9]+) --D ([0-9]+).*/hx\1 W\2 \3 eta\4 \5 r\6 D\7/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
jobs_list | xargs -P "$P" -n 6 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D PEPS runs done; comparing"
jobs_list | xargs -P "$P" -n 6 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_hx.done

#!/usr/bin/env bash
# Sign (frustration) control (report/D_sign_plan.md): coupling disorder without on-site disorder, 4x4, D = 8, h_x = 0.5, t <= 10,
# bond landscapes r 0..9 of the existing coupling-only runs, W = 2 and 4.
#   N: |1 + W u| (sizes kept, signs removed); Bell state Psi+ on the landscapes whose pair bond is negative (r = 0 2 4 5), Phi+ otherwise   20 runs
#   A: |1 + W u| with Phi+ on those four landscapes (side check)                                                                              8 runs
#   G: c sign(1 + W u), c = 1.48 (W = 2), 2.45 (W = 4), Phi+ (signs kept, one size)                                                          20 runs
#   U: uniform coupling c, no disorder, Psi+                                                                                                  2 runs
# Steps: exact references at h_x = 0.5 and h_x = 0 (entropy baseline) for every run, PEPS (D = 8, loops <= 8, dense states at every
# output time), comparison. Everything is written to data/exact_sign and data/peps_sign; existing directories are not touched.
# Run on karax from the repository root:
#   mkdir -p data/peps_sign/logs && nohup scripts/bench_sign.sh > data/peps_sign/logs/L4.log 2>&1 < /dev/null &
# Env overrides: P (PEPS at once, default 25) PX (exact at once, default 30) MINFREE_GB (default 60) FAMS (default "N A G U").
# Finished files are skipped, so rerunning resumes. Done marker: scratch/bench_sign.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4 D=8 GLOOPS=8 DT=0.025
P=${P:-25}
PX=${PX:-30}
FAMS=${FAMS:-"N A G U"}
export MINFREE=${MINFREE_GB:-60}
export OUTX=data/exact_sign OUTP=data/peps_sign
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_sign.done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] sign control L$L D$D DT=$DT start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); GLOOPS=$GLOOPS P=$P PX=$PX MINFREE_GB=$MINFREE FAMS=$FAMS; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_sign.sh > "$OUTP/logs/code_md5.txt"

mag() { if [ "$1" = "2" ]; then echo 1.48; else echo 2.45; fi; }          # uniform size that goes with W (the couplings of the size control)
export -f mag
# job = "MODE W BELL R"
jobs_list() {
  for F in $FAMS; do
    case $F in
      N) for W in 2 4; do for R in 0 1 2 3 4 5 6 7 8 9; do case " 0 2 4 5 " in *" $R "*) B=Psi+;; *) B=Phi+;; esac; echo "abs $W $B $R"; done; done;;
      A) for W in 2 4; do for R in 0 2 4 5; do echo "abs $W Phi+ $R"; done; done;;
      G) for W in 2 4; do for R in 0 1 2 3 4 5 6 7 8 9; do echo "sign $W Phi+ $R"; done; done;;
      U) for W in 2 4; do echo "uniform $W Psi+ 0"; done;;
    esac
  done
}
# arguments that select the couplings, in one fixed order (the memory monitor parses them): --J --bond-W --bond-mode --bond-mag --bell
model_args() {  # MODE W BELL
  local m; m=$(mag "$2")
  case $1 in
    abs)     echo "--J 1 --bond-W $2 --bond-mode abs --bond-mag $m --bell $3";;       # --bond-mag is ignored by mode abs
    sign)    echo "--J 1 --bond-W $2 --bond-mode sign --bond-mag $m --bell $3";;
    uniform) echo "--J $m --bond-W 0 --bond-mode signed --bond-mag $m --bell $3";;    # uniform coupling of size mag; --bond-mag is ignored
  esac
}
dir_tag() {  # MODE W BELL -> "J<J>_<bell><suffix>" as the run scripts name the directories
  local m; m=$(mag "$2")
  case $1 in
    abs)     echo "J1_$3_W$2abs";;
    sign)    echo "J1_$3_W$2sgn$m";;
    uniform) echo "J${m}_$3";;
  esac
}
exact_ref() { echo "$OUTX/L${L}_hx$1_$(dir_tag "$2" "$3" "$4")/eta0_r$(printf %04d "$5").npz"; }   # hx MODE W BELL R
export -f model_args dir_tag exact_ref
exact_job() {  # hx MODE W BELL R
  local log="$OUTX/logs/hx$1_$2_W$3_$4_r$5.log"
  # shellcheck disable=SC2046
  "$PY" scripts/run_exact.py --L "$L" --hx "$1" $(model_args "$2" "$3" "$4") --eta 0 --nreal 1 --r0 "$5" --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ] && [ -f "$(exact_ref "$1" "$2" "$3" "$4" "$5")" ]; then echo "hx$1 $2 W$3 $4 r$5: $m"; else echo "FAILED exact hx$1 $2 W$3 $4 r$5"; fi
}
peps_job() {  # MODE W BELL R
  local log="$OUTP/logs/runs/D${D}_$1_W$2_$3_r$4.log" tf
  tf=$(exact_ref 0.5 "$1" "$2" "$3" "$4")
  if [ ! -f "$tf" ]; then echo "FAILED peps $1 W$2 $3 r$4 (no exact reference $tf)"; return; fi
  # do not start a new run while less than MINFREE GiB is available (running jobs are never touched)
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  # shellcheck disable=SC2046
  "$PY" scripts/run_peps.py --L "$L" $(model_args "$1" "$2" "$3") --eta 0 --nreal 1 --r0 "$4" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --times-from "$tf" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "D$D $1 W$2 $3 r$4: $m"; else echo "FAILED peps D$D $1 W$2 $3 r$4"; fi
}
compare_job() {  # MODE W BELL R
  local dir b f; dir="L${L}_hx0.5_$(dir_tag "$1" "$2" "$3")_D${D}_dt${DT}_g${GLOOPS}"; b="eta0_r$(printf %04d "$4")"; f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref 0.5 "$1" "$2" "$3" "$4")" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f exact_job peps_job compare_job

# 1) exact references: h_x = 0.5 and h_x = 0 for every run
{ jobs_list | while read -r M W B R; do echo "0.5 $M $W $B $R"; done
  jobs_list | while read -r M W B R; do echo "0 $M $W $B $R"; done; } | xargs -P "$PX" -n 5 bash -c 'exact_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L exact done"
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every minute
PAT="python scripts/run_peps.py --L $L --J [0-9.]* --bond-W [0-9.]* --bond-mode [a-z]* .*--out $OUTP"
( sleep 30
  while pgrep -f "$PAT" > /dev/null; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--J ([0-9.]+) --bond-W ([0-9.]+) --bond-mode ([a-z]+) --bond-mag ([0-9.]+) --bell ([A-Za-z+]+) .*--r0 ([0-9]+) --D ([0-9]+).*/J\1 W\2 \3 \5 r\6 D\7/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
# 2) PEPS
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
jobs_list | xargs -P "$P" -n 4 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D PEPS runs done; comparing"
# 3) comparison with the exact references, in parallel
jobs_list | xargs -P "$P" -n 4 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L D$D ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_sign.done

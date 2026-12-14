#!/usr/bin/env bash
# The four cells (sign x size of the longitudinal field) against the field size (report/D_cellscan_plan.md): 4x4, h_x = 0.5, J = 1, t <= 10,
# exact runs only. Job = "KIND X R BELL":
#   sign   h_i = X sign(u_i)        (--hs X --hs-p 0.5)            X = field size h
#   size   h_i = X |u_i|            (--eta X --eta-mode abs)       X = strength eta
#   rand   h_i = X u_i              (--eta X)                      X = strength eta (on-site disorder)
#   uni    h_i = X                  (--hz X), R = 0                X = field h, lattice without disorder
# New runs (the cells at h = 2.31 and 4.62 and the on-site disorder at eta = 2, 4, 8, 16 exist):
#   stage 1, with the Bell pair (Phi+): sign 8 x 100, size 8 x 100, rand 6 x 100, uni 9.24                      2,201 runs
#   stage 2, Bell-less controls (none): the same 2,200 random-cell runs and the uniform field at ten values     2,210 runs
# Everything is written to data/exact_cellscan; existing directories are not touched.
# Run on karax from the repository root:
#   mkdir -p data/exact_cellscan/logs && (setsid nohup scripts/bench_cellscan.sh > data/exact_cellscan/logs/run.log 2>&1 < /dev/null &)
# Env overrides: PX (runs at once, default 30) OUTX TMAX JOBS (all|trial|timing) STAGES (default "bell control").
# Finished files are skipped, so rerunning resumes. Markers: scratch/bench_cellscan.bell.done (after stage 1), scratch/bench_cellscan.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4
PX=${PX:-30}
export OUTX=${OUTX:-data/exact_cellscan} TMAX=${TMAX:-10}
MARK=${MARK:-scratch/bench_cellscan.done}
MARKB=${MARKB:-scratch/bench_cellscan.bell.done}
JOBS=${JOBS:-all}
STAGES=${STAGES:-bell control}
mkdir -p "$OUTX/logs/runs" scratch
rm -f "$MARK" "$MARKB"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] four cells against the field size, L$L TMAX=$TMAX start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); PX=$PX JOBS=$JOBS STAGES=$STAGES; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/bench_cellscan.sh > "$OUTX/logs/code_md5.txt"

HS_SIGN="1.15 1.5 2 3 3.46 4 5 9.24"            # field sizes of the sign-only cell (new)
ETAS_SIZE="2 2.6 3.46 5.2 6 6.93 8.66 16"       # strengths of the size-only cell (new)
ETAS_RAND="2.6 3.46 5.2 6 6.93 8.66"            # strengths of the on-site disorder (new; 2, 4, 8, 16 exist)
HS_UNI_NEW="9.24"                               # uniform field with the Bell pair (new)
HS_UNI_ALL="1.15 1.5 2 2.31 3 3.46 4 4.62 5 9.24"   # uniform field without the Bell pair (none exists)
random_cells() {  # BELL: the random-cell jobs, the costliest field sizes first
  local B=$1
  for R in $(seq 0 99); do echo "size 16 $R $B"; echo "sign 9.24 $R $B"; done
  for E in 8.66 6.93 6 5.2 3.46 2.6; do for R in $(seq 0 99); do echo "size $E $R $B"; echo "rand $E $R $B"; done; done
  for R in $(seq 0 99); do echo "size 2 $R $B"; done
  for H in 5 4 3.46 3 2 1.5 1.15; do for R in $(seq 0 99); do echo "sign $H $R $B"; done; done
}
jobs_bell() {
  if [ "$JOBS" = "trial" ]; then printf '%s\n' "size 16 3 Phi+" "sign 9.24 3 Phi+" "uni 9.24 0 Phi+" "rand 6 5 Phi+" "sign 1.5 20 Phi+" "size 2.6 20 Phi+" "rand 2.6 20 Phi+"; return; fi
  if [ "$JOBS" = "timing" ]; then printf '%s\n' "size 16 150 Phi+" "sign 9.24 150 Phi+" "uni 9.3 0 Phi+" "rand 6.93 150 Phi+"; return; fi   # combinations outside the plan (timing only)
  for H in $HS_UNI_NEW; do echo "uni $H 0 Phi+"; done
  random_cells "Phi+"
}
jobs_control() {
  if [ "$JOBS" = "trial" ]; then printf '%s\n' "uni 1.5 0 none" "size 2.6 20 none" "sign 1.5 20 none"; return; fi
  if [ "$JOBS" = "timing" ]; then printf '%s\n' "size 16 150 none"; return; fi
  for H in $HS_UNI_ALL; do echo "uni $H 0 none"; done
  random_cells "none"
}
model_args() {  # KIND X R BELL
  case "$1" in
    sign) echo "--J 1 --hs $2 --hs-p 0.5 --bell $4 --eta 0";;
    size) echo "--J 1 --eta-mode abs --bell $4 --eta $2";;
    rand) echo "--J 1 --bell $4 --eta $2";;
    uni)  echo "--J 1 --hz $2 --bell $4 --eta 0";;
  esac
}
dir_tag() {  # as run_exact.py names the directories
  case "$1" in
    sign) echo "J1_$4_hs$2p0.5";;
    size) echo "J1_$4_etaabs";;
    rand) echo "J1_$4";;
    uni)  echo "J1_$4_hz$2";;
  esac
}
stem() { case "$1" in size|rand) echo "eta$2_r$(printf %04d "$3")";; *) echo "eta0_r$(printf %04d "$3")";; esac; }
exact_ref() { echo "$OUTX/L${L}_hx0.5_$(dir_tag "$@")/$(stem "$@").npz"; }
export -f model_args dir_tag stem exact_ref
exact_job() {  # KIND X R BELL
  local log="$OUTX/logs/runs/$1_$2_r$3_$4.log"
  # shellcheck disable=SC2046
  "$PY" scripts/run_exact.py --L "$L" --hx 0.5 $(model_args "$@") --nreal 1 --r0 "$3" --tmax "$TMAX" --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ] && [ -f "$(exact_ref "$@")" ]; then echo "exact $1 $2 r$3 $4: $m"; else echo "FAILED exact $1 $2 r$3 $4"; fi
}
export -f exact_job
mem() { echo "MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"; }

# peak resident memory of the exact processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every minute
PAT="scripts/run_exact.py --L $L .*--out $OUTX"
( sleep 20
  while [ ! -f "$MARK" ]; do
    mx=0; n=0
    for pid in $(pgrep -f "$PAT"); do h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}'); [ -n "$h" ] && { n=$((n + 1)); [ "$h" -gt "$mx" ] && mx=$h; }; done
    echo "$(date -u +%FT%TZ) nproc $n max_VmHWM_kB $mx system_MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo)"
    sleep 60
  done ) >> "$OUTX/logs/rss.log" 2>&1 &
MON=$!

case " $STAGES " in *" bell "*)
  echo "[$(date -u +%FT%TZ)] stage 1: $(jobs_bell | wc -l) runs with the Bell pair; $(mem)"
  jobs_bell | xargs -P "$PX" -n 4 bash -c 'exact_job "$@"' _
  echo "[$(date -u +%FT%TZ)] stage 1 done: $(find "$OUTX" -path '*Phi+*' -name 'eta*_r*.npz' | wc -l) files with the Bell pair; $(mem)"
  echo "exit 0 $(date -u +%FT%TZ)" > "$MARKB";;
esac
case " $STAGES " in *" control "*)
  echo "[$(date -u +%FT%TZ)] stage 2: $(jobs_control | wc -l) Bell-less controls; $(mem)"
  jobs_control | xargs -P "$PX" -n 4 bash -c 'exact_job "$@"' _
  echo "[$(date -u +%FT%TZ)] stage 2 done: $(find "$OUTX" -path '*_none*' -name 'eta*_r*.npz' | wc -l) files without the Bell pair; $(mem)";;
esac
echo "[$(date -u +%FT%TZ)] L$L ALL DONE: $(find "$OUTX" -name 'eta*_r*.npz' | wc -l) files"
echo "exit 0 $(date -u +%FT%TZ)" > "$MARK"
kill "$MON" 2>/dev/null

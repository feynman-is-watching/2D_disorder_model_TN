#!/usr/bin/env bash
# Entanglement of the Bell pair from quantities an experiment measures: reading out the six neighbours (report/D_meas_plan.md).
# 4x4, J = 1, t <= 10 (output step 0.05 plus the exact n pi/2), exact runs with the option --nb-blocks.  Job = "HX W HZ ETA R BELL":
#   H = sum J (1 + W u_ij) Z_i Z_j + HX sum X_i + sum (ETA u_i + HZ) Z_i, landscape R, BELL = Phi+ or none (Bell-less control)
# Stages:
#   check    h_x = 0 (closed form f_loc = 1, control 1/2): uniform couplings; W = 0.5; W = 2 with eta = 4          3 + 3 runs
#   bell     with the Bell pair: uniform field 0, 1.15, 2.31, 3.46, 4.62 (no disorder); random field eta = 1, 2, 4, 8, 16;
#            bond disorder W = 0.5, 1, 2, 4; bond disorder W = 0.5, 2 with the uniform field 4.62; landscapes 0..99      1,105 runs
#   control  the same conditions without the Bell pair, landscapes 0..9                                               115 runs
# Everything is written to data/exact_meas; existing directories are not touched.
# Run on karax from the repository root:
#   mkdir -p data/exact_meas/logs && (setsid nohup scripts/bench_meas.sh > data/exact_meas/logs/run.log 2>&1 < /dev/null &)
# Env overrides: PX (runs at once, default 30) OUTX TMAX STAGES (default "check bell control") RSX RSCX (landscapes) JX (coupling) SEEDX.
# Rehearsal of the whole pipeline outside the plan (other coupling, three landscapes, separate folder):
#   OUTX=scratch/meas_rehearsal JX=1.3 RSX="0 1 2" RSCX="0 1" MARK=scratch/bench_meas.rehearsal.done MARKB=scratch/bench_meas.rehearsal.bell.done scripts/bench_meas.sh
# Finished files are skipped, so rerunning resumes.  Markers: scratch/bench_meas.bell.done (after check + bell), scratch/bench_meas.done
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=4
PX=${PX:-30}
export OUTX=${OUTX:-data/exact_meas} TMAX=${TMAX:-10} JX=${JX:-1} SEEDX=${SEEDX:-20261106}
MARK=${MARK:-scratch/bench_meas.done}
MARKB=${MARKB:-scratch/bench_meas.bell.done}
RSX=${RSX:-$(seq -s' ' 0 99)}
RSCX=${RSCX:-$(seq -s' ' 0 9)}
STAGES=${STAGES:-check bell control}
mkdir -p "$OUTX/logs/runs" scratch
rm -f "$MARK" "$MARKB"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date -u +%FT%TZ)] neighbour read-out, L$L J=$JX TMAX=$TMAX start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); PX=$PX STAGES=$STAGES OUTX=$OUTX; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/bench_meas.sh > "$OUTX/logs/code_md5.txt"

HZ_U="0 1.15 2.31 3.46 4.62"
jobs_check() { for B in "Phi+" none; do echo "0 0 0 0 0 $B"; echo "0 0.5 0 0 0 $B"; echo "0 2 0 4 0 $B"; done; }
jobs_cond() {  # BELL, landscapes
  local B=$1; shift
  for H in $HZ_U; do echo "0.5 0 $H 0 0 $B"; done
  for E in 16 8 4 2 1; do for R in "$@"; do echo "0.5 0 0 $E $R $B"; done; done
  for W in 4 2 1 0.5; do for R in "$@"; do echo "0.5 $W 0 0 $R $B"; done; done
  for W in 2 0.5; do for R in "$@"; do echo "0.5 $W 4.62 0 $R $B"; done; done
}
# shellcheck disable=SC2086
jobs_bell() { jobs_cond "Phi+" $RSX; }
# shellcheck disable=SC2086
jobs_control() { jobs_cond none $RSCX; }
exact_ref() {  # HX W HZ ETA R BELL -> the file run_exact.py writes
  local tag=""; [ "$2" != "0" ] && tag="${tag}_W$2"; [ "$3" != "0" ] && tag="${tag}_hz$3"
  echo "$OUTX/L${L}_hx$1_J${JX}_$6${tag}/eta$4_r$(printf %04d "$5").npz"
}
export -f exact_ref
exact_job() {  # HX W HZ ETA R BELL
  local log="$OUTX/logs/runs/hx$1_W$2_hz$3_eta$4_r$5_$6.log"
  "$PY" scripts/run_exact.py --L "$L" --hx "$1" --J "$JX" --bond-W "$2" --hz "$3" --bell "$6" --eta "$4" --nreal 1 --r0 "$5" --master-seed "$SEEDX" \
        --tmax "$TMAX" --revival-times --nb-blocks --backend numpy --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ] && [ -f "$(exact_ref "$@")" ]; then echo "exact hx$1 W$2 hz$3 eta$4 r$5 $6: $m"; else echo "FAILED exact hx$1 W$2 hz$3 eta$4 r$5 $6"; fi
}
export -f exact_job
mem() { echo "MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"; }

# peak resident memory of the exact processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every 30 s
PAT="scripts/run_exact.py --L $L .*--out $OUTX"
( sleep 15
  while [ ! -f "$MARK" ]; do
    mx=0; n=0
    for pid in $(pgrep -f "$PAT"); do h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}'); [ -n "$h" ] && { n=$((n + 1)); [ "$h" -gt "$mx" ] && mx=$h; }; done
    echo "$(date -u +%FT%TZ) nproc $n max_VmHWM_kB $mx system_MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo)"
    sleep 30
  done ) >> "$OUTX/logs/rss.log" 2>&1 &
MON=$!

case " $STAGES " in *" check "*)
  echo "[$(date -u +%FT%TZ)] stage check: $(jobs_check | wc -l) runs at h_x = 0; $(mem)"
  jobs_check | xargs -P "$PX" -n 6 bash -c 'exact_job "$@"' _;;
esac
case " $STAGES " in *" bell "*)
  echo "[$(date -u +%FT%TZ)] stage bell: $(jobs_bell | wc -l) runs with the Bell pair; $(mem)"
  jobs_bell | xargs -P "$PX" -n 6 bash -c 'exact_job "$@"' _
  echo "[$(date -u +%FT%TZ)] stage bell done: $(find "$OUTX" -path '*Phi+*' -name 'eta*_r*.npz' | wc -l) files with the Bell pair; $(mem)"
  echo "exit 0 $(date -u +%FT%TZ)" > "$MARKB";;
esac
case " $STAGES " in *" control "*)
  echo "[$(date -u +%FT%TZ)] stage control: $(jobs_control | wc -l) Bell-less controls; $(mem)"
  jobs_control | xargs -P "$PX" -n 6 bash -c 'exact_job "$@"' _
  echo "[$(date -u +%FT%TZ)] stage control done: $(find "$OUTX" -path '*_none*' -name 'eta*_r*.npz' | wc -l) files without the Bell pair; $(mem)";;
esac
echo "[$(date -u +%FT%TZ)] L$L ALL DONE: $(find "$OUTX" -name 'eta*_r*.npz' | wc -l) files"
echo "exit 0 $(date -u +%FT%TZ)" > "$MARK"
kill "$MON" 2>/dev/null

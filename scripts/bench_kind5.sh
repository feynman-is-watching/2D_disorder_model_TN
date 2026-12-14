#!/usr/bin/env bash
# 5x5 repeat of the two headline comparisons (report/D_kind5_plan.md): D = 8, h_x = 0.5, Phi+ pair, t <= 10, landscapes r = 0 1 2 5 6 7 8.
#   k1: coupling disorder only, W = 2 (J_ij = 1 + 2 u_ij)                 7 PEPS runs, exact h_x = 0.5 and 0
#   k2: on-site disorder only, eta = 4, uniform coupling J_u = 1.4          7 PEPS runs, exact h_x = 0.5
#   k0: no disorder, uniform coupling J_u = 1.14 and 1.4                    2 PEPS runs, exact h_x = 0.5 and 0 (entropy baselines)
# Step 0 (memory probe): the W = 2 landscape whose default dense contraction would be largest (r = 5) is run alone for the output times
#   0, 0.5, 1.0 with --dense-pad; the driver stops if its peak resident memory exceeds PROBE_MAX_GB.
# Step 1: exact references on the GPU, one at a time (h_x = 0.5 first, in the order of the PEPS queue; then h_x = 0).
# Step 2: PEPS, dense conversion every 10th output time with --dense-pad, 4 threads each, at most P at once; a run starts when its own
#   exact reference exists and at least MINFREE_GB of memory is available (running jobs are never touched).
# Step 3: comparison with the exact references.
# Everything is written to data/exact_kind5 and data/peps_kind5; existing directories are only read.
# Run on karax from the repository root:
#   mkdir -p data/peps_kind5/logs && nohup scripts/bench_kind5.sh > data/peps_kind5/logs/L5.log 2>&1 < /dev/null &
# Env overrides: RS P MINFREE_GB PROBE_MAX_GB SKIP_PROBE=1. Finished files are skipped, so rerunning resumes.
# Done marker: scratch/bench_kind5.done ("exit 0 ..." or "ABORT ...").
set -uo pipefail
export PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export L=5 D=8 DT=0.025 GLOOPS=8 DENSE_EVERY=10 W=2 JU=1.4 JM=1.14 ETA=4
RS=${RS:-"0 1 2 5 6 7 8"}; P=${P:-4}
export MINFREE=${MINFREE_GB:-110}
PROBE_MAX=${PROBE_MAX_GB:-45}; PROBE_R=5
export OUTX=data/exact_kind5 OUTP=data/peps_kind5
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" "$OUTP/probe" scratch
rm -f scratch/bench_kind5.done scratch/bench_kind5.exact_done
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "[$(date -u +%FT%TZ)] kind5 L$L D$D start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); W=$W JU=$JU JM=$JM ETA=$ETA RS=$RS DT=$DT GLOOPS=$GLOOPS DENSE_EVERY=$DENSE_EVERY P=$P MINFREE_GB=$MINFREE PROBE_MAX_GB=$PROBE_MAX threads 4; MemAvailable_GiB $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_kind5.sh > "$OUTP/logs/code_md5.txt"

# job = "J W eta r":  k1 = "1 2 0 r",  k2 = "1.4 0 4 r",  k0 = "1.14 0 0 0" and "1.4 0 0 0"
jobs_list() {
  for R in $RS; do echo "1 $W 0 $R"; echo "$JU 0 $ETA $R"; done
  echo "$JM 0 0 0"; echo "$JU 0 0 0"
}
wtag() { if [ "$1" = "0" ]; then echo ""; else echo "_W$1"; fi; }
exact_ref() {  # hx J W eta r -> path without extension
  echo "$OUTX/L${L}_hx$1_J$2_Phi+$(wtag "$3")/eta$4_r$(printf %04d "$5")"
}
peps_dir() { echo "L${L}_hx0.5_J$1_Phi+$(wtag "$2")_D${D}_dt${DT}_g${GLOOPS}"; }   # J W
export -f wtag exact_ref peps_dir
exact_job() {  # hx J W eta r   (GPU, one at a time)
  local log="$OUTX/logs/L${L}_hx$1_J$2_W$3_eta$4_r$5.log"
  "$PY" scripts/run_exact.py --L "$L" --hx "$1" --J "$2" --bond-W "$3" --eta "$4" --nreal 1 --r0 "$5" --backend cupy --m-max 40 --tol 1e-10 --out "$OUTX" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "L$L hx$1 J$2 W$3 eta$4 r$5: $m"; else echo "FAILED exact L$L hx$1 J$2 W$3 eta$4 r$5"; fi
}
peps_job() {  # J W eta r
  local ref; ref=$(exact_ref 0.5 "$1" "$2" "$3" "$4"); local log="$OUTP/logs/runs/L${L}_D${D}_J$1_W$2_eta$3_r$4.log"
  while [ ! -f "$ref.json" ]; do   # wait for the exact reference of this run (the .json is written after the .npz)
    if [ -f scratch/bench_kind5.exact_done ] && [ ! -f "$ref.json" ]; then echo "FAILED peps L$L D$D J$1 W$2 eta$3 r$4 (no exact reference)"; return; fi
    sleep 20
  done
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$MINFREE" ]; do sleep 30; done
  echo "[$(date -u +%FT%TZ)] start peps L$L D$D J$1 W$2 eta$3 r$4"
  "$PY" scripts/run_peps.py --L "$L" --J "$1" --bond-W "$2" --eta "$3" --nreal 1 --r0 "$4" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every "$DENSE_EVERY" --dense-pad --times-from "$ref.npz" --out "$OUTP" > "$log" 2>&1
  local m; m=$(grep -E '^(done|skip)' "$log")
  if [ -n "$m" ]; then echo "L$L D$D J$1 W$2 eta$3 r$4: $m"; else echo "FAILED peps L$L D$D J$1 W$2 eta$3 r$4"; fi
}
compare_job() {  # J W eta r
  local dir b f; dir=$(peps_dir "$1" "$2"); b="eta$3_r$(printf %04d "$4")"; f="$OUTP/$dir/$b.npz"
  if [ -f "$f" ]; then
    "$PY" scripts/compare_peps_exact.py "$f" "$(exact_ref 0.5 "$1" "$2" "$3" "$4").npz" --out "$OUTP/compare/${dir}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
  else
    echo "missing PEPS file: $f"
  fi
}
export -f exact_job peps_job compare_job
PAT="python scripts/run_peps.py --L $L --J [0-9.]* --bond-W [0-9.]* --eta [0-9.]* .*--out $OUTP"

# 0) memory probe with --dense-pad: W = 2, r = PROBE_R, output times 0, 0.5, 1.0, alone
if [ "${SKIP_PROBE:-0}" != "1" ] && [ ! -f "$OUTP/logs/probe_peak.txt" ]; then
  echo "[$(date -u +%FT%TZ)] probe: W=$W r=$PROBE_R, output times 0 0.5 1.0, --dense-pad"
  "$PY" scripts/run_peps.py --L "$L" --J 1 --bond-W "$W" --eta 0 --nreal 1 --r0 "$PROBE_R" --D "$D" --dt "$DT" --gloops "$GLOOPS" --dense --dense-every 1 --dense-pad --tmax 1.0 --dt-out 0.5 --overwrite --out "$OUTP/probe" > "$OUTP/logs/probe.log" 2>&1 &
  PROBE_PID=$!; peak=0
  while kill -0 "$PROBE_PID" 2>/dev/null; do
    h=$(grep VmHWM /proc/$PROBE_PID/status 2>/dev/null | awk '{print $2}'); [ -n "${h:-}" ] && [ "$h" -gt "$peak" ] && peak=$h
    echo "$(date -u +%FT%TZ) probe $PROBE_PID VmHWM_kB ${h:-0}" >> "$OUTP/logs/probe_rss.log"
    sleep 10
  done
  wait "$PROBE_PID"; rc=$?
  m=$(grep -E '^(done|skip)' "$OUTP/logs/probe.log")
  echo "probe exit $rc; peak VmHWM_kB $peak ($(awk -v k="$peak" 'BEGIN{printf "%.1f", k/1048576}') GiB); ${m:-no done line}"
  if [ "$rc" != "0" ] || [ -z "$m" ]; then echo "ABORT: the probe failed (see $OUTP/logs/probe.log)"; echo "ABORT probe failed $(date -u +%FT%TZ)" > scratch/bench_kind5.done; exit 1; fi
  if [ "$peak" -gt $((PROBE_MAX * 1048576)) ]; then
    echo "ABORT: probe peak above ${PROBE_MAX} GiB"; echo "ABORT probe memory $(date -u +%FT%TZ)" > scratch/bench_kind5.done; exit 1
  fi
  echo "peak_VmHWM_kB $peak" > "$OUTP/logs/probe_peak.txt"
fi

# 1) exact queue on the GPU in the background: h_x = 0.5 in the order of the PEPS queue, then h_x = 0 (k1 landscapes, k0 baselines)
( jobs_list | while read -r J WW E R; do exact_job 0.5 "$J" "$WW" "$E" "$R"; done
  echo "[$(date -u +%FT%TZ)] L$L exact h_x = 0.5 done"
  for R in $RS; do exact_job 0 1 "$W" 0 "$R"; done
  exact_job 0 "$JM" 0 0 0; exact_job 0 "$JU" 0 0 0
  echo "[$(date -u +%FT%TZ)] L$L exact done"; touch scratch/bench_kind5.exact_done ) &
EXACT_PID=$!
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes) and the available memory of the machine, every minute
( while [ ! -f scratch/bench_kind5.done ]; do
    for pid in $(pgrep -f "$PAT"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--L ([0-9]+) --J ([0-9.]+) --bond-W ([0-9.]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/L\1 J\2 W\3 eta\4 r\5 D\6/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}'); s=$(grep VmRSS /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmRSS_kB ${s:-0} VmHWM_kB $h"
    done
    echo "$(date -u +%FT%TZ) system MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) nproc $(pgrep -fc "$PAT")"
    sleep 60
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
# 2) PEPS pool
echo "[$(date -u +%FT%TZ)] $(jobs_list | wc -l) PEPS jobs"
jobs_list | xargs -P "$P" -n 4 bash -c 'peps_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L PEPS runs done"
wait "$EXACT_PID"
# 3) comparison with the exact references
jobs_list | xargs -P "$P" -n 4 bash -c 'compare_job "$@"' _
echo "[$(date -u +%FT%TZ)] L$L ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_kind5.done

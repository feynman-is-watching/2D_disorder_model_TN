#!/usr/bin/env bash
# Test of the stricter internal criteria (report/D_convpred_plan.md): pair-only read-outs with one numerical setting changed at a time,
# at field strengths that were not used when the criteria were chosen (base part) and on new disorder realisations (part A).
#   (setsid nohup scripts/bench_convpred.sh > /dev/null 2>&1 &)        (from the repository root, on karax)
# Settings (folder under POUT; scripts/run_peps_pulse.py unchanged; no state-vector conversion):
#   A       bond dimension 8,  step 0.025,  loops up to 8   (the base; only for the new realisations, whose base runs do not exist)
#   B       bond dimension 8,  step 0.025,  loops up to 6
#   bond12  bond dimension 12, step 0.025,  loops up to 6
#   step    bond dimension 8,  step 0.0125, loops up to 6
# Jobs "CFG L ETA R", Bell-pair runs, random longitudinal field, end time TMAX on 4x4 and 5x5:
#   base part  B, bond12, step            x  ETAS     x RS        (base runs and exact values are stored)
#   part A     A, B, bond12, step, x4     x  ETA_NEW  x RS_NEW    (x4 = exact 4x4 on the CPU, scripts/run_pulse.py)
#              exact 5x5 on the GPU, one at a time, in the background (scripts/run_pulse_xp.py, window TMAX)
# env: PX (30), POUT (data/peps_convpred), XOUT (data/exact_convpred), JX (coupling, 1), ETAS ("2 8"; "" = no base part), RS ("0 .. 9"),
#      ETA_NEW ("4"; "" = no part A), RS_NEW ("10 .. 19"), TMAX (10), GPU (1 = run the exact 5x5 queue), MARK, DRY=1 (print the job lists only)
# Finished files are skipped by the run scripts, so a rerun resumes.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/tn-ent/bin/python}
PX=${PX:-30}; POUT=${POUT:-data/peps_convpred}; XOUT=${XOUT:-data/exact_convpred}; JX=${JX:-1}; MARK=${MARK:-scratch/bench_convpred.done}
ETAS=${ETAS-"2 8"}; RS=${RS:-"0 1 2 3 4 5 6 7 8 9"}; ETA_NEW=${ETA_NEW-"4"}; RS_NEW=${RS_NEW:-"10 11 12 13 14 15 16 17 18 19"}; TMAX=${TMAX:-10}; GPU=${GPU:-1}
LOGD=$POUT/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOGD/run.log"; }

# ---- job lists: the long jobs first
JOBS=$(mktemp); GJOBS=$(mktemp)
{
  for lv in 5 4; do
    for ev in $ETA_NEW; do for rv in $RS_NEW; do echo "bond12 $lv $ev $rv"; done; done
    for ev in $ETAS; do for rv in $RS; do echo "bond12 $lv $ev $rv"; done; done
  done
  for ev in $ETA_NEW; do for rv in $RS_NEW; do echo "A 5 $ev $rv"; done; done
  for cf in step B; do
    for lv in 5 4; do
      [ "$cf" = "B" ] && [ "$lv" = "5" ] && for ev in $ETA_NEW; do for rv in $RS_NEW; do echo "A 4 $ev $rv"; done; done
      for ev in $ETA_NEW; do for rv in $RS_NEW; do echo "$cf $lv $ev $rv"; done; done
      for ev in $ETAS; do for rv in $RS; do echo "$cf $lv $ev $rv"; done; done
    done
  done
  for ev in $ETA_NEW; do for rv in $RS_NEW; do echo "x4 4 $ev $rv"; done; done
} >> "$JOBS"
for ev in $ETA_NEW; do for rv in $RS_NEW; do echo "$ev $rv"; done; done >> "$GJOBS"
if [ "${DRY:-0}" = "1" ]; then
  echo "# CPU pool (CFG L ETA R): $(wc -l < "$JOBS") jobs, duplicated lines $(sort "$JOBS" | uniq -d | wc -l)"; awk '{print $1}' "$JOBS" | sort | uniq -c | tr '\n' ' '; echo; cat "$JOBS"
  echo "# GPU queue (ETA R): $(wc -l < "$GJOBS") jobs"; cat "$GJOBS"; rm -f "$JOBS" "$GJOBS"; exit 0
fi

mkdir -p "$LOGD/runs" "$XOUT" scratch; rm -f "$MARK"
log "start: CPU pool $(wc -l < "$JOBS") ($(sort "$JOBS" | uniq -d | wc -l) duplicated lines), GPU queue $(wc -l < "$GJOBS"), PX=$PX POUT=$POUT XOUT=$XOUT JX=$JX ETAS='$ETAS' RS='$RS' ETA_NEW='$ETA_NEW' RS_NEW='$RS_NEW' TMAX=$TMAX GPU=$GPU host=$(hostname)"
md5sum src/tnent/peps_pulse.py src/tnent/peps.py src/tnent/pulse.py src/tnent/pulse_xp.py src/tnent/exact.py src/tnent/measures.py src/tnent/lattice.py src/tnent/disorder.py \
       scripts/run_peps_pulse.py scripts/run_pulse.py scripts/run_pulse_xp.py scripts/bench_convpred.sh > "$LOGD/code_md5.txt" 2>/dev/null

( while [ ! -f "$MARK" ]; do
    ts=$(date -u +%H:%M:%S); n=0; mx=0
    for p in $(pgrep -f "run_peps_pulse.py|run_pulse.py" 2>/dev/null); do
      v=$(awk '/VmHWM/ {print $2}' /proc/$p/status 2>/dev/null); [ -n "${v:-}" ] && { n=$((n+1)); [ "$v" -gt "$mx" ] && mx=$v; }
    done
    gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    echo "$ts procs $n max_VmHWM_kB $mx MemAvailable_kB $(awk '/MemAvailable/ {print $2}' /proc/meminfo) gpu_MiB ${gpu:-NA} done $(grep -c ' job ' "$LOGD/run.log" 2>/dev/null)" >> "$LOGD/rss.log"; sleep 60
  done ) &
MON=$!

GQ=""
if [ "$GPU" = "1" ] && [ -s "$GJOBS" ]; then                 # exact 5x5 of the new realisations on the GPU, one at a time
  ( while read -r ev rv; do
      tag="x5_L5_eta${ev}_r${rv}"; t0=$(date +%s)
      "$PY" scripts/run_pulse_xp.py --L 5 --bell Phi+ --J "$JX" --eta "$ev" --r "$rv" --tmax "$TMAX" --backend cupy --dt-max 0.1 --out "$XOUT" > "$LOGD/runs/$tag.log" 2>&1 < /dev/null
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$? sec=$(( $(date +%s) - t0 )) $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-200)" >> "$LOGD/run.log"
    done < "$GJOBS"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) gpu queue finished" >> "$LOGD/run.log" ) &
  GQ=$!
fi

one() {
  set -- $1; local cf=$1 lv=$2 ev=$3 rv=$4 dd=8 gl=6 dt=0.025 tag rc t0
  tag="${cf}_L${lv}_eta${ev}_r${rv}"; t0=$(date +%s)
  if [ "$cf" = "x4" ]; then
    "$PY" scripts/run_pulse.py --L 4 --bell Phi+ --J "$JX" --eta "$ev" --r "$rv" --tmax "$TMAX" --out "$XOUT" > "$LOGD/runs/$tag.log" 2>&1
  else
    case "$cf" in
      A) gl=8;;
      B) ;;
      bond12) dd=12;;
      step) dt=0.0125;;
      *) echo "unknown setting $cf" > "$LOGD/runs/$tag.log"; false;;
    esac
    "$PY" scripts/run_peps_pulse.py --L "$lv" --bell Phi+ --J "$JX" --eta "$ev" --r "$rv" --tmax "$TMAX" --D "$dd" --dt "$dt" --gloops "$gl" --out "$POUT/$cf" > "$LOGD/runs/$tag.log" 2>&1
  fi
  rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$rc sec=$(( $(date +%s) - t0 )) $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-200)" >> "$LOGD/run.log"
}
export -f one; export PY POUT XOUT JX LOGD TMAX
xargs -a "$JOBS" -d '\n' -P "$PX" -I{} bash -c 'one "{}"'
log "pool finished"
[ -n "$GQ" ] && wait "$GQ"
FAIL=$(grep -c "rc=[1-9]" "$LOGD/run.log" || true); NP=$(find "$POUT" -path "*/L*" -name "eta*_r*.npz" | wc -l); NX=$(find "$XOUT" -name "eta*_r*.npz" | wc -l)
log "end: PEPS npz $NP, exact npz $NX, failed jobs $FAIL"
( cd "$POUT" && find . -path "./*/L*" \( -name "eta*_r*.npz" -o -name "eta*_r*.json" \) | LC_ALL=C sort | xargs md5sum > logs/md5_karax.txt )
( cd "$XOUT" && find . -path "./L*" \( -name "eta*_r*.npz" -o -name "eta*_r*.json" \) | LC_ALL=C sort | xargs -r md5sum > md5_karax.txt )
touch "$MARK"; kill $MON 2>/dev/null; rm -f "$JOBS" "$GJOBS"

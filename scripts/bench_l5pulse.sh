#!/usr/bin/env bash
# 5x5 benchmark of the pair-only read-outs (report/D_l5pulse_plan.md): exact runs on the GPU (one at a time) and PEPS runs on the CPU, together.
#   (setsid nohup scripts/bench_l5pulse.sh > /dev/null 2>&1 &)        (from the repository root, on karax)
# env: PX (PEPS processes, 30), OUTX (exact root, data/exact_l5pulse), OUTP (PEPS root, data/peps_l5pulse), JX (coupling, 1), LX (lattice, 5),
#      TWIN (window of the exact values, 4), TWINC (window for the uniform field 4.62, 10), TMAXP (PEPS, 10), RS (realisations), BACKEND (cupy),
#      DTMAX (Lanczos sub-step, 0.1), MARK (scratch/bench_l5pulse.done), PARTS ("exact peps"), DRY=1 (print the job lists only)
# Exact job: "BELL W HZ ETA R TMAX HX";  PEPS job: "BELL W HZ ETA R".  Conditions: no disorder with the uniform field 0, 2.31, 4.62; random field
# eta = 8; coupling disorder W = 2 with the uniform field 4.62 - each with the Bell pair and as the control - and two exact check runs without
# the drive.  Finished files are skipped, so a rerun resumes.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/tn-ent/bin/python}
PX=${PX:-30}; OUTX=${OUTX:-data/exact_l5pulse}; OUTP=${OUTP:-data/peps_l5pulse}; JX=${JX:-1}; LX=${LX:-5}; TWIN=${TWIN:-4}; TWINC=${TWINC:-10}; TMAXP=${TMAXP:-10}
RS=${RS:-"0 1 2 3 4 5 6 7 8 9"}; BACKEND=${BACKEND:-cupy}; DTMAX=${DTMAX:-0.1}; MARK=${MARK:-scratch/bench_l5pulse.done}; PARTS=${PARTS:-"exact peps"}
LOGD=$OUTX/logs; LOGP=$OUTP/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOGD/run.log"; }

JE=$(mktemp); JP=$(mktemp)
{ for bl in Phi+ none; do echo "$bl 2 4.62 0 0 $TWIN 0"; done                                  # checks without the drive (seconds)
  for bl in Phi+ none; do echo "$bl 0 4.62 0 0 $TWINC 0.5"; done                               # (c): the long window first
  for bl in Phi+ none; do for hzv in 2.31 0; do echo "$bl 0 $hzv 0 0 $TWIN 0.5"; done; done    # (b), (a)
  for rv in $RS; do for bl in Phi+ none; do echo "$bl 2 4.62 0 $rv $TWIN 0.5"; echo "$bl 0 0 8 $rv $TWIN 0.5"; done; done   # (e), (d): realisation by realisation
} >> "$JE"
for bl in Phi+ none; do
  for rv in $RS; do echo "$bl 2 4.62 0 $rv"; done
  for rv in $RS; do echo "$bl 0 0 8 $rv"; done
  for hzv in 4.62 2.31 0; do echo "$bl 0 $hzv 0 0"; done
done >> "$JP"
if [ "${DRY:-0}" = "1" ]; then echo "# exact"; cat "$JE"; echo "# peps"; cat "$JP"; rm -f "$JE" "$JP"; exit 0; fi
mkdir -p "$LOGD/runs" "$LOGP/runs" scratch; rm -f "$MARK"
log "start: exact $(wc -l < "$JE") jobs ($(sort "$JE" | uniq -d | wc -l) duplicated), peps $(wc -l < "$JP") jobs ($(sort "$JP" | uniq -d | wc -l) duplicated), PARTS='$PARTS' PX=$PX OUTX=$OUTX OUTP=$OUTP JX=$JX LX=$LX TWIN=$TWIN TWINC=$TWINC TMAXP=$TMAXP BACKEND=$BACKEND DTMAX=$DTMAX host=$(hostname)"
md5sum src/tnent/pulse_xp.py src/tnent/exact.py src/tnent/measures.py src/tnent/lattice.py src/tnent/disorder.py src/tnent/peps_pulse.py src/tnent/peps.py scripts/run_pulse_xp.py scripts/run_peps_pulse.py scripts/bench_l5pulse.sh > "$LOGD/code_md5.txt" 2>/dev/null

( while [ ! -f "$MARK" ]; do
    ts=$(date -u +%H:%M:%S); n=0; mx=0
    for p in $(pgrep -f "run_peps_pulse.py" 2>/dev/null); do
      v=$(awk '/VmHWM/ {print $2}' /proc/$p/status 2>/dev/null); [ -n "${v:-}" ] && { n=$((n+1)); [ "$v" -gt "$mx" ] && mx=$v; }
    done
    gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    echo "$ts procs $n max_VmHWM_kB $mx MemAvailable_kB $(awk '/MemAvailable/ {print $2}' /proc/meminfo) gpu_MiB ${gpu:-NA}" >> "$LOGD/rss.log"; sleep 60
  done ) &
MON=$!

exact_part() {
  while read -r bl w hz e r tm hxv; do
    tag="L${LX}_${bl}_W${w}_hz${hz}_eta${e}_r${r}_hx${hxv}"
    "$PY" scripts/run_pulse_xp.py --L "$LX" --hx "$hxv" --bell "$bl" --J "$JX" --bond-W "$w" --hz "$hz" --eta "$e" --r "$r" --tmax "$tm" --backend "$BACKEND" --dt-max "$DTMAX" --out "$OUTX" > "$LOGD/runs/$tag.log" 2>&1
    rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) exact $tag rc=$rc $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-240)" >> "$LOGD/run.log"
  done < "$JE"
  log "exact part finished"
}
one() {
  set -- $1; bl=$1; w=$2; hz=$3; e=$4; r=$5
  tag="L${LX}_${bl}_W${w}_hz${hz}_eta${e}_r${r}"
  "$PY" scripts/run_peps_pulse.py --L "$LX" --bell "$bl" --J "$JX" --bond-W "$w" --hz "$hz" --eta "$e" --r "$r" --tmax "$TMAXP" --D 8 --out "$OUTP" > "$LOGP/runs/$tag.log" 2>&1
  rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) peps $tag rc=$rc $(tail -n 1 "$LOGP/runs/$tag.log" | cut -c1-220)" >> "$LOGD/run.log"
}
export -f one; export PY OUTP JX LX TMAXP LOGD LOGP

EX=""
case " $PARTS " in *" exact "*) exact_part & EX=$! ;; esac
case " $PARTS " in *" peps "*) xargs -a "$JP" -d '\n' -P "$PX" -I{} bash -c 'one "{}"'; log "peps part finished" ;; esac
[ -n "$EX" ] && wait "$EX"
FAIL=$(grep -c "rc=[1-9]" "$LOGD/run.log" || true); NX=$(find "$OUTX" -name "eta*_r*.npz" | wc -l); NP=$(find "$OUTP" -name "eta*_r*.npz" 2>/dev/null | wc -l)
log "end: exact npz $NX, peps npz $NP, failed jobs $FAIL"
( cd "$OUTX" && find . -name "eta*_r*.npz" -o -name "eta*_r*.json" | LC_ALL=C sort | xargs md5sum > logs/md5_karax.txt )
[ -d "$OUTP" ] && ( cd "$OUTP" && find . -name "eta*_r*.npz" -o -name "eta*_r*.json" | LC_ALL=C sort | xargs md5sum > logs/md5_karax.txt )
touch "$MARK"; kill $MON 2>/dev/null; rm -f "$JE" "$JP"

#!/usr/bin/env bash
# The pair-only read-outs against the strength of the random longitudinal field (report/D_etapulse_plan.md).
#   (setsid nohup scripts/bench_etapulse.sh > /dev/null 2>&1 &)        (from the repository root, on karax)
# Three kinds of runs, all with the run scripts of the earlier pulse studies, unchanged:
#   x4  exact 4x4 on the CPU            scripts/run_pulse.py        (end time 10)
#   x5  exact 5x5 on the GPU, one at a time   scripts/run_pulse_xp.py   (window by strength; eta = 16 with --dt-max 0.07)
#   p   PEPS, bond dimension 8          scripts/run_peps_pulse.py   (4x4 with --dense, end time 10; 5x5 end time 10, Bell pair only; larger lattices end time 4)
# env: PX (CPU processes, 30), XOUT (exact root, data/exact_etapulse), POUT (PEPS root, data/peps_etapulse), JX (coupling, 1), RS (realisations),
#      ETAS (new strengths, "1 2 4 16"), ETA_EXT (strength whose exact 5x5 Bell runs are redone with the long window, "8"; "" = none),
#      LBIG (larger lattices, "16 10 8 6"), TBIG (their end time, 4), WINLONG (10), WINSHORT (6), WINCTL (2), ETA_LONG (strengths with the long 5x5 window, "4 8 16"),
#      RS5 (realisations of the exact 5x5 runs, default RS), RS5P (of the 5x5 PEPS runs, default RS), GPU (1 = run the exact 5x5 queue), MARK, DRY=1 (print the job lists only)
# The GPU queue runs in the background while the CPU pool works; finished files are skipped by the run scripts, so a rerun resumes.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/tn-ent/bin/python}
PX=${PX:-30}; XOUT=${XOUT:-data/exact_etapulse}; POUT=${POUT:-data/peps_etapulse}; JX=${JX:-1}; MARK=${MARK:-scratch/bench_etapulse.done}
RS=${RS:-"0 1 2 3 4 5 6 7 8 9"}; RS5=${RS5:-$RS}; RS5P=${RS5P:-$RS}; ETAS=${ETAS:-"1 2 4 16"}; ETA_EXT=${ETA_EXT-8}; LBIG=${LBIG:-"16 10 8 6"}; TBIG=${TBIG:-4}
WINLONG=${WINLONG:-10}; WINSHORT=${WINSHORT:-6}; WINCTL=${WINCTL:-2}; ETA_LONG=${ETA_LONG:-"4 8 16"}; GPU=${GPU:-1}
LOGD=$POUT/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOGD/run.log"; }
win5() { local e=$1 x; for x in $ETA_LONG; do [ "$x" = "$e" ] && { echo "$WINLONG"; return; }; done; echo "$WINSHORT"; }
dtmax() { [ "$1" = "16" ] && echo 0.07 || echo 0.1; }

# ---- job lists
GJOBS=$(mktemp); CJOBS=$(mktemp)
for rv in $RS5; do                                   # GPU: realisation outer, the long windows first inside a realisation
  for ev in 4 16 2 1; do
    case " $ETAS " in *" $ev "*) echo "Phi+ $ev $rv $(win5 "$ev") $(dtmax "$ev")";; esac
  done
  for ev in $ETA_EXT; do echo "Phi+ $ev $rv $(win5 "$ev") $(dtmax "$ev")"; done
done >> "$GJOBS"
for rv in $RS5; do for ev in $ETAS; do echo "none $ev $rv $WINCTL $(dtmax "$ev")"; done; done >> "$GJOBS"
{                                                    # CPU: the long jobs first
  for lv in $LBIG; do [ "$lv" -ge 16 ] && for bl in Phi+ none; do for ev in $ETAS; do for rv in $RS; do echo "p $lv $bl $ev $rv"; done; done; done; done
  for ev in $ETAS; do for rv in $RS5P; do echo "p 5 Phi+ $ev $rv"; done; done
  for lv in $LBIG; do [ "$lv" -lt 16 ] && [ "$lv" -ge 8 ] && for bl in Phi+ none; do for ev in $ETAS; do for rv in $RS; do echo "p $lv $bl $ev $rv"; done; done; done; done
  for bl in Phi+ none; do for ev in $ETAS; do for rv in $RS; do echo "p 4 $bl $ev $rv"; done; done; done
  for lv in $LBIG; do [ "$lv" -lt 8 ] && for bl in Phi+ none; do for ev in $ETAS; do for rv in $RS; do echo "p $lv $bl $ev $rv"; done; done; done; done
  for bl in Phi+ none; do for ev in $ETAS; do
    [ -f "data/exact_pulse/L4_hx0.5_J${JX}_${bl}/eta${ev}_r0000.npz" ] && [ "$XOUT" = "data/exact_etapulse" ] && continue        # exact 4x4 values that exist already (eta = 4)
    for rv in $RS; do echo "x4 4 $bl $ev $rv"; done
  done; done
} >> "$CJOBS"
if [ "${DRY:-0}" = "1" ]; then echo "# GPU queue (BELL ETA R WINDOW DTMAX)"; cat "$GJOBS"; echo "# CPU pool (KIND L BELL ETA R)"; cat "$CJOBS"; rm -f "$GJOBS" "$CJOBS"; exit 0; fi

mkdir -p "$LOGD/runs" "$XOUT/logs" scratch; rm -f "$MARK"
NG=$(wc -l < "$GJOBS"); NC=$(wc -l < "$CJOBS"); ND=$(cat "$GJOBS" "$CJOBS" | sort | uniq -d | wc -l)
log "start: GPU queue $NG, CPU pool $NC ($ND duplicated lines), PX=$PX XOUT=$XOUT POUT=$POUT JX=$JX RS='$RS' RS5='$RS5' RS5P='$RS5P' ETAS='$ETAS' ETA_EXT='$ETA_EXT' LBIG='$LBIG' TBIG=$TBIG windows $WINSHORT/$WINLONG/$WINCTL long='$ETA_LONG' GPU=$GPU host=$(hostname)"
md5sum src/tnent/pulse.py src/tnent/pulse_xp.py src/tnent/peps_pulse.py src/tnent/peps.py src/tnent/exact.py src/tnent/measures.py src/tnent/lattice.py src/tnent/disorder.py \
       scripts/run_pulse.py scripts/run_pulse_xp.py scripts/run_peps_pulse.py scripts/bench_etapulse.sh > "$LOGD/code_md5.txt" 2>/dev/null

( while [ ! -f "$MARK" ]; do
    ts=$(date -u +%H:%M:%S); n=0; mx=0
    for p in $(pgrep -f "run_peps_pulse.py|run_pulse.py" 2>/dev/null); do
      v=$(awk '/VmHWM/ {print $2}' /proc/$p/status 2>/dev/null); [ -n "${v:-}" ] && { n=$((n+1)); [ "$v" -gt "$mx" ] && mx=$v; }
    done
    gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    echo "$ts procs $n max_VmHWM_kB $mx MemAvailable_kB $(awk '/MemAvailable/ {print $2}' /proc/meminfo) gpu_MiB ${gpu:-NA}" >> "$LOGD/rss.log"; sleep 60
  done ) &
MON=$!

# ---- GPU queue (background, one run at a time)
if [ "$GPU" = "1" ]; then
  ( while read -r bl ev rv tw dm; do
      tag="x5_${bl}_eta${ev}_r${rv}_w${tw}"
      "$PY" scripts/run_pulse_xp.py --L 5 --bell "$bl" --J "$JX" --eta "$ev" --r "$rv" --tmax "$tw" --backend cupy --dt-max "$dm" --out "$XOUT" > "$LOGD/runs/$tag.log" 2>&1 < /dev/null
      rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$rc $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-220)" >> "$LOGD/run.log"
    done < "$GJOBS"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) gpu queue finished" >> "$LOGD/run.log" ) &
  GQ=$!
fi

# ---- CPU pool
one() {
  set -- $1; local kind=$1 lv=$2 bl=$3 ev=$4 rv=$5 tag rc
  tag="${kind}_L${lv}_${bl}_eta${ev}_r${rv}"
  if [ "$kind" = "x4" ]; then
    "$PY" scripts/run_pulse.py --L 4 --bell "$bl" --J "$JX" --eta "$ev" --r "$rv" --out "$XOUT" > "$LOGD/runs/$tag.log" 2>&1
  elif [ "$lv" = "4" ]; then
    "$PY" scripts/run_peps_pulse.py --L 4 --bell "$bl" --J "$JX" --eta "$ev" --r "$rv" --D 8 --dense --out "$POUT" > "$LOGD/runs/$tag.log" 2>&1
  elif [ "$lv" = "5" ]; then
    "$PY" scripts/run_peps_pulse.py --L 5 --bell "$bl" --J "$JX" --eta "$ev" --r "$rv" --D 8 --out "$POUT" > "$LOGD/runs/$tag.log" 2>&1
  else
    "$PY" scripts/run_peps_pulse.py --L "$lv" --bell "$bl" --J "$JX" --eta "$ev" --r "$rv" --tmax "$TBIG" --D 8 --out "$POUT" > "$LOGD/runs/$tag.log" 2>&1
  fi
  rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$rc $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-220)" >> "$LOGD/run.log"
}
export -f one; export PY XOUT POUT JX TBIG LOGD
xargs -a "$CJOBS" -d '\n' -P "$PX" -I{} bash -c 'one "{}"'
log "cpu pool finished"
[ "$GPU" = "1" ] && wait "$GQ"
FAIL=$(grep -c "rc=[1-9]" "$LOGD/run.log" || true); NP=$(find "$POUT" -name "eta*_r*.npz" | wc -l); NX=$(find "$XOUT" -name "eta*_r*.npz" | wc -l)
log "end: PEPS npz $NP, exact npz $NX, failed jobs $FAIL"
( cd "$POUT" && find . -name "eta*_r*.npz" -o -name "eta*_r*.json" | LC_ALL=C sort | xargs md5sum > logs/md5_karax.txt )
( cd "$XOUT" && find . -name "eta*_r*.npz" -o -name "eta*_r*.json" | LC_ALL=C sort | xargs md5sum > logs/md5_karax.txt )
touch "$MARK"; kill $MON 2>/dev/null; rm -f "$GJOBS" "$CJOBS"

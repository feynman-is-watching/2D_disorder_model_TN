#!/usr/bin/env bash
# Convergence check of the pair-only read-outs (report/D_conv_plan.md): the same runs with one numerical setting changed at a time.
#   (setsid nohup scripts/bench_conv.sh > /dev/null 2>&1 &)        (from the repository root, on karax)
# Settings (folder under POUT; scripts/run_peps_pulse.py unchanged):
#   A       bond dimension 8,  step 0.025,  loops up to 8   (the base; only where no stored run with the planned end time exists)
#   B       bond dimension 8,  step 0.025,  loops up to 6
#   bond6   bond dimension 6,  step 0.025,  loops up to 6
#   bond12  bond dimension 12, step 0.025,  loops up to 6
#   step    bond dimension 8,  step 0.0125, loops up to 6
#   ctrl    bond dimension 12, step 0.025,  loops up to 8   (control block)
# Bell-pair runs only, random longitudinal field.  End time: TSMALL on 4x4 and 5x5, TBIG ("eta:tmax ...") on the large lattice LBIG.
# env: PX (30), POUT (data/peps_conv), JX (coupling, 1), RS, ETAS ("1 4 16"), LBIG (10), TSMALL (10), TBIG ("1:4 4:6 16:10"),
#      A_JOBS ("10:4" = lattice:eta pairs whose base run is made here; "all" in a rehearsal), CTRL ("10:1"), MARK, DRY=1 (print the job list only)
#      rehearsal only: XOUT (root of exact runs), X4=1 (exact 4x4 on the CPU, end time TSMALL), X5=1 (exact 5x5 on the GPU, window TSMALL), DENSE4=1 (4x4 base runs with --dense)
# Finished files are skipped by the run script, so a rerun resumes.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/tn-ent/bin/python}
PX=${PX:-30}; POUT=${POUT:-data/peps_conv}; JX=${JX:-1}; MARK=${MARK:-scratch/bench_conv.done}
RS=${RS:-"0 1 2 3 4 5 6 7 8 9"}; ETAS=${ETAS:-"1 4 16"}; LBIG=${LBIG:-10}; TSMALL=${TSMALL:-10}; TBIG=${TBIG:-"1:4 4:6 16:10"}
A_JOBS=${A_JOBS:-"10:4"}; CTRL=${CTRL:-"10:1"}; XOUT=${XOUT:-}; X4=${X4:-0}; X5=${X5:-0}; DENSE4=${DENSE4:-0}
LOGD=$POUT/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOGD/run.log"; }
tend() { local lat=$1 eta=$2 kv; if [ "$lat" != "$LBIG" ]; then echo "$TSMALL"; return; fi
         for kv in $TBIG; do [ "${kv%%:*}" = "$eta" ] && { echo "${kv##*:}"; return; }; done; echo "missing"; }
inlist() { local key=$1 lst=$2 kv; [ "$lst" = "all" ] && return 0; for kv in $lst; do [ "$kv" = "$key" ] && return 0; done; return 1; }

# ---- job list: "CFG L ETA R", the long jobs first
JOBS=$(mktemp)
{
  for ev in $ETAS; do inlist "$LBIG:$ev" "$CTRL" && for rv in $RS; do echo "ctrl $LBIG $ev $rv"; done; done
  for cf in bond12 step; do for ev in 16 4 1; do case " $ETAS " in *" $ev "*) for rv in $RS; do echo "$cf $LBIG $ev $rv"; done;; esac; done; done
  for ev in 16 4 1; do case " $ETAS " in *" $ev "*) for rv in $RS; do echo "bond12 5 $ev $rv"; done;; esac; done
  for ev in 16 4 1; do case " $ETAS " in *" $ev "*) inlist "$LBIG:$ev" "$A_JOBS" && for rv in $RS; do echo "A $LBIG $ev $rv"; done; for rv in $RS; do echo "B $LBIG $ev $rv"; done; for rv in $RS; do echo "bond6 $LBIG $ev $rv"; done;; esac; done
  for ev in $ETAS; do for rv in $RS; do echo "bond12 4 $ev $rv"; done; done
  for lv in 5 4; do for cf in step B bond6; do for ev in $ETAS; do for rv in $RS; do echo "$cf $lv $ev $rv"; done; done; done; done
  for lv in 5 4; do for ev in $ETAS; do inlist "$lv:$ev" "$A_JOBS" && for rv in $RS; do echo "A $lv $ev $rv"; done; done; done
  [ "$X4" = "1" ] && for ev in $ETAS; do for rv in $RS; do echo "x4 4 $ev $rv"; done; done
} >> "$JOBS"
GJOBS=$(mktemp); [ "$X5" = "1" ] && for ev in $ETAS; do for rv in $RS; do echo "$ev $rv"; done; done >> "$GJOBS"
for l in $(awk '{print $2":"$3}' "$JOBS" | sort -u); do [ "$(tend "${l%%:*}" "${l##*:}")" = "missing" ] && { echo "no end time for $l" >&2; exit 2; }; done
if [ "${DRY:-0}" = "1" ]; then echo "# jobs (CFG L ETA R): $(wc -l < "$JOBS"), duplicated lines $(sort "$JOBS" | uniq -d | wc -l)"; cat "$JOBS"; [ "$X5" = "1" ] && { echo "# GPU queue (ETA R)"; cat "$GJOBS"; }; rm -f "$JOBS" "$GJOBS"; exit 0; fi

mkdir -p "$LOGD/runs" scratch; rm -f "$MARK"
log "start: jobs $(wc -l < "$JOBS") ($(sort "$JOBS" | uniq -d | wc -l) duplicated lines), PX=$PX POUT=$POUT JX=$JX RS='$RS' ETAS='$ETAS' LBIG=$LBIG TSMALL=$TSMALL TBIG='$TBIG' A_JOBS='$A_JOBS' CTRL='$CTRL' X4=$X4 X5=$X5 DENSE4=$DENSE4 host=$(hostname)"
md5sum src/tnent/peps_pulse.py src/tnent/peps.py src/tnent/pulse.py src/tnent/pulse_xp.py src/tnent/exact.py src/tnent/lattice.py src/tnent/disorder.py \
       scripts/run_peps_pulse.py scripts/run_pulse.py scripts/run_pulse_xp.py scripts/bench_conv.sh > "$LOGD/code_md5.txt" 2>/dev/null

( while [ ! -f "$MARK" ]; do
    ts=$(date -u +%H:%M:%S); n=0; mx=0
    for p in $(pgrep -f "run_peps_pulse.py|run_pulse.py" 2>/dev/null); do
      v=$(awk '/VmHWM/ {print $2}' /proc/$p/status 2>/dev/null); [ -n "${v:-}" ] && { n=$((n+1)); [ "$v" -gt "$mx" ] && mx=$v; }
    done
    echo "$ts procs $n max_VmHWM_kB $mx MemAvailable_kB $(awk '/MemAvailable/ {print $2}' /proc/meminfo) done $(grep -c ' job ' "$LOGD/run.log" 2>/dev/null)" >> "$LOGD/rss.log"; sleep 60
  done ) &
MON=$!

if [ "$X5" = "1" ]; then                                  # rehearsal only: exact 5x5 on the GPU, one at a time
  ( while read -r ev rv; do
      tag="x5_eta${ev}_r${rv}"
      "$PY" scripts/run_pulse_xp.py --L 5 --bell Phi+ --J "$JX" --eta "$ev" --r "$rv" --tmax "$TSMALL" --backend cupy --out "$XOUT" > "$LOGD/runs/$tag.log" 2>&1 < /dev/null
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$? $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-200)" >> "$LOGD/run.log"
    done < "$GJOBS" ) &
  GQ=$!
fi

one() {
  set -- $1; local cf=$1 lv=$2 ev=$3 rv=$4 tm dd=8 gl=6 dt=0.025 extra="" tag rc t0
  tm=$(tend "$lv" "$ev"); tag="${cf}_L${lv}_eta${ev}_r${rv}"; t0=$(date +%s)
  if [ "$cf" = "x4" ]; then
    "$PY" scripts/run_pulse.py --L 4 --bell Phi+ --J "$JX" --eta "$ev" --r "$rv" --tmax "$tm" --out "$XOUT" > "$LOGD/runs/$tag.log" 2>&1
  else
    case "$cf" in
      A) gl=8; [ "$lv" = "4" ] && [ "$DENSE4" = "1" ] && extra="--dense";;
      B) ;;
      bond6) dd=6;;
      bond12) dd=12;;
      step) dt=0.0125;;
      ctrl) dd=12; gl=8;;
      *) echo "unknown setting $cf" > "$LOGD/runs/$tag.log"; false;;
    esac
    "$PY" scripts/run_peps_pulse.py --L "$lv" --bell Phi+ --J "$JX" --eta "$ev" --r "$rv" --tmax "$tm" --D "$dd" --dt "$dt" --gloops "$gl" $extra --out "$POUT/$cf" > "$LOGD/runs/$tag.log" 2>&1
  fi
  rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$rc sec=$(( $(date +%s) - t0 )) $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-200)" >> "$LOGD/run.log"
}
export -f one tend; export PY POUT XOUT JX LOGD LBIG TSMALL TBIG DENSE4
xargs -a "$JOBS" -d '\n' -P "$PX" -I{} bash -c 'one "{}"'
log "pool finished"
[ "$X5" = "1" ] && wait "$GQ"
FAIL=$(grep -c "rc=[1-9]" "$LOGD/run.log" || true); NP=$(find "$POUT" -name "eta*_r*.npz" | wc -l)
log "end: PEPS npz $NP, failed jobs $FAIL"
( cd "$POUT" && find . -path "./*/L*" \( -name "eta*_r*.npz" -o -name "eta*_r*.json" \) | LC_ALL=C sort | xargs md5sum > logs/md5_karax.txt )
[ -n "$XOUT" ] && [ -d "$XOUT" ] && ( cd "$XOUT" && find . -name "eta*_r*.npz" -o -name "eta*_r*.json" | LC_ALL=C sort | xargs md5sum > md5_karax.txt )
touch "$MARK"; kill $MON 2>/dev/null; rm -f "$JOBS" "$GJOBS"

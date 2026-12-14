#!/usr/bin/env bash
# Gate circuit of the three pair-only read-outs with depolarising errors (report/D_circuit_plan.md), 4x4, on karax:
#   scan (error-free circuits at the depths 2 .. 24; 46 runs + 2 checks without drive) -> depths.csv (n_1, n_2) -> noise (276 circuits).
#   (setsid nohup scripts/bench_circuit.sh > /dev/null 2>&1 < /dev/null &)        (from the repository root)
# env: PX (processes, 30), OUTX (output root, data/circuit), EXACT (exact continuous-time runs, data/exact_pulse), JX (coupling, 1),
#      RS (realisations, "0 .. 9"), NPER (samples per reference rate, 1500), MARK (scratch/bench_circuit.done), DRY=1 (print the job lists only),
#      STOP_AFTER_SCAN=1 (stop once depths.csv is written; the marker ${MARK%.done}.scan.done tells; run again without it for the noise part)
# A scan job is "BELL HX W HZ ETA R"; a noise job is "BELL W HZ ETA R TK PROT".  Finished files are skipped, so a rerun resumes.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/tn-ent/bin/python}
PX=${PX:-30}; OUTX=${OUTX:-data/circuit}; EXACT=${EXACT:-data/exact_pulse}; JX=${JX:-1}; NPER=${NPER:-1500}; MARK=${MARK:-scratch/bench_circuit.done}
RS=${RS:-"0 1 2 3 4 5 6 7 8 9"}
LOGD=$OUTX/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# glibc: keep the megabyte-sized temporaries of numpy on the heap instead of mmap/munmap for each (fewer page faults: about twice as fast on karax; same results)
export MALLOC_MMAP_THRESHOLD_=268435456 MALLOC_TRIM_THRESHOLD_=536870912 MALLOC_TOP_PAD_=67108864
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOGD/run.log"; }

# the 46 runs: "BELL W HZ ETA R"
RUNS=$(mktemp); SCAN=$(mktemp); NOISE=$(mktemp)
for bl in Phi+ none; do
  for hzv in 0 2.31 4.62; do echo "$bl 0 $hzv 0 0"; done
  for rv in $RS; do echo "$bl 0 0 8 $rv"; done
  for rv in $RS; do echo "$bl 2 4.62 0 $rv"; done
done > "$RUNS"
while read -r bl w hz e r; do echo "$bl 0.5 $w $hz $e $r"; done < "$RUNS" > "$SCAN"
echo "Phi+ 0 2 4.62 0 0" >> "$SCAN"; echo "none 0 2 4.62 0 0" >> "$SCAN"          # checks without drive (closed forms)

noise_jobs() {    # the 276 circuits, the most expensive first (cost ~ n_1^2 + n_2^2 from depths.csv)
  "$PY" - "$OUTX" "$RUNS" <<'EOF'
import csv, sys
out, runs = sys.argv[1], sys.argv[2]
cond = {(0.0, 0.0, 0.0): "uni0", (0.0, 2.31, 0.0): "uni2.31", (0.0, 4.62, 0.0): "uni4.62", (0.0, 0.0, 8.0): "rand8", (2.0, 4.62, 0.0): "bondhz2"}
dep = {(r["key"], r["tlab"]): (int(r["n1"]), int(r["n2"])) for r in csv.DictReader(open(out + "/depths.csv"))}
jobs = []
for line in open(runs):
    bl, w, hz, e, r = line.split()
    key = cond[(float(w), float(hz), float(e))]
    for tk, tl in enumerate(("080", "pi2")):
        n1, n2 = dep[(key, tl)]
        cost = sum(n * n + n for n in {n1, n2})
        for p in "NRE":
            jobs.append((-cost, len(jobs), f"{bl} {w} {hz} {e} {r} {tk} {p}"))
for _, _, j in sorted(jobs):
    print(j)
EOF
}

if [ "${DRY:-0}" = "1" ]; then
  echo "# scan jobs: $(wc -l < "$SCAN")"; cat "$SCAN"
  if [ -f "$OUTX/depths.csv" ]; then noise_jobs > "$NOISE"; echo "# noise jobs: $(wc -l < "$NOISE")"; cat "$NOISE"; else echo "# noise jobs: 276 expected (depths.csv not there yet)"; fi
  rm -f "$RUNS" "$SCAN" "$NOISE"; exit 0
fi
mkdir -p "$LOGD/runs" scratch; rm -f "$MARK" "${MARK%.done}.scan.done"
log "start: PX=$PX OUTX=$OUTX EXACT=$EXACT JX=$JX NPER=$NPER RS='$RS' host=$(hostname) scan jobs $(wc -l < "$SCAN") ($(sort "$SCAN" | uniq -d | wc -l) duplicated lines)"
md5sum src/tnent/circuit.py src/tnent/exact.py src/tnent/localize.py src/tnent/measures.py src/tnent/lattice.py src/tnent/disorder.py scripts/run_circuit.py scripts/bench_circuit.sh > "$LOGD/code_md5.txt" 2>/dev/null

( while [ ! -f "$MARK" ]; do
    ts=$(date -u +%H:%M:%S); n=0; mx=0
    for p in $(pgrep -f "run_circuit.py" 2>/dev/null); do
      v=$(awk '/VmHWM/ {print $2}' /proc/$p/status 2>/dev/null); [ -n "${v:-}" ] && { n=$((n+1)); [ "$v" -gt "$mx" ] && mx=$v; }
    done
    echo "$ts procs $n max_VmHWM_kB $mx MemAvailable_kB $(awk '/MemAvailable/ {print $2}' /proc/meminfo)" >> "$LOGD/rss.log"; sleep 20
  done ) &
MON=$!

scan_one() {
  set -- $1; bl=$1; hx=$2; w=$3; hz=$4; e=$5; r=$6
  tag="scan_${bl}_hx${hx}_W${w}_hz${hz}_eta${e}_r${r}"
  "$PY" scripts/run_circuit.py --part scan --bell "$bl" --hx "$hx" --J "$JX" --bond-W "$w" --hz "$hz" --eta "$e" --r "$r" --out "$OUTX" > "$LOGD/runs/$tag.log" 2>&1
  rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$rc $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-200)" >> "$LOGD/run.log"
}
noise_one() {
  set -- $1; bl=$1; w=$2; hz=$3; e=$4; r=$5; tk=$6; p=$7
  tag="noise_${bl}_W${w}_hz${hz}_eta${e}_r${r}_t${tk}_${p}"
  "$PY" scripts/run_circuit.py --part noise --bell "$bl" --J "$JX" --bond-W "$w" --hz "$hz" --eta "$e" --r "$r" --tk "$tk" --prot "$p" --nper "$NPER" --out "$OUTX" > "$LOGD/runs/$tag.log" 2>&1
  rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $tag rc=$rc $(tail -n 1 "$LOGD/runs/$tag.log" | cut -c1-200)" >> "$LOGD/run.log"
}
export -f scan_one noise_one; export PY OUTX JX NPER LOGD

xargs -a "$SCAN" -d '\n' -P "$PX" -I{} bash -c 'scan_one "{}"'
log "scan done: $(find "$OUTX" -name "eta*_scan.npz" | wc -l) files"
"$PY" scripts/run_circuit.py --part depths --J "$JX" --out "$OUTX" --exact "$EXACT" --rs "$RS" > "$LOGD/depths.log" 2>&1
rc=$?; log "depths rc=$rc"
if [ $rc -ne 0 ] || [ ! -f "$OUTX/depths.csv" ]; then log "stop: no depths.csv"; touch "$MARK"; kill $MON 2>/dev/null; rm -f "$RUNS" "$SCAN" "$NOISE"; exit 1; fi
touch "${MARK%.done}.scan.done"
if [ "${STOP_AFTER_SCAN:-0}" = "1" ]; then log "stop after the scan and the depths (STOP_AFTER_SCAN=1)"; kill $MON 2>/dev/null; rm -f "$RUNS" "$SCAN" "$NOISE"; exit 0; fi
noise_jobs > "$NOISE"
log "noise start: $(wc -l < "$NOISE") jobs ($(sort "$NOISE" | uniq -d | wc -l) duplicated lines)"
xargs -a "$NOISE" -d '\n' -P "$PX" -I{} bash -c 'noise_one "{}"'
FAIL=$(grep -c "rc=[1-9]" "$LOGD/run.log" || true)
log "end: scan files $(find "$OUTX" -name "eta*_scan.npz" | wc -l), noise files $(find "$OUTX" -name "eta*_noise_*.npz" | wc -l), failed jobs $FAIL"
( cd "$OUTX" && { find . -name "eta*_r*.npz" -o -name "eta*_r*.json"; echo ./depths.csv; } | LC_ALL=C sort | xargs md5sum > logs/md5_karax.txt )
touch "$MARK"; kill $MON 2>/dev/null; rm -f "$RUNS" "$SCAN" "$NOISE"

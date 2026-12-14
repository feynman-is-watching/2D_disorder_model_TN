#!/bin/bash
# Benchmark on the standard quench of the transverse-field Ising model (comparison with other methods).
#   H = J sum ZZ + h_x sum X, J = 1, all spins in |+> (no Bell pair, no longitudinal field, no disorder).
#   <X>(t) of this run equals that of H = -J sum ZZ - h sum X from the x-polarised state (see report/D_tfim_plan.md).
# Runs scripts/run_exact.py and scripts/run_peps.py unchanged.  Plan and readings: report/D_tfim_plan.md.
#
#   nohup scripts/bench_tfim.sh > data/peps_tfim/logs/run.log 2>&1 &
# env: P (concurrent CPU processes, default 24), DRY=1 (print the job list only), FIELDS, XOUT, POUT, TAG (rehearsal)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/tn-ent/bin/python}
P=${P:-24}
XOUT=${XOUT:-data/exact_tfim}
POUT=${POUT:-data/peps_tfim}
HW=${HW:-0.304438}     # h_c / 10
HC=${HC:-3.04438}      # h_c
TW=${TW:-3.0}          # end time at h_c/10
TC=${TC:-1.5}          # end time at h_c
TC16=${TC16:-1.0}      # end time of the bond-dimension-16 runs at h_c
mkdir -p "$XOUT/logs" "$POUT/logs/runs"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# job lines.  exact: "X L HX TMAX BACKEND";  peps: "P L HX D DT G TMAX DENSE"
jobs() {
  cat <<EOF
X 4 $HW $TW numpy
X 4 $HC $TC numpy
X 5 $HW $TW cupy
X 5 $HC $TC cupy
P 4 $HW 8 0.025 8 $TW 1
P 4 $HW 8 0.025 6 $TW 0
P 4 $HW 12 0.025 6 $TW 0
P 5 $HW 8 0.025 8 $TW 0
P 5 $HW 8 0.025 6 $TW 0
P 5 $HW 12 0.025 6 $TW 0
P 11 $HW 8 0.025 8 $TW 0
P 11 $HW 8 0.025 6 $TW 0
P 11 $HW 8 0.0125 8 $TW 0
P 11 $HW 12 0.025 6 $TW 0
P 16 $HW 8 0.025 8 $TW 0
P 4 $HC 8 0.01 8 $TC 1
P 4 $HC 8 0.01 6 $TC 0
P 4 $HC 12 0.01 6 $TC 0
P 4 $HC 16 0.01 6 $TC16 0
P 5 $HC 8 0.01 8 $TC 0
P 5 $HC 8 0.01 6 $TC 0
P 5 $HC 12 0.01 6 $TC 0
P 5 $HC 16 0.01 6 $TC16 0
P 11 $HC 8 0.01 8 $TC 0
P 11 $HC 8 0.01 6 $TC 0
P 11 $HC 8 0.005 8 $TC 0
P 11 $HC 12 0.01 6 $TC 0
P 11 $HC 16 0.01 6 $TC16 0
P 16 $HC 8 0.01 8 $TC 0
P 16 $HC 12 0.01 6 $TC 0
EOF
}

run_one() {
  set -- $1
  local kind=$1 L=$2 hx=$3
  if [ "$kind" = X ]; then
    local tmax=$4 backend=$5 extra=""
    [ "$backend" = cupy ] && extra="--m-max 40 --tol 1e-10"
    local log="$XOUT/logs/L${L}_hx${hx}.log"
    $PY scripts/run_exact.py --L $L --hx $hx --bell none --eta 0 --nreal 1 --tmax $tmax --dt-out 0.05 --gmn-every 0 \
        --backend $backend $extra --out "$XOUT" > "$log" 2>&1
    echo "exact L=$L hx=$hx exit=$? $(date -u +%H:%M:%S)"
  else
    local D=$4 dt=$5 g=$6 tmax=$7 dense=$8 dflag=""
    [ "$dense" = 1 ] && dflag="--dense"
    local tag="L${L}_hx${hx}_D${D}_dt${dt}_g${g}"
    local t0=$(date +%s)
    $PY scripts/run_peps.py --L $L --hx $hx --bell none --eta 0 --nreal 1 --tmax $tmax --dt-out 0.05 --D $D --dt $dt \
        --regions pair --gloops $g --loop-every 1000 $dflag --out "$POUT" > "$POUT/logs/runs/$tag.log" 2>&1
    echo "peps $tag exit=$? sec=$(( $(date +%s) - t0 )) $(date -u +%H:%M:%S)"
  fi
}
export -f run_one
export PY XOUT POUT

if [ "${DRY:-0}" = 1 ]; then jobs; echo "$(jobs | wc -l) jobs"; exit 0; fi

echo "start $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) P=$P"
md5sum src/tnent/peps.py src/tnent/exact.py scripts/run_peps.py scripts/run_exact.py scripts/bench_tfim.sh > "$POUT/logs/code_md5.txt"
# memory log: peak resident set of every run_peps / run_exact process, once a minute
( while true; do
    for pid in $(pgrep -u "$USER" -f "scripts/run_(peps|exact)[.]py"); do
      hwm=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$hwm" ] && echo "$(date -u +%H:%M:%S) $pid $hwm $(tr '\0' ' ' < /proc/$pid/cmdline | cut -c1-160)"
    done
    echo "$(date -u +%H:%M:%S) avail_kB $(grep MemAvailable /proc/meminfo | awk '{print $2}')"
    sleep 60
  done ) >> "$POUT/logs/rss.log" 2>/dev/null &
RSSPID=$!
# the two GPU jobs one after the other in the background, everything else in parallel on the CPU
( jobs | grep cupy | while read -r line; do run_one "$line"; done ) &
GPUPID=$!
jobs | grep -v cupy | sort -k4,4nr -k2,2nr | xargs -P "$P" -I{} bash -c 'run_one "{}"'
wait $GPUPID
kill $RSSPID 2>/dev/null
echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ) npz_exact=$(ls $XOUT/*/*.npz 2>/dev/null | wc -l) npz_peps=$(ls $POUT/*/*.npz 2>/dev/null | wc -l)"
date -u > scratch/bench_tfim.done

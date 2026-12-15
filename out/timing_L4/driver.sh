#!/usr/bin/env bash
# L=4 timing + averaging check: Phi+ only, r = 10, 11, eta 1 2 4 8 16.  PEPS (10 jobs) and ED (10 jobs) start together: 20 processes.
set -u
cd "$(dirname "$0")/../.." || exit 2
T=out/timing_L4; PY=~/miniforge3/envs/tn-ent/bin/python; export PY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p $T/ed/logs
echo "$(date -u +%FT%TZ) start" > $T/STATUS
{ for r in 10 11; do for e in 1 2 4 8 16; do echo "4 Phi+ $e $r 10 1"; done; done; } > $T/jobs_peps.txt

( bash handover/run_batch.sh $T/jobs_peps.txt $T/peps 10 > $T/peps_batch.stdout 2>&1 ) &
( for r in 10 11; do for e in 1 2 4 8 16; do echo "$e $r"; done; done | xargs -P 10 -n 2 sh -c \
    '/usr/bin/time -v "$PY" scripts/run_pulse.py --L 4 --bell Phi+ --eta "$0" --r "$1" --tmax 10 --out out/timing_L4/ed > out/timing_L4/ed/logs/eta$0_r$1.log 2>&1; echo "$(date -u +%FT%TZ) ED eta$0 r$1 rc=$?" >> out/timing_L4/ed/logs/run.log' ) &
wait

$PY handover/check_batch.py $T/jobs_peps.txt $T/peps > $T/check_batch.txt 2>&1
{ echo "== PEPS batch check"; tail -8 $T/check_batch.txt
  echo; echo "== ED runs"; cat $T/ed/logs/run.log
  for f in $T/ed/logs/eta*.log; do printf '%s  %s  %s\n' "$(basename $f)" "$(grep -m1 'Elapsed (wall' $f | awk '{print $NF}')" "$(grep -m1 'Maximum resident' $f | awk '{printf "%.2f GiB", $NF/2^20}')"; done
  echo; echo "== averages"; $PY $T/average_check.py $T 2>&1
} > $T/SUMMARY.txt
echo "$(date -u +%FT%TZ) done" >> $T/STATUS

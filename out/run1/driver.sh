#!/usr/bin/env bash
# run1: Phi+ only, eta 1 2 4 8 16.
#   L=4: r = 10..39 (30 realisations), TMAX 10, DENSE 1, PEPS and ED
#   L=5, 6, 8, 10, 16: r = 10..15 (6 realisations), TMAX 4, DENSE 0, PEPS only
# 20 jobs at a time, one thread each; longest jobs first.  Re-running this script skips finished jobs.
set -u
cd "$(dirname "$0")/../.." || exit 2
R1=out/run1; PY=~/miniforge3/envs/tn-ent/bin/python; export PY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p $R1/tmp $R1/ed/logs $R1/peps
$PY handover/check_env.py > $R1/env.txt 2>&1 || { echo "check_env NOT OK, not starting" > $R1/STATUS; exit 3; }
{ for L in 16 10 8 6 5; do for r in 10 11 12 13 14 15; do for e in 1 2 4 8 16; do echo "peps $L Phi+ $e $r 4 0"; done; done; done
  for r in $(seq 10 39); do for e in 16 8 4 2 1; do echo "peps 4 Phi+ $e $r 10 1"; echo "ed $e $r"; done; done; } > $R1/jobs.txt
grep '^peps' $R1/jobs.txt | cut -d' ' -f2- > $R1/jobs_peps.txt
echo "$(date -u +%FT%TZ) start: $(wc -l < $R1/jobs.txt) jobs, 20 at a time" > $R1/STATUS
xargs -P 20 -L 1 bash $R1/job.sh < $R1/jobs.txt
echo "$(date -u +%FT%TZ) all jobs ended" >> $R1/STATUS

$PY handover/check_batch.py $R1/jobs_peps.txt $R1/peps > $R1/check_batch.txt 2>&1
{ echo "== PEPS batch check"; tail -12 $R1/check_batch.txt
  echo; echo "== ED: $(grep -c 'rc=0' $R1/ed/logs/run.log) of 150 finished with rc=0; failed: $(grep -vc 'rc=0' $R1/ed/logs/run.log)"
  for f in $R1/ed/logs/eta*_r*.log; do grep -m1 'Elapsed (wall' $f | awk '{print $NF}'; done | awk -F: '{s=(NF==3)?$1*3600+$2*60+$3:$1*60+$2; t+=s; n++; if(s>m)m=s} END{printf "ED wall per run: mean %.1f min, max %.1f min, n=%d\n", t/n/60, m/60, n}'
} > $R1/SUMMARY.txt
echo "$(date -u +%FT%TZ) done" >> $R1/STATUS

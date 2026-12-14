#!/usr/bin/env bash
# New landscapes r 10..19 of the family with coupling + on-site disorder at eta = 16 (spec: data/exact_mix_r10/SURVIVAL_TEST.md):
# exact 4x4 runs with the Bell pair, h_x = 0.5, W in {0.25, 0.5, 1}. Same settings as the runs in data/exact_mix; the output goes to a
# separate root so that scripts reading the r 0..9 directories are unaffected. No GMN post-processing.
# Run on karax from the repository root:  nohup scripts/sweep_mix_r10.sh > /dev/null 2>&1 < /dev/null &
# Env overrides: WS="0.25 0.5 1" ETA=16 RS="10 ... 19" P=30 TAG="" SPEC=SURVIVAL_TEST.md.  Finished files are skipped.
# Log data/exact_mix_r10/logs/sweep$TAG.log, peak memory data/exact_mix_r10/logs/rss$TAG.log, done marker scratch/sweep_mix_r10$TAG.done.
# TAG and SPEC were added on 2026-11-12 for the second batch (landscapes r 20..29, spec SCORE_TEST.md: TAG=_r20 SPEC=SCORE_TEST.md RS="20 ... 29");
# with the defaults the script behaves as it did for the first batch.
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
WS=${WS:-"0.25 0.5 1"}; ETA=${ETA:-16}; RS=${RS:-"10 11 12 13 14 15 16 17 18 19"}; P=${P:-30}
TAG=${TAG:-}; SPEC=${SPEC:-SURVIVAL_TEST.md}
OUT=data/exact_mix_r10; LOG=$OUT/logs/sweep$TAG.log; RSS=$OUT/logs/rss$TAG.log; DONE=scratch/sweep_mix_r10$TAG.done
mkdir -p "$OUT/logs" scratch
rm -f "$DONE"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
{
  echo "[$(date -u +%FT%TZ)] start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); WS=$WS ETA=$ETA RS=$RS P=$P; spec $SPEC md5 $(md5sum $OUT/$SPEC | cut -d' ' -f1)"
  md5sum scripts/run_exact.py scripts/sweep_mix_r10.sh scripts/survival_test.py scripts/score_test.py src/tnent/*.py 2>/dev/null
} > "$LOG"
# peak resident memory of the runs (VmHWM, kB of 1024 bytes), every 10 seconds
( sleep 5
  while pgrep -f "bin/python scripts/run_exact.py --L 4 --hx 0.5 --bond-W [0-9.]* --eta $ETA .*--out $OUT" > /dev/null; do
    for pid in $(pgrep -f "bin/python scripts/run_exact.py --L 4 --hx 0.5 --bond-W [0-9.]* --eta $ETA .*--out $OUT"); do
      c=$(cat /proc/$pid/comm 2>/dev/null); h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $c VmHWM_kB $h"
    done
    sleep 10
  done ) >> "$RSS" 2>&1 &
for W in $WS; do for R in $RS; do echo "$W $R"; done; done |
  xargs -P "$P" -n 2 sh -c "$PY scripts/run_exact.py --L 4 --hx 0.5 --bond-W \$0 --eta $ETA --nreal 1 --r0 \$1 --out $OUT > $OUT/logs/hx0.5_W\$0_eta${ETA}_r\$1.log 2>&1; m=\$(grep -E '^(done|skip)' $OUT/logs/hx0.5_W\$0_eta${ETA}_r\$1.log); if [ -n \"\$m\" ]; then echo \"W\$0 eta$ETA r\$1: \$m\"; else echo \"FAILED exact W\$0 eta$ETA r\$1\"; fi" >> "$LOG" 2>&1
N=$(grep -cE ": (done|skip)" "$LOG")
F=$(grep -c FAILED "$LOG")
echo "[$(date -u +%FT%TZ)] ALL DONE: $N files, $F failures" >> "$LOG"
wait
echo "exit $F $(date -u +%FT%TZ)" > "$DONE"

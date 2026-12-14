#!/usr/bin/env bash
# Bell-less control of the family with coupling + on-site disorder at eta = 16 (spec: data/exact_mix/GMN_CTRL.md):
# exact 4x4 runs without the Bell pair for W in {0.25, 0.5, 1} x landscapes r 0..9 (same couplings, fields, output grid and Lanczos
# settings as the runs with the pair in data/exact_mix), then GMN post-processing (0.25 grid, three regions) and an
# array-by-array check that the post-processing changed nothing but gmn_* and meta.
# Run on karax from the repository root:  nohup scripts/gmn_ctrl.sh > /dev/null 2>&1 < /dev/null &
# Env overrides: WS="0.25 0.5 1" ETA=16 RS="0 1 2 3 4 5 6 7 8 9" P=30.  Finished exact files are skipped.
# Log data/exact_mix/logs/gmn_ctrl.log, peak memory data/exact_mix/logs/gmn_ctrl_rss.log, done marker scratch/gmn_ctrl.done.
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
WS=${WS:-"0.25 0.5 1"}; ETA=${ETA:-16}; RS=${RS:-"0 1 2 3 4 5 6 7 8 9"}; P=${P:-30}
OUT=data/exact_mix; LOG=$OUT/logs/gmn_ctrl.log; RSS=$OUT/logs/gmn_ctrl_rss.log; WORK=scratch/gmn_ctrl_work
mkdir -p "$OUT/logs" scratch
rm -f scratch/gmn_ctrl.done; rm -rf "$WORK"; mkdir -p "$WORK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
{
  echo "[$(date -u +%FT%TZ)] start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); WS=$WS ETA=$ETA RS=$RS P=$P; spec md5 $(md5sum $OUT/GMN_CTRL.md | cut -d' ' -f1)"
  md5sum scripts/run_exact.py scripts/compute_gmn.py scripts/check_gmn_post.py scripts/gmn_ctrl.sh src/tnent/*.py
} > "$LOG"
# 1) exact runs without the Bell pair
for W in $WS; do for R in $RS; do echo "$W $R"; done; done |
  xargs -P "$P" -n 2 sh -c "$PY scripts/run_exact.py --L 4 --hx 0.5 --bell none --bond-W \$0 --eta $ETA --nreal 1 --r0 \$1 --out $OUT > $OUT/logs/none_hx0.5_W\$0_eta${ETA}_r\$1.log 2>&1; m=\$(grep -E '^(done|skip)' $OUT/logs/none_hx0.5_W\$0_eta${ETA}_r\$1.log); if [ -n \"\$m\" ]; then echo \"none W\$0 eta$ETA r\$1: \$m\"; else echo \"FAILED exact none W\$0 eta$ETA r\$1\"; fi" >> "$LOG" 2>&1
ls $OUT/L4_hx0.5_J1_none_W*/eta${ETA}_r*.npz > "$WORK/targets.txt" 2>/dev/null
echo "[$(date -u +%FT%TZ)] exact done: $(wc -l < "$WORK/targets.txt") files" >> "$LOG"
# 2) keep the files as run_exact wrote them, for the check after the post-processing
rsync -aR $(cat "$WORK/targets.txt") "$WORK/orig/" >> "$LOG" 2>&1
# 3) peak resident memory of the GMN processes (VmHWM, kB of 1024 bytes), every minute
( sleep 20
  while pgrep -f "scripts/compute_gmn.py $OUT/L4_hx0.5_J1_none_W" > /dev/null; do
    for pid in $(pgrep -f "scripts/compute_gmn.py $OUT/L4_hx0.5_J1_none_W"); do
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid VmHWM_kB $h"
    done
    sleep 60
  done ) >> "$RSS" 2>&1 &
# 4) GMN post-processing, in place
$PY scripts/compute_gmn.py "$OUT/L4_hx0.5_J1_none_W*/eta${ETA}_r*.npz" --every 5 --workers "$P" >> "$LOG" 2>&1
echo "[$(date -u +%FT%TZ)] GMN done, exit $?" >> "$LOG"
# 5) check against the kept copies
$PY scripts/check_gmn_post.py "$WORK/targets.txt" "$WORK/orig" >> "$LOG" 2>&1
V=$?
echo "[$(date -u +%FT%TZ)] ALL DONE; check exit $V" >> "$LOG"
echo "exit $V $(date -u +%FT%TZ)" > scratch/gmn_ctrl.done

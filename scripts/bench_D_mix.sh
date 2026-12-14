#!/usr/bin/env bash
# Coupling disorder together with on-site disorder (report/D_mix_plan.md): J_ij = 1 + W u_ij and eta_i = eta u_i, the third family.
# For every (W, eta, r): exact h_x = 0.5 (reference) and exact h_x = 0 (commuting limit with the same couplings and fields),
# PEPS simple update + BP / loop series with dense comparison, then compare_peps_exact. Outputs go to data/exact_mix and data/peps_mix
# so that the two pure families (data/exact_bond, data/peps_bond, data/exact, data/peps) are untouched.
# Run on karax from the repository root:  nohup scripts/bench_D_mix.sh > data/peps_mix/logs/L4.log 2>&1 &
# Env overrides: L=4 RS="0 1 2 3 4" DS="8" WS="0.25 0.5 1" ETAS="1 4 16" DT=0.025 GLOOPS=8 DENSE_EVERY=1 P=45 PX=30
# Finished files are skipped, so rerunning resumes. Done marker: scratch/bench_D_mix.done. Peak memory: data/peps_mix/logs/rss.log.
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
L=${L:-4}; P=${P:-45}; PX=${PX:-30}
RS=${RS:-"0 1 2 3 4"}; DS=${DS:-"8"}; WS=${WS:-"0.25 0.5 1"}; ETAS=${ETAS:-"1 4 16"}; DT=${DT:-0.025}; GLOOPS=${GLOOPS:-8}; DENSE_EVERY=${DENSE_EVERY:-1}
BACKEND=${BACKEND:-numpy}; XARGS=${XARGS:-""}; THREADS=${THREADS:-1}
OUTX=data/exact_mix
OUTP=data/peps_mix
mkdir -p "$OUTX/logs" "$OUTP/logs/runs" "$OUTP/compare" scratch
rm -f scratch/bench_D_mix.done
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
echo "[$(date -u +%FT%TZ)] mix bench L$L start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null); RS=$RS DS=$DS WS=$WS ETAS=$ETAS DT=$DT GLOOPS=$GLOOPS DENSE_EVERY=$DENSE_EVERY P=$P PX=$PX BACKEND=$BACKEND THREADS=$THREADS"
md5sum src/tnent/*.py scripts/run_exact.py scripts/run_peps.py scripts/compare_peps_exact.py scripts/bench_D_mix.sh > "$OUTP/logs/code_md5.txt"
# 1) exact references: h_x = 0.5 and the commuting limit h_x = 0
for HX in 0.5 0; do for W in $WS; do for E in $ETAS; do for R in $RS; do echo "$HX $W $E $R"; done; done; done; done |
  xargs -P "$PX" -n 4 sh -c "$PY scripts/run_exact.py --L $L --hx \$0 --bond-W \$1 --eta \$2 --nreal 1 --r0 \$3 --backend $BACKEND $XARGS --out $OUTX > $OUTX/logs/hx\$0_W\$1_eta\$2_r\$3.log 2>&1; m=\$(grep -E '^(done|skip)' $OUTX/logs/hx\$0_W\$1_eta\$2_r\$3.log); if [ -n \"\$m\" ]; then echo \"hx\$0 W\$1 eta\$2 r\$3: \$m\"; else echo \"FAILED exact hx\$0 W\$1 eta\$2 r\$3\"; fi"
echo "[$(date -u +%FT%TZ)] L$L exact done"
# peak resident memory of the PEPS processes (VmHWM in kB of 1024 bytes), every 2 minutes
( sleep 60
  while pgrep -f "scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--out $OUTP" > /dev/null; do
    for pid in $(pgrep -f "python scripts/run_peps.py --L $L --bond-W [0-9.]* --eta [0-9.]* .*--out $OUTP"); do
      a=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -E 's/.*--L ([0-9]+) --bond-W ([0-9.]+) --eta ([0-9.]+) .*--r0 ([0-9]+) --D ([0-9]+).*/L\1 W\2 eta\3 r\4 D\5/')
      h=$(grep VmHWM /proc/$pid/status 2>/dev/null | awk '{print $2}')
      [ -n "$h" ] && echo "$(date -u +%FT%TZ) $pid $a VmHWM_kB $h"
    done
    sleep 120
  done ) >> "$OUTP/logs/rss.log" 2>&1 &
# 2) PEPS runs on the output grid of the exact reference
for D in $DS; do for W in $WS; do for E in $ETAS; do for R in $RS; do echo "$D $W $E $R"; done; done; done; done |
  xargs -P "$P" -n 4 sh -c "$PY scripts/run_peps.py --L $L --bond-W \$1 --eta \$2 --nreal 1 --r0 \$3 --D \$0 --dt $DT --gloops $GLOOPS --dense --dense-every $DENSE_EVERY --times-from $OUTX/L${L}_hx0.5_J1_Phi+_W\$1/eta\$2_r\$(printf %04d \$3).npz --out $OUTP > $OUTP/logs/runs/D\$0_W\$1_eta\$2_r\$3.log 2>&1; m=\$(grep -E '^(done|skip)' $OUTP/logs/runs/D\$0_W\$1_eta\$2_r\$3.log); if [ -n \"\$m\" ]; then echo \"D\$0 W\$1 eta\$2 r\$3: \$m\"; else echo \"FAILED peps D\$0 W\$1 eta\$2 r\$3\"; fi"
echo "[$(date -u +%FT%TZ)] L$L PEPS runs done; comparing"
# 3) comparison with the exact reference of the same (W, eta, r)
for f in "$OUTP"/L${L}_*/eta*_r*.npz; do
  d=$(basename "$(dirname "$f")"); b=$(basename "$f" .npz)
  W=$(echo "$d" | sed -E 's/.*_W([0-9.]+)_D.*/\1/')
  "$PY" scripts/compare_peps_exact.py "$f" "$OUTX/L${L}_hx0.5_J1_Phi+_W$W/$b.npz" --out "$OUTP/compare/${d}_${b}.csv" > /dev/null 2>&1 || echo "compare failed: $f"
done
echo "[$(date -u +%FT%TZ)] L$L ALL DONE"
echo "exit 0 $(date -u +%FT%TZ)" > scratch/bench_D_mix.done

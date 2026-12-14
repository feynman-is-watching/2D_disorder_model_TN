#!/usr/bin/env bash
# Extra 5x5 exact runs on the exact pi/2 output grid for the step-D comparison (data/exact_rt/SWEEP_C2.md, data/peps/PILOT_D.md):
# Phi+ at the eta values in ETAS (default "4 16"), realisations R0..R1 (default 0..19), on the GPU with the settings of the other 5x5
# runs (cupy, m-max 40, tol 1e-10), realisation-outer so that every eta has the same realisations at any time. Finished files are
# skipped, so the script can be re-run after a stop. The per-realisation CSV is NOT regenerated here (validate the runs first with
# scripts/check_exact_rerun.py, then scripts/resonance.py).
# Run on karax:  ( setsid nohup scripts/sweep_C2_L5_extra.sh > /dev/null 2>&1 < /dev/null & )   -- writes scratch/exact_L5_extra.done at the end
# Cost: ~8-9 min per run (about 23 GB of GPU memory), 40 runs ~ 5.5 h. Stop: kill the script and its run_exact.py child (user).
set -uo pipefail
cd "$(dirname "$0")/.."
ETAS=${ETAS:-4 16}; R0=${R0:-0}; R1=${R1:-19}; OUT=data/exact_rt
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$OUT/logs" scratch
LOG="$OUT/logs/L5_eta$(echo $ETAS | tr ' ' '_').log"
rm -f scratch/exact_L5_extra.done
echo "[$(date -u +%FT%TZ)] exact 5x5 Phi+ eta {$ETAS} on the exact pi/2 grid, r $R0..$R1, GPU, host $(hostname), git $(git rev-parse --short HEAD) + working tree" >> "$LOG"
RC=0
for ((R=R0; R<=R1; R++)); do
  "$PY" scripts/run_exact.py --L 5 --hx 0.5 --bell Phi+ --eta $ETAS --nreal 1 --r0 "$R" \
    --backend cupy --m-max 40 --tol 1e-10 --revival-times --out "$OUT" 2>&1 | grep -E "^(done|skip|Traceback|.*Error)" >> "$LOG"
  [ "${PIPESTATUS[0]}" -ne 0 ] && RC=1
  echo "[$(date -u +%FT%TZ)] L5 r=$R done" >> "$LOG"
done
for E in $ETAS; do
  echo "[$(date -u +%FT%TZ)] eta $E: $(ls $OUT/L5_hx0.5_J1_Phi+/eta${E}_r*.npz 2>/dev/null | wc -l) NPZ" >> "$LOG"
done
echo "exit $RC $(date -u +%FT%TZ)" > scratch/exact_L5_extra.done

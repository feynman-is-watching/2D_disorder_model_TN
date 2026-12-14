#!/usr/bin/env bash
# Extra 4x4 exact runs on the exact pi/2 output grid for the step-D comparison (data/exact_rt/SWEEP_C2.md, data/peps/PILOT_D.md):
# Phi+ and the Bell-less control at the eta values in ETAS (default "16"), r 0..99, same landscapes and Lanczos defaults as the other
# 4x4 runs in data/exact_rt. Finished files are skipped. The per-realisation CSVs are NOT regenerated here (validate the runs first,
# then scripts/resonance.py).
# Run on karax:  ( setsid nohup scripts/sweep_C2_L4_extra.sh > /dev/null 2>&1 < /dev/null & )   -- writes scratch/exact_L4_extra.done at the end
set -uo pipefail
cd "$(dirname "$0")/.."
ETAS=${ETAS:-16}; P=${P:-30}; NREAL=${NREAL:-100}; OUT=data/exact_rt
export PYTHON=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
mkdir -p "$OUT/logs" scratch
LOG="$OUT/logs/L4_eta$(echo $ETAS | tr ' ' '_').log"
rm -f scratch/exact_L4_extra.done
echo "[$(date -u +%FT%TZ)] exact 4x4 eta {$ETAS} on the exact pi/2 grid (Phi+ and control, r 0..$((NREAL-1))), P=$P, host $(hostname), git $(git rev-parse --short HEAD) + working tree" >> "$LOG"
for BELL in Phi+ none; do
  EXTRA="--revival-times" scripts/sweep.sh 4 0.5 "$BELL" "$NREAL" "$P" "$OUT" $ETAS >> "$LOG" 2>&1
done
RC=$?
for E in $ETAS; do
  echo "[$(date -u +%FT%TZ)] eta $E: $(ls $OUT/L4_hx0.5_J1_Phi+/eta${E}_r*.npz 2>/dev/null | wc -l) Phi+ NPZ, $(ls $OUT/L4_hx0.5_J1_none/eta${E}_r*.npz 2>/dev/null | wc -l) control NPZ" >> "$LOG"
done
echo "exit $RC $(date -u +%FT%TZ)" > scratch/exact_L4_extra.done

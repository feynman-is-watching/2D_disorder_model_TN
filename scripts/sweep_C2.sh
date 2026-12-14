#!/usr/bin/env bash
# Step C strengthening sweep (C2; spec in data/exact_rt/SWEEP_C2.md). Run on karax:
#   nohup scripts/sweep_C2.sh > data/exact_rt/logs/C2.log 2>&1 &
# Output root data/exact_rt (kept apart from the step-C grid, which has no exact revival times).
# Completed files are skipped, so the script can simply be re-run after a stop (scripts/stop_sweeps.sh).
set -uo pipefail
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
OUT=data/exact_rt
mkdir -p "$OUT/logs" "$OUT/perreal"
echo "[$(date -u +%FT%TZ)] C2 sweep start on $(hostname); git $(git rev-parse --short HEAD 2>/dev/null)"

# 5x5 Phi+ on the GPU, realisation-outer: at any time every eta has the same set of realisations.
(
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
  for ((R=0; R<100; R++)); do
    "$PY" scripts/run_exact.py --L 5 --hx 0.5 --bell Phi+ --eta 1 1.5 2 3 --nreal 1 --r0 "$R" \
      --backend cupy --m-max 40 --tol 1e-10 --revival-times --out "$OUT" 2>&1 | grep -E "^(done|skip)"
    echo "[$(date -u +%FT%TZ)] L5 r=$R done"
  done
  echo "[$(date -u +%FT%TZ)] L5 runs done"
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  "$PY" scripts/aggregate.py "$OUT/L5_hx0.5_J1_Phi+" --out "$OUT/agg_L5_hx0.5_J1_Phi+.npz"
  "$PY" scripts/resonance.py "$OUT/L5_hx0.5_J1_Phi+/eta*_r*.npz" --out "$OUT/perreal/L5_Phi+.csv"
  echo "[$(date -u +%FT%TZ)] L5 ALL DONE"
) > "$OUT/logs/L5.log" 2>&1 &

# 4x4 on the CPU (30 workers): Bell and Bell-less control, eta {0, 1, 1.5, 2, 3, 4} x 100 realisations.
export PYTHON="$PY"
EXTRA="--revival-times" scripts/sweep.sh 4 0.5 Phi+ 100 30 "$OUT" 0 1 1.5 2 3 4 > "$OUT/logs/L4.log" 2>&1
EXTRA="--revival-times" scripts/sweep.sh 4 0.5 none 100 30 "$OUT" 0 1 1.5 2 3 4 >> "$OUT/logs/L4.log" 2>&1
echo "[$(date -u +%FT%TZ)] L4 runs done"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in "$OUT"/L4_*/; do n=$(basename "$d"); "$PY" scripts/aggregate.py "$d" --out "$OUT/agg_${n}.npz"; done
"$PY" scripts/resonance.py "$OUT/L4_hx0.5_J1_Phi+/eta*_r*.npz" --out "$OUT/perreal/L4_Phi+.csv"
"$PY" scripts/resonance.py "$OUT/L4_hx0.5_J1_none/eta*_r*.npz" --out "$OUT/perreal/L4_none.csv"
echo "[$(date -u +%FT%TZ)] L4 ALL DONE"
wait
echo "[$(date -u +%FT%TZ)] C2 ALL DONE"

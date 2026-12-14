#!/usr/bin/env bash
# Parallel sweep launcher (CPU/numpy backend): one process per (eta, realisation), P at a time.
# Usage: scripts/sweep.sh <L> <hx> <bell> <nreal> <P> <out> eta1 eta2 ...
#   EXTRA="--revival-times" (env) appends extra run_exact.py flags; R0 (env, default 0) is the first realisation.
#   e.g. scripts/sweep.sh 4 0.5 Phi+ 100 30 data/exact 0 0.5 1 2 4 8 16
set -euo pipefail
L=$1; HX=$2; BELL=$3; NREAL=$4; P=$5; OUT=$6; shift 6
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PYTHON:-python}
for ETA in "$@"; do
  for ((R=${R0:-0}; R<${R0:-0}+NREAL; R++)); do
    echo "$ETA $R"
  done
done | xargs -P "$P" -n 2 sh -c "$PY scripts/run_exact.py --L $L --hx $HX --bell $BELL --eta \$0 --nreal 1 --r0 \$1 --out $OUT ${EXTRA:-} 2>&1 | grep -E '^(done|skip)'"

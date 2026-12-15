#!/usr/bin/env bash
# One job of out/run1/jobs.txt.  "peps L BELL ETA R TMAX DENSE" goes through handover/run_batch.sh (its fixed options, its env check,
# its logs; one line at a time); "ed ETA R" is scripts/run_pulse.py at L=4, Phi+, TMAX 10.
set -u
cd "$(dirname "$0")/../.." || exit 2
R1=out/run1; kind=$1; shift
if [ "$kind" = peps ]; then
  f=$(mktemp "$R1/tmp/job.XXXXXX"); echo "$*" > "$f"
  bash handover/run_batch.sh "$f" "$R1/peps" 1 > /dev/null 2>&1
  rm -f "$f"
else
  eta=$1 r=$2 log="$R1/ed/logs/eta${1}_r${2}.log"
  [ -f "$R1/ed/L4_hx0.5_J1_Phi+/eta${eta}_r$(printf %04d "$r").json" ] && exit 0
  [ -f "$log" ] && mv "$log" "$log.attempt.$(date +%s)"
  /usr/bin/time -v "$PY" scripts/run_pulse.py --L 4 --bell Phi+ --eta "$eta" --r "$r" --tmax 10 --out "$R1/ed" > "$log" 2>&1
  echo "$(date -u +%FT%TZ) ED eta$eta r$r rc=$?" >> "$R1/ed/logs/run.log"
fi

#!/usr/bin/env bash
# Follow-up to the step-D pilot (user approvals 2026-11-09 00:20Z "after the pilot ends" and 03:10Z "add eta 0.5"): once the pilot driver
# (scripts/pilot_D.sh) and its 6x6/8x8 runs have exited,
#   (1) redo the single FAIL (8x8 eta 4 r 2; finished files are skipped), in the background;
#   (2) exact 4x4 at eta 0.5 on the exact pi/2 grid (Phi+ and the Bell-less control, r 0..99; scripts/sweep.sh, 30 workers, minutes) and
#       regenerate data/exact_rt/perreal/L4_{Phi+,none}.csv, so the paired 6x6 - 4x4 shift at eta 0.5 uses the exact pi/2 time;
#   (3) refine the eta grid on 6x6 only, eta in {0.5, 1.5, 3}, r 0..49 (same landscapes, D = 8, dt 0.025, gloops 8, --revival-times, P = 30),
#       so that eta_c(6x6) is bracketed from both sides and sits on the C2 grid {1, 1.5, 2, 3}.
# Spec and pre-registration: data/peps/PILOT_D.md (amendments 2026-11-09 00:20Z and 03:10Z). Expected ~150 PEPS runs x ~2.2 h / 30 ~ 11 h, 0.6 GB each.
# Run on karax:  ( setsid nohup scripts/pilot_D_followup.sh > data/peps/logs/pilot_followup.log 2>&1 < /dev/null & )
# Stop: scripts/stop_pilot.sh (user runs it; it also kills this script). Finished NPZ files are skipped on re-run.
set -uo pipefail
cd "$(dirname "$0")/.."
P=${P:-30}
PY=${PYTHON:-$HOME/.conda/envs/tn-ent/bin/python}
export PYTHON="$PY"
mkdir -p data/exact_rt/logs data/peps/logs
echo "[$(date -u +%FT%TZ)] followup waiting for the pilot driver and its runs to exit (poll every 5 min)"
while pgrep -f 'scripts/pilot_D\.sh' > /dev/null || ps -eo args | grep -q '^/home/sphong/.conda/envs/tn-ent/bin/python scripts/run_peps.py --L [68] '; do
  sleep 300
done
echo "[$(date -u +%FT%TZ)] pilot driver gone; (1) FAIL redo 8x8 eta 4 r 2 in the background"
LS=8 ETAS=4 RS=2 P=1 scripts/pilot_D.sh >> data/peps/logs/pilot.log 2>&1 &
echo "[$(date -u +%FT%TZ)] (2) exact 4x4 eta 0.5 on the exact pi/2 grid (Phi+ and control, r 0..99) -> data/exact_rt, log data/exact_rt/logs/L4_eta0.5.log"
EXTRA="--revival-times" scripts/sweep.sh 4 0.5 Phi+ 100 30 data/exact_rt 0.5 >> data/exact_rt/logs/L4_eta0.5.log 2>&1
EXTRA="--revival-times" scripts/sweep.sh 4 0.5 none 100 30 data/exact_rt 0.5 >> data/exact_rt/logs/L4_eta0.5.log 2>&1
OMP_NUM_THREADS=1 "$PY" scripts/resonance.py "data/exact_rt/L4_hx0.5_J1_Phi+/eta*_r*.npz" --out data/exact_rt/perreal/L4_Phi+.csv >> data/exact_rt/logs/L4_eta0.5.log 2>&1
OMP_NUM_THREADS=1 "$PY" scripts/resonance.py "data/exact_rt/L4_hx0.5_J1_none/eta*_r*.npz" --out data/exact_rt/perreal/L4_none.csv >> data/exact_rt/logs/L4_eta0.5.log 2>&1
echo "[$(date -u +%FT%TZ)] exact 4x4 eta 0.5 done: $(ls data/exact_rt/L4_hx0.5_J1_Phi+/eta0.5_r*.npz 2>/dev/null | wc -l) Phi+ NPZ, $(ls data/exact_rt/L4_hx0.5_J1_none/eta0.5_r*.npz 2>/dev/null | wc -l) control NPZ; perreal rows: $(wc -l < data/exact_rt/perreal/L4_Phi+.csv)"
echo "[$(date -u +%FT%TZ)] (3) 6x6 refinement eta {0.5, 1.5, 3}, r 0..49, P = $P -> data/peps/logs/pilot_refine.log"
LS=6 ETAS="0.5 1.5 3" P="$P" scripts/pilot_D.sh >> data/peps/logs/pilot_refine.log 2>&1
wait
echo "[$(date -u +%FT%TZ)] followup ALL DONE"

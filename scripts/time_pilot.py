#!/usr/bin/env python
"""Timing and memory of the PEPS + BP/loop pipeline on lattices without an exact reference (6x6, 8x8), for the pilot cost estimate.

Evolves the step-C initial state (eta given, realisation r) to t_max with the production settings and, at a few output times,
measures: gate time per Trotter step, BP time and iterations, loop-series RDM time (gloops) for the pair and the plaquette,
loop-weight time and loop count (loop_max), and the process RSS. Writes a CSV.

  python scripts/time_pilot.py --L 6 --D 8 --eta 4 --tmax 1.5 --out data/peps/timing_pilot.csv
"""
from __future__ import annotations

import argparse
import csv
import resource
import socket
import time
from pathlib import Path

import numpy as np

from tnent import Lattice, landscape, eta_field
from tnent import peps


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # Linux: kB -> GB


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=6); ap.add_argument("--D", type=int, default=8); ap.add_argument("--eta", type=float, default=4.0)
    ap.add_argument("--r", type=int, default=0); ap.add_argument("--tmax", type=float, default=1.5); ap.add_argument("--dt", type=float, default=0.025)
    ap.add_argument("--measure-at", type=float, nargs="+", default=[0.5, 1.0, 1.5]); ap.add_argument("--gloops", type=int, default=8)
    ap.add_argument("--loop-max", type=int, default=8); ap.add_argument("--no-loop-weights", action="store_true")
    ap.add_argument("--out", default="data/peps/timing_pilot.csv")
    args = ap.parse_args()
    lat = Lattice(args.L); eta = eta_field(landscape(lat, 20261106, args.r), args.eta); regs = lat.regions(); a, b = lat.pair()
    times = sorted(set([0.0] + list(args.measure_at)))
    rows = []
    gates_prev = [0, 0.0]

    def cb(k, t, ev):
        n_steps = ev.nsteps - gates_prev[0]; wall_gates = ev.stats.wall_gates - gates_prev[1]
        gates_prev[0], gates_prev[1] = ev.nsteps, ev.stats.wall_gates
        psi = ev.state()
        t0 = time.perf_counter(); bp, info = peps.run_bp(psi); t_bp = time.perf_counter() - t0
        t0 = time.perf_counter(); peps.rdm_bp(bp, lat, regs["pair"]); t_bprdm = time.perf_counter() - t0
        t0 = time.perf_counter(); peps.rdm_bp(bp, lat, regs["pair"], gloops=args.gloops, method="loop"); t_loop_pair = time.perf_counter() - t0
        t0 = time.perf_counter(); peps.rdm_bp(bp, lat, regs["pair"], gloops=args.gloops, method="loop"); t_loop_pair2 = time.perf_counter() - t0  # cached path
        t0 = time.perf_counter(); peps.rdm_bp(bp, lat, regs["plaq"], gloops=args.gloops, method="loop"); t_loop_plaq = time.perf_counter() - t0
        t0 = time.perf_counter(); peps.rdm_bp(bp, lat, regs["line4"], gloops=args.gloops, method="loop"); t_loop_line4 = time.perf_counter() - t0
        n_lw, t_lw = 0, np.nan
        if not args.no_loop_weights and t > 0:
            t0 = time.perf_counter(); lw = peps.loop_weights(bp, args.loop_max); t_lw = time.perf_counter() - t0; n_lw = len(lw)
        row = {"host": socket.gethostname(), "L": args.L, "D": args.D, "eta": args.eta, "r": args.r, "dt": args.dt, "gloops": args.gloops, "t": t,
               "max_bond": psi.max_bond(), "steps": n_steps, "gate_s_per_step": wall_gates / max(n_steps, 1), "bp_s": t_bp, "bp_iter": info.iterations,
               "bp_rdm_pair_s": t_bprdm, "loop_pair_first_s": t_loop_pair, "loop_pair_s": t_loop_pair2, "loop_plaq_s": t_loop_plaq, "loop_line4_s": t_loop_line4,
               "loop_weights_s": t_lw, "n_loops": n_lw, "trunc_max_step": max([h[1] for h in ev.stats.history[-max(n_steps, 1):]], default=0.0), "rss_gb": rss_gb()}
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    peps.evolve_peps(lat, 1.0, 0.5, eta, "Phi+", times, args.D, args.dt, cb)
    out = Path(args.out); new = not out.exists()
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); (w.writeheader() if new else None); w.writerows(rows)


if __name__ == "__main__":
    main()

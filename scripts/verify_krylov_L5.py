#!/usr/bin/env python
"""Verification artifact: 5x5 Lanczos with vs without reorthogonalisation (GPU), a few steps at
eta = 16 and 0, plus the a posteriori error estimates. Writes a text file for the report.

  python scripts/verify_krylov_L5.py --out data/exact/verify_krylov_L5.txt
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from tnent import Lattice, landscape, eta_field
from tnent import exact


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--backend", default="cupy")
    args = ap.parse_args()
    xp = exact.get_xp(args.backend)
    lat = Lattice(5)
    N = lat.N
    lines = [f"5x5 Lanczos verification ({args.backend}), {args.steps} output steps of 0.05, h_x = 0.5, Phi+, master_seed 20261106 r = 0"]
    for eta_s in (16.0, 0.0):
        eta = eta_field(landscape(lat, 20261106, 0), eta_s)
        d = exact.diagonal(lat, 1.0, eta, xp)
        res = {}
        for reorth in (True, False):
            st = exact.KrylovStats()
            psi = exact.initial_state(lat, "Phi+", xp)
            t0 = time.perf_counter()
            for _ in range(args.steps):
                psi = exact.krylov_step(lambda v: exact.apply_H(v, d, 0.5, N, xp), psi, 0.05, xp, 40, 1e-10, st, reorth)
            if xp is not np:
                xp.cuda.Device().synchronize()
            res[reorth] = (psi, st, time.perf_counter() - t0)
        diff = float(exact.to_numpy(xp.linalg.norm(res[True][0] - res[False][0])))
        n1 = float(exact.to_numpy(xp.linalg.norm(res[False][0])))
        lines.append(f"eta = {eta_s:g}: ||psi_reorth - psi_plain||_2 = {diff:.3e}, |norm - 1| (plain) = {abs(n1-1):.1e}, Krylov dims {res[False][1].dims}, "
                     f"max a-posteriori error estimate (plain) = {res[False][1].max_err:.1e}, halvings = {res[False][1].halvings}, "
                     f"time reorth/plain = {res[True][2]:.1f}/{res[False][2]:.1f} s")
    open(args.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

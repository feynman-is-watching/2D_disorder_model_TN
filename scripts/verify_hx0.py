#!/usr/bin/env python
"""Verify the h_x = 0 closed forms on the production runs (same pipeline, same files).

Bell pair (Phi+), interior adjacent pair: C_ab = |cos 2Jt|^6, tau_a = 1, C_aj = 0 (j != b),
CKW residual = 1 - cos^12(2Jt), independent of eta and L. Control (|+>^N): C_ab = 0 and
tau_a = 1 - cos^(2 d_a)(2Jt) with d_a the degree of a.

  python scripts/verify_hx0.py data/exact --out data/exact/verify_hx0.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

from tnent import Lattice
from tnent.measures import concurrence


def control_pair_rdm(theta, n_ext_a, n_ext_b):
    """Exact two-site RDM of two adjacent |+> spins coupled by exp(-i theta Z_a Z_b), each with
    n_ext external |+> neighbours coupled by the same ZZ phase and traced out (h_x = 0)."""
    z = np.array([1, -1])
    rho = np.zeros((4, 4), dtype=complex)
    c = np.cos(2 * theta)
    for i, (za, zb) in enumerate([(p, q) for p in z for q in z]):
        for j, (za2, zb2) in enumerate([(p, q) for p in z for q in z]):
            val = 0.25 * np.exp(-1j * theta * (za * zb - za2 * zb2))
            val *= c ** (n_ext_a * (za != za2)) * c ** (n_ext_b * (zb != zb2))
            rho[i, j] = val
    return rho


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datadir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(str(Path(args.datadir) / "L*_hx0_J1_*" / "eta*_r*.npz"))):
        d = np.load(f, allow_pickle=False)
        m = json.loads(str(d["meta"]))
        lat = Lattice(m["L"])
        a, b = lat.pair()
        t = d["times"]
        c2 = np.cos(2 * m["J"] * t)
        row = {"L": m["L"], "bell": m["bell"], "eta": m["eta"], "r": m["r"], "file": Path(f).name,
               "norm_dev": float(np.abs(d["norm"] - 1).max())}
        Ca = d["C_a"].copy()
        Ca[:, [a, b]] = np.nan
        row["max_Caj_other"] = float(np.nanmax(Ca))
        if m["bell"] == "Phi+":
            row["dev_C_ab"] = float(np.abs(d["C_ab"] - np.abs(c2) ** 6).max())
            row["dev_tau_a"] = float(np.abs(d["tau_a"] - 1).max())
            row["dev_residual"] = float(np.abs(d["residual_a"] - (1 - c2**12)).max())
            row["dev_fef_pi2"] = float(abs(d["fef_ab"][int(np.argmin(np.abs(t - np.pi / 2)))] - 1))
        else:
            na, nb = lat.degree(a) - 1, lat.degree(b) - 1
            law = np.array([concurrence(control_pair_rdm(m["J"] * tt, na, nb)) for tt in t])
            row["dev_C_ab"] = float(np.abs(d["C_ab"] - law).max())
            row["dev_tau_a"] = float(np.abs(d["tau_a"] - (1 - c2 ** (2 * lat.degree(a)))).max())
            row["dev_residual"] = float("nan")
            row["dev_fef_pi2"] = float("nan")
        rows.append(row)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"L{r['L']} {r['bell']:5s} eta={r['eta']:4g}: dev C_ab {r['dev_C_ab']:.1e}  dev tau_a {r['dev_tau_a']:.1e}  "
              f"dev residual {r['dev_residual']:.1e}  max C_aj(other) {r['max_Caj_other']:.1e}  dev fef(pi/2) {r['dev_fef_pi2']:.1e}  norm {r['norm_dev']:.0e}")
    print(f"wrote {args.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()

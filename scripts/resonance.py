#!/usr/bin/env python
"""Resonance scores per realisation, for go-condition (iii).

For site i with degree d_i and neighbours in the |+> background, m_i = sum_j z_j is binomially
distributed. Two per-site scores:
  p_hard(i) = sum_m w(m) [ |eta_i + J m| <= h_x ]            (fraction of resonant configurations)
  p_soft(i) = sum_m w(m) h_x^2 / (h_x^2 + (eta_i + J m)^2)   (Lorentzian / perturbative mixing weight)
Scores are reported for the pair sites a, b, their external neighbours, and all sites, and merged
with the revival quantities from each NPZ into one CSV.

  python scripts/resonance.py "data/exact/L4_hx0.5_J1_Phi+/*.npz" --out data/exact/resonance_L4_Phi+.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from math import comb

import numpy as np

from tnent import Lattice


def site_scores(eta_i, d, J, hx):
    hard = soft = 0.0
    for k in range(d + 1):
        m = 2 * k - d
        w = comb(d, k) / 2**d
        x = eta_i + J * m
        hard += w * (abs(x) <= hx)
        soft += w * hx**2 / (hx**2 + x**2)
    return hard, soft


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(args.pattern)):
        d = np.load(f, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        lat = Lattice(meta["L"])
        a, b = lat.pair()
        J, hx = meta["J"], meta["hx"]
        eta = d["eta_field"]
        hard = np.zeros(lat.N)
        soft = np.zeros(lat.N)
        for i in range(lat.N):
            hard[i], soft[i] = site_scores(eta[i], lat.degree(i), J, hx if hx > 0 else 1e-12)
        ext = sorted((set(lat.neighbors(a)) | set(lat.neighbors(b))) - {a, b})
        t = d["times"]
        k2, k4, kpi = (int(np.argmin(np.abs(t - x))) for x in (np.pi / 2, np.pi / 4, np.pi))
        Ca = d["C_a"].copy()
        Ca[:, [a, b]] = np.nan
        peaks = {}
        for n in range(1, 7):
            w = np.abs(t - n * np.pi / 2) <= 0.1 + 1e-9
            peaks[f"fef_peak{n}"] = float(np.nanmax(d["fef_ab"][w]))
            peaks[f"C_peak{n}"] = float(np.nanmax(d["C_ab"][w]))
            peaks[f"fef_grid{n}"] = float(d["fef_ab"][int(np.argmin(np.abs(t - n * np.pi / 2)))])
        rows.append({
            "L": meta["L"], "hx": hx, "bell": meta["bell"], "eta": meta["eta"], "r": meta["r"],
            "hard_a": hard[a], "hard_b": hard[b], "hard_ext_mean": hard[ext].mean(), "hard_all_mean": hard.mean(),
            "soft_a": soft[a], "soft_b": soft[b], "soft_ext_mean": soft[ext].mean(), "soft_all_mean": soft.mean(),
            "soft_pair_plus_ext_sum": soft[[a, b]].sum() + soft[ext].sum(),
            "fef_pi2": d["fef_ab"][k2], "fef_pi": d["fef_ab"][kpi], "C_pi2": d["C_ab"][k2], "C_pi": d["C_ab"][kpi],
            "residual_a_pi4": d["residual_a"][k4], "S_half_tmax": d["S_half"][-1],
            "fef_late_mean": float(np.mean(d["fef_ab"][t >= 5.0])),
            "max_Caj_other_real": float(np.nanmax(Ca)), "tau_a_min": float(np.min(d["tau_a"])),
            "residual_a_peak1": float(np.nanmin(d["residual_a"][np.abs(t - np.pi / 2) <= 0.1 + 1e-9])),
            "norm_dev_max": float(np.max(np.abs(d["norm"] - 1))), "krylov_max_err": meta["krylov"]["max_err"],
            "krylov_max_dim": meta["krylov"]["max_dim"], "reorth": meta.get("reorth"),
            **peaks, "file": f.split("/")[-1],
        })
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()

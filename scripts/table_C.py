#!/usr/bin/env python
"""Key numbers for the step-C report, from aggregate NPZ files and resonance CSVs.

  python scripts/table_C.py data/exact --out data/exact/table_C.csv
Writes one row per (L, bell, eta): n, C_ab and Bell fidelity at Jt = pi/2 and pi, CKW residual at
pi/4, half-cut entropy at t = 10, late-time Bell fidelity (t >= 5), paired differences against
eta = 0, and (if resonance_<set>.csv exists) the within-eta correlation of the revival deficit
with the resonance score of the pair and its external neighbours.
"""
from __future__ import annotations

import argparse
import csv
import glob
import re
from pathlib import Path

import numpy as np


def nearest(t, x):
    return int(np.argmin(np.abs(t - x)))


def peak(series, t, x, halfwidth=0.1):
    """Maximum of a series within +-halfwidth of time x (revival peaks fall between grid points)."""
    w = np.abs(t - x) <= halfwidth + 1e-9
    return float(np.nanmax(series[w]))


def _max_caj_other(d, eta, L):
    """Largest disorder-averaged pairwise concurrence of spin a with any site other than b, over t."""
    a, b = {4: (5, 6), 5: (12, 13)}[L]
    Ca = d[f"C_a_mean_eta{eta:g}"].copy()
    Ca[:, [a, b]] = np.nan
    return float(np.nanmax(Ca))


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datadir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(str(Path(args.datadir) / "agg_L*_hx*_J1_*.npz"))):
        m = re.search(r"agg_L(\d)_hx([0-9.]+)_J1_(.+)\.npz$", f)
        L, hx, bell = int(m.group(1)), float(m.group(2)), m.group(3)
        d = np.load(f, allow_pickle=False)
        t = d["times"]
        k2, kpi, k4 = nearest(t, np.pi / 2), nearest(t, np.pi), nearest(t, np.pi / 4)
        res_file = Path(args.datadir) / f"resonance_L{L}_hx{hx:g}_{bell}.csv"
        res = []
        if res_file.exists():
            with res_file.open() as fh:
                res = list(csv.DictReader(fh))
        for eta in d["etas"]:
            g = lambda k, i: float(d[f"{k}_mean_eta{eta:g}"][i])
            s = lambda k, i: float(d[f"{k}_se_eta{eta:g}"][i])
            row = {
                "L": L, "hx": hx, "bell": bell, "eta": float(eta), "n": int(d[f"nreal_eta{eta:g}"]),
                "C_ab_pi2": peak(d[f"C_ab_mean_eta{eta:g}"], t, np.pi / 2), "C_ab_pi2_se": s("C_ab", k2),
                "fef_pi2": peak(d[f"fef_ab_mean_eta{eta:g}"], t, np.pi / 2), "fef_pi2_se": s("fef_ab", k2),
                "fef_pi": peak(d[f"fef_ab_mean_eta{eta:g}"], t, np.pi), "fef_pi_se": s("fef_ab", kpi),
                "residual_a_pi4": g("residual_a", k4), "residual_a_pi4_se": s("residual_a", k4),
                "S_half_t10": g("S_half", len(t) - 1), "S_half_t10_se": s("S_half", len(t) - 1),
                "fef_late": float(np.mean(d[f"fef_ab_mean_eta{eta:g}"][t >= 5.0])),
                "max_Caj_other": _max_caj_other(d, eta, L),
                "gmn_plaq_max_t_gt_1": float(np.nanmax(d[f"gmn_plaq_mean_eta{eta:g}"][t > 1.0])) if f"gmn_plaq_mean_eta{eta:g}" in d else np.nan,
                "gmn_tri_max_t_gt_1": float(np.nanmax(d[f"gmn_tri_mean_eta{eta:g}"][t > 1.0])) if f"gmn_tri_mean_eta{eta:g}" in d else np.nan,
                "gmn_plaq_t025": float(d[f"gmn_plaq_mean_eta{eta:g}"][nearest(t, 0.25)]) if f"gmn_plaq_mean_eta{eta:g}" in d else np.nan,
                "qfi_plaq_max_t_gt_1": float(np.nanmax(d[f"qfi_max_plaq_mean_eta{eta:g}"][t > 1.0])) if f"qfi_max_plaq_mean_eta{eta:g}" in d else np.nan,
            }
            for key, tag in (("fef_ab", "fef_pi2"), ("C_ab", "C_pi2")):
                dk = f"d{key}_mean_eta{eta:g}_vs0"
                row[f"d{tag}_vs0"] = float(d[dk][k2]) if dk in d else np.nan
                row[f"d{tag}_vs0_se"] = float(d[f"d{key}_se_eta{eta:g}_vs0"][k2]) if dk in d else np.nan
            sub = [r for r in res if float(r["eta"]) == float(eta)]
            if sub:
                deficit = [1 - float(r["fef_pi2"]) for r in sub]
                row["corr_deficit_soft_pair_ext"] = corr(deficit, [float(r["soft_pair_plus_ext_sum"]) for r in sub])
                row["corr_deficit_soft_ab"] = corr(deficit, [float(r["soft_a"]) + float(r["soft_b"]) for r in sub])
                row["deficit_times_eta"] = float(np.mean(deficit)) * float(eta)
            rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("L", "hx", "bell", "eta", "n"), k))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"wrote {args.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()

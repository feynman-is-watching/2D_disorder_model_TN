#!/usr/bin/env python
"""Paired comparison of L = 4 and L = 5 (go condition ii), from the resonance CSVs
(per-realisation revival quantities) and the aggregates.

  python scripts/compare_L.py data/exact --out data/exact/compare_L4_L5.csv
Realisation r of both lattices shares the disorder landscape on the common 4x4 block.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def cross(x, y, level):
    x, y = np.asarray(x, float), np.asarray(y, float)
    for i in range(len(x) - 1):
        if (y[i] - level) * (y[i + 1] - level) <= 0 and y[i] != y[i + 1]:
            return x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
    return np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datadir")
    ap.add_argument("--bell", default="Phi+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    D = Path(args.datadir)
    r4 = pd.read_csv(D / f"resonance_L4_hx0.5_{args.bell}.csv")
    r5 = pd.read_csv(D / f"resonance_L5_hx0.5_{args.bell}.csv")
    for df in (r4, r5):
        if "fef_peak1" in df.columns:  # per-realisation peaks (preferred) replace the nearest-grid values
            df["fef_pi2"] = df["fef_peak1"]; df["C_pi2"] = df["C_peak1"]
            if "residual_a_peak1" in df.columns:
                df["residual_a_pi4"] = df["residual_a_peak1"]
    m = r5.merge(r4, on=["eta", "r"], suffixes=("_5", "_4"))
    a4 = np.load(D / f"agg_L4_hx0.5_J1_{args.bell}.npz", allow_pickle=False)
    a5 = np.load(D / f"agg_L5_hx0.5_J1_{args.bell}.npz", allow_pickle=False)
    t = a5["times"]
    rows = []
    for e, g in m.groupby("eta"):
        n = len(g)
        d = g.fef_pi2_5 - g.fef_pi2_4
        dc = g.C_pi2_5 - g.C_pi2_4
        dr = g.residual_a_pi4_5 - g.residual_a_pi4_4
        row = {
            "eta": e, "n_paired": n,
            "fef_pi2_L4": g.fef_pi2_4.mean(), "fef_pi2_L5": g.fef_pi2_5.mean(),
            "dfef_pi2_L5_L4": d.mean(), "dfef_pi2_se": d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
            "C_pi2_L4": g.C_pi2_4.mean(), "C_pi2_L5": g.C_pi2_5.mean(),
            "dC_pi2_L5_L4": dc.mean(), "dC_pi2_se": dc.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
            "dresidual_pi4_L5_L4": dr.mean(), "dresidual_pi4_se": dr.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
            "corr_fef_L4_L5": g.fef_pi2_5.corr(g.fef_pi2_4) if (g.fef_pi2_4.std() > 1e-9 and g.fef_pi2_5.std() > 1e-9) else np.nan,
            "frac_gt05_L4": (g.fef_pi2_4 > 0.5).mean(), "frac_gt05_L5": (g.fef_pi2_5 > 0.5).mean(),
            "deficit_x_eta_L4": (1 - g.fef_pi2_4.mean()) * e, "deficit_x_eta_L5": (1 - g.fef_pi2_5.mean()) * e,
            "corr_deficit_soft_L5": (1 - g.fef_pi2_5).corr(g.soft_pair_plus_ext_sum_5) if e > 0 else np.nan,
            "S_half_t10_L4": float(a4[f"S_half_mean_eta{e:g}"][-1]), "S_half_t10_L5": float(a5[f"S_half_mean_eta{e:g}"][-1]),
        }
        for L, a in ((4, a4), (5, a5)):
            for nrev in range(1, 7):
                row[f"rev{nrev}_L{L}"] = float(np.nanmax(a[f"fef_ab_mean_eta{e:g}"][np.abs(t - nrev * np.pi / 2) <= 0.1]))
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("eta")
    etas = df.eta.values
    summary = {
        "eta_c_meanfef_L4": cross(etas, df.fef_pi2_L4, 0.5), "eta_c_meanfef_L5": cross(etas, df.fef_pi2_L5, 0.5),
        "eta_c_frac_L4": cross(etas, df.frac_gt05_L4, 0.5), "eta_c_frac_L5": cross(etas, df.frac_gt05_L5, 0.5),
        "eta_c_C_L4": cross(etas, df.C_pi2_L4, 0.5), "eta_c_C_L5": cross(etas, df.C_pi2_L5, 0.5),
    }
    for k, v in summary.items():
        df[k] = v
    df.to_csv(args.out, index=False)
    print(df[["eta", "n_paired", "fef_pi2_L4", "fef_pi2_L5", "dfef_pi2_L5_L4", "dfef_pi2_se", "corr_fef_L4_L5", "frac_gt05_L4", "frac_gt05_L5", "deficit_x_eta_L4", "deficit_x_eta_L5"]].round(3).to_string(index=False))
    print({k: round(v, 2) for k, v in summary.items()})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""W = 0 regression of the bond-disorder code path: a run of the present code with default (uniform) couplings must reproduce the
stored step-C exact file and step-D PEPS file of the same (L, eta, r) -- different machine (the stored files are from karax), so
"reproduce" means to rounding level, not bit for bit.

Every array with one row per output time is compared at all output times. Not compared: wall-clock arrays (step_time, *_wall),
GMN entries that only the stored file has (post-processed), and the sign of the optimal QFI directions qfi_dir_* (a direction n
and -n give the same generator; compared modulo a global sign per time).

  python scripts/check_bond_regression.py --new-exact data/peps_bond/regression/exact/L4_hx0.5_J1_Phi+/eta4_r0000.npz \\
      --ref-exact data/exact/L4_hx0.5_J1_Phi+/eta4_r0000.npz \\
      --new-peps data/peps_bond/regression/peps/L4_hx0.5_J1_Phi+_D4_dt0.025_g8/eta4_r0000.npz \\
      --ref-peps data/peps/L4_hx0.5_J1_Phi+_D4_dt0.025_g8/eta4_r0000.npz --out data/peps_bond/regression/regression_W0.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def compare(kind: str, new: str, ref: str) -> list[dict]:
    a, b = np.load(new, allow_pickle=False), np.load(ref, allow_pickle=False)
    ta, tb = np.asarray(a["times"], float), np.asarray(b["times"], float)
    assert ta.shape == tb.shape and np.abs(ta - tb).max() < 1e-12, "different output grids"
    rows = []
    for k in sorted(set(a.files) & set(b.files)):
        if k in ("times", "meta", "step_time") or k.endswith("_wall"):
            continue
        x, y = a[k], b[k]
        if x.dtype.kind not in "fc" or x.shape != y.shape:
            if x.dtype.kind in "fc":
                rows.append({"kind": kind, "array": k, "status": f"shape {x.shape} vs {y.shape}", "max_abs_diff": np.nan, "n_compared": 0, "n_only_one": 0})
            continue
        if x.ndim == 0 or x.shape[0] != len(ta):   # per-run constants (fields, couplings)
            rows.append({"kind": kind, "array": k, "status": "constant", "max_abs_diff": float(np.abs(x - y).max()) if x.size else 0.0, "n_compared": int(x.size), "n_only_one": 0})
            continue
        m = np.isfinite(x) & np.isfinite(y)
        only_one = int((np.isfinite(x) ^ np.isfinite(y)).sum())
        d = np.abs(x - y)
        status = "per time"
        if k.startswith("qfi_dir_"):      # direction defined up to a sign
            d = np.minimum(d, np.abs(x + y)); status = "per time, modulo sign"
        rows.append({"kind": kind, "array": k, "status": status, "max_abs_diff": float(d[m].max()) if m.any() else np.nan, "n_compared": int(m.sum()), "n_only_one": only_one})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("new-exact", "ref-exact", "new-peps", "ref-peps", "out"):
        ap.add_argument(f"--{k}", required=True)
    args = ap.parse_args()
    rows = compare("exact", args.new_exact, args.ref_exact) + compare("peps", args.new_peps, args.ref_peps)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    for kind, g in df.groupby("kind"):
        gg = g[g.max_abs_diff.notna()]
        w = gg.loc[gg.max_abs_diff.idxmax()]
        print(f"{kind}: {len(gg)} arrays compared, largest |difference| {w['max_abs_diff']:.2e} ({w['array']}); "
              f"entries defined in only one file: {int(g.n_only_one.sum())} ({' '.join(g[g.n_only_one > 0].array)}); shape mismatches: {int(g.status.str.startswith('shape').sum())}")
        print(gg.sort_values("max_abs_diff", ascending=False).head(6)[["array", "status", "max_abs_diff", "n_compared"]].to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Acceptance check for exact runs repeated on a different output grid (or with later code): every array of the new run that has one
row per output time is compared with the reference run of the same (lattice, Bell state, eta, realisation) at the output times the two
runs share. Same Hamiltonian and same disorder landscape must give the same numbers up to the integrator tolerance.

  python scripts/check_exact_rerun.py "data/exact_rt/L4_hx0.5_J1_*/eta16_r*.npz" --ref-root data/exact --new-root data/exact_rt \\
         --out data/exact_rt/check_L4_eta16.csv

Output: one row per run with the number of common times, the largest |difference| of the pair fidelity (fef_ab), of the pair
concurrence (C_ab) and over all compared arrays (and which array), whether the disorder fields are identical, and the integrator
settings of both runs. Entries that are defined (finite) in only one of the two runs are not a difference of the dynamics -- for
example GMN values, which scripts/compute_gmn.py fills in afterwards at every 5th output time -- and are counted separately
(n_defined_only_one, arrays_defined_only_one). The wall-clock array step_time is not compared. Exit status 1 if any run exceeds --limit, has no reference, or has no common times.
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd


SKIP = ("times", "meta", "step_time")   # step_time is the wall-clock time per output step, not an observable


def compare(new_path: Path, ref_path: Path) -> dict:
    a, b = np.load(new_path, allow_pickle=False), np.load(ref_path, allow_pickle=False)
    ta, tb = a["times"], b["times"]
    ia = np.array([int(np.argmin(np.abs(ta - t))) for t in tb])
    ok = np.abs(ta[ia] - tb) < 1e-9
    ia, ib = ia[ok], np.flatnonzero(ok)
    row = {"file": str(new_path), "ref": str(ref_path), "n_times_new": len(ta), "n_times_ref": len(tb), "n_common": int(ok.sum())}
    worst, worst_key, ncmp, n_one, one_keys = 0.0, "", 0, 0, []
    for k in a.files:
        if k in SKIP or k not in b.files:
            continue
        x, y = a[k], b[k]
        if x.dtype.kind not in "fc" or x.ndim == 0 or x.shape[0] != len(ta) or y.shape[0] != len(tb) or x.shape[1:] != y.shape[1:]:
            continue
        xs, ys = x[ia], y[ib]
        m = np.isfinite(xs) & np.isfinite(ys)
        k_one = int((np.isfinite(xs) != np.isfinite(ys)).sum())   # defined in only one run (e.g. post-processed GMN)
        if k_one:
            n_one += k_one; one_keys.append(k)
        d = float(np.abs(xs[m] - ys[m]).max()) if m.any() else 0.0
        ncmp += 1
        row[f"maxdiff_{k}"] = d
        if d > worst:
            worst, worst_key = d, k
    row.update({"n_arrays": ncmp, "maxdiff_all": worst, "worst_array": worst_key, "n_defined_only_one": n_one,
                "arrays_defined_only_one": " ".join(one_keys)})
    for k in ("eta_field", "u_field"):
        if k in a.files and k in b.files:
            row[f"same_{k}"] = bool(np.array_equal(a[k], b[k]))
    for tag, d in (("new", a), ("ref", b)):
        meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
        for k in ("m_max", "tol", "reorth", "git", "finished_utc"):
            row[f"{k}_{tag}"] = meta.get(k)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern", help="glob of the new NPZ files")
    ap.add_argument("--new-root", required=True)
    ap.add_argument("--ref-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=float, default=1e-6, help="largest tolerated |difference| of any compared array")
    args = ap.parse_args()
    files = sorted(glob.glob(args.pattern))
    if not files:
        raise SystemExit("no files")
    rows, missing = [], []
    for f in files:
        ref = Path(args.ref_root) / Path(f).relative_to(args.new_root)
        if not ref.exists():
            missing.append(f); continue
        rows.append(compare(Path(f), ref))
    df = pd.DataFrame(rows)
    keep = ["file", "ref", "n_times_new", "n_times_ref", "n_common", "n_arrays", "maxdiff_fef_ab", "maxdiff_C_ab", "maxdiff_all", "worst_array",
            "n_defined_only_one", "arrays_defined_only_one"]
    keep += [c for c in df.columns if c.startswith("same_")] + [c for c in df.columns if c.endswith(("_new", "_ref")) and not c.startswith("n_times")]
    df[[c for c in keep if c in df.columns]].to_csv(args.out, index=False)
    bad = df[(df.maxdiff_all > args.limit) | (df.n_common == 0)]
    print(f"{len(df)} runs compared, {len(missing)} without reference; common times {df.n_common.min()}-{df.n_common.max()}; arrays per run {df.n_arrays.min()}-{df.n_arrays.max()}")
    print(f"max |diff| fef_ab {df.maxdiff_fef_ab.max():.3e}, C_ab {df.get('maxdiff_C_ab', pd.Series([np.nan])).max():.3e}, any array {df.maxdiff_all.max():.3e} ({df.loc[df.maxdiff_all.idxmax(), 'worst_array']})")
    for c in [c for c in df.columns if c.startswith("same_")]:
        print(f"{c}: {int(df[c].sum())}/{len(df)}")
    one = sorted(set(" ".join(df.arrays_defined_only_one).split()))
    print(f"entries defined in only one run: {int(df.n_defined_only_one.sum())} in arrays {one if one else '[]'} (not compared)")
    print(f"runs above the limit {args.limit:g}: {len(bad)}; wrote {args.out}")
    sys.exit(1 if (len(bad) or missing) else 0)


if __name__ == "__main__":
    main()

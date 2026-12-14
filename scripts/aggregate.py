#!/usr/bin/env python
"""Aggregate per-realisation NPZ files into disorder averages.

For every (L, hx, J, bell, eta) directory group: mean, standard error and realisation count of
the time series, plus paired differences between eta values that share realisation indices
(common random numbers: SE of the difference from the per-realisation differences).

  python scripts/aggregate.py data/exact/L4_hx0.5_J1_Phi+ --out data/exact/agg_L4_hx0.5_J1_Phi+.npz
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

SERIES = ["C_ab", "neg_ab", "fef_ab", "purity_ab", "tau_a", "tau_b", "sumC2_a", "sumC2_b", "residual_a", "residual_b",
          "S_half", "norm", "schmidt"]
SERIES_PREFIX = ["qfi_max_", "depth_", "gmn_", "purity_"]


def load_group(directory: str):
    files = sorted(glob.glob(str(Path(directory) / "eta*_r*.npz")))
    data = defaultdict(dict)  # eta -> r -> dict of arrays
    meta0 = None
    for f in files:
        m = re.search(r"eta([0-9.]+)_r(\d+)\.npz$", f)
        eta, r = float(m.group(1)), int(m.group(2))
        try:
            d = np.load(f, allow_pickle=False)
            meta = json.loads(str(d["meta"]))
        except Exception as exc:  # noqa: BLE001  (file may be mid-rewrite by the GMN post-processor)
            print(f"WARNING: skipping unreadable {f}: {exc}")
            continue
        if meta0 is None:
            meta0 = meta
        keep = {k: d[k] for k in d.files if k in SERIES or any(k.startswith(p) for p in SERIES_PREFIX)}
        keep["times"] = d["times"]
        keep["C_a"] = d["C_a"]
        keep["Z"] = d["Z"]
        data[eta][r] = keep
    return data, meta0


def mean_se(arrs):
    A = np.array(arrs, dtype=float)
    n = np.sum(np.isfinite(A), axis=0)
    mean = np.nanmean(A, axis=0)
    sd = np.nanstd(A, axis=0, ddof=1) if A.shape[0] > 1 else np.full(mean.shape, np.nan)
    se = sd / np.sqrt(np.maximum(n, 1))
    return mean, se, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-eta", type=float, default=None, help="eta for paired differences (default: smallest)")
    args = ap.parse_args()
    data, meta = load_group(args.directory)
    etas = sorted(data)
    ref = args.ref_eta if args.ref_eta is not None else etas[0]
    out = {"etas": np.array(etas), "meta0": json.dumps(meta)}
    keys = None
    for eta in etas:
        runs = data[eta]
        rs = sorted(runs)
        out[f"nreal_eta{eta:g}"] = len(rs)
        out[f"r_eta{eta:g}"] = np.array(rs)
        if keys is None:
            keys = [k for k in runs[rs[0]] if k not in ("times", "C_a", "Z")]
            out["times"] = runs[rs[0]]["times"]
        for k in keys:
            mean, se, n = mean_se([runs[r][k] for r in rs])
            out[f"{k}_mean_eta{eta:g}"] = mean
            out[f"{k}_se_eta{eta:g}"] = se
            out[f"{k}_n_eta{eta:g}"] = n
        # spatial profile of pairwise concurrence from a and local <Z>
        out[f"C_a_mean_eta{eta:g}"] = np.nanmean([runs[r]["C_a"] for r in rs], axis=0)
        out[f"Z_mean_eta{eta:g}"] = np.mean([runs[r]["Z"] for r in rs], axis=0)
        # paired differences against the reference eta (same realisation indices only)
        if eta != ref and ref in data:
            common = sorted(set(rs) & set(data[ref]))
            if common:
                for k in ("C_ab", "fef_ab", "residual_a", "S_half", "qfi_max_plaq", "gmn_plaq"):
                    if k in runs[common[0]]:
                        diffs = [runs[r][k] - data[ref][r][k] for r in common]
                        mean, se, n = mean_se(diffs)
                        out[f"d{k}_mean_eta{eta:g}_vs{ref:g}"] = mean
                        out[f"d{k}_se_eta{eta:g}_vs{ref:g}"] = se
                out[f"npaired_eta{eta:g}_vs{ref:g}"] = len(common)
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out}: etas {etas}, realisations {[len(data[e]) for e in etas]}, keys {len(keys)}")


if __name__ == "__main__":
    main()

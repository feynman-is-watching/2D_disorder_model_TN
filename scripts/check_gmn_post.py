#!/usr/bin/env python
"""Check a GMN post-processing run (scripts/compute_gmn.py rewrites the NPZ files in place).

  python scripts/check_gmn_post.py <targets.txt> <orig_root> [--every 5]

<targets.txt> lists the post-processed files (paths relative to the repository root, one per line); <orig_root> holds
copies of the same files made before the post-processing, under the same relative paths. For every file:
  - every array other than gmn_* and meta is identical to the copy (dtype, shape, values; NaN equal to NaN),
  - meta differs only by the gmn_post entry, and that entry reports no SDP failure,
  - gmn_<region> is finite exactly at every k-th output time (k = --every) and is never negative beyond rounding.
Exit status 1 if anything is off.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets")
    ap.add_argument("orig_root")
    ap.add_argument("--every", type=int, default=5)
    args = ap.parse_args()
    tg = [l.strip() for l in open(args.targets) if l.strip()]
    bad, fails, secs, n_orig_finite, gmin = [], 0, [], 0, 0.0
    for p in tg:
        a = np.load(f"{args.orig_root}/{p}", allow_pickle=False)  # before
        b = np.load(p, allow_pickle=False)                        # after
        if set(a.files) != set(b.files):
            bad.append((p, "keys", sorted(set(a.files) ^ set(b.files))))
        for k in a.files:
            if k == "meta" or k.startswith("gmn_") or k not in b.files:
                continue
            x, y = a[k], b[k]
            same = x.dtype == y.dtype and x.shape == y.shape and (
                np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y))
            if not same:
                bad.append((p, k))
        ma, mb = json.loads(str(a["meta"])), json.loads(str(b["meta"]))
        post = mb.pop("gmn_post", None)
        ma.pop("gmn_post", None)
        if ma != mb:
            bad.append((p, "meta"))
        if not post:
            bad.append((p, "no gmn_post"))
        else:
            fails += post[-1]["failures"]
            secs.append(post[-1]["seconds"])
        for reg in mb["regions"]:
            g = b[f"gmn_{reg}"]
            fin = np.flatnonzero(np.isfinite(g))
            if f"gmn_{reg}" in a.files:
                n_orig_finite += int(np.isfinite(a[f"gmn_{reg}"]).sum())
            if not np.array_equal(fin, np.arange(0, len(g), args.every)):
                bad.append((p, f"gmn_{reg} finite at {len(fin)} times"))
            if len(fin):
                gmin = min(gmin, float(np.nanmin(g)))
    if gmin < -1e-6:
        bad.append(("all", f"negative GMN {gmin:.3e}"))
    print(f"files {len(tg)}; problems {len(bad)}; SDP failures {fails}; finite GMN values before the run {n_orig_finite}; smallest GMN {gmin:.3e}")
    if secs:
        print(f"seconds per file: min {min(secs):.0f}, median {np.median(secs):.0f}, max {max(secs):.0f}, sum {sum(secs) / 3600:.2f} h")
    for x in bad[:20]:
        print("  ", x)
    sys.exit(1 if bad or fails or not tg else 0)


if __name__ == "__main__":
    main()

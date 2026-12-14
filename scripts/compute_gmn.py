#!/usr/bin/env python
"""Post-process saved region RDMs: compute the genuine multipartite negativity (GMN) for every
k-th output time and write it back into the NPZ files (keys gmn_<region>).

  python scripts/compute_gmn.py "data/exact/L4_hx0.5_J1_Phi+/*.npz" --every 5 --workers 30
"""
from __future__ import annotations

import os

# keep every worker single-threaded (OpenBLAS, OpenMP and the Rust/Rayon pool used by CLARABEL)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def process(path: str, every: int, solver: str, force: bool, prescreen: float | None = 1e-6) -> str:
    import warnings

    warnings.filterwarnings("ignore")
    from tnent import measures

    d = dict(np.load(path, allow_pickle=False))
    meta = json.loads(str(d["meta"]))
    regions = meta["regions"]
    T = len(d["times"])
    changed = False
    t0 = time.perf_counter()
    nfail = 0
    for name, sites in regions.items():
        key = f"gmn_{name}"
        g = d.get(key, np.full(T, np.nan))
        for k in range(0, T, every):
            if not force and np.isfinite(g[k]):
                continue
            try:
                g[k] = measures.gmn(d[f"rho_{name}"][k], len(sites), solver=solver, prescreen=prescreen)
            except Exception:  # noqa: BLE001
                nfail += 1
            changed = True
        d[key] = g
    if changed:
        meta.setdefault("gmn_post", []).append({"every": every, "solver": solver, "prescreen": prescreen, "seconds": time.perf_counter() - t0,
                                                "failures": nfail, "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        d["meta"] = json.dumps(meta)
        np.savez_compressed(path, **d)
    return f"{path}: {'updated' if changed else 'skipped'} ({time.perf_counter() - t0:.1f}s, failures {nfail})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern", help="glob pattern of NPZ files (quote it)")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--solver", default="auto")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-prescreen", action="store_true", help="always solve the SDP (default: skip when min bipartite negativity <= 1e-6)")
    args = ap.parse_args()
    files = sorted(glob.glob(args.pattern))
    print(f"{len(files)} files", flush=True)
    pre = None if args.no_prescreen else 1e-6
    n = len(files)
    if args.workers == 1:
        for f in files:
            print(process(f, args.every, args.solver, args.force, pre), flush=True)
    else:
        with ProcessPoolExecutor(args.workers) as ex:
            for msg in ex.map(process, files, [args.every] * n, [args.solver] * n, [args.force] * n, [pre] * n):
                print(msg, flush=True)


if __name__ == "__main__":
    main()

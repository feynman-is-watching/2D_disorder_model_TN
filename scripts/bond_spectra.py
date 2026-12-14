#!/usr/bin/env python
"""Bond-filling spectra for PEPS runs made before scripts/run_peps.py recorded them (2026-11-10).

The simple-update evolution is deterministic, so re-running only the gates (no BP, loop-series or dense
contraction) reproduces the PEPS of a stored run. For every stored NPZ this writes the normalised squared
simple-update singular values of every bond at every output time (``bond_spec``, shape (T, n_bonds, D), bonds in
the order of Lattice.bonds()) to <out>/<run dir>/<file>.npz, together with the recomputed truncation indicator;
its largest deviation from the stored ``trunc_sum`` is printed and saved as a reproduction check.

  python scripts/bond_spectra.py "data/peps/L4_hx0.5_J1_Phi+_D[48]_dt0.025_g8/eta*_r*.npz" --out data/peps/bondspec --workers 4
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tnent import Lattice  # noqa: E402
from tnent import peps  # noqa: E402


def one(job):
    path, out_root, overwrite = job
    path = Path(path)
    out = Path(out_root) / path.parent.name / path.name
    if out.exists() and not overwrite:
        return f"skip {path.parent.name}/{path.name}"
    z = np.load(path)
    m = json.loads(str(z["meta"]))
    lat = Lattice(m["L"])
    times = np.asarray(z["times"], float)
    T, D = len(times), int(m["D"])
    J = np.asarray(z["J_bond"], float) if m.get("bond_W", 0.0) != 0.0 else float(m["J"])
    bell = None if m["bell"] == "none" else m["bell"]
    res = {"times": times, "bond_spec": np.zeros((T, len(lat.bonds()), D)), "trunc_sum": np.zeros(T), "max_bond": np.zeros(T, dtype=int),
           "bonds": np.array(lat.bonds(), dtype=int)}
    prev = [0]

    def callback(k, t, ev):
        hist = ev.stats.history[prev[0]:]
        prev[0] = len(ev.stats.history)
        res["trunc_sum"][k] = sum(max(h[1], 0.0) for h in hist)
        res["max_bond"][k] = ev.psi.max_bond()
        res["bond_spec"][k] = ev.bond_spectra()

    t0 = time.perf_counter()
    peps.evolve_peps(lat, J, float(m["hx"]), np.asarray(z["eta_field"], float), bell, times, D, float(m["dt"]), callback,
                     cutoff=float(m.get("cutoff", 1e-10)), bond_order=m.get("bond_order", "alternate"))
    wall = time.perf_counter() - t0
    stored = np.nan_to_num(np.asarray(z["trunc_sum"], float))
    dev = float(np.max(np.abs(res["trunc_sum"] - stored)))
    rel = dev / max(float(stored.max()), 1e-300)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, meta=json.dumps({"source": str(path), "L": m["L"], "D": D, "dt": m["dt"], "eta": m["eta"], "r": m["r"], "bond_W": m.get("bond_W", 0.0),
                                              "trunc_sum_max_abs_dev": dev, "trunc_sum_rel_dev": rel, "wall_seconds": wall}), **res)
    return f"done {path.parent.name}/{path.name}: wall {wall:.0f}s, trunc_sum dev {dev:.1e} (relative to max {rel:.1e})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    jobs = [(f, args.out, args.overwrite) for f in sorted(glob.glob(args.pattern))]
    print(f"{len(jobs)} runs", flush=True)
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for msg in pool.imap_unordered(one, jobs):
                print(msg, flush=True)
    else:
        for job in jobs:
            print(one(job), flush=True)


if __name__ == "__main__":
    main()

"""Model values for the loss decomposition (report/D_frozen_plan.md): frozen neighbours (model 1) and the eight-spin cluster (model 2).

    python scripts/run_frozen.py --L 4 --etas 1 2 4 8 16 --r0 10 --r1 99

The models need only the disorder landscape (common random numbers), not the exact runs: h_i = eta * u_i.
For L >= 6 the six outer neighbours of the pair are interior sites and the model values do not depend on L.
Output: data/exact_frozen/L{L}/eta{eta}_r{r:04d}.npz (+ .json).  Existing files are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from tnent import cluster
from tnent.disorder import landscape
from tnent.lattice import Lattice

ROOT = Path(__file__).resolve().parents[1]
HX, J = 0.5, 1.0
MASTER_SEED = 20261106


def time_grid() -> np.ndarray:
    """The 56 output times of the pulse runs: 0.2, 0.4, ..., 10.0 and n pi / 2 (n = 1..6)."""
    return np.array(sorted([round(0.2 * k, 10) for k in range(1, 51)] + [n * np.pi / 2 for n in range(1, 7)]))


def run(L: int, eta: float, r: int) -> tuple[dict, dict]:
    lat = Lattice(L)
    a, b = lat.pair()
    u = landscape(lat, MASTER_SEED, r)
    h = eta * u
    times = time_grid()
    t0 = time.time()
    m1, i1 = cluster.cluster_model(lat, J, HX, h, times, driven=(a, b))
    t1 = time.time()
    m2, i2 = cluster.cluster_model(lat, J, HX, h, times)
    t2 = time.time()
    out = {"times": times, "h_field": h, "u_field": u, "sites": np.array(i2["sites"]), "outside": np.array(i2["outside"])}
    for k in cluster.SEQUENCES:
        out[f"M1_{k}"] = m1[k]
        out[f"M2_{k}"] = m2[k]
    meta = {"L": L, "eta": eta, "r": r, "hx": HX, "J": J, "master_seed": MASTER_SEED, "n_times": len(times), "n_configs_M1": i1["n_configs"], "n_configs_M2": i2["n_configs"],
            "seconds_M1": t1 - t0, "seconds_M2": t2 - t1,
            "md5_cluster": hashlib.md5((ROOT / "src" / "tnent" / "cluster.py").read_bytes()).hexdigest(),
            "md5_run": hashlib.md5(Path(__file__).read_bytes()).hexdigest()}
    return out, meta


def fname(eta: float, r: int) -> str:
    return f"eta{eta:g}_r{r:04d}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--etas", type=float, nargs="+", required=True)
    ap.add_argument("--r0", type=int, required=True)
    ap.add_argument("--r1", type=int, required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "exact_frozen"))
    a = ap.parse_args()
    d = Path(a.out) / f"L{a.L}"
    os.makedirs(d, exist_ok=True)
    n = 0
    for eta in a.etas:
        for r in range(a.r0, a.r1 + 1):
            f = d / (fname(eta, r) + ".npz")
            if f.exists():
                continue
            res, meta = run(a.L, eta, r)
            np.savez_compressed(f, **res)
            (d / (fname(eta, r) + ".json")).write_text(json.dumps(meta, indent=1))
            n += 1
            print(f"L{a.L} eta {eta:g} r {r}: M1 {meta['seconds_M1']:.2f} s, M2 {meta['seconds_M2']:.2f} s", flush=True)
    print(f"done: {n} new files in {d}")

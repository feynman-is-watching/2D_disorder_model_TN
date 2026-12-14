#!/usr/bin/env python
"""Internal indicators of the 6x6 / 8x8 pilot runs (no exact reference) for the mechanism analysis
(scripts/mechanism_D.py): per run and output time, the cumulative truncation indicator, the maximal loop
weights by size, the loop decay rate, the BP vs loop-corrected pair RDM distance and the BP convergence flag.
Runs on karax where the pilot NPZ files are; the output CSV is small enough to copy back.

  python scripts/mechanism_pilot.py --etas 0 1 2 4 16 --rmax 4 --out data/peps/mechanism/pilot_indicators.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_peps_exact import trace_distance  # noqa: E402

PAT = re.compile(r"eta(?P<eta>[\d.]+)_r(?P<r>\d+)\.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", default=[str(ROOT / "data/peps/L6_hx0.5_J1_Phi+_D8_dt0.025_g8"), str(ROOT / "data/peps/L8_hx0.5_J1_Phi+_D8_dt0.025_g8")])
    ap.add_argument("--etas", nargs="+", type=float, default=[0, 1, 2, 4, 16])
    ap.add_argument("--rmax", type=int, default=4)
    ap.add_argument("--every", type=int, default=1, help="keep every k-th output time")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for d in args.dirs:
        for f in sorted(glob.glob(str(Path(d) / "eta*_r*.npz"))):
            m = PAT.search(Path(f).name)
            eta, r = float(m["eta"]), int(m["r"])
            if eta not in args.etas or r > args.rmax:
                continue
            try:
                z = np.load(f)
                meta = json.loads(str(z["meta"]))
            except Exception as e:  # unreadable / partial file
                print("skip", f, e); continue
            t = z["times"]
            trunc_cum = np.cumsum(np.nan_to_num(z["trunc_sum"], nan=0.0))
            sizes = list(z["loop_sizes"]); lw = z["loop_wmax"]
            for k in range(0, len(t), args.every):
                row = {"L": meta["L"], "D": meta["D"], "eta": eta, "r": r, "t": float(t[k]), "max_bond": int(z["max_bond"][k]),
                       "trunc_cum": float(trunc_cum[k]), "trunc_sum": float(z["trunc_sum"][k]), "trunc_max": float(z["trunc_max"][k]),
                       "loop_c": float(z["loop_c"][k]), "bp_converged": bool(z["bp_converged"][k]), "bp_iterations": int(z["bp_iterations"][k]),
                       "td_bploop_pair": trace_distance(z["bp_rho_pair"][k], z["loop_rho_pair"][k]),
                       "loop_fef": float(z["loop_fef_ab"][k]), "bp_fef": float(z["bp_fef_ab"][k]), "loop_C": float(z["loop_C_ab"][k])}
                for s in (4, 6, 7, 8):
                    row[f"lw{s}"] = float(lw[k, sizes.index(s)]) if s in sizes else np.nan
                rows.append(row)
            print("done", f, flush=True)
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby(["L", "eta"]).r.nunique())


if __name__ == "__main__":
    main()

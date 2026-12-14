#!/usr/bin/env python
"""Per-run time series of the step-D pilot and of the matching exact runs, for the pilot figures (scripts/plot_pilot.py).

PEPS runs (NPZ of scripts/run_peps.py), pair quantities only -- the pilot reports nothing else (data/peps/PILOT_D.md):
  loop-series and BP-only LU-Bell fidelity F(t), loop-series concurrence C_ab(t), the two internal indicators (cumulative
  truncation weight, trace distance between the BP and the loop-series pair RDM) and the trusted times of the section-5 pair
  rule, computed with the functions and thresholds of scripts/analyze_pilot.py (t_rule = min(t_tr, t_bl, t_bp)).
  eta = 0 keeps r = 0 only (eta_i = 0 on every site: all r are the same computation).
Exact runs (NPZ of scripts/run_exact.py): F(t) and C_ab(t). For each eta the files with the exact n*pi/2 output times
(data/exact_rt) are preferred over the step-C files (0.05 grid).

One output NPZ per lattice: <out>/ts_peps_L{L}.npz and <out>/ts_exact_L{L}.npz with keys '<name>__eta<eta>':
  r (n_r,), times (T,), F, Fbp, C, trunc_cum, td_bl (n_r, T), t_rule, t_tr, t_bl, t_bp (n_r,)   [PEPS]
  r (n_r,), times (T,), F, C (n_r, T)                                                          [exact]
and a JSON 'meta' (inputs, thresholds, file counts, skipped files, git hash, time stamp).

  python scripts/pilot_timeseries.py --out data/peps/pilot
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analyze_pilot import THETA_BL, THETA_TR, first_exceed, first_false, trace_distance

ROOT = Path(__file__).resolve().parents[1]


def git_hash():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def peps_run(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    t = d["times"]
    trunc_cum = np.cumsum(np.nan_to_num(d["trunc_sum"], nan=0.0))
    td_bl = np.array([trace_distance(d["bp_rho_pair"][k], d["loop_rho_pair"][k]) for k in range(len(t))])
    t_tr = first_exceed(t, trunc_cum, THETA_TR)
    t_bl = first_exceed(t, td_bl, THETA_BL)
    t_bp = first_false(t, d["bp_converged"])
    return {"L": int(meta["L"]), "eta": float(meta["eta"]), "r": int(meta["r"]), "times": t, "F": d["loop_fef_ab"], "Fbp": d["bp_fef_ab"],
            "C": d["loop_C_ab"], "trunc_cum": trunc_cum, "td_bl": td_bl, "t_rule": min(t_tr, t_bl, t_bp), "t_tr": t_tr, "t_bl": t_bl, "t_bp": t_bp}


def exact_run(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    return {"L": int(meta["L"]), "eta": float(meta["eta"]), "r": int(meta["r"]), "times": d["times"], "F": d["fef_ab"], "C": d["C_ab"]}


def collect(runs, series, scalars, skipped):
    """Group runs by eta; within a group all runs must share the output grid (others are skipped and listed)."""
    out = {}
    for eta in sorted({x["eta"] for x in runs}):
        g = sorted((x for x in runs if x["eta"] == eta), key=lambda x: x["r"])
        t0 = g[0]["times"]
        keep = []
        for x in g:
            if len(x["times"]) == len(t0) and np.allclose(x["times"], t0, atol=1e-12):
                keep.append(x)
            else:
                skipped.append(f"L{x['L']} eta{eta:g} r{x['r']}: output grid differs ({len(x['times'])} vs {len(t0)} times)")
        tag = f"eta{eta:g}"
        out[f"r__{tag}"] = np.array([x["r"] for x in keep])
        out[f"times__{tag}"] = t0
        for s in series:
            out[f"{s}__{tag}"] = np.array([x[s] for x in keep])
        for s in scalars:
            out[f"{s}__{tag}"] = np.array([x[s] for x in keep])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/peps/pilot")
    ap.add_argument("--peps", nargs="*", default=["data/peps/L6_hx0.5_J1_Phi+_D8_dt0.025_g8", "data/peps/L8_hx0.5_J1_Phi+_D8_dt0.025_g8"])
    ap.add_argument("--exact", nargs="*", default=["data/exact/L4_hx0.5_J1_Phi+", "data/exact_rt/L4_hx0.5_J1_Phi+",
                                                   "data/exact/L5_hx0.5_J1_Phi+", "data/exact_rt/L5_hx0.5_J1_Phi+"],
                    help="later directories override earlier ones for the same (L, eta, r): pass the step-C directory first")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for d in args.peps:
        files = sorted(glob.glob(str(ROOT / d / "eta*_r*.npz")))
        runs, skipped = [], []
        for k, f in enumerate(files):
            x = peps_run(f)
            if x["eta"] == 0.0 and x["r"] != 0:
                continue
            runs.append(x)
            if (k + 1) % 100 == 0:
                print(f"{d}: {k + 1}/{len(files)}", flush=True)
        L = runs[0]["L"]
        res = collect(runs, ["F", "Fbp", "C", "trunc_cum", "td_bl"], ["t_rule", "t_tr", "t_bl", "t_bp"], skipped)
        meta = {"generated": stamp, "git": git_hash(), "source": d, "files": len(files), "runs": len(runs), "skipped": skipped,
                "theta_tr": THETA_TR, "theta_bl": THETA_BL, "rule": "t_rule = min(t_tr, t_bl, t_bp), scripts/analyze_pilot.py"}
        np.savez_compressed(out / f"ts_peps_L{L}.npz", meta=json.dumps(meta), **res)
        print(f"wrote ts_peps_L{L}.npz: {len(runs)} runs, skipped {len(skipped)}", flush=True)

    byL = {}
    for d in args.exact:
        for f in sorted(glob.glob(str(ROOT / d / "eta*_r*.npz"))):
            x = exact_run(f)
            x["source"] = d
            byL.setdefault(x["L"], {})[(x["eta"], x["r"])] = x   # later directories override
    for L, runs in sorted(byL.items()):
        runs = list(runs.values())
        # one source per eta: the directory of the override wins for every r of that eta when it has that eta at all
        etas = sorted({x["eta"] for x in runs})
        pick, src = [], {}
        for eta in etas:
            g = [x for x in runs if x["eta"] == eta]
            last = [s for s in args.exact if any(x["source"] == s for x in g)][-1]
            pick += [x for x in g if x["source"] == last]
            src[f"{eta:g}"] = last
        skipped = []
        res = collect(pick, ["F", "C"], [], skipped)
        meta = {"generated": stamp, "git": git_hash(), "source_per_eta": src, "runs": len(pick), "skipped": skipped}
        np.savez_compressed(out / f"ts_exact_L{L}.npz", meta=json.dumps(meta), **res)
        print(f"wrote ts_exact_L{L}.npz: {len(pick)} runs, sources {src}, skipped {len(skipped)}", flush=True)


if __name__ == "__main__":
    main()

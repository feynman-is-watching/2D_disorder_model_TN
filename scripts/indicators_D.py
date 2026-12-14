#!/usr/bin/env python
"""Internal error indicators versus the true errors (step D, section 5).

Internal indicators need no exact reference and are available on any lattice:
  I_bl  = trace distance between the plain-BP and the loop-corrected pair RDM  (td_bploop_pair)
  I_tr  = accumulated positive truncation weight                                 (trunc_cum)
  c     = loop decay rate                                                        (loop_c, forward-filled)
True errors: E_tot = loop-corrected pair RDM vs exact (td_looptot_pair), |dF| (loop_dfef_ab), E_evo (td_evo_pair).

Rule: trust the result up to the first time an indicator exceeds its threshold. For each threshold pair
(theta_bl, theta_tr) the rule's predicted time t_pred is compared with the actual trusted time t_trust
(|dF| <= 0.01 and td <= 0.02): a run is "unsafe" if t_pred > t_trust (the rule accepts wrong results) and the
"coverage" is min(t_pred, t_trust) / t_trust. The chosen rule maximises mean coverage with at most `--max-unsafe`
unsafe runs. Spearman correlations between indicators and errors over all (run, t) points are also reported.

  python scripts/indicators_D.py "data/peps/compare/L4_*_g8_*.csv" --out data/peps/indicators_D_L4.csv
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# optional _W<W> after the Bell tag marks bond-disorder runs (2026-11-10). For those files the disorder strength
# of a run is W (their eta is 0) and the output column is named "W" instead of "eta".
PAT = re.compile(r"L(?P<L>\d+)_hx(?P<hx>[\d.]+)_J(?P<J>[\d.-]+)_(?P<bell>[^_]+)(?:_W(?P<W>[\d.]+))?_D(?P<D>\d+)_dt(?P<dt>[\d.]+)(?:_g(?P<g>\d+))?_eta(?P<eta>[\d.]+)_r(?P<r>\d+)")


def first_exceed(t, x, theta):
    """Last time before x first exceeds theta (NaN counts as exceeding)."""
    bad = np.flatnonzero(np.nan_to_num(x, nan=np.inf) > theta)
    if bad.size == 0:
        return float(t[-1])
    k = bad[0]
    return float(t[k - 1]) if k > 0 else 0.0


REGIONS = ("tri", "plaq", "line4")


def bp_ok_until(df):
    """Last time before the first BP non-convergence (a stop condition of the rule, independent of the thresholds)."""
    conv = df.bp_converged.astype(bool).values if "bp_converged" in df else np.ones(len(df), dtype=bool)
    bad = np.flatnonzero(~conv)
    if bad.size == 0:
        return float(df.t.iloc[-1])
    return float(df.t.iloc[bad[0] - 1]) if bad[0] > 0 else 0.0


def t_trust(df, fcol, tdcol, f_tol=0.01, td_tol=0.02, criterion="pair"):
    ok = (df[fcol] <= f_tol) & (df[tdcol] <= td_tol)
    if criterion == "all":  # full pre-registered criterion: C_ab error and all region RDM distances too
        pre = fcol.split("_")[0]
        ok &= df[f"{pre}_dC_ab"] <= f_tol
        for r in REGIONS:
            ok &= df[f"td_{pre}tot_{r}"] <= td_tol  # KeyError if a region is missing: the full criterion needs all of them
    ok = ok.fillna(False).values
    if ok.all():
        return float(df.t.iloc[-1])
    k = int(np.argmin(ok))
    return float(df.t.iloc[k - 1]) if k > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern"); ap.add_argument("--out", required=True); ap.add_argument("--dt", type=float, default=0.025)
    ap.add_argument("--max-unsafe", type=int, default=0)
    ap.add_argument("--criterion", default="pair", choices=["pair", "all"], help="actual-trust criterion: pair (F, pair RDM) or all (pre-registered: + C_ab, tri, plaq, line4)")
    ap.add_argument("--loo", action="store_true", help="leave-one-realisation-out: thresholds chosen on the other realisations, evaluated on the held-out one")
    ap.add_argument("--eval", nargs=2, type=float, metavar=("THETA_BL", "THETA_TR"), default=None,
                    help="evaluate a fixed rule (from another lattice) instead of searching: report unsafe runs and coverage")
    args = ap.parse_args()
    runs = []
    kinds = set()
    for f in sorted(glob.glob(args.pattern)):
        m = PAT.search(Path(f).stem)
        if not m or float(m["dt"]) != args.dt:
            continue
        df = pd.read_csv(f).sort_values("t").reset_index(drop=True)
        df["loop_c_ff"] = df.loop_c.ffill()
        kinds.add("W" if m["W"] else "eta")
        runs.append((int(m["D"]), float(m["W"]) if m["W"] else float(m["eta"]), int(m["r"]), df))
    assert len(kinds) <= 1, "do not mix on-site and bond-disorder files in one call"
    sname = kinds.pop() if kinds else "eta"  # name of the disorder-strength column in the outputs
    print(f"{len(runs)} runs (disorder strength: {sname})")
    # --- correlations over all points with t > 0
    allpts = pd.concat([df.assign(D=D, eta=eta, r=r) for D, eta, r, df in runs])
    allpts = allpts[allpts.t > 0]
    for ind, err in (("td_bploop_pair", "td_looptot_pair"), ("td_bploop_pair", "loop_dfef_ab"), ("trunc_cum", "td_evo_pair"),
                     ("trunc_cum", "td_looptot_pair"), ("loop_c_ff", "td_looptot_pair"), ("td_bploop_plaq", "td_looptot_plaq")):
        sub = allpts[[ind, err]].dropna()
        rho = spearmanr(sub[ind], sub[err]).statistic
        print(f"Spearman({ind}, {err}) = {rho:+.3f}  (n = {len(sub)})")
    actual = {(D, eta, r): t_trust(df, "loop_dfef_ab", "td_looptot_pair", criterion=args.criterion) for D, eta, r, df in runs}
    print(f"criterion: {args.criterion}")
    if args.eval is not None:
        a, b = args.eval
        out = []
        for D, eta, r, df in runs:
            tp_bl = first_exceed(df.t.values, df.td_bploop_pair.values, a); tp_tr = first_exceed(df.t.values, df.trunc_cum.values, b)
            tp = min(tp_bl, tp_tr, bp_ok_until(df)); ta = actual[(D, eta, r)]
            # error actually incurred up to the predicted time
            sub = df[df.t <= tp + 1e-9]
            out.append({"D": D, "eta": eta, "r": r, "t_trust_actual": ta, "t_pred": tp, "t_pred_bl": tp_bl, "t_pred_tr": tp_tr,
                        "unsafe": tp > ta + 1e-9, "max_dF_to_pred": float(sub.loop_dfef_ab.max()), "max_td_to_pred": float(sub.td_looptot_pair.max()),
                        "coverage": min(tp, ta) / ta if ta > 0 else 1.0})
        per = pd.DataFrame(out).rename(columns={"eta": sname}); per.to_csv(args.out, index=False)
        print(f"fixed rule theta_bl={a:.2e} theta_tr={b:.2e}: unsafe {int(per.unsafe.sum())}/{len(per)}, mean coverage {per.coverage.mean():.2f}")
        print(per.sort_values(["D", sname, "r"]).to_string(index=False))
        return
    # --- rule search
    th_bl = np.logspace(-4, -1, 25); th_tr = np.logspace(-6, -1, 26)

    def evaluate(a, b, subset):
        unsafe, cov = 0, []
        for D, eta, r, df in subset:
            tp = min(first_exceed(df.t.values, df.td_bploop_pair.values, a), first_exceed(df.t.values, df.trunc_cum.values, b), bp_ok_until(df))
            ta = actual[(D, eta, r)]
            unsafe += tp > ta + 1e-9
            cov.append(min(tp, ta) / ta if ta > 0 else 1.0)
        return unsafe, float(np.mean(cov))

    def search(subset):
        best, rows = None, []
        for a in th_bl:
            for b in th_tr:
                unsafe, cov = evaluate(a, b, subset)
                rows.append({"theta_bl": a, "theta_tr": b, "unsafe": unsafe, "coverage": cov})
                if unsafe <= args.max_unsafe and (best is None or cov > best["coverage"]):
                    best = rows[-1]
        return best, rows

    if args.loo:
        rs = sorted({r for _, _, r, _ in runs})
        for r_out in rs:
            train = [x for x in runs if x[2] != r_out]; test = [x for x in runs if x[2] == r_out]
            b, _ = search(train)
            u, c = evaluate(b["theta_bl"], b["theta_tr"], test)
            print(f"LOO hold out r={r_out}: chosen theta_bl={b['theta_bl']:.2e} theta_tr={b['theta_tr']:.2e} -> held-out unsafe {u}/{len(test)}, coverage {c:.2f}")
        return
    best, rows = search(runs)
    grid = pd.DataFrame(rows)
    grid.to_csv(args.out.replace(".csv", "_grid.csv"), index=False)
    print("best rule (unsafe <= %d):" % args.max_unsafe, best)
    # also single-indicator rules
    for name, col, ths in (("bl", "td_bploop_pair", th_bl), ("tr", "trunc_cum", th_tr)):
        bests = None
        for a in ths:
            unsafe, cov = 0, []
            for D, eta, r, df in runs:
                tp = min(first_exceed(df.t.values, df[col].values, a), bp_ok_until(df)); ta = actual[(D, eta, r)]
                unsafe += tp > ta + 1e-9; cov.append(min(tp, ta) / ta if ta > 0 else 1.0)
            if unsafe <= args.max_unsafe and (bests is None or np.mean(cov) > bests[1]):
                bests = (a, float(np.mean(cov)), unsafe)
        if bests is None:
            print(f"best single-indicator rule {name}: no threshold with unsafe <= {args.max_unsafe}")
        else:
            print(f"best single-indicator rule {name}: theta = {bests[0]:.2e}, coverage {bests[1]:.2f}, unsafe {bests[2]}")
    # per-run table with the best combined rule
    out = []
    for D, eta, r, df in runs:
        tp_bl = first_exceed(df.t.values, df.td_bploop_pair.values, best["theta_bl"])
        tp_tr = first_exceed(df.t.values, df.trunc_cum.values, best["theta_tr"])
        out.append({"D": D, "eta": eta, "r": r, "t_trust_actual": actual[(D, eta, r)], "t_pred": min(tp_bl, tp_tr, bp_ok_until(df)), "t_pred_bl": tp_bl, "t_pred_tr": tp_tr})
    per = pd.DataFrame(out).rename(columns={"eta": sname}); per.to_csv(args.out, index=False)
    print(per.groupby(["D", sname])[["t_trust_actual", "t_pred"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()

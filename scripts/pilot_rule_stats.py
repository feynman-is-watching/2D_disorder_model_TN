#!/usr/bin/env python
"""Rule-mechanics summary of the 6x6/8x8 pilot from data/peps/pilot/perrun.csv (scripts/analyze_pilot.py output):
which indicator ends the trusted window, how t_rule compares between 8x8 and 6x6 on the same realisation, wall times,
the per-realisation |F_8 - F_6| at pi/2, and the agreement of F(n pi/2) between the two lattices split by rule status
(both inside the trusted window / only the smaller lattice inside / only the larger inside). Agreement of the larger lattice with
the smaller one after its own rule has stopped it is compatible with a conservative global indicator, but it does not exclude an
error common to both lattices or a real size difference. Numbers quoted in report/D_report.md section 8 come from here.

Runs whose trusted window is empty because the t = 0 loop contraction failed (loop_nan > 0 and t_rule = 0; a numerical artefact,
section 8.5) say nothing about when the rule stops a run, so the t_rule comparison between the lattices leaves them out
(n_cmp pairs compared, n_artefact_excluded left out; codex review D3, 2026-11-10). The *_all columns keep every common pair.

  python scripts/pilot_rule_stats.py --out data/peps/pilot/rule_stats.csv --md data/peps/pilot/rule_stats.md
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def truthy(s):
    return s.astype(str).str.lower().isin(["true", "1"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perrun", default="data/peps/pilot/perrun.csv")
    ap.add_argument("--L", nargs="+", type=int, default=[6, 8])
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", required=True)
    args = ap.parse_args()
    p = pd.read_csv(args.perrun)
    p = p[p.L.isin(args.L) & ~((p.eta == 0) & (p.r > 0))].copy()  # eta = 0: one realisation per L
    p["censored"] = truthy(p.censored)
    p["usable1"] = truthy(p.usable1)
    p["artefact_t0"] = (p.loop_nan > 0) & (p.t_rule == 0)
    p["trunc_limited"] = (~p.censored) & (~p.artefact_t0) & np.isclose(p.t_rule, p.t_tr)
    p["bl_limited"] = (~p.censored) & (~p.artefact_t0) & (p.t_bl < p.t_tr)
    rows = []
    for (L, eta), g in p.groupby(["L", "eta"]):
        rows.append({"table": "per_L_eta", "L": L, "eta": eta, "N": len(g), "censored": int(g.censored.sum()), "artefact_t0": int(g.artefact_t0.sum()),
                     "trunc_limited": int(g.trunc_limited.sum()), "bl_limited": int(g.bl_limited.sum()), "usable1": int(g.usable1.sum()),
                     "t_rule_median": g.t_rule.median(), "wall_min_median": g.wall_s.median() / 60, "wall_min_min": g.wall_s.min() / 60,
                     "wall_min_max": g.wall_s.max() / 60})
    Ls = sorted(p.L.unique())
    cross = []
    if len(Ls) >= 2:
        L1, L2 = Ls[0], Ls[-1]
        for eta in sorted(p.eta.unique()):
            a = p[(p.L == L1) & (p.eta == eta)].set_index("r"); b = p[(p.L == L2) & (p.eta == eta)].set_index("r")
            c = a.index.intersection(b.index)
            if len(c) < 2:
                continue
            d_all = (b.loc[c, "t_rule"] - a.loc[c, "t_rule"])
            art = a.loc[c, "artefact_t0"] | b.loc[c, "artefact_t0"]
            d = d_all[~art]                                   # t = 0 contraction failures carry no information on the stopping time
            both_c = int((a.loc[c, "censored"] & b.loc[c, "censored"]).sum())
            u = a.loc[c, "usable1"] & b.loc[c, "usable1"]
            dF = (b.loc[c, "fef_grid1"] - a.loc[c, "fef_grid1"])[u]
            cross.append({"table": "cross_L", "pair": f"L{L2}-L{L1}", "eta": eta, "n_common": len(c), "t_rule_diff_median": d.median(),
                          "frac_L2_earlier": float((d < 0).mean()), "frac_equal": float((d == 0).mean()), "frac_L2_later": float((d > 0).mean()),
                          "both_censored": both_c, "n_usable_both": int(u.sum()), "dF_mean": dF.mean(), "dF_se": dF.std(ddof=1) / np.sqrt(len(dF)),
                          "dF_max_abs": dF.abs().max(), "n_cmp": int(len(d)), "n_artefact_excluded": int(art.sum()),
                          "n_L2_earlier": int((d < 0).sum()), "n_equal": int((d == 0).sum()), "n_L2_later": int((d > 0).sum()),
                          "frac_L2_earlier_all": float((d_all < 0).mean()), "frac_equal_all": float((d_all == 0).mean()),
                          "frac_L2_later_all": float((d_all > 0).mean())})
    status = []
    if len(Ls) >= 2:
        L1, L2 = Ls[0], Ls[-1]
        for eta in sorted(p.eta.unique()):
            a = p[(p.L == L1) & (p.eta == eta)].set_index("r"); b = p[(p.L == L2) & (p.eta == eta)].set_index("r")
            c = a.index.intersection(b.index)
            if len(c) < 2:
                continue
            for n in range(1, 7):
                fa, fb = a.loc[c, f"fef_grid{n}"].astype(float), b.loc[c, f"fef_grid{n}"].astype(float)
                ua, ub = truthy(a.loc[c, f"usable{n}"]), truthy(b.loc[c, f"usable{n}"])
                for name, m in (("both_inside", ua & ub), (f"only_L{L1}_inside", ua & ~ub), (f"only_L{L2}_inside", ~ua & ub)):
                    d = (fb - fa)[m].dropna()
                    if len(d) == 0:
                        continue
                    status.append({"table": "status_split", "pair": f"L{L2}-L{L1}", "eta": eta, "n": n, "status": name, "count": len(d),
                                   "dF_mean": d.mean(), "dF_se": d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan,
                                   "dF_max_abs": d.abs().max(), "frac_abs_le_0.01": float((d.abs() <= 0.01).mean())})
    out = pd.concat([pd.DataFrame(rows), pd.DataFrame(cross), pd.DataFrame(status)], ignore_index=True)
    out.to_csv(args.out, index=False)
    tot = {"runs": len(p), "censored": int(p.censored.sum()), "artefact_t0": int(p.artefact_t0.sum()), "trunc_limited": int(p.trunc_limited.sum()),
           "bl_limited": int(p.bl_limited.sum()), "t_bl_below_10_excl_artefact": int(((p.t_bl < 10) & ~p.artefact_t0).sum())}
    lines = [f"# Pilot rule mechanics (scripts/pilot_rule_stats.py, {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}; input {args.perrun})", "",
             f"totals: {tot}", "",
             "| L | eta | N | censored | t=0 artefact | truncation-limited | BP-loop-limited | usable at pi/2 | t_rule median | wall min (median, min-max) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['L']} | {r['eta']:g} | {r['N']} | {r['censored']} | {r['artefact_t0']} | {r['trunc_limited']} | {r['bl_limited']} | {r['usable1']} | "
                     f"{r['t_rule_median']:.2f} | {r['wall_min_median']:.0f} ({r['wall_min_min']:.0f}-{r['wall_min_max']:.0f}) |")
    lines += ["", "t_rule of the larger lattice against the smaller one on the same realisation; pairs with a t = 0 contraction failure on either lattice are left out "
              "(n compared = n_common - excluded). dF = F(pi/2) difference on pairs usable on both lattices.", "",
              "| pair | eta | n_common | excluded (t=0 artefact) | n compared | t_rule diff median | larger-L earlier | equal | later | both censored | n usable both | dF mean | dF SE | max abs dF |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in cross:
        lines.append(f"| {r['pair']} | {r['eta']:g} | {r['n_common']} | {r['n_artefact_excluded']} | {r['n_cmp']} | {r['t_rule_diff_median']:+.2f} | "
                     f"{r['n_L2_earlier']} ({r['frac_L2_earlier']:.2f}) | {r['n_equal']} ({r['frac_equal']:.2f}) | {r['n_L2_later']} ({r['frac_L2_later']:.2f}) | "
                     f"{r['both_censored']} | {r['n_usable_both']} | {r['dF_mean']:+.5f} | {r['dF_se']:.5f} | {r['dF_max_abs']:.4f} |")
    lines += ["", "## F(n pi/2) of the larger lattice minus the smaller one on the same realisation, split by rule status",
              "A lattice is 'inside' when n pi/2 + 0.1 <= t_rule on it. The two only_L6_inside rows at n = 1 are the t = 0 contraction failures on 8x8.", "",
              "| pair | eta | n | status | count | dF mean | dF SE | max abs dF | frac abs dF <= 0.01 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in status:
        se = "" if not np.isfinite(r["dF_se"]) else f"{r['dF_se']:.4f}"
        lines.append(f"| {r['pair']} | {r['eta']:g} | {r['n']} | {r['status']} | {r['count']} | {r['dF_mean']:+.4f} | {se} | {r['dF_max_abs']:.4f} | {r['frac_abs_le_0.01']:.2f} |")
    open(args.md, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {args.out}, {args.md}")


if __name__ == "__main__":
    main()

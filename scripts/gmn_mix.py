#!/usr/bin/env python
"""GMN of the 3- and 4-site regions around the pair in the two new disorder families (coupling disorder only, coupling + on-site),
4x4, exact.  Reads the GMN written into the stored NPZ files by scripts/compute_gmn.py (0.25 grid) and evaluates the summaries and
the expectations E1-E5 fixed in data/exact_mix/GMN_POST.md before the post-processing was run.  Exploratory, not a confirmatory test.

  python scripts/gmn_mix.py            ->  data/exact_mix/gmn/{perrun,points,paired,order,pred,curves}.csv, summary.md
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = "data/exact_mix/gmn"
REGS = ("tri", "plaq", "line4")
WS, ETAS, EPS = (0.25, 0.5, 1.0), (1.0, 4.0, 16.0), 1e-6
IDX = np.arange(0, 201, 5)          # the 0.25 grid written by compute_gmn.py --every 5
LATE = IDX[IDX >= 20]               # t >= 1 (37 times)
I025 = 5                            # t = 0.25


def path(W, eta, r, hx="0.5", bell="Phi+"):
    e = f"{eta:g}"
    if W == 0:
        return f"data/exact/L4_hx{hx}_J1_{bell}/eta{e}_r{r:04d}.npz"
    for base in ("data/exact_mix", "data/exact_bond"):
        p = f"{base}/L4_hx{hx}_J1_{bell}_W{W:g}/eta{e}_r{r:04d}.npz"
        if os.path.exists(p):
            return p
    return None


def summarise(z):
    t = z["times"]
    assert len(t) == 201 and abs(t[20] - 1.0) < 1e-9 and abs(t[I025] - 0.25) < 1e-9
    out = {}
    c = z["C_ab"][LATE] > EPS
    for reg in REGS:
        g = z[f"gmn_{reg}"]
        assert np.isfinite(g[IDX]).all(), f"gmn_{reg} is not filled on the 0.25 grid"
        gl = g[LATE]
        out.update({f"gmax_{reg}": gl.max(), f"gfrac_{reg}": (gl > EPS).mean(), f"gmean_{reg}": gl.mean(), f"g025_{reg}": g[I025],
                    f"tmax_{reg}": t[LATE][gl.argmax()] if gl.max() > EPS else np.nan})
    p = z["gmn_plaq"][LATE] > EPS
    out.update(pair_frac=c.mean(), gme_given_pair=(p & c).sum() / c.sum() if c.any() else np.nan, pair_given_gme=(p & c).sum() / p.sum() if p.any() else np.nan)
    return out


def runs():
    rows = []
    spec = [("무질서 없음", 0.0, 0.0, [0], "0.5", "Phi+")]
    spec += [("on-site만", 0.0, e, range(10), "0.5", "Phi+") for e in ETAS]
    spec += [("결합만", 0.1, 0.0, range(5), "0.5", "Phi+")] + [("결합만", W, 0.0, range(10), "0.5", "Phi+") for W in WS]
    spec += [("결합 + on-site", W, e, range(10), "0.5", "Phi+") for W in WS for e in ETAS]
    spec += [("대조군 (결합만, Bell 쌍 없음)", W, 0.0, range(5), "0.5", "none") for W in (0.1,) + WS]
    spec += [("교환 극한 (h_x = 0)", 0.1, 0.0, range(5), "0", "Phi+")] + [("교환 극한 (h_x = 0)", W, 0.0, range(10), "0", "Phi+") for W in WS]
    for fam, W, eta, rs, hx, bell in spec:
        for r in rs:
            p = path(W, eta, r, hx, bell)
            assert p is not None and os.path.exists(p), (fam, W, eta, r)
            z = np.load(p, allow_pickle=False)
            rows.append(dict(family=fam, W=W, eta=eta, r=r, hx=float(hx), bell=bell, file=p, **summarise(z)))
    return pd.DataFrame(rows)


def se(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def main():
    os.makedirs(OUT, exist_ok=True)
    R = runs()
    R.to_csv(f"{OUT}/perrun.csv", index=False)
    cols = [c for c in R.columns if c.startswith(("gmax", "gfrac", "gmean", "g025")) or c in ("pair_frac", "gme_given_pair", "pair_given_gme")]
    rows = []
    for (fam, W, eta), g in R.groupby(["family", "W", "eta"], sort=False):
        d = dict(family=fam, W=W, eta=eta, n=len(g), n_pos_plaq=int((g.gmax_plaq > EPS).sum()), n_pos_tri=int((g.gmax_tri > EPS).sum()), n_pos_line4=int((g.gmax_line4 > EPS).sum()))
        for c in cols:
            d[c] = g[c].mean()
            d[c + "_se"] = se(g[c].dropna()) if g[c].notna().sum() > 1 else np.nan
        rows.append(d)
    P = pd.DataFrame(rows)
    P.to_csv(f"{OUT}/points.csv", index=False)

    def sel(fam, W, eta):
        return R[(R.family == fam) & np.isclose(R.W, W) & np.isclose(R.eta, eta)].set_index("r")

    # paired differences on the same landscapes
    rows = []
    for W in WS:
        for eta in ETAS:
            m, o, b = sel("결합 + on-site", W, eta), sel("on-site만", 0.0, eta), sel("결합만", W, 0.0)
            for q in ("gmax_plaq", "gmean_plaq", "gfrac_plaq", "gmax_tri", "gmax_line4"):
                for lab, ref in (("minus_onsite_only", o), ("minus_bond_only", b)):
                    d = (m[q] - ref[q]).dropna()
                    rows.append(dict(W=W, eta=eta, quantity=q, comparison=lab, mean_diff=d.mean(), se=se(d), n=len(d), min=d.min(), max=d.max()))
    for W in WS:      # coupling only against the commuting limit of the same coupling landscape, and against the uniform system
        b, c = sel("결합만", W, 0.0), sel("교환 극한 (h_x = 0)", W, 0.0)
        for q in ("gmax_plaq", "gmean_plaq", "gfrac_plaq"):
            d = (b[q] - c[q]).dropna()
            rows.append(dict(W=W, eta=0.0, quantity=q, comparison="bond_only_minus_commuting", mean_diff=d.mean(), se=se(d), n=len(d), min=d.min(), max=d.max()))
    PA = pd.DataFrame(rows)
    PA.to_csv(f"{OUT}/paired.csv", index=False)

    # landscape order at eta = 16
    o16 = sel("on-site만", 0.0, 16.0)
    rows = []
    for W in WS:
        m = sel("결합 + on-site", W, 16.0)
        for q in ("gmean_plaq", "gmax_plaq", "gfrac_plaq"):
            rho = spearmanr(o16[q].loc[range(10)], m[q].loc[range(10)])[0]
            rows.append(dict(W=W, quantity=q, spearman_vs_W0=rho))
    OR = pd.DataFrame(rows)
    OR.to_csv(f"{OUT}/order.csv", index=False)

    # uniform commuting limit from the stage-C aggregate (one curve; independent of eta)
    A = np.load("data/exact/agg_L4_hx0_J1_Phi+.npz", allow_pickle=True)
    assert np.isfinite(A["gmn_plaq_mean_eta0"][IDX]).all()
    uni = {f"gfrac_{reg}": float((A[f"gmn_{reg}_mean_eta0"][LATE] > EPS).mean()) for reg in REGS}
    uni.update({f"gmax_{reg}": float(A[f"gmn_{reg}_mean_eta0"][LATE].max()) for reg in REGS})

    # ---- expectations fixed before the run (GMN_POST.md, section 4)
    pr = []
    weak = pd.concat([sel("결합만", 0.1, 0.0), sel("결합만", 0.25, 0.0), sel("결합만", 0.5, 0.0), sel("결합 + on-site", 0.25, 1.0), sel("결합 + on-site", 0.5, 1.0)])
    n, k = len(weak), int((weak.gmax_plaq > EPS).sum())
    pr.append(dict(prediction="E1a", value=k, reference=n, criterion="runs with any 2x2 GMN > 1e-6 at t >= 1: at most 10 % (eta <= 1, W <= 0.5)", holds=bool(k <= 0.10 * n), detail=f"{k}/{n}"))
    w1 = pd.concat([sel("결합만", 1.0, 0.0), sel("결합 + on-site", 1.0, 1.0)])
    n, k = len(w1), int((w1.gmax_plaq > EPS).sum())
    pr.append(dict(prediction="E1b", value=k, reference=n, criterion="same for W = 1 (eta = 0, 1): at most 30 %", holds=bool(k <= 0.30 * n), detail=f"{k}/{n}"))
    for W in WS:
        m = sel("결합 + on-site", W, 16.0)
        k = int((m.gmax_plaq > EPS).sum())
        pr.append(dict(prediction="E2a", W=W, value=k, reference=7, criterion="eta = 16: at least 7 of 10 landscapes with G_max(2x2) > 1e-6", holds=bool(k >= 7), detail=f"{k}/10"))
        x = PA[np.isclose(PA.W, W) & np.isclose(PA.eta, 16.0) & (PA.quantity == "gmax_plaq") & (PA.comparison == "minus_onsite_only")].iloc[0]
        pr.append(dict(prediction="E2b", W=W, value=x.mean_diff, reference=0.02, criterion="eta = 16: mean paired difference of G_max(2x2), combined minus on-site only, at most +0.02", holds=bool(x.mean_diff <= 0.02),
                       detail=f"{x.mean_diff:+.4f} ± {x.se:.4f}"))
    new = P[P.family.isin(["결합만", "결합 + on-site"])]
    lo, hi = new.g025_plaq.min(), new.g025_plaq.max()
    pr.append(dict(prediction="E3", value=lo, reference=hi, criterion="group means of the 2x2 GMN at t = 0.25 all within 0.05-0.09 (new families)", holds=bool(lo >= 0.05 and hi <= 0.09), detail=f"{lo:.4f} … {hi:.4f} over {len(new)} groups"))
    cf = [P[(P.family == "교환 극한 (h_x = 0)") & np.isclose(P.W, W)].gfrac_plaq.iloc[0] for W in WS]
    pr.append(dict(prediction="E4a", value=cf[0], reference=cf[2], criterion="commuting limit: G_frac(2x2) ordered W 0.25 > 0.5 >= 1", holds=bool(cf[0] > cf[1] >= cf[2]), detail=" / ".join(f"{x:.3f}" for x in cf)))
    pr.append(dict(prediction="E4b", value=max(cf), reference=uni["gfrac_plaq"], criterion="commuting limit: G_frac(2x2) below the uniform value for all three W", holds=bool(max(cf) < uni["gfrac_plaq"]), detail=f"max {max(cf):.3f} vs uniform {uni['gfrac_plaq']:.3f}"))
    for W in WS:
        rho = OR[np.isclose(OR.W, W) & (OR.quantity == "gmean_plaq")].spearman_vs_W0.iloc[0]
        pr.append(dict(prediction="E5", W=W, value=rho, reference=0.6, criterion="eta = 16: Spearman of per-landscape G_mean(2x2) between W = 0 and W at least 0.6", holds=bool(rho >= 0.6), detail=f"{rho:.2f}"))
    PR = pd.DataFrame(pr)
    PR.to_csv(f"{OUT}/pred.csv", index=False)

    # group-mean curves on the 0.25 grid (for figures)
    rows = []
    for (fam, W, eta), g in R.groupby(["family", "W", "eta"], sort=False):
        zs = [np.load(f, allow_pickle=False) for f in g.file]
        t = zs[0]["times"][IDX]
        for reg in REGS:
            a = np.array([z[f"gmn_{reg}"][IDX] for z in zs])
            for i, ti in enumerate(t):
                rows.append(dict(family=fam, W=W, eta=eta, region=reg, t=ti, mean=a[:, i].mean(), se=se(a[:, i]), frac_pos=(a[:, i] > EPS).mean(), n=len(zs)))
    pd.DataFrame(rows).to_csv(f"{OUT}/curves.csv", index=False)

    # ---- summary
    def pm(m, s, nd=4):
        return f"{m:.{nd}f}" + (f" ± {s:.{nd}f}" if np.isfinite(s) and s > 0 else "")

    L = ["# GMN of the regions around the pair, 4×4 (0.25 grid, t ≥ 1 unless stated) — exploratory", "",
         f"Uniform commuting limit (stage-C aggregate): 2×2 G_max {uni['gmax_plaq']:.4f}, G_frac {uni['gfrac_plaq']:.3f}; 3-site {uni['gmax_tri']:.4f}, {uni['gfrac_tri']:.3f}; line {uni['gmax_line4']:.4f}, {uni['gfrac_line4']:.3f}", "",
         "| family | W | η | n | runs with 2×2 GMN > 0 | G_max 2×2 | G_frac 2×2 | G_mean 2×2 | GMN(0.25) 2×2 | G_max 3-site | G_max line | pair frac | P(GMN>0 given pair>0) | P(pair>0 given GMN>0) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in P.iterrows():
        L.append(f"| {x.family} | {x.W:g} | {x.eta:g} | {int(x.n)} | {int(x.n_pos_plaq)} | {pm(x.gmax_plaq, x.gmax_plaq_se)} | {pm(x.gfrac_plaq, x.gfrac_plaq_se, 3)} | {pm(x.gmean_plaq, x.gmean_plaq_se)} | {pm(x.g025_plaq, x.g025_plaq_se)} | "
                 f"{pm(x.gmax_tri, x.gmax_tri_se)} | {pm(x.gmax_line4, x.gmax_line4_se)} | {pm(x.pair_frac, x.pair_frac_se, 3)} | {x.gme_given_pair:.3f} | {x.pair_given_gme:.3f} |")
    L += ["", "## Paired differences (same landscapes)", "", "| W | η | quantity | comparison | mean ± SE | min … max | n |", "|---|---|---|---|---|---|---|"]
    for _, x in PA.iterrows():
        L.append(f"| {x.W:g} | {x.eta:g} | {x.quantity} | {x.comparison} | {x.mean_diff:+.4f} ± {x.se:.4f} | {x['min']:+.4f} … {x['max']:+.4f} | {int(x.n)} |")
    L += ["", "## Landscape order at η = 16 (Spearman against W = 0)", "", "| W | quantity | Spearman |", "|---|---|---|"]
    L += [f"| {x.W:g} | {x.quantity} | {x.spearman_vs_W0:.2f} |" for _, x in OR.iterrows()]
    L += ["", "## Expectations written before the run (data/exact_mix/GMN_POST.md)", "", "| | W | criterion | observed | holds |", "|---|---|---|---|---|"]
    L += [f"| {x.prediction} | {'' if pd.isna(x.get('W')) else format(x.W, 'g')} | {x.criterion} | {x.detail} | {'yes' if x.holds else 'NO'} |" for _, x in PR.iterrows()]
    open(f"{OUT}/summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

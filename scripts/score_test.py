#!/usr/bin/env python
"""Resonance score against the survival ratio of the pair's entanglement: tests on data the score was not chosen on
(spec and predictions: data/exact_mix_r10/SCORE_TEST.md).

  python scripts/score_test.py --part seen     # eta = 16: on-site-only landscapes r 0..99 and W > 0 landscapes r 0..19 (seen before the predictions)
  python scripts/score_test.py --part eta8     # on-site only, eta = 8, landscapes r 0..99 (stage-C files)
  python scripts/score_test.py --part eta4     # on-site only, eta = 4, landscapes r 0..99 (stage-C files)
  python scripts/score_test.py --part new20    # eta = 16, landscapes r 20..29: W = 0 from stage C, W > 0 from data/exact_mix_r10

4x4, h_x = 0.5, Bell pair Phi+; exact runs on the 0.05 output grid, times t >= 1 (181 of them). Per landscape:
  rho    survival ratio = time average of the pair concurrence / time average of its commuting limit (closed form, same couplings)
  score  resonance score of the pair and its six neighbours: for each of the eight spins, the average over the configurations of its
         neighbours (z_j = +-1, equal weights) of h_x^2 / (h_x^2 + eps^2), eps = eta_i + sum_j J_ij z_j; summed over the eight spins.
         No fitted constant. Same function as in scripts/survival_test.py (imported from there).
  m      smallest |eta_i| among the eight spins (the predictor of the earlier test; kept for comparison)
The reference curve f16(score) is the piecewise-linear interpolation through the decile-bin means of (score, rho) of the 100 on-site-only
landscapes at eta = 16 (held constant beyond the ends).

Outputs in data/exact_mix_r10/score/: <part>_perrun.csv, <part>_points.csv, <part>_pred.csv, <part>_summary.md, ref_curve.csv.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from survival_test import A, B, BONDS, EXT, S8, flip_score  # noqa: E402  (same definitions as the earlier test)

OUT = "data/exact_mix_r10/score"
EPS = 1e-6
NBOOT, SEED = 10000, 20261112
BINS = [0, 0.1, 0.2, 0.4, 0.7, np.inf]
BIN_LABELS = ["0.1 이하", "0.1–0.2", "0.2–0.4", "0.4–0.7", "0.7 초과"]
W3 = (0.25, 0.5, 1.0)


def path(W, eta, r):
    if W == 0:
        return f"data/exact/L4_hx0.5_J1_Phi+/eta{eta:g}_r{r:04d}.npz"
    root = "data/exact_mix" if r < 10 else "data/exact_mix_r10"
    return f"{root}/L4_hx0.5_J1_Phi+_W{W:g}/eta{eta:g}_r{r:04d}.npz"


def one(W, eta, r):
    p = path(W, eta, r)
    if not os.path.exists(p):
        raise SystemExit(f"missing file: {p}")
    z = np.load(p, allow_pickle=False)
    t = z["times"]
    assert len(t) == 201 and abs(t[1] - 0.05) < 1e-12 and abs(t[-1] - 10) < 1e-9, p
    assert abs(z["C_ab"][0] - 1) < 1e-12, p
    ef = z["eta_field"]
    assert np.abs(ef).max() <= eta * (1 + 1e-12), p
    J = z["J_bond"] if "J_bond" in z.files else np.ones(len(BONDS))
    assert (W == 0 and np.allclose(J, 1)) or (W > 0 and np.abs(J - 1).max() <= W + 1e-12 and np.ptp(J) > 0), p
    m = t >= 1 - 1e-9
    C0 = np.prod(np.abs(np.cos(2 * np.outer(t, J[EXT]))), axis=1)
    C = z["C_ab"]
    per = flip_score(ef, J, S8)
    return dict(W=W, eta=eta, r=r, rho=C[m].mean() / C0[m].mean(), C_mean=C[m].mean(), C0_mean=C0[m].mean(), frac_ent=(C[m] > EPS).mean(),
                score=sum(per.values()), score_pair=per[A] + per[B], m=min(abs(ef[i]) for i in S8), eta_field=ef)


def table(Ws, eta, rs):
    rows, ref = [], {}
    for W in Ws:
        for r in rs:
            x = one(W, eta, r)
            ef = x.pop("eta_field")
            if r in ref:
                assert np.array_equal(ef, ref[r]), (W, r)      # same on-site landscape for every W
            ref[r] = ef
            rows.append(x)
    return pd.DataFrame(rows)


def se(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def sp(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def sp_ci(x, y, rng, groups=None):
    """percentile interval under resampling of landscapes (groups = landscape label of every point; a landscape is drawn with all its points)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if groups is None:
        groups = np.arange(len(x))
    groups = np.asarray(groups)
    labs = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in labs]
    v = []
    for _ in range(NBOOT):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(labs), len(labs))])
        v.append(sp(x[idx], y[idx]))
    v = np.array(v)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 100 else (float("nan"), float("nan"))


def ref_curve():
    """decile-bin means of (score, rho) of the 100 on-site-only landscapes at eta = 16"""
    P = table((0.0,), 16.0, range(100)).sort_values("score").reset_index(drop=True)
    P["dec"] = np.arange(len(P)) // 10
    c = P.groupby("dec")[["score", "rho"]].mean()
    return P, c.score.to_numpy(), c.rho.to_numpy()


def binned(P):
    b = pd.cut(P.score, BINS, labels=BIN_LABELS)
    return P.groupby(b, observed=False).rho.agg(["count", "mean", "min", "max"])


def onsite_part(eta, rng, xs, ys):
    P = table((0.0,), eta, range(100))
    P["rho_ref"] = np.interp(P.score, xs, ys)
    P["dev"] = P.rho - P.rho_ref
    lo, hi = sp_ci(P.score, P.rho, rng)
    G = pd.DataFrame([dict(eta=eta, W=0.0, n=len(P), rho_mean=P.rho.mean(), rho_se=se(P.rho), frac_ent=P.frac_ent.mean(), score_mean=P.score.mean(),
                           score_min=P.score.min(), score_max=P.score.max(), sp_score=sp(P.score, P.rho), sp_score_lo=lo, sp_score_hi=hi,
                           sp_m=sp(P.m, P.rho), sp_score_pair=sp(P.score_pair, P.rho), dev_mean=P.dev.mean(), dev_se=se(P.dev),
                           absdev_mean=P.dev.abs().mean(), n_rho_ge09=int((P.rho >= 0.9).sum()), n_rho_le03=int((P.rho <= 0.3).sum()))])
    return P, G


def fm(v, nd=2):
    return " / ".join("—" if not np.isfinite(x) else f"{x:.{nd}f}" for x in v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["seen", "eta8", "eta4", "new20"], required=True)
    args = ap.parse_args()
    part = args.part
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    P16, xs, ys = ref_curve()
    P16["rho_ref"] = np.interp(P16.score, xs, ys)
    P16["dev"] = P16.rho - P16.rho_ref
    pd.DataFrame(dict(score=xs, rho=ys)).to_csv(f"{OUT}/ref_curve.csv", index=False)
    b16 = binned(P16)
    pred, L = [], []

    if part == "seen":
        lo, hi = sp_ci(P16.score, P16.rho, rng)
        G = [dict(family="on-site만", eta=16.0, W=0.0, rs="0..99", n=100, rho_mean=P16.rho.mean(), sp_score=sp(P16.score, P16.rho), sp_score_lo=lo, sp_score_hi=hi,
                  sp_m=sp(P16.m, P16.rho), absdev_mean=P16.dev.abs().mean())]
        M = table(W3, 16.0, range(20))
        for W in W3:
            g = M[np.isclose(M.W, W)]
            lo, hi = sp_ci(g.score, g.rho, rng)
            G.append(dict(family="결합 + on-site", eta=16.0, W=W, rs="0..19", n=len(g), rho_mean=g.rho.mean(), sp_score=sp(g.score, g.rho), sp_score_lo=lo, sp_score_hi=hi, sp_m=sp(g.m, g.rho)))
        lo, hi = sp_ci(M.score, M.rho, rng, groups=M.r)
        G.append(dict(family="결합 + on-site", eta=16.0, W=np.nan, rs="0..19", n=len(M), rho_mean=M.rho.mean(), sp_score=sp(M.score, M.rho), sp_score_lo=lo, sp_score_hi=hi, sp_m=sp(M.m, M.rho)))
        G = pd.DataFrame(G)
        pd.concat([P16.assign(part="onsite"), M.assign(part="mixed")]).to_csv(f"{OUT}/seen_perrun.csv", index=False)
        G.to_csv(f"{OUT}/seen_points.csv", index=False)
        L = ["# 공명 점수와 남는 비율 — 예측을 적기 전에 이미 본 자료 (η = 16)", "",
             "| 계열 | W | 지형 | 점 | ρ의 평균 | 순위 상관(공명 점수, ρ) [95%] | 순위 상관(m, ρ) |", "|---|---|---|---|---|---|---|"]
        for _, x in G.iterrows():
            L.append(f"| {x.family} | {'세 W 합침' if not np.isfinite(x.W) else format(x.W, 'g')} | {x.rs} | {int(x.n)} | {x.rho_mean:.3f} | {x.sp_score:.2f} [{x.sp_score_lo:.2f}, {x.sp_score_hi:.2f}] | {x.sp_m:.2f} |")
        L += ["", "기준 곡선 f16 (on-site만, η = 16, 지형 100개를 공명 점수 순으로 열 묶음):", "", "| 묶음 | 공명 점수의 평균 | ρ의 평균 |", "|---|---|---|"]
        L += [f"| {k + 1} | {a:.3f} | {b:.3f} |" for k, (a, b) in enumerate(zip(xs, ys))]
        L += ["", f"곡선에서 벗어난 정도(η = 16 자신): |ρ − f16|의 평균 {P16.dev.abs().mean():.3f}.", "", "공명 점수 구간별 ρ (on-site만, η = 16, 지형 100개):", "",
              "| 공명 점수 | 지형 | ρ의 평균 | 최소 – 최대 |", "|---|---|---|---|"]
        L += [f"| {k} | {int(x['count'])} | {x['mean']:.2f} | {x['min']:.2f} – {x['max']:.2f} |" for k, x in b16.iterrows()]
        # scores at lower detuning follow from the landscapes alone (u = eta_field / 16 of the eta = 16 files); no run at those eta is read here
        us = [np.load(path(0.0, 16.0, r), allow_pickle=False)["eta_field"] / 16.0 for r in range(100)]
        Jone = np.ones(len(BONDS))
        sd = []
        for e in (16.0, 8.0, 4.0):
            sc = np.array([sum(flip_score(e * u, Jone, S8).values()) for u in us])
            f = np.interp(sc, xs, ys)
            sd.append(dict(eta=e, score_mean=sc.mean(), score_min=sc.min(), score_max=sc.max(), frac_beyond=(sc > xs[-1]).mean(), rho_implied_mean=f.mean()))
        SD = pd.DataFrame(sd)
        SD.to_csv(f"{OUT}/seen_scoredist.csv", index=False)
        L += ["", "지형만으로 계산한 공명 점수의 분포와, 기준 곡선을 그대로 적용했을 때의 ρ 평균 (η = 8·4의 실행은 읽지 않았다):", "",
              "| η | 공명 점수: 평균 (최소 – 최대) | 곡선의 마지막 묶음보다 큰 지형의 비율 | f16이 주는 ρ의 평균 |", "|---|---|---|---|"]
        L += [f"| {x.eta:g} | {x.score_mean:.2f} ({x.score_min:.2f} – {x.score_max:.2f}) | {x.frac_beyond:.2f} | {x.rho_implied_mean:.3f} |" for _, x in SD.iterrows()]

    elif part in ("eta8", "eta4"):
        eta = 8.0 if part == "eta8" else 4.0
        P, G = onsite_part(eta, rng, xs, ys)
        P.to_csv(f"{OUT}/{part}_perrun.csv", index=False)
        G.to_csv(f"{OUT}/{part}_points.csv", index=False)
        x = G.iloc[0]
        if part == "eta8":
            pred.append(dict(pred="R1", statement="η = 8, on-site만, 지형 100개: 순위 상관(공명 점수, ρ) ≤ −0.8", observed=f"{x.sp_score:.2f} [{x.sp_score_lo:.2f}, {x.sp_score_hi:.2f}]",
                             verdict="맞음" if x.sp_score <= -0.8 else "어긋남"))
            pred.append(dict(pred="R3a", statement="η = 8: ρ − f16(공명 점수)의 평균이 ±0.1 안 (η = 16의 곡선을 그대로 따른다)", observed=f"{x.dev_mean:+.3f} ± {x.dev_se:.3f}; |차이|의 평균 {x.absdev_mean:.3f}",
                             verdict="맞음" if abs(x.dev_mean) <= 0.1 else "어긋남"))
        else:
            pred.append(dict(pred="R2", statement="η = 4, on-site만, 지형 100개: 순위 상관(공명 점수, ρ) ≤ −0.5", observed=f"{x.sp_score:.2f} [{x.sp_score_lo:.2f}, {x.sp_score_hi:.2f}]",
                             verdict="맞음" if x.sp_score <= -0.5 else "어긋남"))
            pred.append(dict(pred="R3b", statement="η = 4: ρ − f16(공명 점수)의 평균이 ±0.1 안", observed=f"{x.dev_mean:+.3f} ± {x.dev_se:.3f}; |차이|의 평균 {x.absdev_mean:.3f}",
                             verdict="맞음" if abs(x.dev_mean) <= 0.1 else "어긋남"))
        bb = binned(P)
        L = [f"# 공명 점수와 남는 비율 — on-site만, η = {eta:g}, 지형 r 0..99 (시험)", "",
             "| 지형 | ρ의 평균 | 얽혀 있는 시간의 비율 | 공명 점수: 평균 (최소 – 최대) | 순위 상관(공명 점수, ρ) [95%] | 순위 상관(m, ρ) | 순위 상관(쌍의 점수만, ρ) | ρ − f16: 평균 | \\|ρ − f16\\|의 평균 | ρ ≥ 0.9 / ρ ≤ 0.3 |", "|---|---|---|---|---|---|---|---|---|---|",
             f"| {int(x.n)} | {x.rho_mean:.3f} ± {x.rho_se:.3f} | {x.frac_ent:.3f} | {x.score_mean:.2f} ({x.score_min:.2f} – {x.score_max:.2f}) | {x.sp_score:.2f} [{x.sp_score_lo:.2f}, {x.sp_score_hi:.2f}] | "
             f"{x.sp_m:.2f} | {x.sp_score_pair:.2f} | {x.dev_mean:+.3f} ± {x.dev_se:.3f} | {x.absdev_mean:.3f} | {int(x.n_rho_ge09)} / {int(x.n_rho_le03)} |",
             "", "공명 점수 구간별 ρ:", "", f"| 공명 점수 | 지형 (η = {eta:g}) | ρ의 평균 | 최소 – 최대 | η = 16: 지형 | ρ의 평균 |", "|---|---|---|---|---|---|"]
        for k in BIN_LABELS:
            a, c = bb.loc[k], b16.loc[k]
            L.append(f"| {k} | {int(a['count'])} | " + (f"{a['mean']:.2f} | {a['min']:.2f} – {a['max']:.2f}" if a["count"] else "— | —") + f" | {int(c['count'])} | {c['mean']:.2f} |")

    else:  # new20
        rs = range(20, 30)
        P = table((0.0,) + W3, 16.0, rs)
        P.to_csv(f"{OUT}/new20_perrun.csv", index=False)
        r0 = P[P.W == 0].sort_values("r")
        pts = []
        for W in (0.0,) + W3:
            g = P[np.isclose(P.W, W)].sort_values("r")
            lo, hi = sp_ci(g.score, g.rho, rng)
            rec = dict(W=W, n=len(g), rho_mean=g.rho.mean(), rho_se=se(g.rho), frac_ent=g.frac_ent.mean(), sp_score=sp(g.score, g.rho), sp_score_lo=lo, sp_score_hi=hi, sp_m=sp(g.m, g.rho))
            if W > 0:
                d = g.rho.to_numpy() - r0.rho.to_numpy()
                rec.update(sp_rho0=sp(r0.rho, g.rho), d_rho=d.mean(), d_rho_se=se(d))
            pts.append(rec)
        M = P[P.W > 0]
        lo, hi = sp_ci(M.score, M.rho, rng, groups=M.r)
        pts.append(dict(W=np.nan, n=len(M), rho_mean=M.rho.mean(), rho_se=np.nan, frac_ent=M.frac_ent.mean(), sp_score=sp(M.score, M.rho), sp_score_lo=lo, sp_score_hi=hi, sp_m=sp(M.m, M.rho)))
        G = pd.DataFrame(pts)
        G.to_csv(f"{OUT}/new20_points.csv", index=False)
        per = [float(G[np.isclose(G.W, W)].sp_score.iloc[0]) for W in W3]
        pool = float(G[~np.isfinite(G.W)].sp_score.iloc[0])
        nok = sum(v <= -0.7 for v in per)
        pred.append(dict(pred="R4", statement="새 지형 r 20..29, W > 0: 순위 상관(공명 점수, ρ)이 30점을 합쳐 ≤ −0.7이고, 세 W 가운데 둘 이상에서 ≤ −0.7",
                         observed=f"합쳐서 {pool:.2f} [{float(G[~np.isfinite(G.W)].sp_score_lo.iloc[0]):.2f}, {float(G[~np.isfinite(G.W)].sp_score_hi.iloc[0]):.2f}]; W별 {fm(per)}",
                         verdict="맞음" if pool <= -0.7 and nok >= 2 else "어긋남"))
        v = [float(G[np.isclose(G.W, W)].sp_rho0.iloc[0]) for W in W3]
        pred.append(dict(pred="R5", statement="새 지형 r 20..29: 순위 상관(ρ(W = 0), ρ(W)) ≥ 0.7, W = 0.25 / 0.5 / 1 모두 (앞선 시험 T1의 되풀이)", observed=fm(v),
                         verdict="맞음" if all(x >= 0.7 for x in v) else "어긋남"))
        L = ["# 공명 점수와 남는 비율 — 새 지형 r 20..29, η = 16 (시험)", "",
             "| W | 점 | ρ의 평균 | 얽혀 있는 시간의 비율 | 순위 상관(공명 점수, ρ) [95%] | 순위 상관(m, ρ) | 순위 상관(ρ(0), ρ(W)) | ρ(W) − ρ(0) |", "|---|---|---|---|---|---|---|---|"]
        for _, x in G.iterrows():
            w = "W > 0 합침" if not np.isfinite(x.W) else format(x.W, "g")
            c0 = f"{x.sp_rho0:.2f}" if np.isfinite(x.get("sp_rho0", np.nan)) else "—"
            d = f"{x.d_rho:+.3f} ± {x.d_rho_se:.3f}" if np.isfinite(x.get("d_rho", np.nan)) else "—"
            L.append(f"| {w} | {int(x.n)} | {x.rho_mean:.3f} | {x.frac_ent:.3f} | {x.sp_score:.2f} [{x.sp_score_lo:.2f}, {x.sp_score_hi:.2f}] | {x.sp_m:.2f} | {c0} | {d} |")
        L += ["", "지형별 값 (W = 0의 공명 점수가 작은 순서):", "", "| 지형 | 공명 점수: W = 0 | 0.25 | 0.5 | 1 | m | ρ: W = 0 | 0.25 | 0.5 | 1 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in r0.sort_values("score").r:
            x = P[P.r == r].sort_values("W")
            L.append(f"| {int(r)} | " + " | ".join(f"{v:.3f}" for v in x.score) + f" | {x.m.iloc[0]:.2f} | " + " | ".join(f"{v:.2f}" for v in x.rho) + " |")

    if pred:
        PR = pd.DataFrame(pred)
        PR.to_csv(f"{OUT}/{part}_pred.csv", index=False)
        L += ["", "## 예측 대 관찰", "", "| 예측 | 관찰 | 판정 |", "|---|---|---|"] + [f"| {x.pred}: {x.statement} | {x.observed} | {x.verdict} |" for _, x in PR.iterrows()]
    text = "\n".join(L) + "\n"
    open(f"{OUT}/{part}_summary.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()

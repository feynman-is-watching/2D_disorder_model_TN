#!/usr/bin/env python
"""Resonance score against the survival ratio of the pair's entanglement on the 5x5 lattice, with the reference curve of the 4x4
lattice (spec and predictions: data/exact_mix_r10/SCORE_TEST_L5.md). On-site disorder only; existing stage-C exact files.

  python scripts/score_test_L5.py --part check4   # the lattice-general functions reproduce the 4x4 tables of scripts/score_test.py
  python scripts/score_test_L5.py --part prep     # scores of the 5x5 lattice from the landscapes alone (no 5x5 run is read)
  python scripts/score_test_L5.py --part eta16    # 5x5, eta = 16, landscapes r 0..19
  python scripts/score_test_L5.py --part eta4     # 5x5, eta = 4, landscapes r 0..19

Definitions as in scripts/score_test.py, written for any lattice size L:
  rho    time average (t >= 1, 0.05 grid) of the pair concurrence / time average of its commuting limit |cos 2t|^6 (uniform couplings)
  score  for the pair and its six neighbours: average over the configurations of each spin's neighbours of h_x^2 / (h_x^2 + eps^2),
         eps = eta_i + sum_j z_j, summed over the eight spins. The number of neighbours of a spin is whatever the lattice gives.
  f16    reference curve of the 4x4 lattice (data/exact_mix_r10/score/ref_curve.csv, written by scripts/score_test.py)
The landscape of realisation r is shared between the lattices (common random numbers): the eight spins have the same fields on 4x4 and 5x5;
three of the six neighbours have three neighbours on 4x4 and four on 5x5.

Outputs in data/exact_mix_r10/score/: L5_<part>_perrun.csv, L5_<part>_points.csv, L5_<part>_pred.csv, L5_<part>_summary.md.
"""
from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tnent.disorder import landscape
from tnent.lattice import Lattice

OUT = "data/exact_mix_r10/score"
HX, EPS, MASTER_SEED = 0.5, 1e-6, 20261106
NBOOT, SEED = 10000, 20261112
RS = range(20)


class Geo:
    """pair, its six neighbours and the neighbour lists of an L x L open lattice"""

    def __init__(self, L):
        self.lat = Lattice(L)
        self.a, self.b = self.lat.pair()
        self.eight = [self.a, self.b] + sorted((set(self.lat.neighbors(self.a)) | set(self.lat.neighbors(self.b))) - {self.a, self.b})
        assert len(self.eight) == 8
        ra, ca = self.lat.coords(self.a)
        self.rel = {s: (self.lat.coords(s)[0] - ra, self.lat.coords(s)[1] - ca) for s in self.eight}   # position relative to a

    def score(self, eta):
        tot, per = 0.0, {}
        for s in self.eight:
            k = self.lat.degree(s)
            p = sum(HX ** 2 / (HX ** 2 + (eta[s] + sum(z)) ** 2) for z in itertools.product((-1, 1), repeat=k)) / 2 ** k
            per[self.rel[s]] = p
            tot += p
        return tot, per


def rho_of(path, geo, eta):
    z = np.load(path, allow_pickle=False)
    t = z["times"]
    assert len(t) == 201 and abs(t[1] - 0.05) < 1e-12 and abs(t[-1] - 10) < 1e-9, path
    assert abs(z["C_ab"][0] - 1) < 1e-12, path
    assert "J_bond" not in z.files or np.allclose(z["J_bond"], 1), path
    m = t >= 1 - 1e-9
    C0 = np.abs(np.cos(2 * t)) ** 6            # six bonds leave the pair on any L >= 4 lattice with the pair in the interior
    assert len(set(geo.lat.neighbors(geo.a)) - {geo.b}) == 3 and len(set(geo.lat.neighbors(geo.b)) - {geo.a}) == 3
    C = z["C_ab"]
    return C[m].mean() / C0[m].mean(), (C[m] > EPS).mean(), z["eta_field"]


def se(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def sp(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def sp_ci(x, y, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    v = np.array([sp(x[i], y[i]) for i in rng.integers(0, len(x), (NBOOT, len(x)))])
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 100 else (float("nan"), float("nan"))


def scores_from_landscape(geo, eta, r):
    u = landscape(geo.lat, MASTER_SEED, r)
    tot, per = geo.score(eta * u)
    return tot, per, u


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["check4", "prep", "eta16", "eta4"], required=True)
    args = ap.parse_args()
    part = args.part
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    g4, g5 = Geo(4), Geo(5)
    c = pd.read_csv(f"{OUT}/ref_curve.csv")
    xs, ys = c.score.to_numpy(), c.rho.to_numpy()
    L = []

    if part == "check4":
        # the general functions against the frozen 4x4 tables (eta = 16, on-site only, r 0..99)
        ref = pd.read_csv(f"{OUT}/seen_perrun.csv")
        ref = ref[ref.part == "onsite"].sort_values("r")
        d_rho = d_sc = d_u = 0.0
        for _, x in ref.iterrows():
            r = int(x.r)
            rho, _, ef = rho_of(f"data/exact/L4_hx0.5_J1_Phi+/eta16_r{r:04d}.npz", g4, 16.0)
            sc, _ = g4.score(ef)
            sc2, _, u = scores_from_landscape(g4, 16.0, r)
            d_rho, d_sc, d_u = max(d_rho, abs(rho - x.rho)), max(d_sc, abs(sc - x.score), abs(sc2 - x.score)), max(d_u, float(np.abs(16.0 * u - ef).max()))
        D = pd.DataFrame([dict(n=len(ref), max_diff_rho=d_rho, max_diff_score=d_sc, max_diff_field_from_seed=d_u)])
        D.to_csv(f"{OUT}/L5_check4.csv", index=False)
        print(D.to_string(index=False))
        return

    if part == "prep":
        rows = []
        for eta in (16.0, 4.0):
            for r in RS:
                s5, p5, u5 = scores_from_landscape(g5, eta, r)
                s4, p4, u4 = scores_from_landscape(g4, eta, r)
                # same fields on the eight spins of the two lattices
                assert all(abs(u5[s] - u4[t]) < 1e-15 for s in g5.eight for t in g4.eight if g5.rel[s] == g4.rel[t])
                rows.append(dict(eta=eta, r=r, score5=s5, score4=s4, dscore=s5 - s4, rho5_curve=float(np.interp(s5, xs, ys)), rho4_curve=float(np.interp(s4, xs, ys))))
        P = pd.DataFrame(rows)
        P["drho_curve"] = P.rho5_curve - P.rho4_curve
        P.to_csv(f"{OUT}/L5_prep_perrun.csv", index=False)
        L = ["# 5×5의 공명 점수 — 지형만으로 계산한 값 (5×5의 실행은 읽지 않았다)", "",
             "| η | 지형 | 점수(5×5): 평균 (최소 – 최대) | 점수(4×4), 같은 지형 | 5×5 − 4×4: 평균 (최소 – 최대) | \\|차이\\| ≥ 0.05인 지형 | f16이 주는 ρ: 5×5 | 4×4 | 순위 상관(점수 5×5, 점수 4×4) |", "|---|---|---|---|---|---|---|---|---|"]
        for eta, g in P.groupby("eta", sort=False):
            L.append(f"| {eta:g} | {len(g)} | {g.score5.mean():.2f} ({g.score5.min():.2f} – {g.score5.max():.2f}) | {g.score4.mean():.2f} | {g.dscore.mean():+.3f} ({g.dscore.min():+.3f} – {g.dscore.max():+.3f}) | "
                     f"{int((g.dscore.abs() >= 0.05).sum())} | {g.rho5_curve.mean():.3f} | {g.rho4_curve.mean():.3f} | {sp(g.score5, g.score4):.2f} |")
        big = P[(P.eta == 16) & (P.drho_curve.abs() >= 0.04)]
        L += ["", f"η = 16에서 곡선이 0.04 이상의 변화를 예상하는 지형: {', '.join(f'{int(x.r)} ({x.drho_curve:+.3f})' for _, x in big.iterrows())}.",
              "", "η = 16의 지형별 값:", "", "| 지형 | 점수 4×4 | 점수 5×5 | 차이 | f16이 주는 ρ의 차이 (5×5 − 4×4) |", "|---|---|---|---|---|"]
        L += [f"| {int(x.r)} | {x.score4:.3f} | {x.score5:.3f} | {x.dscore:+.3f} | {x.drho_curve:+.3f} |" for _, x in P[P.eta == 16].iterrows()]

    else:
        eta = 16.0 if part == "eta16" else 4.0
        ref4 = pd.read_csv(f"{OUT}/seen_perrun.csv") if eta == 16 else pd.read_csv(f"{OUT}/eta4_perrun.csv")
        ref4 = ref4[(ref4.W == 0) & (ref4.r < 20)].sort_values("r").set_index("r")
        assert len(ref4) == 20
        rows = []
        for r in RS:
            rho, fe, ef = rho_of(f"data/exact/L5_hx0.5_J1_Phi+/eta{eta:g}_r{r:04d}.npz", g5, eta)
            sc, _ = g5.score(ef)
            sc2, _, u = scores_from_landscape(g5, eta, r)
            assert abs(sc - sc2) < 1e-12 and np.abs(eta * u - ef).max() < 1e-12, r        # the file has the landscape of the seed
            s4, _, _ = scores_from_landscape(g4, eta, r)
            assert abs(s4 - ref4.loc[r, "score"]) < 1e-12, r                              # 4x4 score of the frozen table
            rows.append(dict(eta=eta, r=r, rho5=rho, frac_ent5=fe, score5=sc, rho4=ref4.loc[r, "rho"], score4=s4))
        P = pd.DataFrame(rows)
        P["rho5_curve"] = np.interp(P.score5, xs, ys)
        P["dev5"] = P.rho5 - P.rho5_curve
        P["drho"], P["dscore"] = P.rho5 - P.rho4, P.score5 - P.score4
        P["drho_curve"] = P.rho5_curve - np.interp(P.score4, xs, ys)
        P.to_csv(f"{OUT}/L5_{part}_perrun.csv", index=False)
        lo, hi = sp_ci(P.score5, P.rho5, rng)
        lo4, hi4 = sp_ci(P.score4, P.rho4, rng)
        lod, hid = sp_ci(P.dscore, P.drho, rng)
        G = pd.DataFrame([dict(eta=eta, n=len(P), rho5_mean=P.rho5.mean(), rho5_se=se(P.rho5), rho4_mean=P.rho4.mean(), frac_ent5=P.frac_ent5.mean(),
                               sp5=sp(P.score5, P.rho5), sp5_lo=lo, sp5_hi=hi, sp4=sp(P.score4, P.rho4), sp4_lo=lo4, sp4_hi=hi4,
                               dev_mean=P.dev5.mean(), dev_se=se(P.dev5), absdev_mean=P.dev5.abs().mean(),
                               drho_mean=P.drho.mean(), drho_se=se(P.drho), sp_d=sp(P.dscore, P.drho), sp_d_lo=lod, sp_d_hi=hid,
                               sp_d_curve=sp(P.drho_curve, P.drho), sp_cross=sp(P.score4, P.rho5), sp_rho45=sp(P.rho4, P.rho5),
                               n_big=int((P.drho_curve.abs() >= 0.04).sum()),
                               sign_agree=int(((P.drho_curve.abs() >= 0.04) & (np.sign(P.drho) == np.sign(P.drho_curve))).sum()),
                               r_top=int(P.loc[P.drho_curve.abs().idxmax(), "r"]), drho_top_curve=float(P.loc[P.drho_curve.abs().idxmax(), "drho_curve"]),
                               drho_top=float(P.loc[P.drho_curve.abs().idxmax(), "drho"]))])
        G.to_csv(f"{OUT}/L5_{part}_points.csv", index=False)
        x = G.iloc[0]
        pred = []
        if part == "eta16":
            pred.append(dict(pred="L1", statement="5×5, η = 16, 지형 20개: 순위 상관(공명 점수, ρ) ≤ −0.8", observed=f"{x.sp5:.2f} [{x.sp5_lo:.2f}, {x.sp5_hi:.2f}]", verdict="맞음" if x.sp5 <= -0.8 else "어긋남"))
            pred.append(dict(pred="L2", statement="5×5, η = 16: ρ − f16(공명 점수)의 평균이 ±0.1 안 (4×4의 곡선을 그대로 따른다)", observed=f"{x.dev_mean:+.3f} ± {x.dev_se:.3f}; |차이|의 평균 {x.absdev_mean:.3f}",
                             verdict="맞음" if abs(x.dev_mean) <= 0.1 else "어긋남"))
            pred.append(dict(pred="L3a", statement="같은 지형의 5×5 − 4×4: 순위 상관(점수의 차이, ρ의 차이) ≤ −0.5 (지형 20개)", observed=f"{x.sp_d:.2f} [{x.sp_d_lo:.2f}, {x.sp_d_hi:.2f}]",
                             verdict="맞음" if x.sp_d <= -0.5 else "어긋남"))
            ok_b = x.sign_agree >= x.n_big - 1 and x.n_big >= 3 and np.sign(x.drho_top) == np.sign(x.drho_top_curve) and abs(x.drho_top) >= 0.1
            pred.append(dict(pred="L3b", statement="곡선이 0.04 이상의 변화를 예상하는 지형 가운데 하나를 빼고 모두 예상한 방향으로 움직이고, 가장 큰 변화가 예상되는 지형은 그 방향으로 0.1 이상 움직인다",
                             observed=f"{int(x.n_big)}개 중 {int(x.sign_agree)}개가 예상 방향; 지형 {int(x.r_top)}: 예상 {x.drho_top_curve:+.3f}, 관찰 {x.drho_top:+.3f}", verdict="맞음" if ok_b else "어긋남"))
        else:
            pred.append(dict(pred="L4a", statement="5×5, η = 4, 지형 20개: 순위 상관(공명 점수, ρ) ≤ −0.4", observed=f"{x.sp5:.2f} [{x.sp5_lo:.2f}, {x.sp5_hi:.2f}]", verdict="맞음" if x.sp5 <= -0.4 else "어긋남"))
            pred.append(dict(pred="L4b", statement="η = 4, 같은 지형의 5×5 − 4×4: 순위 상관(점수의 차이, ρ의 차이) ≤ −0.3", observed=f"{x.sp_d:.2f} [{x.sp_d_lo:.2f}, {x.sp_d_hi:.2f}]", verdict="맞음" if x.sp_d <= -0.3 else "어긋남"))
        PR = pd.DataFrame(pred)
        PR.to_csv(f"{OUT}/L5_{part}_pred.csv", index=False)
        L = [f"# 5×5에서의 공명 점수와 남는 비율 — on-site만, η = {eta:g}, 지형 r 0..19 (시험)", "",
             "| 지형 | ρ의 평균: 5×5 | 4×4 (같은 지형) | 얽혀 있는 시간의 비율 | 순위 상관(점수, ρ): 5×5 [95%] | 4×4, 같은 지형 [95%] | ρ − f16의 평균 | \\|ρ − f16\\|의 평균 | ρ(5×5) − ρ(4×4) | 순위 상관(점수 차이, ρ 차이) [95%] | 순위 상관(곡선이 주는 ρ 차이, ρ 차이) |",
             "|---|---|---|---|---|---|---|---|---|---|---|",
             f"| {int(x.n)} | {x.rho5_mean:.3f} ± {x.rho5_se:.3f} | {x.rho4_mean:.3f} | {x.frac_ent5:.3f} | {x.sp5:.2f} [{x.sp5_lo:.2f}, {x.sp5_hi:.2f}] | {x.sp4:.2f} [{x.sp4_lo:.2f}, {x.sp4_hi:.2f}] | "
             f"{x.dev_mean:+.3f} ± {x.dev_se:.3f} | {x.absdev_mean:.3f} | {x.drho_mean:+.3f} ± {x.drho_se:.3f} | {x.sp_d:.2f} [{x.sp_d_lo:.2f}, {x.sp_d_hi:.2f}] | {x.sp_d_curve:.2f} |",
             "", f"견줄 값: 순위 상관(4×4의 점수, 5×5의 ρ) = {x.sp_cross:.2f}; 순위 상관(ρ 4×4, ρ 5×5) = {x.sp_rho45:.2f}.",
             "", "지형별 값:", "", "| 지형 | 점수 4×4 | 점수 5×5 | ρ 4×4 | ρ 5×5 | f16(점수 5×5) | ρ 5×5 − f16 | 점수 차이 | ρ 차이 |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {int(y.r)} | {y.score4:.3f} | {y.score5:.3f} | {y.rho4:.3f} | {y.rho5:.3f} | {y.rho5_curve:.3f} | {y.dev5:+.3f} | {y.dscore:+.3f} | {y.drho:+.3f} |" for _, y in P.iterrows()]
        L += ["", "## 예측 대 관찰", "", "| 예측 | 관찰 | 판정 |", "|---|---|---|"] + [f"| {y.pred}: {y.statement} | {y.observed} | {y.verdict} |" for _, y in PR.iterrows()]

    text = "\n".join(L) + "\n"
    open(f"{OUT}/L5_{part}_summary.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()

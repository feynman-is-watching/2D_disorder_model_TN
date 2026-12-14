#!/usr/bin/env python
"""Rule times of the 6x6 / 8x8 PEPS pilot (on-site disorder) against the lattice-wide resonance score
(spec: data/peps_mix/SCORE_PILOT_TEST.md).

  python scripts/pilot_score_test.py --part check4   # the score functions reproduce the stage-C columns on 4x4
  python scripts/pilot_score_test.py --part prep     # scores from the landscapes alone, run counts and censoring; no rule time is related to a score
  python scripts/pilot_score_test.py --part test     # predictions B1-B5

Input (read only; written by scripts/analyze_pilot.py of the on-site pilot): data/peps/pilot/perrun.csv, one row per run with
  t_rule         last output time allowed by the pair rule (cumulative truncation indicator <= 1e-4 and BP-loop pair distance <= 0.075); 10 if never stopped
  trunc_cum_end  cumulative truncation indicator at t = 10 (sum over Trotter steps of the largest discarded weight of that step)
Runs whose t = 0 loop contraction failed (loop_nan > 0 and t_rule = 0) are left out, as in scripts/pilot_rule_stats.py.
Scores (uniform couplings; stage-C definition, scripts/resonance.py): for spin i with d_i neighbours,
  p_i = sum over the neighbour sums m = -d_i, -d_i + 2, ..., d_i of binom(d_i, k) / 2^d_i * h_x^2 / (h_x^2 + (eta_i + m)^2)
  score_all = sum of p_i over every spin of the lattice (N * soft_all_mean of stage C)        <- the primary predictor
  score8    = sum over the pair and its six neighbours (soft_pair_plus_ext_sum of stage C)
  p_max     = largest p_i;  bond_max = largest p_i + p_j over nearest-neighbour bonds
The landscape of realisation r is built from the seed (tnent.disorder.landscape); the pilot files store the same fields.

Outputs in data/peps_mix/score_link/: pilot_<part>_*.csv, pilot_<part>_summary.md.
"""
from __future__ import annotations

import argparse
import os
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from tnent.disorder import landscape
from tnent.lattice import Lattice

OUT = "data/peps_mix/score_link"
HX, MASTER_SEED, NBOOT, SEED = 0.5, 20261106, 10000, 20261112
CELLS = [(6, 16.0), (8, 16.0), (6, 4.0), (8, 4.0), (6, 3.0), (6, 2.0), (8, 2.0), (6, 1.5), (6, 1.0), (8, 1.0), (6, 0.5)]
PRED = ("score_all", "score8", "p_max", "bond_max")


def site_p(eta_i, d):
    return sum(comb(d, k) / 2 ** d * HX ** 2 / (HX ** 2 + (eta_i + (2 * k - d)) ** 2) for k in range(d + 1))


def scores(L, eta, r):
    lat = Lattice(L)
    u = landscape(lat, MASTER_SEED, r)
    p = np.array([site_p(eta * u[i], lat.degree(i)) for i in range(lat.N)])
    a, b = lat.pair()
    eight = sorted({a, b} | set(lat.neighbors(a)) | set(lat.neighbors(b)))
    return dict(score_all=p.sum(), score8=p[eight].sum(), p_max=p.max(), bond_max=max(p[i] + p[j] for i, j in lat.bonds()))


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def spearman_ci(x, y, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    v = np.array([spearman(x[i], y[i]) for i in rng.integers(0, len(x), (NBOOT, len(x)))])
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 100 else (float("nan"), float("nan"))


def load():
    d = pd.read_csv("data/peps/pilot/perrun.csv")
    d = d[(d.L >= 6) & (d.eta > 0)].copy()
    assert not d.duplicated(["L", "eta", "r"]).any() and (d.t_end == 10).all() and (d.D == 8).all()
    d["artefact_t0"] = (d.loop_nan > 0) & (d.t_rule == 0)
    d["censored"] = d.censored.astype(str).str.lower().isin(("true", "1", "1.0"))
    sc = pd.DataFrame([scores(int(x.L), float(x.eta), int(x.r)) for x in d.itertuples()], index=d.index)
    d = pd.concat([d[["L", "eta", "r", "t_rule", "t_tr", "t_bl", "censored", "trunc_cum_end", "artefact_t0"]], sc], axis=1)
    d["log_trunc"] = np.log10(d.trunc_cum_end)
    return d


def fmt(x, nd=2):
    return "—" if not np.isfinite(x) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["check4", "prep", "test"], required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)

    if args.part == "check4":
        C = pd.read_csv("data/exact/perreal/L4_Phi+.csv")
        rows = []
        for eta in (16.0, 8.0, 4.0):
            c = C[C.eta == eta].sort_values("r")
            s = pd.DataFrame([scores(4, eta, int(r)) for r in c.r])
            rows.append(dict(eta=eta, n=len(c), max_diff_all=float(np.abs(s.score_all.to_numpy() - 16 * c.soft_all_mean.to_numpy()).max()),
                             max_diff_pair_ext=float(np.abs(s.score8.to_numpy() - c.soft_pair_plus_ext_sum.to_numpy()).max())))
        D = pd.DataFrame(rows)
        D.to_csv(f"{OUT}/pilot_check4.csv", index=False)
        print(D.to_string(index=False))
        return

    d = load()
    if args.part == "prep":
        g = d.groupby(["L", "eta"]).agg(runs=("r", "size"), left_out=("artefact_t0", "sum"), stopped_before_10=("censored", lambda s: int((~s).sum())),
                                        score_all_min=("score_all", "min"), score_all_mean=("score_all", "mean"), score_all_max=("score_all", "max"),
                                        score8_mean=("score8", "mean"), p_max_mean=("p_max", "mean")).reset_index()
        g["stopped_before_10"] -= g.left_out
        g.to_csv(f"{OUT}/pilot_prep_points.csv", index=False)
        d[["L", "eta", "r", "score_all", "score8", "p_max", "bond_max", "artefact_t0"]].to_csv(f"{OUT}/pilot_prep_perrun.csv", index=False)
        # the lattices share the landscape: how the lattice-wide score changes from 6x6 to 8x8 on the same landscape
        m = d[d.L == 6].merge(d[d.L == 8], on=["eta", "r"], suffixes=("6", "8"))
        cr = m.groupby("eta").apply(lambda x: pd.Series(dict(n=len(x), sp_scores=spearman(x.score_all6, x.score_all8), d_mean=(x.score_all8 - x.score_all6).mean())), include_groups=False).reset_index()
        cr.to_csv(f"{OUT}/pilot_prep_cross.csv", index=False)
        L = ["# 큰 격자 pilot과 격자 전체의 공명 점수 — 지형만으로 계산한 값과 실행 수 (규칙 시각과 점수를 견주지 않았다)", "",
             "| 격자 | η | 실행 | 빼는 실행 (t = 0 수축 실패) | t = 10 전에 규칙이 끝낸 실행 | 격자 전체 점수: 최소 / 평균 / 최대 | 쌍 둘레 점수의 평균 | 한 스핀 점수의 최댓값의 평균 |", "|---|---|---|---|---|---|---|---|"]
        L += [f"| {int(x.L)}×{int(x.L)} | {x.eta:g} | {int(x.runs)} | {int(x.left_out)} | {int(x.stopped_before_10)} | {x.score_all_min:.2f} / {x.score_all_mean:.2f} / {x.score_all_max:.2f} | {x.score8_mean:.2f} | {x.p_max_mean:.2f} |" for x in g.itertuples()]
        L += ["", "같은 지형의 6×6과 8×8 (두 격자가 모두 있는 η):", "", "| η | 지형 | 순위 상관(6×6의 점수, 8×8의 점수) | 8×8 − 6×6의 평균 |", "|---|---|---|---|"]
        L += [f"| {x.eta:g} | {int(x.n)} | {x.sp_scores:.2f} | {x.d_mean:+.2f} |" for x in cr.itertuples()]
        text = "\n".join(L) + "\n"
        open(f"{OUT}/pilot_prep_summary.md", "w").write(text)
        print(text)
        return

    # ---------------------------------------------------------------- test
    d = d[~d.artefact_t0]
    d.to_csv(f"{OUT}/pilot_test_perrun.csv", index=False)
    rows = []
    for L_, eta in CELLS:
        x = d[(d.L == L_) & np.isclose(d.eta, eta)]
        for tgt in ("t_rule", "log_trunc"):
            rec = dict(L=L_, eta=eta, n=len(x), censored=int(x.censored.sum()), target=tgt)
            for p in PRED:
                rec[f"sp_{p}"] = spearman(x[p], x[tgt])
            rec["lo"], rec["hi"] = spearman_ci(x.score_all, x[tgt], rng)
            rows.append(rec)
    G = pd.DataFrame(rows)
    G.to_csv(f"{OUT}/pilot_test_points.csv", index=False)
    # same landscape on the two lattices
    cross = []
    for eta in (16.0, 4.0, 2.0, 1.0):
        m = d[(d.L == 6) & np.isclose(d.eta, eta)].merge(d[(d.L == 8) & np.isclose(d.eta, eta)], on=["eta", "r"], suffixes=("6", "8"))
        ds, dl, dt = m.score_all8 - m.score_all6, m.log_trunc8 - m.log_trunc6, m.t_rule8 - m.t_rule6
        lo, hi = spearman_ci(ds, dl, rng)
        cross.append(dict(eta=eta, n=len(m), sp_dscore_dlogtrunc=spearman(ds, dl), lo=lo, hi=hi, sp_dscore_dtrule=spearman(ds, dt),
                          n_8_earlier=int((dt < 0).sum()), n_same=int((dt == 0).sum()), n_8_later=int((dt > 0).sum())))
    X = pd.DataFrame(cross)
    X.to_csv(f"{OUT}/pilot_test_cross.csv", index=False)

    def g(L_, eta, tgt):
        return G[(G.L == L_) & np.isclose(G.eta, eta) & (G.target == tgt)].iloc[0]

    def ob(x):
        return f"{fmt(x.sp_score_all)} [{fmt(x.lo)}, {fmt(x.hi)}] (지형 {int(x.n)}개)"

    pred = []
    for k, (L_, eta, thr) in (("B1", (6, 16.0, -0.4)), ("B2", (8, 16.0, -0.4))):
        x = g(L_, eta, "t_rule")
        pred.append(dict(pred=k, statement=f"{L_}×{L_}, η = {eta:g}: 순위 상관(격자 전체 점수, 규칙 시각) ≤ {thr:g}".replace("-", "−"), observed=ob(x), verdict="맞음" if x.sp_score_all <= thr else "어긋남"))
    xa, xb = g(6, 4.0, "t_rule"), g(8, 4.0, "t_rule")
    pred.append(dict(pred="B3", statement="η = 4: 같은 순위 상관이 6×6과 8×8 모두에서 ≤ −0.3", observed=f"6×6 {ob(xa)}; 8×8 {ob(xb)}", verdict="맞음" if xa.sp_score_all <= -0.3 and xb.sp_score_all <= -0.3 else "어긋남"))
    xa, xb = g(6, 16.0, "log_trunc"), g(8, 16.0, "log_trunc")
    pred.append(dict(pred="B4", statement="η = 16: 순위 상관(격자 전체 점수, t = 10의 누적 절단 지표)이 6×6과 8×8 모두에서 ≥ +0.5", observed=f"6×6 {ob(xa)}; 8×8 {ob(xb)}",
                     verdict="맞음" if xa.sp_score_all >= 0.5 and xb.sp_score_all >= 0.5 else "어긋남"))
    xc = X[np.isclose(X.eta, 16)].iloc[0]
    pred.append(dict(pred="B5", statement="η = 16, 같은 지형의 8×8 − 6×6: 순위 상관(점수의 차이, 누적 절단 지표의 로그의 차이) ≥ +0.3", observed=f"{fmt(xc.sp_dscore_dlogtrunc)} [{fmt(xc.lo)}, {fmt(xc.hi)}] (지형 {int(xc.n)}개)",
                     verdict="맞음" if xc.sp_dscore_dlogtrunc >= 0.3 else "어긋남"))
    PR = pd.DataFrame(pred)
    PR.to_csv(f"{OUT}/pilot_test_pred.csv", index=False)
    tn = {"t_rule": "규칙 시각", "log_trunc": "t = 10의 누적 절단 지표"}
    L = ["# 큰 격자 pilot의 규칙 시각과 격자 전체의 공명 점수 — 시험 (on-site 무질서, D = 8)", "",
         "순위 상관은 지형에 걸친 값이고, 대괄호는 지형을 재표집한 95% 구간(격자 전체 점수에 대해서만).", "",
         "| 격자 | η | 지형 | t = 10까지 통과 | 대상 | 격자 전체 점수 [95%] | 쌍 둘레 점수 | 한 스핀 점수의 최댓값 | 한 bond 양 끝 점수 합의 최댓값 |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {int(x.L)}×{int(x.L)} | {x.eta:g} | {int(x.n)} | {int(x.censored)} | {tn[x.target]} | {fmt(x.sp_score_all)} [{fmt(x.lo)}, {fmt(x.hi)}] | {fmt(x.sp_score8)} | {fmt(x.sp_p_max)} | {fmt(x.sp_bond_max)} |" for x in G.itertuples()]
    L += ["", "같은 지형의 8×8 − 6×6:", "", "| η | 지형 | 순위 상관(점수의 차이, 누적 절단 지표의 로그의 차이) [95%] | 순위 상관(점수의 차이, 규칙 시각의 차이) | 8×8의 규칙 시각이 이른 / 같은 / 늦은 지형 |", "|---|---|---|---|---|"]
    L += [f"| {x.eta:g} | {int(x.n)} | {fmt(x.sp_dscore_dlogtrunc)} [{fmt(x.lo)}, {fmt(x.hi)}] | {fmt(x.sp_dscore_dtrule)} | {int(x.n_8_earlier)} / {int(x.n_same)} / {int(x.n_8_later)} |" for x in X.itertuples()]
    L += ["", "## 예측 대 관찰", "", "| 예측 | 관찰 | 판정 |", "|---|---|---|"] + [f"| {x.pred}: {x.statement} | {x.observed} | {x.verdict} |" for x in PR.itertuples()]
    text = "\n".join(L) + "\n"
    open(f"{OUT}/pilot_test_summary.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()

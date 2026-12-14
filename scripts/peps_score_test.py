#!/usr/bin/env python
"""Does the PEPS pair trust time follow the resonance score? Existing 4x4, D = 8 runs (spec: data/peps_mix/SCORE_PEPS_TEST.md).

  python scripts/peps_score_test.py --part seen    # what was already known: eta = 16 (which runs break), counts, score ranges
  python scripts/peps_score_test.py --part test    # eta = 4 (predictions P1-P4), eta = 16 (P4 only), eta = 1 and eta = 0 (description)

Input: data/peps_mix/mechanism/allruns_L4_r0-9.csv (scripts/mechanism_mix2.py): one row per PEPS run with the pair trust time
t_tot_loop_pair (loop-corrected pair state against the exact run: |dF| <= 0.01 and trace distance <= 0.02; 10 if never violated),
the break times of the time-evolution error (t_evo_pair) and of the loop-corrected contraction error (t_con_loop_pair), and the
excess half-cut entropy of the exact run at t = 5 (dS5 = S_half(5) minus its commuting-limit value).
Scores: resonance score of the pair and its six neighbours ("score8", the stage-C score generalised to random couplings; function
flip_score of scripts/survival_test.py) and the same sum over all 16 spins ("score16"), from the fields and couplings of each run.

Statistics: rank correlations across the ten landscapes within each W, averaged over the W values of the set ("within-W mean"); the
interval resamples landscapes (a landscape is drawn with all its W). The pooled value over all runs of a set is also given.

Outputs in data/peps_mix/score_link/: <part>_perrun.csv, <part>_points.csv, test_pred.csv, <part>_summary.md.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from survival_test import A, B, BONDS, LAT, S8, flip_score  # noqa: E402

from tnent.disorder import bond_couplings, bond_landscape, landscape  # noqa: E402

OUT = "data/peps_mix/score_link"
MASTER_SEED, NBOOT, SEED = 20261106, 10000, 20261112
RS = range(10)


def exact_path(W, eta, r):
    if W == 0:
        return f"data/exact/L4_hx0.5_J1_Phi+/eta{eta:g}_r{r:04d}.npz"
    for base in ("data/exact_mix", "data/exact_bond"):
        p = f"{base}/L4_hx0.5_J1_Phi+_W{W:g}/eta{eta:g}_r{r:04d}.npz"
        if os.path.exists(p):
            return p
    raise SystemExit(f"no exact file for W = {W:g}, eta = {eta:g}, r = {r}")


def scores(W, eta, r):
    ef = eta * landscape(LAT, MASTER_SEED, r)
    J = bond_couplings(bond_landscape(LAT, MASTER_SEED, r), 1.0, W) if W > 0 else np.ones(len(BONDS))
    z = np.load(exact_path(W, eta, r), allow_pickle=False)           # the run really has these fields and couplings
    assert np.abs(z["eta_field"] - ef).max() < 1e-12, (W, eta, r)
    if W > 0:
        assert np.abs(z["J_bond"] - J).max() < 1e-12, (W, eta, r)
    return sum(flip_score(ef, J, S8).values()), sum(flip_score(ef, J, range(LAT.N)).values())


def load():
    D = pd.read_csv("data/peps_mix/mechanism/allruns_L4_r0-9.csv")
    assert len(D) == 150 and sorted(D.r.unique()) == list(RS)
    sc = [scores(float(x.W), float(x.eta), int(x.r)) for x in D.itertuples()]
    D["score8"], D["score16"] = [s[0] for s in sc], [s[1] for s in sc]
    return D


def sp(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def within_w(D, a, b):
    """mean over W of the rank correlation across landscapes; W values where it is undefined are left out"""
    v = [sp(g[a], g[b]) for _, g in D.groupby("W")]
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def within_w_ci(D, a, b, rng):
    rs = np.array(sorted(D.r.unique()))
    by = {r: D[D.r == r] for r in rs}
    v = []
    for _ in range(NBOOT):
        pick = rng.choice(rs, len(rs))
        X = pd.concat([by[r].assign(r=k) for k, r in enumerate(pick)])     # relabel so that a landscape drawn twice counts twice
        v.append(within_w(X, a, b))
    v = np.array(v)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 100 else (float("nan"), float("nan"))


def row(D, eta, a, b, rng):
    X = D[np.isclose(D.eta, eta)]
    lo, hi = within_w_ci(X, a, b, rng)
    per = {f"W{W:g}": sp(g[a], g[b]) for W, g in X.groupby("W")}
    m = X.groupby("r")[[a, b]].mean()
    return dict(eta=eta, x=a, y=b, n_runs=len(X), within_w=within_w(X, a, b), lo=lo, hi=hi, pooled=sp(X[a], X[b]), by_landscape_mean=sp(m[a], m[b]), **per)


def fmt(x, nd=2):
    return "—" if not np.isfinite(x) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["seen", "test"], required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    D = load()
    L = []

    if args.part == "seen":
        X = D[np.isclose(D.eta, 16)].copy()
        X["rank_score"] = X.groupby("W").score8.rank(ascending=False).astype(int)        # 1 = largest score among the ten landscapes of that W
        X[["family", "W", "eta", "r", "t_tot_loop_pair", "cens_tot_loop_pair", "score8", "score16", "rank_score"]].to_csv(f"{OUT}/seen_perrun.csv", index=False)
        br = X[X.cens_tot_loop_pair == 0].sort_values(["W", "r"])
        cnt = D.groupby("eta").agg(runs=("r", "size"), broke_before_10=("cens_tot_loop_pair", lambda s: int((s == 0).sum())),
                                   score8_min=("score8", "min"), score8_mean=("score8", "mean"), score8_max=("score8", "max")).reset_index()
        cnt.to_csv(f"{OUT}/seen_points.csv", index=False)
        L = ["# PEPS의 쌍 신뢰 시각과 공명 점수 — 예측을 적기 전에 이미 알던 것", "",
             "η = 16 (4×4, D = 8, 지형 r 0..9 × W 0 / 0.25 / 0.5 / 1의 40건): t = 10 전에 쌍 기준을 어긴 실행", "",
             "| W | 지형 | 쌍 신뢰 시각 | 공명 점수 | 그 W의 열 지형 가운데 점수의 순위 (1 = 가장 큼) |", "|---|---|---|---|---|"]
        L += [f"| {x.W:g} | {int(x.r)} | {x.t_tot_loop_pair:.2f} | {x.score8:.3f} | {int(x.rank_score)} |" for x in br.itertuples()]
        top2 = X[X.rank_score <= 2]
        L += ["", f"어긴 실행은 {len(br)}건이고 모두 점수의 순위가 1 또는 2인 지형이다(순위 1·2인 실행 {len(top2)}건 가운데 {int((top2.cens_tot_loop_pair == 0).sum())}건이 어겼다).",
              "", "세기별 실행 수와 공명 점수의 범위(점수는 장과 결합만으로 계산):", "", "| η | 실행 | t = 10 전에 어긴 실행 | 공명 점수: 최소 / 평균 / 최대 |", "|---|---|---|---|"]
        L += [f"| {x.eta:g} | {int(x.runs)} | {int(x.broke_before_10)} | {x.score8_min:.2f} / {x.score8_mean:.2f} / {x.score8_max:.2f} |" for x in cnt.itertuples()]
    else:
        D.to_csv(f"{OUT}/test_perrun.csv", index=False)
        rows = []
        for eta in (4.0, 1.0, 0.0, 16.0):
            for a, b in (("score8", "t_tot_loop_pair"), ("score8", "t_evo_pair"), ("score8", "t_con_loop_pair"), ("dS5", "t_tot_loop_pair"), ("score8", "dS5"),
                         ("score16", "t_tot_loop_pair"), ("score16", "dS5"), ("score16", "t_evo_pair")):
                rows.append(row(D, eta, a, b, rng))
        G = pd.DataFrame(rows)
        G.to_csv(f"{OUT}/test_points.csv", index=False)

        def g(eta, a, b):
            return G[np.isclose(G.eta, eta) & (G.x == a) & (G.y == b)].iloc[0]

        def obs(x):
            return f"{fmt(x.within_w)} [{fmt(x.lo)}, {fmt(x.hi)}]; W별 " + " / ".join(fmt(x[c]) for c in ("W0", "W0.25", "W0.5", "W1") if c in x.index and np.isfinite(x[c])) + f"; {int(x.n_runs)}건을 합치면 {fmt(x.pooled)}"

        pred = []
        x = g(4.0, "score8", "t_tot_loop_pair")
        pred.append(dict(pred="P1", statement="η = 4: 순위 상관(공명 점수, 쌍 신뢰 시각)의 W 평균 ≤ −0.3", observed=obs(x), verdict="맞음" if x.within_w <= -0.3 else "어긋남"))
        x = g(4.0, "score8", "t_evo_pair")
        pred.append(dict(pred="P2", statement="η = 4: 순위 상관(공명 점수, 시간진화 오차의 깨짐 시각)의 W 평균 ≤ −0.3", observed=obs(x), verdict="맞음" if x.within_w <= -0.3 else "어긋남"))
        x = g(4.0, "dS5", "t_tot_loop_pair")
        pred.append(dict(pred="P3", statement="η = 4: 순위 상관(t = 5의 초과 반분할 얽힘, 쌍 신뢰 시각)의 W 평균 ≤ −0.5", observed=obs(x), verdict="맞음" if x.within_w <= -0.5 else "어긋남"))
        x4, x16 = g(4.0, "score8", "dS5"), g(16.0, "score8", "dS5")
        pred.append(dict(pred="P4a", statement="η = 4: 순위 상관(공명 점수, t = 5의 초과 반분할 얽힘)의 W 평균 ≥ +0.3", observed=obs(x4), verdict="맞음" if x4.within_w >= 0.3 else "어긋남"))
        pred.append(dict(pred="P4b", statement="η = 16: 같은 순위 상관의 W 평균 ≥ +0.5", observed=obs(x16), verdict="맞음" if x16.within_w >= 0.5 else "어긋남"))
        PR = pd.DataFrame(pred)
        PR.to_csv(f"{OUT}/test_pred.csv", index=False)
        L = ["# PEPS의 쌍 신뢰 시각과 공명 점수 — 시험 (4×4, D = 8, 지형 r 0..9)", "",
             "순위 상관은 W마다 지형 열 개에 걸쳐 내고 W에 대해 평균한 값이다. 대괄호는 지형을 재표집한 95% 구간.", "",
             "| η | 두 양 | W 평균 [95%] | W별 | 모든 실행을 합친 값 | 지형마다 W를 평균한 뒤의 값 |", "|---|---|---|---|---|---|"]
        name = {"score8": "공명 점수", "score16": "공명 점수(16 스핀)", "t_tot_loop_pair": "쌍 신뢰 시각", "t_evo_pair": "시간진화 오차의 깨짐 시각", "t_con_loop_pair": "수축 오차의 깨짐 시각", "dS5": "t = 5의 초과 반분할 얽힘"}
        for _, x in G.iterrows():
            per = " / ".join(fmt(x[c]) for c in ("W0", "W0.25", "W0.5", "W1") if c in G.columns and np.isfinite(x[c]))
            L.append(f"| {x.eta:g} | {name[x.x]} 대 {name[x.y]} | {fmt(x.within_w)} [{fmt(x.lo)}, {fmt(x.hi)}] | {per} | {fmt(x.pooled)} | {fmt(x.by_landscape_mean)} |")
        L += ["", "## 예측 대 관찰", "", "| 예측 | 관찰 | 판정 |", "|---|---|---|"] + [f"| {x.pred}: {x.statement} | {x.observed} | {x.verdict} |" for x in PR.itertuples()]
        X = D[np.isclose(D.eta, 4)].sort_values(["r", "W"])
        L += ["", "## η = 4의 지형별 값", "", "| 지형 | 공명 점수: W = 0 / 0.25 / 0.5 / 1 | 쌍 신뢰 시각 | 시간진화 오차의 깨짐 시각 | t = 5의 초과 반분할 얽힘 |", "|---|---|---|---|---|"]
        for r, gx in X.groupby("r"):
            L.append(f"| {int(r)} | " + " / ".join(f"{v:.2f}" for v in gx.score8) + " | " + " / ".join(f"{v:.2f}" for v in gx.t_tot_loop_pair) + " | " + " / ".join(f"{v:.2f}" for v in gx.t_evo_pair)
                     + " | " + " / ".join(f"{v:.2f}" for v in gx.dS5) + " |")
    text = "\n".join(L) + "\n"
    open(f"{OUT}/{args.part}_summary.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()

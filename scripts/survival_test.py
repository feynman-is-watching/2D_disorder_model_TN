#!/usr/bin/env python
"""How much of the pair's entanglement survives at strong detuning, against the on-site landscape
(spec and predictions: data/exact_mix_r10/SURVIVAL_TEST.md).

  python scripts/survival_test.py --set train      # landscapes r 0..9, the ones the predictions were built on
  python scripts/survival_test.py --set new        # r 10..19: W = 0 from data/exact (stage C), W > 0 from data/exact_mix_r10
  python scripts/survival_test.py --set onsite80   # r 20..99, on-site disorder only (stage-C files), W = 0

4x4, h_x = 0.5, eta = 16, Bell pair Phi+ on sites (a, b); J_ij = 1 + W u_ij. Exact runs on the 0.05 output grid; everything below
uses the times t >= 1 (181 of them). Each quantity is computed per landscape first; the independent unit is the landscape.

  C(t), F(t)   pair concurrence and fully entangled fraction of the run
  C0(t)        commuting limit (h_x = 0) of the same couplings, closed form: product of |cos 2 J_k t| over the six bonds leaving the pair;
               F0 = (1 + C0) / 2
  rho          survival ratio = time average of C / time average of C0
  m            smallest |eta_i| among the eight spins made of the pair and its six neighbours (from the on-site landscape alone)
  margin       smallest (|eta_i| - sum_j |J_ij|) over the same eight spins: how far the least detuned spin is beyond the reach of its neighbours
  timing       correlation over time of F with F0 of its own coupling landscape, against F0 of the other landscapes of the set (same W)

Outputs in data/exact_mix_r10/survival/: <set>_perrun.csv, <set>_points.csv, <set>_pred.csv, <set>_summary.md.
"""
from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tnent.lattice import Lattice

LAT = Lattice(4)
BONDS = [tuple(x) for x in LAT.bonds()]
A, B = LAT.pair()
EXT = [k for k, (i, j) in enumerate(BONDS) if ((i in (A, B)) != (j in (A, B)))]         # the six bonds leaving the pair
NB = {s: [(j if i == s else i, k) for k, (i, j) in enumerate(BONDS) if s in (i, j)] for s in range(LAT.N)}
S8 = [A, B] + sorted({j for s in (A, B) for j, _ in NB[s]} - {A, B})                     # the pair and its six neighbours
HX, ETA, EPS = 0.5, 16.0, 1e-6
SETS = {"train": (range(0, 10), (0.0, 0.25, 0.5, 1.0)), "new": (range(10, 20), (0.0, 0.25, 0.5, 1.0)), "onsite80": (range(20, 100), (0.0,))}
NBOOT, SEED = 10000, 20261112
OUT = "data/exact_mix_r10/survival"


def path(W, r, which):
    if W == 0:
        return f"data/exact/L4_hx0.5_J1_Phi+/eta16_r{r:04d}.npz"
    root = "data/exact_mix" if which == "train" else "data/exact_mix_r10"
    return f"{root}/L4_hx0.5_J1_Phi+_W{W:g}/eta16_r{r:04d}.npz"


def flip_score(eta, J, sites):
    """Sum over spins and neighbour configurations of w * hx^2 / (hx^2 + eps^2), eps = eta_i + sum_j J_ij z_j (z_j = +-1, equal weights):
    the time-averaged weight with which a spin is rotated by the transverse field (kept for the record; not the primary predictor)."""
    per = {}
    for i in sites:
        js = [J[k] for _, k in NB[i]]
        p = sum(HX ** 2 / (HX ** 2 + (eta[i] + sum(a * b for a, b in zip(js, z))) ** 2) for z in itertools.product((-1, 1), repeat=len(js)))
        per[i] = p / 2 ** len(js)
    return per


def se(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def sp(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def sp_ci(x, y, rng):
    """percentile interval of the Spearman coefficient under resampling of landscapes"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    idx = rng.integers(0, n, (NBOOT, n))
    v = np.array([sp(x[i], y[i]) for i in idx])
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 100 else (float("nan"), float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=list(SETS), required=True)
    args = ap.parse_args()
    which = args.set
    rs, Ws = SETS[which]
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ---------------------------------------------------------------- per landscape
    rows, Fs, F0s, eta_ref = [], {}, {}, {}
    for W in Ws:
        for r in rs:
            p = path(W, r, which)
            if not os.path.exists(p):
                raise SystemExit(f"missing file: {p}")
            z = np.load(p, allow_pickle=False)
            t = z["times"]
            assert len(t) == 201 and abs(t[1] - 0.05) < 1e-12 and abs(t[-1] - 10) < 1e-9, p
            assert abs(z["C_ab"][0] - 1) < 1e-12, p                        # the run starts from the Bell pair
            eta = z["eta_field"]
            assert abs(np.abs(eta).max() / ETA) <= 1 + 1e-12, p
            if r in eta_ref:
                assert np.array_equal(eta, eta_ref[r]), (W, r)            # same on-site landscape for every W
            eta_ref[r] = eta
            J = z["J_bond"] if "J_bond" in z.files else np.ones(len(BONDS))
            assert (W == 0 and np.allclose(J, 1)) or (W > 0 and np.abs(J - 1).max() <= W + 1e-12 and np.ptp(J) > 0), (W, r)
            m = t >= 1 - 1e-9
            C0 = np.prod(np.abs(np.cos(2 * np.outer(t, J[EXT]))), axis=1)
            C, F = z["C_ab"], z["fef_ab"]
            per = flip_score(eta, J, S8)
            per16 = flip_score(eta, J, range(LAT.N))
            Fs[W, r], F0s[W, r] = F[m], (1 + C0[m]) / 2
            rows.append(dict(
                set=which, W=W, r=r, rho=C[m].mean() / C0[m].mean(), C_mean=C[m].mean(), C0_mean=C0[m].mean(), frac_ent=(C[m] > EPS).mean(),
                F_latemax=F[t >= 3 - 1e-9].max(),
                m=min(abs(eta[i]) for i in S8), m_pair=min(abs(eta[i]) for i in (A, B)), m_nbr=min(abs(eta[i]) for i in S8[2:]),
                i_min=int(S8[int(np.argmin([abs(eta[i]) for i in S8]))]),
                margin=min(abs(eta[i]) - sum(abs(J[k]) for _, k in NB[i]) for i in S8),
                score8=sum(per.values()), score_pair=per[A] + per[B], score16=sum(per16.values()), eta_a=eta[A], eta_b=eta[B]))
    P = pd.DataFrame(rows)
    # timing: own coupling landscape against the others of the same W (only meaningful for W > 0, where the couplings differ)
    P["tc_own"], P["tc_other_mean"], P["tc_other_max"] = np.nan, np.nan, np.nan
    for W in Ws:
        for r in rs:
            own = np.corrcoef(Fs[W, r], F0s[W, r])[0, 1]
            oth = [np.corrcoef(Fs[W, r], F0s[W, q])[0, 1] for q in rs if q != r] if W > 0 else [np.nan]
            k = P.index[(P.W == W) & (P.r == r)][0]
            P.loc[k, ["tc_own", "tc_other_mean", "tc_other_max"]] = [own, np.mean(oth), np.max(oth)]
    P["own_is_largest"] = P.tc_own > P.tc_other_max
    P.to_csv(f"{OUT}/{which}_perrun.csv", index=False)

    # ---------------------------------------------------------------- per W
    r0 = P[P.W == 0].sort_values("r")
    pts = []
    for W in Ws:
        g = P[P.W == W].sort_values("r")
        rec = dict(set=which, W=W, n=len(g), rho_mean=g.rho.mean(), rho_se=se(g.rho), frac_ent=g.frac_ent.mean(), C_mean=g.C_mean.mean(), C0_mean=g.C0_mean.mean(),
                   n_rho_ge09=int((g.rho >= 0.9).sum()), n_rho_le03=int((g.rho <= 0.3).sum()))
        for q in ("m", "m_pair", "m_nbr", "margin", "score8", "score_pair", "score16"):
            rec[f"sp_{q}"] = sp(g[q], g.rho)
        rec["sp_m_lo"], rec["sp_m_hi"] = sp_ci(g.m, g.rho, rng)
        if W > 0:
            d = g.rho.to_numpy() - r0.rho.to_numpy()
            rec.update(sp_rho0=sp(r0.rho, g.rho), d_rho=d.mean(), d_rho_se=se(d), absd_mean=np.abs(d).mean(), absd_max=np.abs(d).max(),
                       tc_own=g.tc_own.mean(), tc_other_mean=g.tc_other_mean.mean(), n_own_largest=int(g.own_is_largest.sum()),
                       n_surv=int((g.rho >= 0.3).sum()), n_surv_own_largest=int((g.own_is_largest & (g.rho >= 0.3)).sum()))
            rec["sp_rho0_lo"], rec["sp_rho0_hi"] = sp_ci(r0.rho, g.rho, rng)
        else:
            rec["tc_own"] = g.tc_own.mean()
        nm = g[g.margin >= 1]
        rec.update(n_margin=len(nm), margin_min_rho=(nm.rho.min() if len(nm) else np.nan))
        pts.append(rec)
    G = pd.DataFrame(pts)
    if len(Ws) > 1:
        G.attrs["sp_m_pooled"] = sp(P.m, P.rho)
    G.to_csv(f"{OUT}/{which}_points.csv", index=False)

    # ---------------------------------------------------------------- predictions T1-T5
    def gW(W):
        return G[np.isclose(G.W, W)].iloc[0]

    def fm(v, nd=2):
        return " / ".join("—" if not np.isfinite(x) else f"{x:.{nd}f}" for x in v)

    pred = []
    Wp = [W for W in Ws if W > 0]
    if which in ("train", "new"):
        v = [gW(W).sp_rho0 for W in Wp]
        pred.append(dict(pred="T1", statement="순위 상관(ρ(W = 0), ρ(W)) ≥ 0.7, W = 0.25 / 0.5 / 1 모두", observed=fm(v), verdict="맞음" if all(x >= 0.7 for x in v) else "어긋남"))
        v = [gW(W).sp_m for W in Ws]
        pred.append(dict(pred="T2a", statement="순위 상관(m, ρ(W)) ≥ 0.7, W = 0 / 0.25 / 0.5 / 1 모두", observed=fm(v) + f"; 40개를 합치면 {sp(P.m, P.rho):.2f}",
                         verdict="맞음" if all(x >= 0.7 for x in v) else "어긋남"))
    if which == "onsite80":
        x = gW(0.0)
        pred.append(dict(pred="T2b", statement="on-site만 넣은 지형 80개에서 순위 상관(m, ρ) ≥ 0.75", observed=f"{x.sp_m:.2f} [{x.sp_m_lo:.2f}, {x.sp_m_hi:.2f}]",
                         verdict="맞음" if x.sp_m >= 0.75 else "어긋남"))
    nq = int(G.n_margin.sum())
    lo = float(np.nanmin(G.margin_min_rho)) if nq else float("nan")
    pred.append(dict(pred="T3", statement="여유(margin) ≥ 1인 경우는 모두 ρ ≥ 0.8", observed=(f"해당 {nq}건, 가장 작은 ρ {lo:.2f}" if nq else "해당 0건"),
                     verdict=("맞음" if lo >= 0.8 else "어긋남") if nq else "판정 불가(해당 없음)"))
    if which in ("train", "new"):
        ns, nw = int(sum(gW(W).n_surv for W in Wp)), int(sum(gW(W).n_surv_own_largest for W in Wp))
        pred.append(dict(pred="T4", statement="W > 0에서 ρ ≥ 0.3인 지형의 80% 이상에서, F(t)는 자기 결합 지형의 교환 극한 F0(t)와 가장 높은 시간 상관을 보인다",
                         observed=f"{ns}건 중 {nw}건 ({' / '.join(f'{int(gW(W).n_surv_own_largest)}/{int(gW(W).n_surv)}' for W in Wp)})",
                         verdict=("맞음" if nw >= 0.8 * ns else "어긋남") if ns else "판정 불가(해당 없음)"))
        v = [gW(W).d_rho for W in Wp]
        pred.append(dict(pred="T5", statement="ρ(W) − ρ(W = 0)의 짝지은 평균이 ±0.2 안, W = 0.25 / 0.5 / 1 모두",
                         observed=" / ".join(f"{gW(W).d_rho:+.3f} ± {gW(W).d_rho_se:.3f}" for W in Wp), verdict="맞음" if all(abs(x) <= 0.2 for x in v) else "어긋남"))
    PR = pd.DataFrame(pred)
    PR.to_csv(f"{OUT}/{which}_pred.csv", index=False)

    # ---------------------------------------------------------------- summary
    title = {"train": "기존 지형 r 0..9 (예측의 근거)", "new": "새 지형 r 10..19 (시험)", "onsite80": "on-site만 넣은 지형 r 20..99 (기존 파일, 시험)"}[which]
    L = [f"# 강한 detuning에서 쌍의 얽힘이 남는 비율 — {title}", "",
         "`scripts/survival_test.py`가 만든 표. 4×4, h_x = 0.5, η = 16, t ≥ 1(0.05 격자). ρ = 쌍 concurrence의 시간 평균 ÷ 같은 결합의 교환 극한 값; "
         "m = 쌍과 그 이웃 여섯 스핀 가운데 가장 작은 |η_i|. 정의와 예측은 `data/exact_mix_r10/SURVIVAL_TEST.md`.", "",
         "| W | 지형 | ρ의 평균 | 얽혀 있는 시간의 비율 | ρ ≥ 0.9 / ρ ≤ 0.3인 지형 | 순위 상관(m, ρ) [95%] | 순위 상관(ρ(0), ρ(W)) [95%] | ρ(W) − ρ(0) | 여유 ≥ 1인 지형 (가장 작은 ρ) |", "|---|---|---|---|---|---|---|---|---|"]
    for _, x in G.iterrows():
        c0 = f"{x.sp_rho0:.2f} [{x.sp_rho0_lo:.2f}, {x.sp_rho0_hi:.2f}]" if x.W > 0 and "sp_rho0" in G else "—"
        d = f"{x.d_rho:+.3f} ± {x.d_rho_se:.3f}" if x.W > 0 and "d_rho" in G else "—"
        mg = f"{int(x.n_margin)} ({x.margin_min_rho:.2f})" if x.n_margin else "0"
        L.append(f"| {x.W:g} | {int(x.n)} | {x.rho_mean:.3f} ± {x.rho_se:.3f} | {x.frac_ent:.3f} | {int(x.n_rho_ge09)} / {int(x.n_rho_le03)} | "
                 f"{x.sp_m:.2f} [{x.sp_m_lo:.2f}, {x.sp_m_hi:.2f}] | {c0} | {d} | {mg} |")
    L += ["", "다른 후보 변수와 ρ의 순위 상관(기록용; 주 변수는 m):", "", "| W | 쌍의 두 스핀만 | 이웃 여섯만 | 여유 | 공명 점수(여덟 스핀) | 공명 점수(쌍) | 공명 점수(16 스핀) |", "|---|---|---|---|---|---|---|"]
    for _, x in G.iterrows():
        L.append(f"| {x.W:g} | {x.sp_m_pair:.2f} | {x.sp_m_nbr:.2f} | {x.sp_margin:.2f} | {x.sp_score8:.2f} | {x.sp_score_pair:.2f} | {x.sp_score16:.2f} |")
    if Wp:
        L += ["", "시간 무늬(W > 0): F(t)와 교환 극한 F0(t)의 시간 상관", "", "| W | 자기 결합 지형 | 다른 지형(평균) | 자기 지형이 가장 높은 지형 | 그 가운데 ρ ≥ 0.3인 지형 |", "|---|---|---|---|---|"]
        for W in Wp:
            x = gW(W)
            L.append(f"| {W:g} | {x.tc_own:.3f} | {x.tc_other_mean:.3f} | {int(x.n_own_largest)}/{int(x.n)} | {int(x.n_surv_own_largest)}/{int(x.n_surv)} |")
    L += ["", "## 예측 대 관찰" if which != "train" else "## 같은 기준을 기존 지형에 적용한 값 (예측의 근거; 시험이 아니다)", "", "| 예측 | 관찰 | 판정 |", "|---|---|---|"]
    for _, x in PR.iterrows():
        L.append(f"| {x.pred}: {x.statement} | {x.observed} | {x.verdict} |")
    L += ["", "## 지형별 값", "", "| W | 지형 | ρ | m (그 스핀) | 쌍의 |η|: a, b | 여유 | 얽혀 있는 시간의 비율 | 시간 상관: 자기 / 다른 지형 최대 |", "|---|---|---|---|---|---|---|---|"]
    show = P if which != "onsite80" else P.sort_values("m")
    for _, x in show.iterrows():
        tc = f"{x.tc_own:.2f} / {x.tc_other_max:.2f}" if x.W > 0 else f"{x.tc_own:.2f} / —"
        L.append(f"| {x.W:g} | {int(x.r)} | {x.rho:.3f} | {x.m:.2f} ({int(x.i_min)}) | {abs(x.eta_a):.2f}, {abs(x.eta_b):.2f} | {x.margin:+.2f} | {x.frac_ent:.3f} | {tc} |")
    text = "\n".join(L) + "\n"
    open(f"{OUT}/{which}_summary.md", "w").write(text)
    print(text if which != "onsite80" else "\n".join(L[:20] + ["..."] + [l for l in L if l.startswith("| T")]))


if __name__ == "__main__":
    main()

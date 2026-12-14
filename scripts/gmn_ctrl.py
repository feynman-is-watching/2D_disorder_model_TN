#!/usr/bin/env python
"""Bell-less control against the runs with the Bell pair: GMN of the regions around the pair (spec: data/exact_mix/GMN_CTRL.md).

  python scripts/gmn_ctrl.py                                   # eta = 16, W in {0, 0.25, 0.5, 1}, landscapes r 0..9
  python scripts/gmn_ctrl.py --eta 0 --W 0.25 0.5 1 --rs 0 1 2 3 4 --outdir scratch/gmn_ctrl_dry   # dry run on files that existed before

Reads the stored GMN (0.25 grid) of the exact 4x4 files with the pair (bell = Phi+) and without it (bell = none) for the same
(W, eta, landscape r), h_x = 0.5. Everything is computed per landscape first and averaged afterwards; the independent unit is the
landscape. Outputs (in --outdir, default data/exact_mix/gmn): ctrl_perrun.csv, ctrl_points.csv, ctrl_pred.csv, ctrl_pairconc.csv,
ctrl_curves.csv, ctrl_summary.md.

Definitions (as in data/exact_mix/GMN_POST.md, section 3): times on the 0.25 grid with t >= 1 (37 of them);
G_max = largest GMN, G_frac = fraction of those times with GMN > 1e-6, G_mean = time average; g025 = value at t = 0.25.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

IDX = np.arange(0, 201, 5)          # 0.25 grid
LATE = IDX[IDX >= 20]               # t >= 1
I025 = 5
EPS = 1e-6
REGS = ("tri", "plaq", "line4")
REG_KO = {"tri": "3-사이트", "plaq": "2×2", "line4": "4-사이트 직선"}
A, B = 5, 6                         # the pair on 4x4
QS = ("gmax", "gfrac", "gmean")
NBOOT, SEED = 10000, 20261112
RMIN = 1e-4                         # no ratio R when the mean with the pair is below this (numerical floor of the SDP)


def path(W, eta, r, bell):
    e = f"{eta:g}"
    if W == 0:
        return f"data/exact/L4_hx0.5_J1_{bell}/eta{e}_r{r:04d}.npz"
    for base in ("data/exact_mix", "data/exact_bond"):
        p = f"{base}/L4_hx0.5_J1_{bell}_W{W:g}/eta{e}_r{r:04d}.npz"
        if os.path.exists(p):
            return p
    return None


def se(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def pm(m, s, nd=3):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def spear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def corr(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eta", type=float, default=16.0)
    ap.add_argument("--W", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    ap.add_argument("--rs", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--outdir", default="data/exact_mix/gmn")
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    eta = args.eta

    # ---------------------------------------------------------------- per landscape
    rows, curves, pc = [], [], []
    for W in args.W:
        for r in args.rs:
            pb, pn = path(W, eta, r, "Phi+"), path(W, eta, r, "none")
            if pb is None or pn is None or not (os.path.exists(pb) and os.path.exists(pn)):
                if args.allow_missing:
                    continue
                raise SystemExit(f"missing file for W = {W:g}, eta = {eta:g}, r = {r}: {pb} / {pn}")
            b, n = np.load(pb, allow_pickle=False), np.load(pn, allow_pickle=False)
            mb, mn = json.loads(str(b["meta"])), json.loads(str(n["meta"]))
            # same landscape, same grid, same regions; the control really has no Bell pair
            assert np.array_equal(b["times"], n["times"]) and len(b["times"]) == 201, (W, r)
            assert np.array_equal(b["eta_field"], n["eta_field"]), (W, r)
            if "J_bond" in b.files or "J_bond" in n.files:
                assert np.array_equal(b["J_bond"], n["J_bond"]), (W, r)
            assert mb["regions"] == mn["regions"] and mb["pair"] == mn["pair"] == [A, B], (W, r)
            assert mb["bell"] == "Phi+" and mn["bell"] in (None, "none"), (W, r, mb["bell"], mn["bell"])
            assert abs(n["C_ab"][0]) < 1e-12 and abs(b["C_ab"][0] - 1) < 1e-12, (W, r)
            t = b["times"]
            for reg in REGS:
                gb, gn = b[f"gmn_{reg}"], n[f"gmn_{reg}"]
                for g in (gb, gn):
                    assert np.array_equal(np.flatnonzero(np.isfinite(g)), IDX), (W, r, reg)
                xb, xn = gb[LATE], gn[LATE]
                posb, posn = xb > EPS, xn > EPS
                ib, i_n = int(np.argmax(xb)), int(np.argmax(xn))
                rows.append(dict(
                    W=W, eta=eta, r=r, region=reg,
                    gmax_B=xb.max(), gmax_N=xn.max(), gfrac_B=posb.mean(), gfrac_N=posn.mean(), gmean_B=xb.mean(), gmean_N=xn.mean(),
                    g025_B=gb[I025], g025_N=gn[I025],
                    n_both=int((posb & posn).sum()), n_onlyB=int((posb & ~posn).sum()), n_onlyN=int((~posb & posn).sum()),
                    tcorr=(corr(xb, xn) if xb.max() > EPS and xn.max() > EPS else float("nan")),   # undefined when one curve is zero
                    t_maxB=t[LATE][ib], gN_at_tmaxB=xn[ib], t_maxN=t[LATE][i_n], gB_at_tmaxN=xb[i_n]))
                for k in IDX:
                    curves.append(dict(W=W, eta=eta, r=r, region=reg, t=t[k], gmn_B=gb[k], gmn_N=gn[k]))
            # by-product (description only): concurrence of the pair's first spin with a spin outside the pair, t >= 1 (0.05 grid)
            m = t >= 1 - 1e-9
            rec = dict(W=W, eta=eta, r=r)
            for tag, z in (("B", b), ("N", n)):
                Ca = z["C_a"].copy()
                Ca[:, [A, B]] = 0.0
                Cm = Ca[m]
                i = np.unravel_index(int(np.argmax(Cm)), Cm.shape)
                rec.update({f"Ca_max_{tag}": Cm.max(), f"t_{tag}": t[m][i[0]], f"j_{tag}": int(i[1]),
                            f"Ca_frac_{tag}": (Cm.max(axis=1) > EPS).mean(), f"Cab_max_{tag}": z["C_ab"][m].max(),
                            f"Cab_mean_{tag}": z["C_ab"][m].mean()})
                if tag == "B":
                    iB = i
            CaN = n["C_a"].copy()
            CaN[:, [A, B]] = 0.0
            rec["CaN_at_B"] = CaN[m][iB]            # control value at the time and partner of the maximum with the pair
            pc.append(rec)
    P = pd.DataFrame(rows)
    for q in QS + ("g025",):
        P[f"d_{q}"] = P[f"{q}_B"] - P[f"{q}_N"]
    P.to_csv(f"{args.outdir}/ctrl_perrun.csv", index=False)
    pd.DataFrame(curves).to_csv(f"{args.outdir}/ctrl_curves.csv", index=False)
    PC = pd.DataFrame(pc)
    PC.to_csv(f"{args.outdir}/ctrl_pairconc.csv", index=False)

    # ---------------------------------------------------------------- per (W, region)
    rng = np.random.default_rng(SEED)
    pts = []
    for (W, reg), g in P.groupby(["W", "region"], sort=False):
        g = g.sort_values("r")
        nL = len(g)
        idx = rng.integers(0, nL, (NBOOT, nL))
        rec = dict(W=W, eta=eta, region=reg, n=nL)
        for q in QS + ("g025",):
            xb, xn = g[f"{q}_B"].to_numpy(), g[f"{q}_N"].to_numpy()
            d = xb - xn
            rec.update({f"{q}_B": xb.mean(), f"{q}_B_se": se(xb), f"{q}_N": xn.mean(), f"{q}_N_se": se(xn),
                        f"d_{q}": d.mean(), f"d_{q}_se": se(d), f"nge_{q}": int((d >= -EPS).sum())})
            if q != "g025":
                has = xb.mean() > RMIN
                R = xn.mean() / xb.mean() if has else float("nan")
                bm, nm = xb[idx].mean(axis=1), xn[idx].mean(axis=1)
                ok = bm > 0
                Rb = nm[ok] / bm[ok]
                lo, hi = (np.percentile(Rb, [2.5, 97.5]) if has and ok.sum() > 100 else (float("nan"), float("nan")))
                rec.update({f"R_{q}": R, f"R_{q}_lo": lo, f"R_{q}_hi": hi, f"R_{q}_nodenom": float((~ok).mean()),
                            f"rho_{q}": spear(xn, xb)})
        nb, ob, on = g.n_both.sum(), g.n_onlyB.sum(), g.n_onlyN.sum()
        rec.update(n_both=int(nb), n_onlyB=int(ob), n_onlyN=int(on),
                   frac_N_in_B=(nb / (nb + on) if nb + on > 0 else float("nan")),
                   frac_B_in_N=(nb / (nb + ob) if nb + ob > 0 else float("nan")),
                   tcorr_mean=float(np.nanmean(g.tcorr)) if g.tcorr.notna().any() else float("nan"), tcorr_n=int(g.tcorr.notna().sum()),
                   n_posB=int((g.gmax_B > EPS).sum()), n_posN=int((g.gmax_N > EPS).sum()),
                   atpeak_B=g.gmax_B.mean(), atpeak_N=g.gN_at_tmaxB.mean())
        pts.append(rec)
    G = pd.DataFrame(pts)
    G.to_csv(f"{args.outdir}/ctrl_points.csv", index=False)

    # ---------------------------------------------------------------- expectations K1-K6 (2x2 region; W > 0)
    def row(W, reg="plaq"):
        x = G[(G.W == W) & (G.region == reg)]
        return x.iloc[0] if len(x) else None

    Ws = [W for W in args.W if W > 0 and row(W) is not None]
    pred = []

    def add(k, text, obs, ok):
        pred.append(dict(pred=k, statement=text, observed=obs, verdict=ok))

    def fm(vals, nd=2):
        return " / ".join("—" if not np.isfinite(v) else f"{v:.{nd}f}" for v in vals)

    if Ws:
        r_mean = [row(W).R_gmean for W in Ws]
        r_max = [row(W).R_gmax for W in Ws]
        k1 = all(np.isfinite(a) and np.isfinite(b) and a >= 0.5 and b >= 0.5 for a, b in zip(r_mean, r_max))
        add("K1", "R(G_mean) ≥ 0.5이고 R(G_max) ≥ 0.5 (세 W 모두)", f"R(G_mean) {fm(r_mean)}; R(G_max) {fm(r_max)}", "맞음" if k1 else "어긋남")
        r0 = row(0.0).R_gmax if row(0.0) is not None else float("nan")
        nk2 = sum(1 for v in r_max if np.isfinite(v) and np.isfinite(r0) and v > r0)
        add("K2", "R(G_max)가 세 W 가운데 둘 이상에서 고른 결합의 값보다 크다",
            f"R(G_max) {fm(r_max)}, 고른 결합 {r0:.2f}: {len(Ws)}개 중 {nk2}개",
            ("맞음" if nk2 >= 2 else "어긋남") if np.isfinite(r0) else "판정 불가")
        d_mean = [row(W).d_gmean for W in Ws]
        d_frac = [row(W).d_gfrac for W in Ws]
        k3 = all(a >= 0 and b >= 0 for a, b in zip(d_mean, d_frac))
        add("K3", "G_mean과 G_frac의 짝지은 차이(쌍 있음 − 대조군)의 평균이 0 이상 (세 W 모두)",
            "G_mean " + " / ".join(f"{row(W).d_gmean:+.4f} ± {row(W).d_gmean_se:.4f}" for W in Ws)
            + "; G_frac " + " / ".join(f"{row(W).d_gfrac:+.3f} ± {row(W).d_gfrac_se:.3f}" for W in Ws), "맞음" if k3 else "어긋남")
        ov = [row(W).frac_N_in_B for W in Ws]
        k4 = all(np.isfinite(v) and v >= 0.7 for v in ov)
        add("K4", "대조군의 GMN이 0보다 큰 시각의 70% 이상이 쌍 있는 실행에서도 0보다 큰 시각 (세 W 모두)",
            fm(ov) + " (" + " / ".join(f"{int(row(W).n_both + row(W).n_onlyN)}개 중 {int(row(W).n_both)}개" for W in Ws) + ")",
            "맞음" if k4 else ("판정 불가" if not all(np.isfinite(v) for v in ov) else "어긋남"))
        rho = [row(W).rho_gmean for W in Ws]
        k5 = all(np.isfinite(v) and v >= 0.7 for v in rho)
        add("K5", "지형별 G_mean의 순위 상관(대조군 대 쌍 있음) ≥ 0.7 (세 W 모두)", fm(rho), "맞음" if k5 else "어긋남")
        if eta > 0:
            nin = ntot = 0
            dmax = 0.0
            for W in Ws:
                for r in range(5):
                    p0 = path(W, 0.0, r, "none")
                    x = P[(P.W == W) & (P.r == r) & (P.region == "plaq")]
                    if p0 is None or not os.path.exists(p0) or not len(x):
                        continue
                    d = abs(float(x.g025_N.iloc[0]) - float(np.load(p0, allow_pickle=False)["gmn_plaq"][I025]))
                    ntot += 1
                    nin += d <= 0.01
                    dmax = max(dmax, d)
            add("K6", "t = 0.25의 대조군 값이 η = 0의 대조군 값과 0.01 안으로 같은 쌍이 15쌍 중 13쌍 이상 (지형 r 0..4)",
                f"{ntot}쌍 중 {nin}쌍; 가장 큰 차이 {dmax:.4f}", ("맞음" if nin >= 13 else "어긋남") if ntot == 15 else "판정 불가")
        # reading rule fixed before the run
        if k1:
            reading = "K1이 세 W 모두에서 맞았다 → 'η = 16에 남는 2×2 GMN의 절반 이상은 Bell 쌍 없이도 생긴다'"
        elif any(np.isfinite(v) and v <= 0.25 for v in r_mean):
            reading = "R(G_mean) ≤ 0.25인 W가 있다 → 그 W에서는 '쌍이 있어야 생긴다': W = " + ", ".join(f"{W:g}" for W, v in zip(Ws, r_mean) if np.isfinite(v) and v <= 0.25)
        else:
            reading = "그 사이 → '섞여 있다'"
    else:
        reading = "W > 0인 그룹이 없다"
    PR = pd.DataFrame(pred)
    PR.to_csv(f"{args.outdir}/ctrl_pred.csv", index=False)

    # ---------------------------------------------------------------- summary
    L = [f"# Bell 쌍 없는 대조군 대 쌍이 있는 실행: 영역의 GMN (4×4, h_x = 0.5, η = {eta:g})", "",
         f"`scripts/gmn_ctrl.py`가 만든 표. 0.25 격자의 t ≥ 1(37개 시각), 지형 평균 ± 표준오차. 정의와 예상은 `data/exact_mix/GMN_CTRL.md`.", ""]
    for reg in REGS:
        L += [f"## {REG_KO[reg]} 영역", "",
              "| W | 지형 | 양 | 쌍 있음 | 대조군 | 짝지은 차이 | 쌍 있는 쪽이 크거나 같은 지형 | 비 R [95% 구간] | 순위 상관 |", "|---|---|---|---|---|---|---|---|---|"]
        for _, x in G[G.region == reg].iterrows():
            for q, name, nd in (("gmax", "최댓값", 3), ("gfrac", "0보다 큰 시각의 비율", 3), ("gmean", "시간 평균", 4)):
                L.append(f"| {x.W:g} | {int(x.n)} | {name} | {pm(x[f'{q}_B'], x[f'{q}_B_se'], nd)} | {pm(x[f'{q}_N'], x[f'{q}_N_se'], nd)} | "
                         f"{x[f'd_{q}']:+.{nd}f} ± {x[f'd_{q}_se']:.{nd}f} | {int(x[f'nge_{q}'])}/{int(x.n)} | "
                         f"{x[f'R_{q}']:.2f} [{x[f'R_{q}_lo']:.2f}, {x[f'R_{q}_hi']:.2f}] | {x[f'rho_{q}']:.2f} |")
        L += ["", "| W | GMN > 0인 지형 (쌍 있음 / 대조군) | 대조군이 0보다 큰 시각 가운데 쌍 있는 실행도 0보다 큰 비율 | 그 반대 | 시간 상관의 평균 (지형 수) | t = 0.25: 쌍 있음 | 대조군 | 쌍 있는 실행의 최대 시각에서: 쌍 있음 | 대조군 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for _, x in G[G.region == reg].iterrows():
            L.append(f"| {x.W:g} | {int(x.n_posB)} / {int(x.n_posN)} | {x.frac_N_in_B:.2f} ({int(x.n_both + x.n_onlyN)}개 중 {int(x.n_both)}개) | "
                     f"{x.frac_B_in_N:.2f} ({int(x.n_both + x.n_onlyB)}개 중 {int(x.n_both)}개) | {x.tcorr_mean:.2f} ({int(x.tcorr_n)}) | "
                     f"{pm(x.g025_B, x.g025_B_se)} | {pm(x.g025_N, x.g025_N_se)} | {x.atpeak_B:.3f} | {x.atpeak_N:.3f} |")
        L.append("")
    L += ["## 예상 대 관찰 (2×2 영역; 정식 검정이 아니다)", "", "| 예상 | 관찰 | 판정 |", "|---|---|---|"]
    for _, x in PR.iterrows():
        L.append(f"| {x.pred}: {x.statement} | {x.observed} | {x.verdict} |")
    L += ["", f"읽는 법(실행 전에 정함): {reading}.", "",
          "## 부산물: 쌍의 첫 스핀과 쌍 밖 스핀 사이의 concurrence (t ≥ 1, 0.05 격자; 서술만)", "",
          "| W | 쌍 있음: 최댓값의 지형 평균 (가장 큰 지형) | 대조군: 최댓값의 지형 평균 (가장 작은 – 가장 큰 지형) | 쌍 있는 실행의 최대 시각·상대에서 대조군의 값 (평균) | 대조군의 쌍 자리 concurrence C_ab 최댓값 (평균) |",
          "|---|---|---|---|---|"]
    for W, g in PC.groupby("W", sort=False):
        L.append(f"| {W:g} | {g.Ca_max_B.mean():.3f} ({g.Ca_max_B.max():.3f}) | {g.Ca_max_N.mean():.3f} ({g.Ca_max_N.min():.3f} – {g.Ca_max_N.max():.3f}) | "
                 f"{g.CaN_at_B.mean():.3f} | {g.Cab_max_N.mean():.3f} |")
    L += ["", "대조군에서는 첫 스핀이 처음에 순수 상태라 ZZ 결합만으로 이웃과 얽힌다. 쌍이 있으면 교환 극한에서 이 값이 0이다. 기작이 달라 이 표로 '배경의 효과'인지를 가릴 수 없다(명세 6절).", ""]
    text = "\n".join(L).replace("nan [nan, nan]", "—").replace(" nan ", " — ").replace("nan (", "— (")
    open(f"{args.outdir}/ctrl_summary.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()

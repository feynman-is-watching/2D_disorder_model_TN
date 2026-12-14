#!/usr/bin/env python
"""Pre-registered analysis of the step-C strengthening sweep (spec: data/exact_rt/SWEEP_C2.md).

Primary observable: F(pi/2), the pair's LU-optimised Bell fidelity at exactly t = pi/2 (column fef_grid1 of the
per-realisation CSVs, whose grid contains pi/2). Secondary: window peak fef_peak1, concurrence C_pi2, revivals 2 and 3.
eta_c is the linear-interpolation crossing of 0.5 by the mean F (and by the fraction F > 0.5) on the grid {1, 1.5, 2, 3}.
Bootstrap resamples realisation indices jointly for all eta and both lattices; resamples without a crossing are counted
and reported, never dropped silently.

  python scripts/stats_C2.py data/exact_rt/perreal --out data/exact_rt/stats_C2.csv --md report/C2_stats.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

GRID = [1.0, 1.5, 2.0, 3.0]
LEVEL = 0.5


def cross(x, y, level):
    x, y = np.asarray(x, float), np.asarray(y, float)
    for i in range(len(x) - 1):
        if (y[i] - level) * (y[i + 1] - level) <= 0 and y[i] != y[i + 1]:
            return x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
    return np.nan


def clopper_pearson(k, n, alpha=0.05):
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def wide(df, col, etas):
    w = df[df.eta.isin(etas)].pivot(index="r", columns="eta", values=col)
    return w.dropna()


def eta_c(W, mode):
    etas = np.array(W.columns, float)
    y = W.mean(axis=0).values if mode == "mean" else (W > LEVEL).mean(axis=0).values
    return cross(etas, y, LEVEL)


def boot_pair(W4, W5, mode, B, rng):
    """Joint bootstrap over the common realisation index of eta_c(4), eta_c(5) and the relative difference."""
    A4, A5 = W4.values, W5.values
    n = A4.shape[0]
    e4 = np.empty(B); e5 = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        e4[b] = eta_c(pd.DataFrame(A4[idx], columns=W4.columns), mode)
        e5[b] = eta_c(pd.DataFrame(A5[idx], columns=W5.columns), mode)
    rel = (e5 - e4) / e4
    ok = np.isfinite(rel)
    out = {"n_boot": B, "frac_no_crossing": float(1 - ok.mean())}
    if ok.sum() > 10:
        out["eta_c4_ci"] = list(np.percentile(e4[np.isfinite(e4)], [2.5, 97.5]))
        out["eta_c5_ci"] = list(np.percentile(e5[np.isfinite(e5)], [2.5, 97.5]))
        out["rel_ci"] = list(np.percentile(rel[ok], [2.5, 97.5]))
    return out


def boot_single(W, mode, B, rng):
    A = W.values; n = A.shape[0]
    e = np.array([eta_c(pd.DataFrame(A[rng.integers(0, n, n)], columns=W.columns), mode) for _ in range(B)])
    ok = np.isfinite(e)
    return {"ci": list(np.percentile(e[ok], [2.5, 97.5])) if ok.sum() > 10 else [np.nan, np.nan], "frac_no_crossing": float(1 - ok.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("perreal_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--min-n", type=int, default=5, help="minimum common realisations for the L4/L5 comparison")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    D = Path(args.perreal_dir)
    sets = {f.stem: pd.read_csv(f) for f in sorted(D.glob("L*_*.csv"))}
    rows, J = [], {"spec": "data/exact_rt/SWEEP_C2.md", "grid": GRID, "level": LEVEL, "primary": "fef_grid1 = F(pi/2)"}
    md = ["# 보강 계산 C2 통계 (scripts/stats_C2.py; 사전 등록 data/exact_rt/SWEEP_C2.md)\n",
          f"일차 관측량 F(π/2) = 정확히 t = π/2에서의 쌍 LU-Bell fidelity. η_c는 격자 {GRID}에서 평균 F(또는 비율 F > 0.5)가 0.5를 지나는 점의 선형 보간. "
          f"bootstrap {args.boot}회, 실현 r을 η·L에 걸쳐 함께 재표집.\n"]
    # ---------------- per set, per eta
    md.append("## 1. η별 요약 (전체 실현)\n\n| 세트 | η | n | mean F(π/2) | SE | 비율 F>0.5 [95% CI] | mean peak F | mean C(π/2) | mean F(π) | mean F(3π/2) |\n|---|---|---|---|---|---|---|---|---|---|")
    for name, df in sets.items():
        for eta, g in df.groupby("eta"):
            n = len(g); k = int((g.fef_grid1 > LEVEL).sum()); lo, hi = clopper_pearson(k, n)
            row = {"set": name, "eta": eta, "n": n, "F_mean": g.fef_grid1.mean(), "F_se": g.fef_grid1.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                   "frac": k / n, "frac_lo": lo, "frac_hi": hi, "peak_mean": g.fef_peak1.mean(), "C_pi2_mean": g.C_pi2.mean(),
                   "F_rev2_mean": g.fef_grid2.mean(), "F_rev3_mean": g.fef_grid3.mean()}
            rows.append(row)
            md.append(f"| {name} | {eta:g} | {n} | {row['F_mean']:.4f} | {row['F_se']:.4f} | {row['frac']:.2f} [{lo:.2f}, {hi:.2f}] | {row['peak_mean']:.4f} | {row['C_pi2_mean']:.4f} | {row['F_rev2_mean']:.4f} | {row['F_rev3_mean']:.4f} |")
    # ---------------- eta_c per set (all realisations of that set)
    md.append("\n## 2. η_c (세트별, 전체 실현; 격자 {1, 1.5, 2, 3})\n\n| 세트 | n | η_c(mean F) [95% CI] (교차 없는 표본 비율) | η_c(비율) [95% CI] (교차 없는 비율) |\n|---|---|---|---|")
    J["eta_c"] = {}
    for name, df in sets.items():
        W = wide(df, "fef_grid1", GRID)
        if W.shape[1] < len(GRID) or W.shape[0] < args.min_n:
            md.append(f"| {name} | {W.shape[0]} | 자료 부족 (η {sorted(W.columns)}) | |")
            continue
        res = {}
        for mode in ("mean", "frac"):
            res[mode] = {"point": eta_c(W, mode), **boot_single(W, mode, args.boot, rng)}
        J["eta_c"][name] = {"n": int(W.shape[0]), **res}
        md.append(f"| {name} | {W.shape[0]} | {res['mean']['point']:.3f} [{res['mean']['ci'][0]:.3f}, {res['mean']['ci'][1]:.3f}] ({res['mean']['frac_no_crossing']:.1%}) | "
                  f"{res['frac']['point']:.3f} [{res['frac']['ci'][0]:.3f}, {res['frac']['ci'][1]:.3f}] ({res['frac']['frac_no_crossing']:.1%}) |")
    # ---------------- L4 vs L5 paired comparison (common r)
    md.append("\n## 3. 4×4 대 5×5 (공통 실현, 짝지은 비교)\n")
    if "L4_Phi+" in sets and "L5_Phi+" in sets:
        W4 = wide(sets["L4_Phi+"], "fef_grid1", GRID); W5 = wide(sets["L5_Phi+"], "fef_grid1", GRID)
        common = W4.index.intersection(W5.index)
        n = len(common)
        J["compare"] = {"n_common": int(n)}
        if n >= args.min_n and W5.shape[1] == len(GRID):
            W4c, W5c = W4.loc[common], W5.loc[common]
            md.append(f"공통 실현 n = {n}.\n\n| η | mean F L4 | mean F L5 | 짝지은 Δ(L5−L4) ± SE | 비율 L4 | 비율 L5 | 상관 |\n|---|---|---|---|---|---|---|")
            for eta in GRID:
                d = W5c[eta] - W4c[eta]
                corr = np.corrcoef(W4c[eta], W5c[eta])[0, 1] if W4c[eta].std() > 0 and W5c[eta].std() > 0 else np.nan
                rows.append({"set": "L5-L4", "eta": eta, "n": n, "F_mean": W4c[eta].mean(), "F_mean_L5": W5c[eta].mean(), "paired_diff": d.mean(),
                             "paired_se": d.std(ddof=1) / np.sqrt(n), "frac": (W4c[eta] > LEVEL).mean(), "frac_L5": (W5c[eta] > LEVEL).mean(), "corr": corr})
                md.append(f"| {eta:g} | {W4c[eta].mean():.4f} | {W5c[eta].mean():.4f} | {d.mean():+.4f} ± {d.std(ddof=1)/np.sqrt(n):.4f} | {(W4c[eta] > LEVEL).mean():.2f} | {(W5c[eta] > LEVEL).mean():.2f} | {corr:.3f} |")
            md.append("\n| 지표 | η_c(L4) | η_c(L5) | 상대차 (L5−L4)/L4 | 95% CI | 교차 없는 표본 | 판정 (ii) |\n|---|---|---|---|---|---|---|")
            for mode in ("mean", "frac"):
                e4, e5 = eta_c(W4c, mode), eta_c(W5c, mode)
                rel = (e5 - e4) / e4
                bt = boot_pair(W4c, W5c, mode, args.boot, rng)
                ci = bt.get("rel_ci", [np.nan, np.nan])
                verdict = "충족" if (np.isfinite(ci[0]) and ci[0] >= -0.2 and ci[1] <= 0.2) else ("약하게 충족" if abs(rel) <= 0.2 else "미충족")
                if mode == "frac":
                    verdict += " (참고)"
                J["compare"][mode] = {"eta_c4": e4, "eta_c5": e5, "rel": rel, **bt, "verdict": verdict}
                md.append(f"| {'평균 F' if mode == 'mean' else '비율 F>0.5'} | {e4:.3f} | {e5:.3f} | {rel:+.1%} | [{ci[0]:+.1%}, {ci[1]:+.1%}] | {bt['frac_no_crossing']:.1%} | {verdict} |")
            md.append("\n판정 규칙(사전 등록): 평균 F 기준 상대차의 95% CI가 [−20%, +20%] 안이면 충족; 점추정만 안이면 약하게 충족; 아니면 미충족.")
        else:
            md.append(f"공통 실현 n = {n} (η 격자 {sorted(W5.columns)}): 5×5 자료가 아직 부족해 비교를 보류한다 (최소 {args.min_n}개).")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    Path(args.out).with_suffix(".json").write_text(json.dumps(J, indent=1, default=float))
    Path(args.md).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

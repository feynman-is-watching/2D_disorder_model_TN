#!/usr/bin/env python
"""Headline statistics for step C from the per-realisation CSVs (scripts/resonance.py output).

All revival quantities are the per-realisation maximum within +-0.1 of n*pi/2 ("peak"), so means,
standard errors, paired differences and fractions refer to the same quantity. Bootstrap CIs
resample realisation indices jointly across eta (and across L for the L4/L5 comparison).

  python scripts/stats_C.py data/exact/perreal --out data/exact/stats_C.csv --md report/C_stats.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta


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


def wide(df, col):
    """realisation x eta matrix of `col` (rows = r shared by all eta)."""
    w = df.pivot(index="r", columns="eta", values=col).dropna()
    return w


def eta_c_from_matrix(W, level, mode):
    etas = np.array(W.columns, float)
    if mode == "mean":
        y = W.mean(axis=0).values
    elif mode == "frac":
        y = (W > 0.5).mean(axis=0).values
    return cross(etas, y, level)


def bootstrap_eta_c(W, mode, B, rng, level=0.5):
    n = W.shape[0]
    vals = []
    A = W.values
    for _ in range(B):
        idx = rng.integers(0, n, n)
        Wb = pd.DataFrame(A[idx], columns=W.columns)
        vals.append(eta_c_from_matrix(Wb, level, mode))
    vals = np.array(vals, float)
    return np.nanpercentile(vals, [2.5, 97.5]), np.mean(np.isnan(vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("perreal_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261106)
    args = ap.parse_args()
    D = Path(args.perreal_dir)
    rng = np.random.default_rng(args.seed)
    sets = {}
    baselines = {}  # (L, bell) -> h_x = 0 revival peak on the same time grid (from the hx0 sets)
    for f in sorted(D.glob("L*_*.csv")):
        name = f.stem  # e.g. L4_Phi+ or L4hx0_Phi+
        df = pd.read_csv(f)
        if "hx0" in name.split("_")[0]:
            L = int(name[1]); bell = name.split("_", 1)[1]
            baselines[(L, bell)] = float(df.fef_peak1.mean())
            continue
        sets[name] = df
    rows = []
    md = ["# 단계 C 통계 (scripts/stats_C.py; 실현 단위 CSV data/exact/perreal/*.csv에서 생성)\n",
          "되살아남 값은 실현마다 |t − nπ/2| ≤ 0.1 창의 최댓값(봉우리)이다. 평균·표준오차·짝지은 차이·비율이 모두 같은 양을 가리킨다.\n"]
    summary = {}
    # ---- per set, per eta
    for name, df in sets.items():
        L = int(name[1]); bell = name.split("_", 1)[1]
        md.append(f"\n## {name}: η별 통계 (n = 실현 수)\n")
        md.append("| η | n | fidelity 봉우리 1 (π/2) | 봉우리 2 (π) | 봉우리 6 (3π) | C_ab 봉우리 1 | CKW 잔여 최소(π/2 창) | S_half(t=10) | fidelity 평균(t ≥ 5) | 비율 봉우리1 > 0.5 [95% CI] | max_j≠b C_aj (실현 최대 / 평균) | τ_a 최소 | norm 편차 최대 | Krylov 오차 최대 |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for e, g in df.groupby("eta"):
            n = len(g)
            def ms(c):
                return g[c].mean(), (g[c].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan)
            k = int((g.fef_peak1 > 0.5).sum()); lo, hi = clopper_pearson(k, n)
            rec = {"set": name, "L": L, "bell": bell, "eta": e, "n": n}
            for c in ("fef_peak1", "fef_peak2", "fef_peak6", "C_peak1", "residual_a_peak1", "S_half_tmax", "fef_late_mean", "max_Caj_other_real"):
                rec[c + "_mean"], rec[c + "_se"] = ms(c)
            rec.update({"frac_peak1_gt05": k / n, "frac_ci_lo": lo, "frac_ci_hi": hi, "max_Caj_other_max": g.max_Caj_other_real.max(),
                        "tau_a_min": g.tau_a_min.min(), "norm_dev_max": g.norm_dev_max.max(), "krylov_max_err": g.krylov_max_err.max(), "krylov_max_dim": int(g.krylov_max_dim.max())})
            rows.append(rec)
            md.append(f"| {e:g} | {n} | {rec['fef_peak1_mean']:.3f} ± {rec['fef_peak1_se']:.3f} | {rec['fef_peak2_mean']:.3f} ± {rec['fef_peak2_se']:.3f} | {rec['fef_peak6_mean']:.3f} ± {rec['fef_peak6_se']:.3f} | {rec['C_peak1_mean']:.3f} ± {rec['C_peak1_se']:.3f} | {rec['residual_a_peak1_mean']:.3f} | {rec['S_half_tmax_mean']:.3f} ± {rec['S_half_tmax_se']:.3f} | {rec['fef_late_mean_mean']:.3f} | {k}/{n} = {k/n:.2f} [{lo:.2f}, {hi:.2f}] | {rec['max_Caj_other_max']:.4f} / {rec['max_Caj_other_real_mean']:.4f} | {rec['tau_a_min']:.4f} | {rec['norm_dev_max']:.0e} | {rec['krylov_max_err']:.0e} |")
        # paired differences vs eta = 0 and eta_c with bootstrap
        W = wide(df, "fef_peak1"); Wc = wide(df, "C_peak1")
        if 0.0 in W.columns:
            md.append(f"\n짝지은 차이 Δfidelity 봉우리1 (η − η=0), n = {W.shape[0]}: " + "; ".join(
                f"η = {e:g}: {(W[e]-W[0.0]).mean():+.3f} ± {(W[e]-W[0.0]).std(ddof=1)/np.sqrt(W.shape[0]):.3f}" for e in W.columns if e != 0.0))
            for e in W.columns:
                if e == 0.0:
                    continue
                d = W[e] - W[0.0]
                rows.append({"set": name, "L": L, "bell": bell, "eta": e, "n": W.shape[0], "dfef_peak1_vs0": d.mean(), "dfef_peak1_vs0_se": d.std(ddof=1) / np.sqrt(W.shape[0])})
        etas = np.array(W.columns, float)
        ec = {"mean": eta_c_from_matrix(W, 0.5, "mean"), "frac": eta_c_from_matrix(W, 0.5, "frac"), "C": cross(etas, Wc.mean(axis=0).values, 0.5)}
        ci = {}
        for mode, M in (("mean", W), ("frac", W)):
            (lo, hi), nanfrac = bootstrap_eta_c(M, mode, args.boot, rng)
            ci[mode] = (lo, hi, nanfrac)
        (lo, hi), nanfrac = bootstrap_eta_c(Wc, "mean", args.boot, rng)
        ci["C"] = (lo, hi, nanfrac)
        summary[name] = {"eta_grid": etas.tolist(), "eta_c": ec, "eta_c_ci95": {k: [float(v[0]), float(v[1])] for k, v in ci.items()}, "eta_c_ci_undefined_frac": {k: float(v[2]) for k, v in ci.items()}}
        def fmt(k):
            lo, hi, nf = ci[k]
            tag = "" if nf < 0.01 else f" (교차 없는 표본 {nf:.0%} 제외한 조건부 CI)"
            return f"{ec[k]:.2f} [{lo:.2f}, {hi:.2f}]{tag}"
        md.append(f"\nη_c (η 격자 {etas.tolist()}, 선형 보간; bootstrap 95% CI, B = {args.boot}): 평균 fidelity = 0.5 → {fmt('mean')}; "
                  f"비율 > 0.5 = 0.5 → {fmt('frac')}; 평균 C_ab = 0.5 → {fmt('C')}.")
        # deficit x eta (raw and baseline-corrected)
        b0 = baselines.get((L, bell), np.nan)
        md.append(f"손실 × η (손실 = 1 − 평균 fidelity 봉우리1; 괄호: 같은 세트의 h_x = 0 봉우리 기준값 {b0:.4f}로 보정, 즉 (기준값 − 평균) × η): " + "; ".join(
            f"η = {e:g}: {(1-W[e].mean())*e:.2f} ({(b0-W[e].mean())*e:.2f})" for e in W.columns if e > 0))
        summary.setdefault(name, {})["baseline_hx0_peak1"] = b0
    # ---- L4 vs L5 (Phi+), common realisations and common eta grid
    if "L4_Phi+" in sets and "L5_Phi+" in sets:
        a, b = sets["L4_Phi+"], sets["L5_Phi+"]
        m = b.merge(a, on=["eta", "r"], suffixes=("_5", "_4"))
        md.append("\n## 4×4 대 5×5 (Φ+, 같은 실현 r, 같은 η 격자)\n")
        md.append("| η | n | fidelity 봉우리1 L4 | L5 | 차이 L5−L4 ± SE | 실현별 상관 | C 봉우리1 L4 / L5 | 비율 > 0.5 L4 / L5 |")
        md.append("|---|---|---|---|---|---|---|---|")
        for e, g in m.groupby("eta"):
            d = g.fef_peak1_5 - g.fef_peak1_4; n = len(g)
            corr = g.fef_peak1_5.corr(g.fef_peak1_4) if (g.fef_peak1_4.std() > 1e-9 and g.fef_peak1_5.std() > 1e-9) else np.nan
            rows.append({"set": "L5vsL4_Phi+", "L": 5, "bell": "Phi+", "eta": e, "n": n, "dfef_peak1_L5_L4": d.mean(), "dfef_peak1_L5_L4_se": d.std(ddof=1) / np.sqrt(n), "corr_fef_peak1_L4_L5": corr})
            md.append(f"| {e:g} | {n} | {g.fef_peak1_4.mean():.3f} | {g.fef_peak1_5.mean():.3f} | {d.mean():+.3f} ± {d.std(ddof=1)/np.sqrt(n):.3f} | {corr:.2f} | {g.C_peak1_4.mean():.3f} / {g.C_peak1_5.mean():.3f} | {(g.fef_peak1_4>0.5).mean():.2f} / {(g.fef_peak1_5>0.5).mean():.2f} |")
        W4 = m.pivot(index="r", columns="eta", values="fef_peak1_4").dropna(); W5 = m.pivot(index="r", columns="eta", values="fef_peak1_5").dropna()
        common = W4.index.intersection(W5.index); W4, W5 = W4.loc[common], W5.loc[common]
        etas = np.array(W4.columns, float)
        res = {}
        for mode in ("mean", "frac"):
            e4 = eta_c_from_matrix(W4, 0.5, mode); e5 = eta_c_from_matrix(W5, 0.5, mode)
            rel = []
            A4, A5 = W4.values, W5.values
            for _ in range(args.boot):
                idx = rng.integers(0, len(common), len(common))
                b4 = eta_c_from_matrix(pd.DataFrame(A4[idx], columns=W4.columns), 0.5, mode)
                b5 = eta_c_from_matrix(pd.DataFrame(A5[idx], columns=W5.columns), 0.5, mode)
                rel.append((b5 - b4) / b4 if b4 and np.isfinite(b4) and np.isfinite(b5) else np.nan)
            rel = np.array(rel, float)
            res[mode] = {"eta_c_L4": e4, "eta_c_L5": e5, "rel_diff": (e5 - e4) / e4, "rel_ci95": [float(np.nanpercentile(rel, 2.5)), float(np.nanpercentile(rel, 97.5))], "undefined_frac": float(np.mean(np.isnan(rel)))}
            md.append(f"η_c ({'평균 fidelity' if mode=='mean' else '비율 > 0.5'} = 0.5 기준, 같은 {len(common)}개 실현, 격자 {etas.tolist()}): L4 {e4:.2f}, L5 {e5:.2f}, 상대 차이 {(e5-e4)/e4:+.1%}, bootstrap 95% CI [{res[mode]['rel_ci95'][0]:+.1%}, {res[mode]['rel_ci95'][1]:+.1%}]"
                      + ("" if res[mode]['undefined_frac'] < 0.01 else f" (교차 없는 표본 {res[mode]['undefined_frac']:.0%} 제외한 조건부 CI)"))
        # grid sensitivity: L4 eta_c on the full grid vs on the L5 sub-grid, same 20 realisations
        full = sets["L4_Phi+"]; Wf = full[full.r.isin(common)].pivot(index="r", columns="eta", values="fef_peak1").dropna()
        md.append(f"η 격자 민감도(같은 {len(common)}개 실현): L4 평균 fidelity 기준 η_c는 7점 격자 {eta_c_from_matrix(Wf, 0.5, 'mean'):.2f} 대 4점 격자 {res['mean']['eta_c_L4']:.2f}; "
                  f"비율 기준 {eta_c_from_matrix(Wf, 0.5, 'frac'):.2f} 대 {res['frac']['eta_c_L4']:.2f}. 선형 보간의 격자 의존성이 bootstrap CI에 포함되지 않는다.")
        res["grid_sensitivity_L4"] = {"mean_7pt": eta_c_from_matrix(Wf, 0.5, 'mean'), "mean_4pt": res['mean']['eta_c_L4'], "frac_7pt": eta_c_from_matrix(Wf, 0.5, 'frac'), "frac_4pt": res['frac']['eta_c_L4']}
        summary["L5vsL4"] = res
    # ---- robustness and control, paired on common r
    base = sets.get("L4_Phi+")
    if base is not None:
        md.append("\n## 견고성·대조군 (4×4, Φ+ 대비 짝지은 차이, 같은 실현 r)\n")
        md.append("| η | Ψ+ − Φ+ (n) | Φ− − Φ+ (n) | 대조군 − Φ+ fidelity 봉우리1 (n) | 대조군 − Φ+ S_half(10) (n) |")
        md.append("|---|---|---|---|---|")
        for e in sorted(base.eta.unique()):
            cells = []
            for other, col in (("L4_Psi+", "fef_peak1"), ("L4_Phi-", "fef_peak1"), ("L4_none", "fef_peak1"), ("L4_none", "S_half_tmax")):
                if other not in sets:
                    cells.append("—"); continue
                mm = sets[other][sets[other].eta == e].merge(base[base.eta == e], on="r", suffixes=("_o", "_b"))
                d = mm[col + "_o"] - mm[col + "_b"]; n = len(mm)
                se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                cells.append(f"{d.mean():+.3f} ± {se:.3f} ({n})")
                rows.append({"set": f"{other}_minus_L4_Phi+", "L": 4, "bell": other.split('_',1)[1], "eta": e, "n": n, f"d{col}": d.mean(), f"d{col}_se": se})
            md.append(f"| {e:g} | " + " | ".join(cells) + " |")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    Path(args.md).write_text("\n".join(md) + "\n")
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"wrote {args.out}, {args.md}, {Path(args.out).with_suffix('.json')}")


if __name__ == "__main__":
    main()

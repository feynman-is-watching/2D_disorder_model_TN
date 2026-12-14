#!/usr/bin/env python
"""Markdown tables for the step-C report, generated from the data files.

  python scripts/report_tables_C.py data/exact --out report/C_tables.md
Reads table_C.csv, resonance_L4_hx0.5_Phi+.csv and agg_L{4,5}_*.npz in <datadir>.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def cross(x, y, level):
    x, y = np.asarray(x, float), np.asarray(y, float)
    for i in range(len(x) - 1):
        if (y[i] - level) * (y[i + 1] - level) <= 0 and y[i] != y[i + 1]:
            return x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
    return np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datadir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    D = Path(args.datadir)
    t = pd.read_csv(D / "table_C.csv")
    PR = D / "perreal"

    def perreal(L, bell):
        f = PR / f"L{L}_{bell}.csv"
        return pd.read_csv(f) if f.exists() else None
    out = [f"# 단계 C 결과 표 ({D}/table_C.csv, resonance_*.csv, agg_*.npz에서 생성)\n"]
    for L in (4, 5):
        sets = {b: t[(t.L == L) & (t.hx == 0.5) & (t.bell == b)].sort_values("eta") for b in ("Phi+", "none", "Psi+", "Phi-")}
        phi = sets["Phi+"]
        if phi.empty:
            continue
        res_file = D / f"resonance_L{L}_hx0.5_Phi+.csv"
        res = pd.read_csv(res_file) if res_file.exists() else None
        out.append(f"\n## {L}×{L}, 표 1. Bell 쌍 Φ+, h_x = 0.5\n")
        pr = perreal(L, "Phi+")
        out.append("| η | n | C_ab 봉우리(π/2) | Bell fidelity 봉우리(π/2) | 봉우리(π) | CKW 잔여(π/4) | S_half(t=10) | fidelity 평균(t ≥ 5) | 평균 곡선 max_j≠b C_aj | GMN plaq 최대(t > 1) | QFI plaq 최대(t > 1) |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in phi.itertuples():
            g = pr[pr.eta == r.eta] if pr is not None else None
            n = len(g) if g is not None else int(r.n)
            se = lambda c: (g[c].std(ddof=1) / np.sqrt(n)) if g is not None and n > 1 else np.nan
            cpk, fpk, fpk2 = (g.C_peak1.mean(), g.fef_peak1.mean(), g.fef_peak2.mean()) if g is not None else (r.C_ab_pi2, r.fef_pi2, r.fef_pi)
            out.append(f"| {r.eta:g} | {n} | {cpk:.3f} ± {se('C_peak1'):.3f} | {fpk:.3f} ± {se('fef_peak1'):.3f} | {fpk2:.3f} ± {se('fef_peak2'):.3f} | {r.residual_a_pi4:.4f} | {r.S_half_t10:.3f} ± {r.S_half_t10_se:.3f} | {r.fef_late:.3f} | {r.max_Caj_other:.4f} | {r.gmn_plaq_max_t_gt_1:.4f} | {r.qfi_plaq_max_t_gt_1:.2f} |")
        out.append("\n(되살아남 열은 실현 단위 봉우리 값의 평균 ± SE, `perreal/`; 나머지 열은 시계열 평균에서.)")
        out.append(f"\n## {L}×{L}, 표 2. 조건 (i), (iii): 짝지은 차이, 1/η 스케일링, 공명 점수 상관, 실현 수준 문턱\n")
        out.append("| η | Δfidelity(π/2) vs η = 0 (짝지은) | 손실 × η | corr(손실, 공명 점수: 쌍+이웃) | corr(손실, 쌍 자리만) | fidelity(π/2) > 0.5인 실현 비율 |")
        out.append("|---|---|---|---|---|---|")
        frac = res.groupby("eta").fef_pi2.apply(lambda s: (s > 0.5).mean()) if res is not None else None
        for r in phi.itertuples():
            d = "—" if np.isnan(r.dfef_pi2_vs0) else f"{r.dfef_pi2_vs0:+.3f} ± {r.dfef_pi2_vs0_se:.3f}"
            c1 = "—" if r.eta == 0 or np.isnan(r.corr_deficit_soft_pair_ext) else f"{r.corr_deficit_soft_pair_ext:.2f}"
            c2 = "—" if r.eta == 0 or np.isnan(r.corr_deficit_soft_ab) else f"{r.corr_deficit_soft_ab:.2f}"
            fr = f"{frac[r.eta]:.2f}" if frac is not None and r.eta in frac else "—"
            out.append(f"| {r.eta:g} | {d} | {r.deficit_times_eta:.2f} | {c1} | {c2} | {fr} |")
        etas = phi.eta.values
        ec = [cross(etas, phi.fef_pi2.values, 0.5), cross(etas, [frac[e] for e in etas], 0.5) if frac is not None else np.nan, cross(etas, phi.C_ab_pi2.values, 0.5)]
        out.append(f"\nη_c 추정(선형 보간): 평균 fidelity(π/2) = 0.5 → {ec[0]:.2f}; fidelity > 0.5인 실현 비율 = 0.5 → {ec[1]:.2f}; 평균 C_ab(π/2) = 0.5 → {ec[2]:.2f}.")
        agg = np.load(D / f"agg_L{L}_hx0.5_J1_Phi+.npz", allow_pickle=False)
        tt = agg["times"]
        for e in (16.0, 4.0):
            if f"fef_ab_mean_eta{e:g}" in agg:
                peaks = [float(np.nanmax(agg[f"fef_ab_mean_eta{e:g}"][np.abs(tt - n * np.pi / 2) <= 0.1])) for n in range(1, 7)]
                out.append(f"연속 되살아남 fidelity η = {e:g} (n = 1…6): " + ", ".join(f"{p:.3f}" for p in peaks) + ".")
        if not sets["none"].empty:
            out.append(f"\n## {L}×{L}, 표 3. 견고성: Jt = π/2의 Bell fidelity, Bell 종류별과 대조군\n")
            out.append("| η | Φ+ | Ψ+ | Φ− | 대조군 \\|+⟩^N |")
            out.append("|---|---|---|---|---|")
            for e in etas:
                cells = []
                for b in ("Phi+", "Psi+", "Phi-", "none"):
                    g = perreal(L, b)
                    g = g[g.eta == e] if g is not None else None
                    if g is None or g.empty:
                        cells.append("—"); continue
                    n = len(g); cells.append(f"{g.fef_peak1.mean():.3f} ± {g.fef_peak1.std(ddof=1)/np.sqrt(n) if n>1 else float('nan'):.3f} (n={n})")
                out.append(f"| {e:g} | " + " | ".join(cells) + " |")
            out.append("\n(실현 단위 봉우리 값의 평균 ± SE.)")
            ctl = np.load(D / f"agg_L{L}_hx0.5_J1_none.npz", allow_pickle=False)
            out.append(f"\n## {L}×{L}, 표 4. 영역 QFI·depth·GMN과 반분할 엔트로피: Bell 대 대조군\n")
            out.append("| η | QFI_plaq 최대(t > 1) Bell | 대조군 | depth 하한 평균 최대(t > 1) Bell | 대조군 | GMN_plaq 최대(t > 1) Bell | 대조군 | GMN_plaq(t = 0.25) Bell | S_half(10) Bell − 대조군 (짝지은, 공통 r) |")
            out.append("|---|---|---|---|---|---|---|---|---|")
            for e in etas:
                if f"S_half_mean_eta{e:g}" not in ctl:
                    continue
                qb = np.nanmax(agg[f"qfi_max_plaq_mean_eta{e:g}"][tt > 1]); qc = np.nanmax(ctl[f"qfi_max_plaq_mean_eta{e:g}"][tt > 1])
                db = np.nanmax(agg[f"depth_plaq_mean_eta{e:g}"][tt > 1]); dc = np.nanmax(ctl[f"depth_plaq_mean_eta{e:g}"][tt > 1])
                gb = np.nanmax(agg[f"gmn_plaq_mean_eta{e:g}"][tt > 1]) if f"gmn_plaq_mean_eta{e:g}" in agg else np.nan
                gc = np.nanmax(ctl[f"gmn_plaq_mean_eta{e:g}"][tt > 1]) if f"gmn_plaq_mean_eta{e:g}" in ctl else np.nan
                g0 = float(agg[f"gmn_plaq_mean_eta{e:g}"][int(np.argmin(np.abs(tt - 0.25)))]) if f"gmn_plaq_mean_eta{e:g}" in agg else np.nan
                pb, pc = perreal(L, "Phi+"), perreal(L, "none")
                if pb is not None and pc is not None:
                    mm = pb[pb.eta == e].merge(pc[pc.eta == e], on="r", suffixes=("_b", "_c"))
                    dd = mm.S_half_tmax_b - mm.S_half_tmax_c
                    dS, dse = float(dd.mean()), float(dd.std(ddof=1) / np.sqrt(len(dd))) if len(dd) > 1 else float("nan")
                else:
                    dS = float(agg[f"S_half_mean_eta{e:g}"][-1] - ctl[f"S_half_mean_eta{e:g}"][-1]); dse = float("nan")
                out.append(f"| {e:g} | {qb:.2f} | {qc:.2f} | {db:.2f} | {dc:.2f} | {gb:.4f} | {gc:.4f} | {g0:.4f} | {dS:+.3f} ± {dse:.3f} |")
    Path(args.out).write_text("\n".join(out) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

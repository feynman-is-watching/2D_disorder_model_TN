#!/usr/bin/env python
"""A bond-filling trust rule for the PEPS evolution, calibrated on 4x4 on-site disorder and tested on a different
lattice size (5x5 on-site) and a different disorder kind (4x4 bond disorder). Post hoc (2026-11-10): the variable
was chosen after the bond-disorder benchmark showed that the excess-entanglement capacity rule of
report/D_mechanism.md does not carry over, while the filling of the fullest bond at the break does.

Indicators (all internal, from the simple-update spectra; scripts/mechanism_D.py columns):
  fill(t)   = max over bonds of S_bond / ln D                       (bond_fill_max)
  xfill(t)  = running max over time of max over bonds (S_bond - S_bond^0) / ln D, S^0 = h_x = 0 closed form
  trunc(t)  = cumulative truncation indicator                        (trunc_cum; the rule of report/D_report.md)
Rule: trust up to the last output time before the indicator first exceeds its threshold, the BP-vs-loop pair
distance exceeds 0.075, or BP fails to converge. "unsafe" = the rule allows a time beyond the actual trusted time
(pair criterion: |dF| <= 0.01 and pair trace distance <= 0.02 against exact); coverage = min(t_rule, t_actual)/t_actual.
The xfill threshold is the largest grid value with no unsafe run on the calibration set (4x4 on-site, D >= 4).
D = 2 is not covered: there the rule fails its own check (unsafe in 28 of 35 calibration-set runs and 14 of 20 bond-disorder
runs when the D >= 4 threshold is applied), so it is reported but not used. The plain fill is reported at the break but is not used as a
rule, because the Bell-pair bond (ln 2 from t = 0) and the ZZ gates alone fill a D = 4 bond to 0.5.

Outputs: data/peps_bond/mechanism/fill_rule.csv (per run), fill_rule.md, fill_pilot.csv (rule times on 6x6 / 8x8 if
data/peps/bondspec and data/peps/mechanism/pilot_indicators_r9.csv exist), report/figures/B4_fill_vs_t.png.

  python scripts/fill_rule.py
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from indicators_D import first_exceed  # noqa: E402
from mechanism_D import bond_entropy_baseline, THETA_TR, THETA_BL  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

OUT = ROOT / "data/peps_bond/mechanism"


def load_set(points: Path, brk: Path, key: str, name: str):
    """Runs of one benchmark as {(D, strength, r): (time table, actual pair time, actual dense-PEPS pair time)}."""
    p = pd.read_csv(points); b = pd.read_csv(brk)
    if "bond_fill_max" not in p:
        raise SystemExit(f"{points} has no bond-filling columns (run scripts/bond_spectra.py and scripts/mechanism_D.py first)")
    act = b[b.criterion == "tot_loop_pair"].set_index(["D", key, "r"]).t_good
    evo = b[b.criterion == "evo_pair"].set_index(["D", key, "r"]).t_good
    runs = {}
    for (D, s, r), g in p.groupby(["D", key, "r"]):
        g = g.sort_values("t").reset_index(drop=True)
        g["xfill"] = g.bond_dS_max_run / np.log(D)
        runs[(int(D), float(s), int(r))] = (g, float(act.loc[(D, s, r)]), float(evo.loc[(D, s, r)]))
    return name, key, runs


def bp_ok_until(g):
    bad = np.flatnonzero(~g.bp_converged.astype(bool).values)
    if bad.size == 0:
        return float(g.t.iloc[-1])
    return float(g.t.iloc[bad[0] - 1]) if bad[0] > 0 else 0.0


def rule_time(g, col, theta):
    t = g.t.values
    return min(first_exceed(t, g[col].values, theta), first_exceed(t, g.td_bploop_pair.values, THETA_BL), bp_ok_until(g))


def evaluate(runs, col, theta, Ds=None):
    rows = []
    for (D, s, r), (g, ta, te) in runs.items():
        if Ds is not None and D not in Ds:
            continue
        tp = rule_time(g, col, theta)
        rows.append({"D": D, "strength": s, "r": r, "t_rule": tp, "t_actual": ta, "t_evo": te, "unsafe": tp > ta + 1e-9, "coverage": min(tp, ta) / ta if ta > 0 else 1.0})
    return pd.DataFrame(rows)


def calibrate(runs, col, grid, Ds=None):
    best = None
    for th in grid:
        ev = evaluate(runs, col, th, Ds)
        if not ev.unsafe.any():
            best = (float(th), float(ev.coverage.mean()))
    return best


def main():
    sets = [load_set(ROOT / "data/peps/mechanism/points_L4.csv", ROOT / "data/peps/mechanism/break_L4.csv", "eta", "4×4 on-site (보정)"),
            load_set(ROOT / "data/peps/mechanism/points_L5.csv", ROOT / "data/peps/mechanism/break_L5.csv", "eta", "5×5 on-site (다른 크기)"),
            load_set(OUT / "points_L4.csv", OUT / "break_L4.csv", "W", "4×4 결합 무질서 (다른 종류)")]
    if (OUT / "points_L5.csv").exists():
        sets.append(load_set(OUT / "points_L5.csv", OUT / "break_L5.csv", "W", "5×5 결합 무질서"))
    cal = sets[0][2]
    grid = np.round(np.arange(0.005, 0.901, 0.005), 3)
    CAL_D = {4, 8}
    th_xfill = calibrate(cal, "xfill", grid, CAL_D) or (0.0, 0.0)
    th_fill = (float(np.mean([g.bond_fill_max.values[int(np.argmin(np.abs(g.t.values - te)))] for (D, s, r), (g, ta, te) in cal.items()
                              if D in CAL_D and te < g.t.iloc[-1] - 1e-9])), np.nan)  # descriptive only: mean fill at the dense-PEPS break
    n_cal = sum(1 for k in cal if k[0] in CAL_D)
    rules = [("누적 절단 (기존 규칙)", "trunc_cum", THETA_TR), ("초과 채움 xfill", "xfill", th_xfill[0])]
    lines = ["# bond 채움 신뢰 규칙 (scripts/fill_rule.py; 사후 분석, 2026-11-10)\n",
             f"보정: 4×4 on-site D = 4·8의 {n_cal}개 실행에서 unsafe = 0인 최대 문턱 — xfill θ = {th_xfill[0]:.3f} (표본 내 회수율 {th_xfill[1]:.2f}). "
             f"기존 규칙: 누적 절단 ≤ {THETA_TR:g}. 두 규칙 모두 BP–loop pair 거리 ≤ {THETA_BL:g}와 BP 수렴 조건을 함께 건다. D = 2에는 쓰지 않는다(같은 문턱을 적용하면 아래 표처럼 대부분 unsafe다: 이 규칙은 D = 2에서 검증에 실패한다). 표의 ± 는 표본 표준편차(ddof = 1).\n",
             "| 자료 | D | 실행 | 규칙 | 문턱 | unsafe | 평균 회수율 | t_rule 평균 | 실제(총 pair) 평균 | unsafe의 최대 초과 시간 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    allrows = []
    for name, key, runs in sets:
        for D in sorted({k[0] for k in runs}):
            for rname, col, th in rules:
                ev = evaluate(runs, col, th, {D})
                over = (ev.t_rule - ev.t_actual)[ev.unsafe]
                lines.append(f"| {name} | {D}{' (규칙 적용 안 함)' if D == 2 else ''} | {len(ev)} | {rname} | {th:g} | {int(ev.unsafe.sum())} | {ev.coverage.mean():.2f} | {ev.t_rule.mean():.2f} | {ev.t_actual.mean():.2f} | "
                             + (f"{over.max():.2f}" if len(over) else "–") + " |")
                allrows.append(ev.assign(set=name, rule=rname, theta=th))
    pd.concat(allrows, ignore_index=True).to_csv(OUT / "fill_rule.csv", index=False)

    # value of the indicators at the actual dense-PEPS pair break, per set and D
    lines.append("\n## dense PEPS의 pair 기준 마지막 통과 시각의 지표값 (검열 제외; 평균 ± 표본 sd; fill은 그 시각의 값, xfill은 그때까지의 최댓값)\n")
    lines.append("| 자료 | D | n | fill = max S_bond / ln D | xfill | D번째 특이값 가중치 최댓값 | 누적 절단 |")
    lines.append("|---|---|---|---|---|---|---|")
    for name, key, runs in sets:
        for D in sorted({k[0] for k in runs}):
            vals = []
            for (DD, s, r), (g, ta, te) in runs.items():
                if DD != D or te >= g.t.iloc[-1] - 1e-9:
                    continue
                k = int(np.argmin(np.abs(g.t.values - te)))
                vals.append((g.bond_fill_max.values[k], g.xfill.values[k], g.bond_plast_max.values[k], g.trunc_cum.values[k]))
            if vals:
                v = np.array(vals)
                lines.append(f"| {name} | {D} | {len(v)} | {v[:, 0].mean():.3f} ± {v[:, 0].std(ddof=1):.3f} | {v[:, 1].mean():.3f} ± {v[:, 1].std(ddof=1):.3f} | {v[:, 2].mean():.1e} ± {v[:, 2].std(ddof=1):.0e} | {v[:, 3].mean():.1e} ± {v[:, 3].std(ddof=1):.0e} |")

    # ------------------------------------------------------------------ pilot lattices (no exact reference)
    ind_path = ROOT / "data/peps/mechanism/pilot_indicators_r9.csv"
    spec_files = sorted(glob.glob(str(ROOT / "data/peps/bondspec/L[68]_*_D8_*/eta*_r*.npz")))
    curves = {}
    if ind_path.exists() and spec_files:
        ind = pd.read_csv(ind_path)
        rows = []
        for f in spec_files:
            z = np.load(f); m = json.loads(str(z["meta"]))
            L, D, eta, r = int(m["L"]), int(m["D"]), float(m["eta"]), int(m["r"])
            g = ind[(ind.L == L) & (ind.eta == eta) & (ind.r == r)].sort_values("t").reset_index(drop=True)
            if not len(g) or len(g) != len(z["times"]) or not np.allclose(g.t.values, z["times"]):
                continue
            lat = Lattice(L)
            spec = np.asarray(z["bond_spec"], float)
            with np.errstate(divide="ignore", invalid="ignore"):
                Sb = -np.sum(np.where(spec > 0, spec * np.log(spec), 0.0), axis=2)
            g["bond_fill_max"] = Sb.max(1) / np.log(D)
            g["xfill"] = np.maximum.accumulate((Sb - bond_entropy_baseline(lat, np.ones(len(lat.bonds())), g.t.values)).max(1)) / np.log(D)
            rows.append({"L": L, "eta": eta, "r": r, "t_trunc": rule_time(g, "trunc_cum", THETA_TR),
                         "t_xfill": rule_time(g, "xfill", th_xfill[0]), "t_bl": first_exceed(g.t.values, g.td_bploop_pair.values, THETA_BL), "t_end": float(g.t.iloc[-1]),
                         "fill_max_all_t": float(g.bond_fill_max.max()), "xfill_end": float(g.xfill.iloc[-1])})
            curves.setdefault((L, eta), []).append(g[["t", "bond_fill_max"]])
        pil = pd.DataFrame(rows)
        pil.to_csv(OUT / "fill_pilot.csv", index=False)
        lines.append("\n## 정확 참조가 없는 격자에 적용 (D = 8 pilot, 실현 r ≤ 9; 규칙이 허락한 시각의 중앙값 [최소, 최대])\n")
        lines.append("| L | η | n | 누적 절단 규칙 | xfill 규칙 | t ≤ 10 최대 fill | t = 10의 xfill |")
        lines.append("|---|---|---|---|---|---|---|")
        q = lambda x: f"{x.median():.2f} [{x.min():.2f}, {x.max():.2f}]"  # noqa: E731
        for (L, eta), g in pil.groupby(["L", "eta"]):
            lines.append(f"| {L} | {eta:g} | {len(g)} | {q(g.t_trunc)} | {q(g.t_xfill)} | {g.fill_max_all_t.mean():.2f} | {g.xfill_end.mean():.2f} |")
        # the same three rule times on the benchmark lattices for reference
        lines.append("\n같은 규칙의 벤치마크 격자 값 (D = 8, 실현 평균; 괄호는 실제 총 pair 신뢰 시각):\n")
        lines.append("| 자료 | 세기 | 누적 절단 규칙 | xfill 규칙 | 실제 |")
        lines.append("|---|---|---|---|---|")
        for name, key, runs in sets:
            for s in sorted({k[1] for k in runs if k[0] == 8}):
                sub = [(g, ta) for (D, ss, r), (g, ta, te) in runs.items() if D == 8 and ss == s]
                tt = [np.mean([rule_time(g, c, th) for g, _ in sub]) for _, c, th in rules]
                lines.append(f"| {name} | {key} = {s:g} | {tt[0]:.2f} | {tt[1]:.2f} | {np.mean([ta for _, ta in sub]):.2f} |")
    else:
        lines.append("\n(pilot 격자 적용 생략: data/peps/bondspec 또는 pilot_indicators_r9.csv 없음)")

    # ------------------------------------------------------------------ figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
        cmap = plt.get_cmap("viridis")
        # (a) 4x4 on-site D = 8
        runs = sets[0][2]
        etas = sorted({k[1] for k in runs if k[0] == 8})
        for i, e in enumerate(etas):
            gs = [g for (D, s, r), (g, ta, te) in runs.items() if D == 8 and s == e]
            m = pd.concat(gs).groupby("t").bond_fill_max.mean()
            ax[0].plot(m.index, m.values, color=cmap(i / max(1, len(etas) - 1)), label=f"η = {e:g}")
            for (D, s, r), (g, ta, te) in runs.items():
                if D == 8 and s == e and te < g.t.iloc[-1] - 1e-9:
                    ax[0].plot(te, g.bond_fill_max.values[int(np.argmin(np.abs(g.t.values - te)))], "x", color=cmap(i / max(1, len(etas) - 1)), ms=6)
        ax[0].set_title("4×4 on-site, D = 8 (× = dense-PEPS pair break)", fontsize=10)
        # (b) 4x4 bond D = 8 (or the largest D available)
        runs = sets[2][2]
        Db = max(k[0] for k in runs)
        Ws = sorted({k[1] for k in runs if k[0] == Db})
        for i, W in enumerate(Ws):
            gs = [g for (D, s, r), (g, ta, te) in runs.items() if D == Db and s == W]
            m = pd.concat(gs).groupby("t").bond_fill_max.mean()
            ax[1].plot(m.index, m.values, color=cmap(i / max(1, len(Ws) - 1) * 0.9), label=f"W = {W:g}")
            for (D, s, r), (g, ta, te) in runs.items():
                if D == Db and s == W and te < g.t.iloc[-1] - 1e-9:
                    ax[1].plot(te, g.bond_fill_max.values[int(np.argmin(np.abs(g.t.values - te)))], "x", color=cmap(i / max(1, len(Ws) - 1) * 0.9), ms=6)
        ax[1].set_title(f"4×4 bond disorder, D = {Db}", fontsize=10)
        # (c) pilot lattices
        if curves:
            sel = [(L, e) for (L, e) in sorted(curves) if e in (0.0, 1.0, 4.0, 16.0)]
            for (L, e) in sel:
                m = pd.concat(curves[(L, e)]).groupby("t").bond_fill_max.mean()
                ax[2].plot(m.index, m.values, color=cmap({0.0: 0.0, 1.0: 0.33, 4.0: 0.66, 16.0: 1.0}[e]), ls="-" if L == 6 else "--", label=f"L = {L}, η = {e:g}")
            ax[2].set_title("6×6 (solid) and 8×8 (dashed) pilot, D = 8", fontsize=10)
        for a in ax:
            a.axhline(th_fill[0], color="k", ls=":", lw=1); a.set_xlabel("t J"); a.legend(fontsize=7, ncol=2)
        ax[0].set_ylabel("filling of the fullest bond, max S_bond / ln D")
        fig.suptitle(f"Bond filling from the simple-update spectra (realisation means); dotted: mean filling at the 4×4 on-site break ({th_fill[0]:.2f})", fontsize=11)
        fig.tight_layout(); fig.savefig(ROOT / "report/figures/B4_fill_vs_t.png", dpi=150); plt.close(fig)
        lines.append("\n그림: report/figures/B4_fill_vs_t.png")
    except Exception as exc:  # pragma: no cover
        lines.append(f"\n(그림 생략: {exc})")
    text = "\n".join(lines) + "\n"
    (OUT / "fill_rule.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

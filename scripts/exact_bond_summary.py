#!/usr/bin/env python
"""Exact-evolution summary of the bond-disorder benchmark (report/D_bond_plan.md): half-cut entanglement, excess entanglement
and pair fidelity for coupling disorder J_ij = 1 + W u_ij (eta = 0) next to on-site disorder of the same realisation indices,
the Bell-less control, and the h_x = 0 closed form of the first revival.

All values are read at stored output times of the 0.05 grid: "t = 1.55" is the grid point nearest to pi/2 and "t = 3.15" the
one nearest to pi (the bond-disorder benchmark was run without --revival-times, like the step-C on-site files it is compared with).
The two disorder kinds are independent random streams, so standard errors across kinds are unpaired.

h_x = 0 closed form: the pair coherence is c(t) = prod over the 6 external bonds of cos(2 J_k t), F = (1 + |c|)/2. Its ensemble
mean for independent u_k ~ U[-1, 1] is (1 + m(t)^6)/2 with m(t) = E|cos(2 J t (1 + W u))| (numerical quadrature).

Outputs in data/peps_bond/mechanism/: exact_summary_L{L}.csv, control_summary_L{L}.csv, hx0_revival_L{L}.csv, exact_summary_L{L}.md

  python scripts/exact_bond_summary.py --L 4 --W 0.1 0.25 0.5 1 --eta 0 0.5 1 2 4 8 --rmax 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tnent.lattice import Lattice  # noqa: E402

XB, XS = ROOT / "data/exact_bond", ROOT / "data/exact"


def at(t, y, x):
    k = int(np.argmin(np.abs(t - x)))
    return float(y[k]), float(t[k])


def mse(x):
    x = np.asarray(x, float)
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--W", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--eta", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--rmax", type=int, default=4)
    args = ap.parse_args()
    L = args.L
    lat = Lattice(L)
    a, b = lat.pair()
    ext = [k for k, (i, j) in enumerate(lat.bonds()) if (i in (a, b)) != (j in (a, b))]
    out = ROOT / "data/peps_bond/mechanism"
    out.mkdir(parents=True, exist_ok=True)
    z0 = np.load(XS / f"agg_L{L}_hx0_J1_Phi+.npz", allow_pickle=True)   # uniform-J commuting baseline (eta-independent)
    S0t, S0u = np.asarray(z0["times"], float), np.asarray(z0["S_half_mean_eta0"], float)
    rows, ctrl, hx0 = [], [], []

    def collect(kind, strength, files, baselines):
        per = []
        for f, S0 in zip(files, baselines):
            z = np.load(f)
            t = np.asarray(z["times"], float); S = np.asarray(z["S_half"], float); F = np.asarray(z["fef_ab"], float); C = np.asarray(z["C_ab"], float)
            dS = S - S0(t)
            per.append({"S2": at(t, S, 2.0)[0], "S5": at(t, S, 5.0)[0], "S10": at(t, S, 10.0)[0], "S0_tmean": float(S0(t).mean()), "dS5": at(t, dS, 5.0)[0], "dS_max": float(dS.max()),
                        "F_1.55": at(t, F, np.pi / 2)[0], "t_near_pi2": at(t, F, np.pi / 2)[1], "F_3.15": at(t, F, np.pi)[0], "t_near_pi": at(t, F, np.pi)[1], "C_1.55": at(t, C, np.pi / 2)[0]})
        if not per:
            return
        p = pd.DataFrame(per)
        row = {"kind": kind, "strength": strength, "n": len(p)}
        for c in ("S2", "S5", "S10", "S0_tmean", "dS5", "dS_max", "F_1.55", "F_3.15", "C_1.55"):
            row[c], row[c + "_se"] = mse(p[c])
        row["t_near_pi2"], row["t_near_pi"] = float(p.t_near_pi2.iloc[0]), float(p.t_near_pi.iloc[0])
        rows.append(row)

    for eta in args.eta:
        files = [XS / f"L{L}_hx0.5_J1_Phi+" / f"eta{eta:g}_r{r:04d}.npz" for r in range(args.rmax + 1)]
        files = [f for f in files if f.exists()]
        collect("on-site eta", eta, files, [lambda t: np.interp(t, S0t, S0u)] * len(files))
    for W in args.W:
        files, bases = [], []
        for r in range(args.rmax + 1):
            f = XB / f"L{L}_hx0.5_J1_Phi+_W{W:g}" / f"eta0_r{r:04d}.npz"
            f0 = XB / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"eta0_r{r:04d}.npz"
            if f.exists() and f0.exists():
                E0 = np.load(f0)
                files.append(f); bases.append(lambda t, t0=np.asarray(E0["times"], float), s0=np.asarray(E0["S_half"], float): np.interp(t, t0, s0))
        collect("bond W", W, files, bases)
        # Bell-less control: half-cut entropy with and without the pair, same couplings
        cs = []
        for r in range(args.rmax + 1):
            f = XB / f"L{L}_hx0.5_J1_Phi+_W{W:g}" / f"eta0_r{r:04d}.npz"
            fc = XB / f"L{L}_hx0.5_J1_none_W{W:g}" / f"eta0_r{r:04d}.npz"
            if f.exists() and fc.exists():
                zb, zc = np.load(f), np.load(fc)
                assert np.array_equal(zb["J_bond"], zc["J_bond"])
                tb = np.asarray(zb["times"], float)
                row_ = {f"S{x:g}_{k}": at(tb, np.asarray(z["S_half"], float), x)[0] for x in (2.0, 5.0, 10.0) for k, z in (("bell", zb), ("control", zc))}
                # initial energies <H>: the Bell state has J_ab + h_x (N - 2), the control h_x N, so they differ by J_ab - 2 h_x = W u_ab at J = 2 h_x
                eb, ec = (json.load(open(q.with_suffix(".json"))).get("energy_t0", np.nan) for q in (f, fc))
                row_["dE0"] = eb - ec
                cs.append(row_)
        if cs:
            c = pd.DataFrame(cs)
            row = {"W": W, "n": len(c)}
            for x in (2, 5, 10):
                row[f"S{x}_bell"], row[f"S{x}_control"] = c[f"S{x}_bell"].mean(), c[f"S{x}_control"].mean()
                row[f"S{x}_diff"], row[f"S{x}_diff_se"] = mse(c[f"S{x}_bell"] - c[f"S{x}_control"])   # paired: same couplings
            row["dE0_min"], row["dE0_max"] = float(c.dE0.min()), float(c.dE0.max())
            ctrl.append(row)
        # h_x = 0: data versus closed form at the same stored time, and the ensemble mean of the closed form
        hs = []
        for r in range(args.rmax + 1):
            f0 = XB / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"eta0_r{r:04d}.npz"
            if not f0.exists():
                continue
            E0 = np.load(f0)
            t = np.asarray(E0["times"], float); Jb = np.asarray(E0["J_bond"], float)
            Fd, tk = at(t, np.asarray(E0["fef_ab"], float), np.pi / 2)
            hs.append({"F_data": Fd, "F_closed": (1 + abs(np.prod(np.cos(2 * Jb[ext] * tk)))) / 2, "t": tk})
        if hs:
            h = pd.DataFrame(hs)
            u = np.linspace(-1, 1, 400001)
            m = lambda tt: float(np.trapezoid(np.abs(np.cos(2 * tt * (1 + W * u))), u) / 2)       # noqa: E731  E|cos(2 J t (1 + W u))|
            hx0.append({"W": W, "n": len(h), "t": float(h.t.iloc[0]), "F_data_mean": mse(h.F_data)[0], "F_data_se": mse(h.F_data)[1], "max_abs_data_minus_closed": float((h.F_data - h.F_closed).abs().max()),
                        "F_ensemble_t": (1 + m(float(h.t.iloc[0])) ** len(ext)) / 2, "F_ensemble_pi2": (1 + m(np.pi / 2) ** len(ext)) / 2, "n_external_bonds": len(ext)})

    rows, ctrl, hx0 = pd.DataFrame(rows), pd.DataFrame(ctrl), pd.DataFrame(hx0)
    rows.to_csv(out / f"exact_summary_L{L}.csv", index=False)
    ctrl.to_csv(out / f"control_summary_L{L}.csv", index=False)
    hx0.to_csv(out / f"hx0_revival_L{L}.csv", index=False)
    f2 = lambda m, s, nd=2: f"{m:.{nd}f} ± {s:.{nd}f}" if np.isfinite(s) and s > 0 else f"{m:.{nd}f}"  # noqa: E731
    lines = [f"# 결합 무질서 정확 계산 요약 L = {L} (scripts/exact_bond_summary.py)\n",
             f"읽은 시각은 0.05 격자의 저장 시각이다: π/2 근처 = {rows.t_near_pi2.iloc[0]:.2f}, π 근처 = {rows.t_near_pi.iloc[0]:.2f}. 평균 ± SE (실현 r 0..{args.rmax}).\n",
             "| 종류 | 세기 | n | S_half(2) | S_half(5) | S_half(10) | dS(5) | max_t dS | F(1.55) | F(3.15) | C_ab(1.55) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows.itertuples():
        lines.append(f"| {x.kind} | {x.strength:g} | {x.n} | {f2(x.S2, x.S2_se)} | {f2(x.S5, x.S5_se)} | {f2(x.S10, x.S10_se)} | {f2(x.dS5, x.dS5_se)} | {f2(x.dS_max, x.dS_max_se)} | "
                     f"{f2(rows.loc[x.Index, 'F_1.55'], rows.loc[x.Index, 'F_1.55_se'], 3)} | "
                     f"{f2(rows.loc[x.Index, 'F_3.15'], rows.loc[x.Index, 'F_3.15_se'], 3)} | {f2(rows.loc[x.Index, 'C_1.55'], rows.loc[x.Index, 'C_1.55_se'], 3)} |")
    if ctrl.empty:
        lines.append("\n(Bell 쌍 없는 대조군은 이 격자에서 돌리지 않았다.)")
    else:
        lines += ["\n## Bell 쌍 없는 대조군 (같은 결합, 짝지은 차이 ± SE)\n",
                  "초기 에너지 ⟨H⟩는 Bell 쌍이 있으면 J_ab + h_x (N − 2), 없으면 h_x N이라 결합 무질서에서는 실현마다 W u_ab만큼 다르다(마지막 열).\n",
                  "| W | n | S_half(2) Bell − 대조 | S_half(5) | S_half(10) | 초기 에너지 차이의 범위 |", "|---|---|---|---|---|---|"]
        for x in ctrl.itertuples():
            lines.append(f"| {x.W:g} | {x.n} | {x.S2_bell:.2f} − {x.S2_control:.2f} = {f2(x.S2_diff, x.S2_diff_se)} | {x.S5_bell:.2f} − {x.S5_control:.2f} = {f2(x.S5_diff, x.S5_diff_se)} | "
                         f"{x.S10_bell:.2f} − {x.S10_control:.2f} = {f2(x.S10_diff, x.S10_diff_se)} | {x.dE0_min:+.3f} … {x.dE0_max:+.3f} |")
    lines += [f"\n## h_x = 0의 첫 되살아남 (pair fidelity; 바깥 bond {len(ext)}개의 닫힌 식)\n",
              "| W | n | 저장 시각 | 자료 평균 ± SE | 자료 − 닫힌 식 (최대 절댓값) | 닫힌 식의 앙상블 평균 (같은 시각) | 앙상블 평균 (정확한 π/2) |", "|---|---|---|---|---|---|---|"]
    for x in hx0.itertuples():
        lines.append(f"| {x.W:g} | {x.n} | {x.t:.2f} | {f2(x.F_data_mean, x.F_data_se, 3)} | {x.max_abs_data_minus_closed:.1e} | {x.F_ensemble_t:.3f} | {x.F_ensemble_pi2:.3f} |")
    text = "\n".join(lines) + "\n"
    (out / f"exact_summary_L{L}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

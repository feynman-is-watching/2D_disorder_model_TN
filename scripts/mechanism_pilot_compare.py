#!/usr/bin/env python
"""Do the internal indicators of the PEPS runs behave the same way on 4x4, 5x5 (benchmark, D = 8) and 6x6, 8x8
(pilot, D = 8)? If the mechanism is local (X-driven dressing whose growth disorder slows), the loop weights of
the norm network and the BP-vs-loop pair distance should be nearly L-independent at fixed (eta, t), while the
cumulative truncation indicator (a per-step maximum over all gates) grows with the number of gates.

Inputs: data/peps/mechanism/points_L4.csv, points_L5.csv (scripts/mechanism_D.py) and
data/peps/mechanism/pilot_indicators.csv (scripts/mechanism_pilot.py, run on karax).
Outputs: data/peps/mechanism/pilot_compare.csv (per (L, eta): indicator crossing times and values, means over r)
and report/figures/M4_indicators_vs_L.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from indicators_D import first_exceed  # noqa: E402

THETA_TR, THETA_BL = 1e-4, 7.5e-2
COLS = ["L", "eta", "r", "t", "trunc_cum", "max_bond", "lw4", "lw8", "loop_c", "td_bploop_pair", "bp_converged"]


def main():
    parts = []
    for L in (4, 5):
        p = pd.read_csv(ROOT / f"data/peps/mechanism/points_L{L}.csv")
        p = p[p.D == 8]
        parts.append(p[COLS])
    pil = pd.read_csv(ROOT / "data/peps/mechanism/pilot_indicators.csv")
    parts.append(pil[COLS])
    df = pd.concat(parts, ignore_index=True)
    df["lw8_ff"] = df.groupby(["L", "eta", "r"]).lw8.transform(lambda s: s.ffill())
    df["lw4_ff"] = df.groupby(["L", "eta", "r"]).lw4.transform(lambda s: s.ffill())
    rows = []
    for (L, eta, r), g in df.groupby(["L", "eta", "r"]):
        g = g.sort_values("t")
        t = g.t.values
        row = {"L": L, "eta": eta, "r": r, "t_end": t[-1],
               "t_tr": first_exceed(t, g.trunc_cum.values, THETA_TR), "t_bl": first_exceed(t, g.td_bploop_pair.values, THETA_BL),
               "t_lw8_1e-3": first_exceed(t, g.lw8_ff.values, 1e-3), "t_lw8_4.5e-3": first_exceed(t, g.lw8_ff.values, 4.5e-3),
               "t_lw4_1e-2": first_exceed(t, g.lw4_ff.values, 1e-2), "t_bond_sat": float(t[np.argmax(g.max_bond.values >= 8)]) if (g.max_bond.values >= 8).any() else np.nan,
               "n_unconverged": int((~g.bp_converged.astype(bool)).sum())}
        for x in (1.0, 2.0, 3.0, 5.0):
            k = int(np.argmin(np.abs(t - x)))
            row[f"trunc_cum_t{x:g}"] = g.trunc_cum.values[k]; row[f"lw8_t{x:g}"] = g.lw8_ff.values[k]; row[f"bl_t{x:g}"] = g.td_bploop_pair.values[k]
            row[f"loop_c_t{x:g}"] = g.loop_c.ffill().values[k]
        rows.append(row)
    per = pd.DataFrame(rows)
    per.to_csv(ROOT / "data/peps/mechanism/pilot_compare_perrun.csv", index=False)
    agg = per.groupby(["L", "eta"]).agg(n=("r", "size"), t_tr=("t_tr", "mean"), t_bl=("t_bl", "mean"), t_lw8_1e3=("t_lw8_1e-3", "mean"),
                                        t_lw8_45e3=("t_lw8_4.5e-3", "mean"), t_bond_sat=("t_bond_sat", "mean"),
                                        trunc1=("trunc_cum_t1", "mean"), trunc2=("trunc_cum_t2", "mean"), trunc5=("trunc_cum_t5", "mean"),
                                        lw8_1=("lw8_t1", "mean"), lw8_2=("lw8_t2", "mean"), lw8_5=("lw8_t5", "mean"),
                                        bl_1=("bl_t1", "mean"), bl_2=("bl_t2", "mean"), bl_5=("bl_t5", "mean"),
                                        c_2=("loop_c_t2", "mean"), c_5=("loop_c_t5", "mean"), unconv=("n_unconverged", "sum")).reset_index()
    agg.to_csv(ROOT / "data/peps/mechanism/pilot_compare.csv", index=False)
    lines = ["# 격자 크기별 내부 지표 (D = 8; 4×4·5×5 벤치마크, 6×6·8×8 pilot; 실현 평균, η = 0은 1개)\n",
             "t_tr: 누적 절단 > 1e−4 직전 시각; t_bl: BP–loop pair 거리 > 0.075 직전 시각; t_lw8: 크기-8 loop 최대 가중치가 1e−3 / 4.5e−3을 넘기 직전 시각; "
             "t_sat: max bond가 8에 처음 도달한 시각. 값 열은 t = 1, 2, 5에서의 누적 절단, lw8, BP–loop 거리, loop c.\n",
             "| L | η | n | t_tr | t_bl | t_lw8>1e−3 | t_lw8>4.5e−3 | t_sat | trunc(1) | trunc(2) | trunc(5) | lw8(1) | lw8(2) | lw8(5) | bl(1) | bl(2) | bl(5) | c(2) | c(5) |",
             "|" + "---|" * 19]
    for _, r in agg.sort_values(["eta", "L"]).iterrows():
        lines.append(f"| {int(r.L)} | {r.eta:g} | {int(r.n)} | {r.t_tr:.2f} | {r.t_bl:.2f} | {r.t_lw8_1e3:.2f} | {r.t_lw8_45e3:.2f} | {r.t_bond_sat:.2f} | "
                     f"{r.trunc1:.1e} | {r.trunc2:.1e} | {r.trunc5:.1e} | {r.lw8_1:.1e} | {r.lw8_2:.1e} | {r.lw8_5:.1e} | {r.bl_1:.1e} | {r.bl_2:.1e} | {r.bl_5:.1e} | {r.c_2:.2f} | {r.c_5:.2f} |")
    text = "\n".join(lines) + "\n"
    (ROOT / "data/peps/mechanism/pilot_compare.md").write_text(text)
    print(text)
    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    etas = [1.0, 4.0, 16.0]
    Ls = sorted(df.L.unique())
    cmap = plt.get_cmap("plasma")
    colL = {L: cmap(i / max(1, len(Ls) - 1) * 0.85) for i, L in enumerate(Ls)}
    fig, ax = plt.subplots(3, len(etas), figsize=(4.2 * len(etas), 9), sharex=True)
    for j, eta in enumerate(etas):
        for L in Ls:
            g = df[(df.L == L) & (df.eta == eta)]
            if not len(g):
                continue
            m = g.groupby("t").agg(trunc_cum=("trunc_cum", "mean"), lw8=("lw8", "mean"), bl=("td_bploop_pair", "mean"))
            ax[0, j].semilogy(m.index, m.trunc_cum + 1e-16, color=colL[L], label=f"L = {L}")
            mm = m.lw8.dropna()
            ax[1, j].semilogy(mm.index, mm.values + 1e-16, "o-", ms=3, color=colL[L])
            ax[2, j].semilogy(m.index, m.bl + 1e-16, color=colL[L])
        ax[0, j].axhline(THETA_TR, color="k", ls="--", lw=1); ax[2, j].axhline(THETA_BL, color="k", ls="--", lw=1)
        ax[0, j].set_title(f"η = {eta:g}"); ax[2, j].set_xlabel("t J")
    ax[0, 0].set_ylabel("cumulative truncation (θ_tr dashed)"); ax[1, 0].set_ylabel("max |Z_l|, loops of size 8"); ax[2, 0].set_ylabel("BP vs loop pair distance (θ_bl dashed)")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Internal indicators versus lattice size (D = 8, realisation means)", fontsize=11)
    fig.tight_layout(); fig.savefig(ROOT / "report/figures/M4_indicators_vs_L.png", dpi=150)
    print("figure: report/figures/M4_indicators_vs_L.png")


if __name__ == "__main__":
    main()

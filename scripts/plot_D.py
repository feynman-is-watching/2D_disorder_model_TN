#!/usr/bin/env python
"""Figures for step D from the PEPS-vs-exact comparison CSVs (scripts/compare_peps_exact.py).

  D1  trusted time t_trust versus eta for the three results (dense PEPS state, loop-corrected BP, plain BP),
      one panel per bond dimension; mean over realisations with the min-max band.
  D2  pair RDM error versus time at eta = 0, 4, 16 (D fixed): time-evolution error, BP contraction error,
      loop-corrected contraction error, with the 0.02 trust line.
  D3  loop decay rate c versus time for all eta (D fixed), with c0 = log(2(Delta-1)) + 1/2.

  python scripts/plot_D.py "data/peps/compare/*_g8_*.csv" --L 4 --D 8 --out report/figures
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAT = re.compile(r"L(?P<L>\d+)_hx(?P<hx>[\d.]+)_J(?P<J>[\d.-]+)_(?P<bell>[^_]+)_D(?P<D>\d+)_dt(?P<dt>[\d.]+)(?:_g(?P<g>\d+))?_eta(?P<eta>[\d.]+)_r(?P<r>\d+)")
# validated categorical palette (dataviz skill, light surface): blue, orange, aqua
C_EVO, C_LOOP, C_BP = "#2a78d6", "#eb6834", "#1baf7a"
# sequential blue ramp for ordered eta (light -> dark)
BLUES = ["#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
C0 = np.log(2 * 3) + 0.5
TEXT = "#0b0b0b"; MUTED = "#52514e"

import matplotlib.font_manager as fm
_korean = [f for f in ("Apple SD Gothic Neo", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR") if any(x.name == f for x in fm.fontManager.ttflist)]
plt.rcParams["font.family"] = _korean + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
                     "legend.frameon": False, "lines.linewidth": 1.6})


def load(pattern, L):
    runs = []
    for f in sorted(glob.glob(pattern)):
        m = PAT.search(Path(f).stem)
        if not m or int(m["L"]) != L:
            continue
        df = pd.read_csv(f)
        df["D"], df["eta"], df["r"], df["dt"] = int(m["D"]), float(m["eta"]), int(m["r"]), float(m["dt"])
        df["gloops"] = int(m["g"]) if m["g"] else 6
        runs.append(df)
    return pd.concat(runs, ignore_index=True)


def t_trust(df, fcol, tdcol, only_dense=False, f_tol=0.01, td_tol=0.02):
    if only_dense and "dense" in df:
        df = df[df.dense.astype(bool)]
    ok = ((df[fcol] <= f_tol) & (df[tdcol] <= td_tol)).fillna(False).values
    if ok.all():
        return float(df.t.iloc[-1])
    k = int(np.argmin(ok))
    return float(df.t.iloc[k - 1]) if k > 0 else 0.0


def t_trust_all(df, f_tol=0.01, td_tol=0.02):
    """Full pre-registered criterion for the loop-corrected result: F and C_ab errors <= 0.01, all region RDM distances <= 0.02."""
    ok = (df.loop_dfef_ab <= f_tol) & (df.loop_dC_ab <= f_tol) & (df.td_looptot_pair <= td_tol)
    for r in ("tri", "plaq", "line4"):
        if f"td_looptot_{r}" in df:
            ok &= df[f"td_looptot_{r}"] <= td_tol
    ok = ok.fillna(False).values
    if ok.all():
        return float(df.t.iloc[-1])
    k = int(np.argmin(ok))
    return float(df.t.iloc[k - 1]) if k > 0 else 0.0


def fig_D1(data, dt, out, L=4):
    Ds = sorted(data.D.unique())
    fig, axes = plt.subplots(1, len(Ds), figsize=(3.2 * len(Ds), 3.0), sharey=True, squeeze=False)
    for ax, D in zip(axes[0], Ds):
        sub = data[(data.D == D) & (data.dt == dt)]
        rows = []
        for (eta, r), g in sub.groupby(["eta", "r"]):
            g = g.sort_values("t")
            rows.append({"eta": eta, "r": r, "evo": t_trust(g, "dfef_ab", "td_evo_pair", only_dense=True),
                         "loop": t_trust(g, "loop_dfef_ab", "td_looptot_pair"), "bp": t_trust(g, "bp_dfef_ab", "td_bptot_pair"),
                         "loop_all": t_trust_all(g)})
        tt = pd.DataFrame(rows)
        x = np.array(sorted(tt.eta.unique()))
        xs = np.where(x == 0, 0.25, x)  # plot eta = 0 at 0.25 on the log axis
        for key, col, label, style in (("evo", C_EVO, "PEPS 상태 (dense), pair 기준", "o-"), ("loop", C_LOOP, "loop 보정 BP, pair 기준", "o-"),
                                       ("loop_all", C_LOOP, "loop 보정 BP, 전체 기준 (C_ab·영역 RDM 포함)", "s--"), ("bp", C_BP, "BP만, pair 기준", "o-")):
            g = tt.groupby("eta")[key]
            ax.plot(xs, g.mean().values, style, color=col, label=label, ms=4)
            if key != "loop_all":
                ax.fill_between(xs, g.min().values, g.max().values, color=col, alpha=0.15, lw=0)
        ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([f"{v:g}" for v in x])
        ax.set_title(f"D = {D}", color=TEXT); ax.set_xlabel("η"); ax.grid(True, axis="y")
        ax.set_ylim(0, 10.5)
    axes[0][0].set_ylabel("신뢰 시각 t_trust (단위 1/J)")
    axes[0][0].legend(loc="upper left", fontsize=7)
    fig.suptitle(f"{L}×{L}: 신뢰 시각 (pair 기준: |ΔF| ≤ 0.01, pair RDM 거리 ≤ 0.02; 전체 기준: + |ΔC_ab| ≤ 0.01, tri·plaq·line4 RDM 거리 ≤ 0.02); 실현 평균, 띠 = 최소–최대", fontsize=8, color=TEXT)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def fig_D2(data, D, dt, out, etas=(0.0, 4.0, 16.0), L=4):
    fig, axes = plt.subplots(1, len(etas), figsize=(3.2 * len(etas), 3.0), sharey=True, squeeze=False)
    for ax, eta in zip(axes[0], etas):
        sub = data[(data.D == D) & (data.dt == dt) & (data.eta == eta)]
        if sub.empty:
            continue
        dense = sub[sub.dense.astype(bool)] if "dense" in sub else sub
        # contraction errors are measured against the dense PEPS RDM, so they exist only at dense times;
        # the total errors (vs exact) exist at every time
        for col, c, label, grp, style in (("td_evo_pair", C_EVO, "시간진화 (dense 대 정확)", dense, "o-"), ("td_bp_pair", C_BP, "수축: BP", dense, "o-"),
                                          ("td_loop_pair", C_LOOP, "수축: loop 보정", dense, "o-")):
            m = grp.groupby("t")[col].mean()
            ax.plot(m.index, np.maximum(m.values, 1e-7), style, color=c, label=label, ms=2.5 if len(m) < 60 else 0, lw=1.6 if len(m) >= 60 else 1.0)
        ax.axhline(0.02, color=MUTED, lw=0.8, ls=":"); ax.set_yscale("log"); ax.set_ylim(1e-6, 1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"$10^{{{int(round(np.log10(y)))}}}$"))
        ax.set_title(f"η = {eta:g}", color=TEXT); ax.set_xlabel("t (1/J)"); ax.grid(True, axis="y")
    axes[0][0].set_ylabel("pair RDM trace distance"); axes[0][0].legend(loc="lower right", fontsize=7)
    fig.suptitle(f"{L}×{L}, D = {D}: 시간진화 오차와 두 수축 오차 (실현 평균; 점선 0.02)", fontsize=9, color=TEXT)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def fig_D3(data, D, dt, out, L=4):
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    sub = data[(data.D == D) & (data.dt == dt)]
    etas = sorted(sub.eta.unique())
    for i, eta in enumerate(etas):
        s = sub[sub.eta == eta]
        s = s[np.isfinite(s.loop_c)]
        m = s.groupby("t").loop_c.mean()
        ax.plot(m.index, m.values, "o-", ms=2.5, color=BLUES[min(i + 2, len(BLUES) - 1)], label=f"η = {eta:g}")
    ax.axhline(C0, color=MUTED, lw=0.8, ls=":"); ax.text(10, C0 + 0.05, "c₀ = 2.29", ha="right", color=MUTED, fontsize=8)
    ax.set_xlabel("t (1/J)"); ax.set_ylabel("loop 감쇠율 c"); ax.grid(True, axis="y"); ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title(f"{L}×{L}, D = {D}: |Z_l| ~ e^(−c|l|) 의 c (크기 4–8 loop, 실현 평균)", fontsize=9, color=TEXT)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern"); ap.add_argument("--L", type=int, default=4); ap.add_argument("--D", type=int, default=8)
    ap.add_argument("--dt", type=float, default=0.025); ap.add_argument("--out", default="report/figures"); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    data = load(args.pattern, args.L)
    fig_D1(data, args.dt, Path(args.out) / f"D1_ttrust_vs_eta_L{args.L}{args.tag}.png", L=args.L)
    fig_D2(data, args.D, args.dt, Path(args.out) / f"D2_errors_vs_t_L{args.L}_D{args.D}{args.tag}.png", L=args.L)
    fig_D3(data, args.D, args.dt, Path(args.out) / f"D3_loop_c_L{args.L}_D{args.D}{args.tag}.png", L=args.L)
    print("wrote figures to", args.out)


if __name__ == "__main__":
    main()

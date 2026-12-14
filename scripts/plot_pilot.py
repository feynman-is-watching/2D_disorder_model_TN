#!/usr/bin/env python
"""Figures of the step-D pilot (6x6 and 8x8; PEPS D = 8, dt = 0.025, loop corrections <= 8), slide format.

Only the pair fidelity F is drawn, and only inside the trusted time of the section-5 pair rule: the rule is validated for the
pair RDM (|dF| <= 0.01), not for the 4-site regions, QFI, GMN or the CKW budget (data/peps/PILOT_D.md).

Inputs
  data/peps/pilot/ts_peps_L{6,8}.npz, ts_exact_L4.npz   per-run time series (scripts/pilot_timeseries.py)
  data/peps/pilot/perrun.csv, agg.csv, paired_crossL.csv  pre-registered analysis (scripts/analyze_pilot.py)
  data/peps/pilot/etac_grids.csv                          eta_c on matched grids (scripts/etac_grids.py)
  data/exact/perreal/L{4,5}_Phi+.csv, data/exact_rt/perreal/L{4,5}_Phi+.csv   exact per-realisation values (scripts/resonance.py)
Outputs: report/figures/P1..P5 (PNG) and data/peps/pilot/fig_numbers.json (every number drawn in P2-P5 and the reach in P1).

P1  mean F(t) on 6x6 and 8x8 for eta = 0, 1, 4, 16: at each time the mean over the runs still trusted at that time; full
    colour while >= 90% of the runs are trusted, faint while >= 20 runs are; black thin line = exact 4x4 mean over the same
    runs at the same time (same disorder landscapes); lower strip = fraction of runs trusted.
P2  first revival F(pi/2) against eta for L = 4, 5 (exact) and 6, 8 (PEPS), realisations r <= 49: overview and zoom.
P3  finite-size shift: paired difference F_L - F_4x4 on common realisations against eta; eta_c against L.
P4  trusted time of the pair rule against eta (median and quartiles).
P5  later revivals at eta = 16: survivor mean of the window peak, exact 4x4 on the same survivors and on all 50; paired difference.

  python scripts/plot_pilot.py            # all figures
  python scripts/plot_pilot.py P1 P3
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
PIL = ROOT / "data/peps/pilot"
OUT = ROOT / "report/figures"

INK, ACCENT, TEAL, BLUE, MUTED, GRID = "#1F2A44", "#E4572E", "#1BAF7A", "#2A78D6", "#6B7280", "#E5E7EB"
ETAS_REF = [0, 0.5, 1, 2, 4, 8, 16]                      # colour scale of the 4x4 slides
ETA_COLOR = {e: plt.get_cmap("plasma")(v) for e, v in zip(ETAS_REF, np.linspace(0.02, 0.85, len(ETAS_REF)))}
ETA_ALL = [0, 0.5, 1, 1.5, 2, 3, 4, 8, 16]
ETA_OVER = [0, 0.5, 1, 1.5, 2, 3, 4, 16]                 # eta values that at least two lattices share
L_COLOR = {4: INK, 5: ACCENT, 6: BLUE, 8: TEAL}
L_MARK = {4: "o", 5: "s", 6: "D", 8: "^"}
L_FILL = {4: INK, 5: "white", 6: BLUE, 8: "white"}
L_LABEL = {4: r"$4\times4$ exact", 5: r"$5\times5$ exact", 6: r"$6\times6$ PEPS", 8: r"$8\times8$ PEPS"}
RMAX = 49                                                # common realisations of the pilot
NUM: dict = {}

plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath,amssymb,bm}", "font.family": "serif",
    "font.size": 15, "axes.labelsize": 16, "axes.titlesize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6, "axes.grid": True,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2.2, "savefig.dpi": 200, "figure.dpi": 100,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print(f"saved {path.relative_to(ROOT)}")


def truthy(s):
    return s.astype(str).str.lower().isin(["true", "1"])


def load_perrun():
    per = pd.read_csv(PIL / "perrun.csv")
    per = per[~((per.eta == 0) & (per.r != 0))]            # eta = 0: one computation (eta_i = 0 on every site)
    return per.drop_duplicates(["L", "eta", "r"])


def load_exact(col):
    """Exact per-realisation values of one column; files with the exact n*pi/2 output times override the 0.05-grid ones."""
    frames = []
    for d in ("exact", "exact_rt"):
        for L in (4, 5):
            x = pd.read_csv(ROOT / f"data/{d}/perreal/L{L}_Phi+.csv")
            frames.append(x[["L", "eta", "r", col]].assign(src=d))
    ex = pd.concat(frames, ignore_index=True).drop_duplicates(["L", "eta", "r"], keep="last")
    return ex[~((ex.eta == 0) & (ex.r != 0))]


# ------------------------------------------------------------------------------------------------ P1
def fig_F_t():
    E4 = np.load(PIL / "ts_exact_L4.npz")
    etas = [0, 1, 4, 16]
    fig, axs = plt.subplots(2, 2, figsize=(9.8, 4.4), sharex=True, sharey="row",
                            gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.10, "wspace": 0.07})
    tt = np.linspace(0, 10, 2001)
    NUM["P1"] = {}
    for col, L in enumerate([6, 8]):
        P = np.load(PIL / f"ts_peps_L{L}.npz")
        ax, bx = axs[0, col], axs[1, col]
        for n in range(1, 7):
            for a in (ax, bx):
                a.axvline(n * np.pi / 2, color=MUTED, lw=0.6, ls=":", zorder=0)
        ax.plot(tt, 0.5 * (1 + np.abs(np.cos(2 * tt)) ** 6), color=MUTED, lw=1.0, ls="--", zorder=1)  # h_x = 0: F = (1 + |cos 2Jt|^6)/2 (checked against the exact h_x = 0 runs to 2e-15); (1 + 3|c|)/4 was drawn here until 2026-11-23 and is wrong
        for eta in etas:
            tag = f"eta{eta:g}"
            t, F, tr, r = P[f"times__{tag}"], P[f"F__{tag}"], P[f"t_rule__{tag}"], P[f"r__{tag}"]
            N = len(r)
            alive = (tr[:, None] >= t[None, :] - 1e-9) & np.isfinite(F)
            n = alive.sum(0)
            mean = np.where(n > 0, np.where(alive, F, 0.0).sum(0) / np.maximum(n, 1), np.nan)
            n_main = int(np.ceil(0.9 * N))
            n_tail = min(20, n_main)
            main = n >= n_main
            tail = n >= n_tail
            k_main, k_tail = np.flatnonzero(main)[-1], np.flatnonzero(tail)[-1]
            c = ETA_COLOR[eta]
            ax.plot(t[: k_tail + 1], mean[: k_tail + 1], color=c, lw=3.0, alpha=0.5, zorder=2, solid_capstyle="butt")
            ax.plot(t[: k_main + 1], mean[: k_main + 1], color=c, lw=3.0, zorder=3, solid_capstyle="butt")
            ax.plot([t[k_tail]], [mean[k_tail]], marker="o", ms=5, color=c, zorder=4)
            # exact 4x4 on the same runs at the same time (own output grid, no interpolation)
            t4, F4, r4 = E4[f"times__{tag}"], E4[f"F__{tag}"], E4[f"r__{tag}"]
            pos = {int(x): i for i, x in enumerate(r4)}
            F4 = F4[[pos[int(x)] for x in r]]
            ok = np.isfinite(F[:, 0])                      # a run without a loop-series RDM at t = 0 never enters
            alive4 = (tr[:, None] >= t4[None, :] - 1e-9) & ok[:, None]
            n4 = alive4.sum(0)
            mean4 = np.where(n4 > 0, (F4 * alive4).sum(0) / np.maximum(n4, 1), np.nan)
            m4 = t4 <= t[k_tail] + 1e-9
            ax.plot(t4[m4], mean4[m4], color="black", lw=0.9, zorder=5)
            if N > 1:
                bx.step(t, n / N, where="post", color=c, lw=2.0)
            NUM["P1"][f"L{L}_eta{eta:g}"] = {"N": N, "t_90pct": float(t[k_main]), "t_20runs": float(t[k_tail]),
                                              "n_at_end": int(n[k_tail])}
        ax.set_xlim(0, 10); ax.set_ylim(0.2, 1.02)
        bx.set_ylim(0, 1.12); bx.set_yticks([0, 0.5, 1]); bx.axhline(0.9, color=MUTED, lw=0.8, ls="--")
        bx.set_xlabel(r"$Jt$")
        ax.set_title(rf"${L}\times{L}$ PEPS, 50 realisations", loc="left", fontsize=14)
    axs[0, 0].set_ylabel(r"Bell fidelity $F$")
    axs[1, 0].set_ylabel("runs\ntrusted", fontsize=13)
    axs[1, 1].text(9.9, 0.93, r"90\%", color=MUTED, fontsize=11, ha="right", va="bottom")
    axs[1, 0].text(3.4, 0.10, r"full colour: $\ge90\%$ trusted", color=MUTED, fontsize=11, ha="left", va="bottom")
    axs[1, 1].text(3.4, 0.10, r"faint: $\ge20$ runs trusted", color=MUTED, fontsize=11, ha="left", va="bottom")
    # eta = 0 after the first revival: the 4x4 lattice departs from the larger ones (exact 5x5 as the independent check)
    E5 = np.load(PIL / "ts_exact_L5.npz")
    tq = 2.2
    at = lambda d, key: float(d[f"F__{key}"][0][int(np.argmin(np.abs(d[f"times__{key}"] - tq)))])
    NUM["P1"]["eta0_Jt2.2"] = {"L4_exact": at(E4, "eta0"), "L5_exact": at(E5, "eta0"),
                               "L6_peps": at(np.load(PIL / "ts_peps_L6.npz"), "eta0"), "L8_peps": at(np.load(PIL / "ts_peps_L8.npz"), "eta0")}
    h = [Line2D([], [], color=ETA_COLOR[e], lw=3.0, label=rf"$\eta={e:g}$") for e in etas]
    h += [Line2D([], [], color="black", lw=0.9, label=r"exact $4\times4$, same runs"),
          Line2D([], [], color=MUTED, lw=1.0, ls="--", label=r"$h_x=0$")]
    fig.legend(handles=h, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.095), columnspacing=1.2, handlelength=1.5, fontsize=12.5)
    save(fig, "P1_pilot_F_vs_t")


# ------------------------------------------------------------------------------------------------ P2
def peak_table():
    per = load_perrun()
    pe = per[per.L.isin([6, 8]) & truthy(per.usable1)][["L", "eta", "r", "fef_grid1"]]
    df = pd.concat([pe, load_exact("fef_grid1")[["L", "eta", "r", "fef_grid1"]]], ignore_index=True)
    return df[df.r <= RMAX].rename(columns={"fef_grid1": "F"})


def fig_peak():
    df = peak_table()
    st = df.groupby(["L", "eta"]).F.agg(["mean", "sem", "count"]).reset_index()
    NUM["P2"] = {f"L{int(a.L)}_eta{a.eta:g}": {"mean": float(a["mean"]), "se": None if np.isnan(a["sem"]) else float(a["sem"]), "n": int(a["count"])}
                 for _, a in st.iterrows()}
    fig, (ax, zx) = plt.subplots(1, 2, figsize=(9.8, 3.9), gridspec_kw={"wspace": 0.24, "width_ratios": [1.0, 1.0]})
    for L, dx in [(4, -0.13), (5, -0.045), (6, 0.045), (8, 0.13)]:
        s = st[st.L == L].sort_values("eta")
        kw = dict(color=L_COLOR[L], marker=L_MARK[L], mfc=L_FILL[L], ms=7, capsize=2.5, lw=1.8, label=L_LABEL[L])
        o = s[s.eta.isin(ETA_OVER)]
        ax.errorbar([ETA_OVER.index(e) + dx for e in o.eta], o["mean"], yerr=o["sem"].fillna(0), **kw)
        z = s[(s.eta >= 0.5) & (s.eta <= 3)]
        zx.errorbar(z.eta + dx * 0.25, z["mean"], yerr=z["sem"].fillna(0), **kw)
    for a in (ax, zx):
        a.axhline(0.5, color=MUTED, lw=1.0, ls="--")
    ax.text(len(ETA_OVER) - 0.6, 0.462, r"$F=0.5$ (product state)", color=MUTED, fontsize=12, ha="right")
    ax.set_xticks(range(len(ETA_OVER))); ax.set_xticklabels([f"{e:g}" for e in ETA_OVER])
    ax.set_xlabel(r"disorder strength $\eta$"); ax.set_ylabel(r"first revival $F(Jt=\pi/2)$")
    ax.set_ylim(0.3, 0.95); ax.legend(loc="upper left", fontsize=12.5)
    zx.set_xlim(0.3, 3.2); zx.set_ylim(0.445, 0.575); zx.set_xticks([0.5, 1, 1.5, 2, 3])
    zx.set_xlabel(r"disorder strength $\eta$"); zx.set_title("zoom on the crossover", loc="left", fontsize=14)
    save(fig, "P2_pilot_revival_vs_eta")


# ------------------------------------------------------------------------------------------------ P3
def fig_finite_size():
    pc = pd.read_csv(PIL / "paired_crossL.csv")
    pc = pc[pc.n == 1]
    eg = pd.read_csv(PIL / "etac_grids.csv")
    eg = eg[eg["mode"] == "mean"].set_index("case")
    fig, (ax, cx) = plt.subplots(1, 2, figsize=(9.8, 3.8), gridspec_kw={"wspace": 0.30, "width_ratios": [1.45, 1.0]})
    xs = [0.5, 1, 1.5, 2, 3, 4, 16]
    NUM["P3"] = {"shift": {}, "eta_c": {}}
    for pair, L, dx, lab in [("L5ex-L4ex", 5, -0.12, r"$5\times5$ exact"), ("L6-L4ex", 6, 0.0, r"$6\times6$ PEPS"), ("L8-L4ex", 8, 0.12, r"$8\times8$ PEPS")]:
        s = pc[(pc.pair == pair) & pc.eta.isin(xs)].sort_values("eta")
        ax.errorbar([xs.index(e) + dx for e in s.eta], s.mean_diff, yerr=s.se_diff, color=L_COLOR[L], marker=L_MARK[L], mfc=L_FILL[L],
                    ms=7, capsize=2.5, lw=1.8, label=lab)
        for _, a in s.iterrows():
            NUM["P3"]["shift"][f"{pair}_eta{a.eta:g}"] = {"mean_diff": float(a.mean_diff), "se_diff": float(a.se_diff), "n_common": int(a.n_common)}
    ax.axhline(0, color=MUTED, lw=1.0)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([f"{e:g}" for e in xs])
    ax.set_xlabel(r"disorder strength $\eta$"); ax.set_ylabel(r"$F_L(\pi/2)-F_{4\times4}(\pi/2)$")
    ax.set_ylim(-0.008, 0.032); ax.legend(loc="upper right", fontsize=12.5)
    ax.set_title("same disorder landscapes, paired", loc="left", fontsize=14)
    for L, case in [(4, "L4ex_full_r0-49"), (5, "L5ex_C2grid_r0-49"), (6, "L6peps_full_r0-49")]:
        a = eg.loc[case]
        cx.errorbar([L], [a.eta_c], yerr=[[a.eta_c - a.ci_lo], [a.ci_hi - a.eta_c]], color=L_COLOR[L], marker=L_MARK[L], mfc=L_FILL[L], ms=8, capsize=4, lw=1.8)
        cx.text(L + 0.22, a.eta_c, f"{a.eta_c:.2f}", va="center", fontsize=13, color=L_COLOR[L])
        NUM["P3"]["eta_c"][f"L{L}"] = {"case": case, "eta_c": float(a.eta_c), "ci_lo": float(a.ci_lo), "ci_hi": float(a.ci_hi), "n_r": int(a.n_r)}
    a8 = eg.loc["L8peps_pilotgrid_r0-49"]
    cx.annotate("", xy=(8, 0.80), xytext=(8, 1.0), arrowprops=dict(arrowstyle="-|>", color=L_COLOR[8], lw=1.8))
    cx.plot([8], [1.0], marker=L_MARK[8], mfc="white", color=L_COLOR[8], ms=8)
    cx.text(7.75, 1.04, r"$\le 1$", ha="right", va="bottom", fontsize=13, color=L_COLOR[8])
    NUM["P3"]["eta_c"]["L8"] = {"case": "L8peps_pilotgrid_r0-49", "eta_c": None, "note": "grid {1,2,4,16} starts above the crossing: eta_c <= 1",
                                "frac_no_crossing": float(a8.frac_no_crossing)}
    cx.set_xlim(3.4, 8.8); cx.set_xticks([4, 5, 6, 8]); cx.set_xticklabels([r"$4$", r"$5$", r"$6$", r"$8$"])
    cx.set_ylim(0.72, 1.5); cx.set_xlabel(r"lattice size $L$"); cx.set_ylabel(r"crossover $\eta_c$")
    cx.set_title(r"mean $F(\pi/2)=0.5$", loc="left", fontsize=14)
    save(fig, "P3_pilot_finite_size")


# ------------------------------------------------------------------------------------------------ P4
def fig_t_rule():
    ag = pd.read_csv(PIL / "agg.csv")
    ag = ag[ag.n == 1]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for n in range(1, 7):
        y = n * np.pi / 2 + 0.1
        ax.axhline(y, color=MUTED, lw=0.7, ls=":")
        ax.text(len(ETA_ALL) - 0.42, y, rf"$n={n}$", color=MUTED, fontsize=11.5, va="center", ha="left")
    NUM["P4"] = {}
    for L, dx, ms, lw in [(4, -0.18, 5, 1.2), (5, -0.06, 5, 1.2), (6, 0.06, 7, 1.8), (8, 0.18, 7, 1.8)]:
        s = ag[ag.L == L].sort_values("eta")
        lab = L_LABEL[L].replace("exact", "PEPS") + (r" ($n=50$)" if L >= 6 else rf" ($n={int(s.N.max())}$)")
        ax.errorbar([ETA_ALL.index(e) + dx for e in s.eta], s.t_rule_median, yerr=[s.t_rule_median - s.t_rule_q25, s.t_rule_q75 - s.t_rule_median],
                    color=L_COLOR[L], marker=L_MARK[L], mfc=L_FILL[L], ms=ms, capsize=2.5, lw=lw, alpha=1.0 if L >= 6 else 0.75, label=lab)
        for _, a in s.iterrows():
            NUM["P4"][f"L{int(a.L)}_eta{a.eta:g}"] = {"N": int(a.N), "median": float(a.t_rule_median), "q25": float(a.t_rule_q25), "q75": float(a.t_rule_q75),
                                                       "frac_censored": float(a.frac_censored)}
    ax.set_xticks(range(len(ETA_ALL))); ax.set_xticklabels([f"{e:g}" for e in ETA_ALL])
    ax.set_xlim(-0.5, len(ETA_ALL) - 0.45)
    ax.set_ylim(0, 10.6); ax.set_xlabel(r"disorder strength $\eta$"); ax.set_ylabel(r"trusted time $Jt_{\rm rule}$ (median, quartiles)")
    ax.legend(loc="upper left", fontsize=12, bbox_to_anchor=(0.0, 0.93))
    ax.text(len(ETA_ALL) - 0.42, 10.45, "revival", color=MUTED, fontsize=11.5, va="center", ha="left")
    save(fig, "P4_pilot_trusted_time")


# ------------------------------------------------------------------------------------------------ P5
def fig_later():
    per = load_perrun()
    # exact window peaks; runs with the exact n*pi/2 output times (data/exact_rt) override the 0.05-grid ones
    cols = [f"fef_peak{n}" for n in range(1, 7)]
    frames = []
    for d in ("exact", "exact_rt"):
        for L in (4, 5):
            x = pd.read_csv(ROOT / f"data/{d}/perreal/L{L}_Phi+.csv")
            frames.append(x[["L", "eta", "r"] + cols].assign(src=d))
    exa = pd.concat(frames, ignore_index=True).drop_duplicates(["L", "eta", "r"], keep="last")
    ex = exa[(exa.L == 4) & (exa.eta == 16) & (exa.r <= RMAX)].set_index("r")
    ns = np.arange(1, 7)
    res = {}
    for L in (6, 8):
        p = per[(per.L == L) & (per.eta == 16)].set_index("r")
        rows = []
        for n in ns:
            S = p.index[truthy(p[f"usable{n}"])]
            a, b = p.loc[S, f"fef_peak{n}"].values, ex.loc[S, f"fef_peak{n}"].values
            d = a - b
            rows.append({"n": int(n), "n_surv": int(len(S)), "peps": float(a.mean()), "peps_se": float(a.std(ddof=1) / np.sqrt(len(S))),
                         "exact_same": float(b.mean()), "exact_all": float(ex[f"fef_peak{n}"].mean()), "n_all": int(len(ex)),
                         "diff": float(d.mean()), "diff_se": float(d.std(ddof=1) / np.sqrt(len(S)))})
        res[L] = pd.DataFrame(rows)
    e5 = exa[(exa.L == 5) & (exa.eta == 16)].set_index("r")
    rr = sorted(set(e5.index) & set(ex.index))
    rows = []
    for n in ns:
        d = e5.loc[rr, f"fef_peak{n}"].values - ex.loc[rr, f"fef_peak{n}"].values
        rows.append({"n": int(n), "n_common": len(rr), "diff": float(d.mean()), "diff_se": float(d.std(ddof=1) / np.sqrt(len(rr)))})
    ex5 = pd.DataFrame(rows)
    NUM["P5"] = {f"L{L}": res[L].to_dict(orient="records") for L in res}
    NUM["P5"]["L5ex-L4ex"] = ex5.to_dict(orient="records")
    NUM["P5"]["exact_source"] = {"L4": sorted(ex.src.unique()), "L5": sorted(e5.loc[rr].src.unique())}
    fig, (ax, dx) = plt.subplots(1, 2, figsize=(9.8, 3.9), gridspec_kw={"wspace": 0.28})
    q = res[6]
    ax.plot(ns, q.exact_all, color=MUTED, lw=1.4, ls=":", marker="x", ms=6, label=r"exact $4\times4$, all 50 runs")
    ax.plot(ns, q.exact_same, color=INK, lw=1.6, ls="--", marker="o", mfc="white", ms=7, label=r"exact $4\times4$, same runs")
    ax.errorbar(ns, q.peps, yerr=q.peps_se, color=BLUE, marker="D", ms=7, capsize=2.5, lw=2.0, label=r"$6\times6$ PEPS, trusted runs")
    for n, k in zip(ns, q.n_surv):
        ax.text(n, 0.612, f"{k}", ha="center", va="bottom", fontsize=12, color=BLUE)
    ax.text(0.62, 0.636, "trusted runs:", ha="left", va="bottom", fontsize=11.5, color=BLUE)
    ax.set_xlim(0.6, 6.4); ax.set_ylim(0.6, 0.93); ax.set_xticks(ns)
    ax.set_xlabel(r"revival number $n$ ($Jt=n\pi/2$)"); ax.set_ylabel(r"revival peak $F$, $\eta=16$")
    ax.legend(loc="upper right", fontsize=12)
    dx.axhspan(-0.01, 0.01, color=GRID, zorder=0)
    dx.axhline(0, color=MUTED, lw=1.0)
    dx.errorbar(ns - 0.12, ex5["diff"], yerr=ex5.diff_se, color=L_COLOR[5], marker=L_MARK[5], mfc=L_FILL[5], ms=7, capsize=2.5, lw=1.8,
                label=r"$5\times5$ exact ($n=20$)")
    for L, off in [(6, 0.0), (8, 0.12)]:
        q = res[L]
        dx.errorbar(ns + off, q["diff"], yerr=q.diff_se, color=L_COLOR[L], marker=L_MARK[L], mfc=L_FILL[L], ms=7, capsize=2.5, lw=1.8,
                    label=L_LABEL[L] + ", trusted runs")
    dx.set_xlim(0.6, 6.4); dx.set_xticks(ns); dx.set_ylim(-0.092, 0.03)
    dx.set_xlabel(r"revival number $n$"); dx.set_ylabel(r"peak $F_L-F_{4\times4}$, same runs")
    dx.legend(loc="lower left", fontsize=11.5, ncol=1, labelspacing=0.25)
    dx.text(6.35, 0.0115, r"validated precision $\pm0.01$", ha="right", va="bottom", fontsize=11, color=MUTED)
    save(fig, "P5_pilot_later_revivals")


ALL = {"P1": fig_F_t, "P2": fig_peak, "P3": fig_finite_size, "P4": fig_t_rule, "P5": fig_later}

if __name__ == "__main__":
    which = sys.argv[1:] or list(ALL)
    for w in which:
        ALL[w]()
    numf = PIL / "fig_numbers.json"
    old = json.loads(numf.read_text()) if numf.exists() else {}
    old.update(NUM)
    old["generated"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    old["script"] = "scripts/plot_pilot.py"
    numf.write_text(json.dumps(old, indent=1))
    print(f"wrote {numf.relative_to(ROOT)}")

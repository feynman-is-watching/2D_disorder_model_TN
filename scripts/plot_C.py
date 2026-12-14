#!/usr/bin/env python
"""Figures for the step-C report from aggregated NPZ files (scripts/aggregate.py output).

  python scripts/plot_C.py data/exact --out report/figures
Figures
  C1_pair_vs_t.png      : pair concurrence and LU Bell fidelity vs t for each eta (L=4), h_x=0 law overlaid
  C2_revival_vs_eta.png : revival fidelity at Jt = pi/2 and pi vs eta, L=4 and L=5, with paired SE
  C3_ledger_vs_t.png    : one-tangle, pairwise sum and CKW residual of spin a vs t for each eta
  C4_multipartite.png   : region QFI depth bound and GMN vs t for each eta
  C5_spatial_Caj.png    : map of pairwise concurrence C_aj at selected times, eta = 0 vs largest eta
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = plt.cm.viridis(np.linspace(0, 0.95, 7))


def load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def nearest(times, t):
    return int(np.argmin(np.abs(times - t)))


def fig_pair_vs_t(agg, out):
    t = agg["times"]
    etas = agg["etas"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for c, eta in zip(COLORS, etas):
        for ax, key in zip(axes, ("C_ab", "fef_ab")):
            m, se = agg[f"{key}_mean_eta{eta:g}"], agg[f"{key}_se_eta{eta:g}"]
            ax.plot(t, m, color=c, label=f"η = {eta:g}")
            ax.fill_between(t, m - se, m + se, color=c, alpha=0.25, lw=0)
    axes[0].plot(t, np.abs(np.cos(2 * t)) ** 6, "k--", lw=1, label="h_x = 0: |cos 2Jt|^6")
    axes[0].set_ylabel("pair concurrence C_ab")
    axes[1].set_ylabel("Bell fidelity (LU-optimised)")
    for ax in axes:
        ax.set_xlabel("t (1/J)")
        for n in range(1, 7):
            ax.axvline(n * np.pi / 2, color="0.85", lw=0.8, zorder=0)
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "C1_pair_vs_t.png", dpi=160)
    plt.close(fig)


def fig_revival_vs_eta(aggs, out, perreal=None):
    """Revival fidelity vs eta: mean +- SE of the per-realisation peak (perreal CSVs when given)."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for (label, agg), marker in zip(aggs.items(), ("o", "s", "^")):
        L = int(label.split("=")[1])
        pr = perreal.get(L) if perreal else None
        t = agg["times"]
        etas = agg["etas"]
        for n, ls in ((1, "-"), (2, "--")):
            if pr is not None:
                gm = pr.groupby("eta")[f"fef_peak{n}"]
                m = [gm.mean()[e] for e in etas]
                se = [gm.std(ddof=1)[e] / np.sqrt(gm.count()[e]) for e in etas]
            else:
                tt = n * np.pi / 2
                w = np.abs(t - tt) <= 0.1 + 1e-9
                m = [np.nanmax(agg[f"fef_ab_mean_eta{e:g}"][w]) for e in etas]
                se = [agg[f"fef_ab_se_eta{e:g}"][nearest(t, tt)] for e in etas]
            ax.errorbar(etas, m, yerr=se, marker=marker, ls=ls, capsize=2, label=f"{label}, Jt = {'π/2' if n == 1 else 'π'}")
    ax.set_xscale("symlog", linthresh=0.5)
    ax.set_xlabel("disorder strength η")
    ax.set_ylabel("Bell fidelity at revival time")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "C2_revival_vs_eta.png", dpi=160)
    plt.close(fig)


def fig_ledger(agg, out):
    t = agg["times"]
    etas = agg["etas"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
    for c, eta in zip(COLORS, etas):
        for ax, key in zip(axes, ("tau_a", "sumC2_a", "residual_a")):
            m, se = agg[f"{key}_mean_eta{eta:g}"], agg[f"{key}_se_eta{eta:g}"]
            ax.plot(t, m, color=c, label=f"η = {eta:g}")
            ax.fill_between(t, m - se, m + se, color=c, alpha=0.25, lw=0)
    axes[2].plot(t, 1 - np.cos(2 * t) ** 12, "k--", lw=1, label="h_x = 0 law")
    axes[0].set_ylabel("one-tangle τ_a = 4 det ρ_a")
    axes[1].set_ylabel("Σ_j C_aj² (pairwise)")
    axes[2].set_ylabel("CKW residual τ_a − Σ_j C_aj²")
    for ax in axes:
        ax.set_xlabel("t (1/J)")
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "C3_ledger_vs_t.png", dpi=160)
    plt.close(fig)


def fig_multipartite(agg, out, regions=("tri", "plaq", "line4")):
    t = agg["times"]
    etas = agg["etas"]
    fig, axes = plt.subplots(2, len(regions), figsize=(4 * len(regions), 6), sharex=True)
    for j, reg in enumerate(regions):
        for c, eta in zip(COLORS, etas):
            kq, kg = f"qfi_max_{reg}", f"gmn_{reg}"
            if f"{kq}_mean_eta{eta:g}" in agg:
                m, se = agg[f"{kq}_mean_eta{eta:g}"], agg[f"{kq}_se_eta{eta:g}"]
                axes[0, j].plot(t, m, color=c, label=f"η = {eta:g}")
                axes[0, j].fill_between(t, m - se, m + se, color=c, alpha=0.25, lw=0)
            if f"{kg}_mean_eta{eta:g}" in agg:
                m, se = agg[f"{kg}_mean_eta{eta:g}"], agg[f"{kg}_se_eta{eta:g}"]
                ok = np.isfinite(m)
                axes[1, j].errorbar(t[ok], m[ok], yerr=se[ok], color=c, marker=".", ms=3, lw=0.8, capsize=1)
        nq = {"tri": 3, "plaq": 4, "line4": 4}[reg]
        for k in range(1, nq):
            s, r = divmod(nq, k)
            axes[0, j].axhline(s * k * k + r * r, color="0.7", lw=0.8, ls=":")
        axes[0, j].set_title(f"region {reg} ({nq} sites)")
        axes[0, j].set_ylabel("max QFI (spin-1/2 generator)")
        axes[1, j].set_ylabel("genuine multipartite negativity")
        axes[1, j].set_xlabel("t (1/J)")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "C4_multipartite.png", dpi=160)
    plt.close(fig)


def fig_spatial(agg, out, L):
    """C5: (left) largest pairwise concurrence of spin a with any site other than b, vs t;
    (right) top half-cut Schmidt weights vs t for the smallest and largest eta."""
    t = agg["times"]
    etas = agg["etas"]
    a, b = {4: (5, 6), 5: (12, 13)}[L]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for c, eta in zip(COLORS, etas):
        Ca = agg[f"C_a_mean_eta{eta:g}"].copy()
        Ca[:, [a, b]] = np.nan
        axes[0].plot(t, np.nanmax(Ca, axis=1), color=c, label=f"η = {eta:g}")
    axes[0].set_yscale("symlog", linthresh=1e-3)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("t (1/J)")
    axes[0].set_ylabel("max_{j≠b} C_aj (pairwise with any other site)")
    axes[0].legend(fontsize=7, ncol=2)
    key = "schmidt_mean_eta"
    for eta, ls in ((etas[0], "--"), (etas[-1], "-")):
        if f"{key}{eta:g}" not in agg:
            continue
        sp = agg[f"{key}{eta:g}"]
        for i, c in zip(range(4), ("C0", "C1", "C2", "C3")):
            axes[1].plot(t, sp[:, i], color=c, ls=ls, lw=1.2, label=f"λ_{i+1}, η = {eta:g}")
    axes[1].set_xlabel("t (1/J)")
    axes[1].set_ylabel("half-cut Schmidt weights (cut between a and b)")
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "C5_pairwise_and_schmidt.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datadir")
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--bell", default="Phi+")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    aggs = {}
    for L in (4, 5):
        f = Path(args.datadir) / f"agg_L{L}_hx0.5_J1_{args.bell}.npz"
        if f.exists():
            aggs[f"L = {L}"] = load(f)
    if not aggs:
        raise SystemExit("no aggregate files found")
    a4 = aggs.get("L = 4") or next(iter(aggs.values()))
    import pandas as pd
    perreal = {}
    for L in (4, 5):
        f = Path(args.datadir) / "perreal" / f"L{L}_{args.bell}.csv"
        if f.exists():
            perreal[L] = pd.read_csv(f)
    fig_pair_vs_t(a4, out)
    fig_revival_vs_eta(aggs, out, perreal)
    fig_ledger(a4, out)
    fig_multipartite(a4, out)
    L = 4 if "L = 4" in aggs else 5
    fig_spatial(a4, out, L)
    print("figures written to", out)


if __name__ == "__main__":
    main()

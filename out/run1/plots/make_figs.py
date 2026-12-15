"""Figures of run1 (Phi+ only).  Pair value: f_phi = (P00 + P11)/2 + |rho_03| (tnent.localize.f_phi), loop-corrected PEPS / exact.

  python out/run1/plots/make_figs.py out/run1

F1  L=4: disorder mean of f_phi(t), PEPS (solid, +-SE band) and ED (dashed), one panel per protocol N/R/E, one line per eta (30 realisations)
F2  L=4: |PEPS - ED| of f_phi, mean over realisations of the per-realisation difference, log scale
F3  all L (PEPS, t <= 4): mean f_phi(t), rows = protocols, columns = eta; realisations r = 10..15 for every L (same landscapes)
F4  run time per job vs number of sites (PEPS, TMAX 4 for L >= 5, TMAX 10 for L = 4) and ED
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R1 = Path(sys.argv[1]); FIG = R1 / "plots"; FIG.mkdir(exist_ok=True)
ETAS = [1, 2, 4, 8, 16]; LS = [4, 5, 6, 8, 10, 16]; PROTO = {"N": "N: no pulse", "R": "R: reversal", "E": "E: echo"}
SEQ = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]                     # eta, light -> dark
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]         # L, fixed order
MARK = ["o", "s", "^", "D", "v", "P"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 200})


def fphi(rho):
    return (rho[..., 0, 0].real + rho[..., 3, 3].real) / 2 + np.abs(rho[..., 0, 3])


def peps(L, eta, rs):
    out = []
    for r in rs:
        z = np.load(R1 / f"peps/L{L}_hx0.5_J1_Phi+_D8/eta{eta}_r{r:04d}.npz")
        out.append(np.stack([fphi(z[f"rho_loop_{p}"]) for p in "NRE"]))
    return z["times"], np.array(out)                                              # (nr, 3, T)


def ed(eta, rs, t):
    out = []
    for r in rs:
        z = np.load(R1 / f"ed/L4_hx0.5_J1_Phi+/eta{eta}_r{r:04d}.npz")
        k = [int(np.argmin(abs(z["times"] - x))) for x in t]; ke = [int(np.argmin(abs(z["times_echo"] - x))) for x in t]
        out.append(np.stack([fphi(z["rho_N"][k]), fphi(z["rho_R"][k, 0]), fphi(z["rho_E"][ke])]))
    return np.array(out)


def mse(a):
    n = np.sum(~np.isnan(a), 0)
    return np.nanmean(a, 0), np.nanstd(a, 0, ddof=1) / np.sqrt(n)


R4 = range(10, 40)
# F1, F2
fig1, ax1 = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
fig2, ax2 = plt.subplots(1, 3, figsize=(13, 4.0), sharey=True)
for i, eta in enumerate(ETAS):
    t, P = peps(4, eta, R4); E = ed(eta, R4, t)
    for j, p in enumerate("NRE"):
        m, s = mse(P[:, j]); me, _ = mse(E[:, j])
        ax1[j].fill_between(t, m - s, m + s, color=SEQ[i], alpha=0.18, lw=0)
        ax1[j].plot(t, m, color=SEQ[i], label=f"η = {eta}")
        ax1[j].plot(t, me, color=SEQ[i], ls=(0, (3, 2)), lw=1.4)
        ax2[j].plot(t, np.nanmean(np.abs(P[:, j] - E[:, j]), 0), color=SEQ[i], label=f"η = {eta}")
for j, p in enumerate("NRE"):
    for ax in (ax1[j], ax2[j]):
        ax.set_title(PROTO[p], color=INK, loc="left"); ax.set_xlabel("Jt"); ax.set_xlim(0, 10)
    ax2[j].set_yscale("log")
ax1[0].set_ylabel("⟨f_φ⟩  (realisation mean)"); ax2[0].set_ylabel("⟨|f_φ(PEPS) − f_φ(ED)|⟩")
ax1[0].plot([], [], color=INK2, label="PEPS (D=8), ±SE"); ax1[0].plot([], [], color=INK2, ls=(0, (3, 2)), lw=1.4, label="ED")
h,l=ax1[0].get_legend_handles_labels(); ax1[2].legend(h[:5],l[:5],loc="upper right",fontsize=9); ax1[1].legend(h[5:],l[5:],loc="upper right",fontsize=9); ax2[2].legend(loc="lower right", fontsize=9)
fig1.suptitle("4×4, Bell pair Φ+, 30 realisations per η: PEPS vs ED", x=0.01, ha="left", color=INK)
fig2.suptitle("4×4: PEPS error relative to ED, mean over 30 realisations", x=0.01, ha="left", color=INK)
fig1.tight_layout(); fig1.savefig(FIG / "F1_L4_fphi_peps_vs_ed.png"); fig2.tight_layout(); fig2.savefig(FIG / "F2_L4_peps_error.png")

# F3
R6 = range(10, 16)
fig3, ax3 = plt.subplots(3, 5, figsize=(16, 8.5), sharex=True, sharey=True)
for c, eta in enumerate(ETAS):
    for k, L in enumerate(LS):
        t, P = peps(L, eta, R6); sel = t <= 4 + 1e-9
        for j in range(3):
            m, _ = mse(P[:, j]); ax3[j, c].plot(t[sel], m[sel], color=CAT[k], marker=MARK[k], ms=3.5, markevery=3, lw=1.6, label=f"L = {L}")
    ax3[0, c].set_title(f"η = {eta}", color=INK)
    ax3[2, c].set_xlabel("Jt")
for j, p in enumerate("NRE"):
    ax3[j, 0].set_ylabel(f"{PROTO[p]}\n⟨f_φ⟩")
ax3[0, 4].legend(loc="upper right", fontsize=8.5)
fig3.suptitle("Size dependence (PEPS D=8, Jt ≤ 4): mean over realisations r = 10–15, same landscapes for every L", x=0.01, ha="left", color=INK)
fig3.tight_layout(); fig3.savefig(FIG / "F3_size_dependence.png")

# F4
fig4, ax4 = plt.subplots(figsize=(6.5, 4.2))
mins = []
for L in LS:
    w = [json.loads(p.read_text())["wall_seconds"] / 60 for p in (R1 / f"peps/L{L}_hx0.5_J1_Phi+_D8").glob("*.json")]
    mins.append((L, np.median(w), min(w), max(w)))
Ls = [m[0] for m in mins]
ax4.errorbar([L * L for L in Ls[1:]], [m[1] for m in mins[1:]], yerr=[[m[1] - m[2] for m in mins[1:]], [m[3] - m[1] for m in mins[1:]]],
             color=CAT[0], marker="o", ms=7, capsize=3, label="PEPS, TMAX 4")
ax4.errorbar([16], [mins[0][1]], yerr=[[mins[0][1] - mins[0][2]], [mins[0][3] - mins[0][1]]], color=CAT[1], marker="s", ms=8, capsize=3, ls="none",
             label="PEPS 4×4, TMAX 10 (+dense check)")
edw = [json.loads(p.read_text())["wall_seconds"] / 60 for p in (R1 / "ed/L4_hx0.5_J1_Phi+").glob("*.json")]
ax4.errorbar([16], [np.median(edw)], yerr=[[np.median(edw) - min(edw)], [max(edw) - np.median(edw)]], color=CAT[2], marker="^", ms=8, capsize=3,
             ls="none", label="ED 4×4, TMAX 10")
for L, m, _, _ in mins:
    ax4.annotate(f"L={L}", (L * L, m), textcoords="offset points", xytext=(10, -4) if L == 4 else (8, -14), fontsize=8.5, color=INK2)
ax4.set_xlabel("number of sites N = L²"); ax4.set_ylabel("minutes per job (median, min–max)")
ax4.set_title("Run time per job on scqi-node08, 20 jobs at a time", color=INK, loc="left"); ax4.legend(fontsize=8.5, loc="upper left")
fig4.tight_layout(); fig4.savefig(FIG / "F4_runtime.png")
print("\n".join(str(p) for p in sorted(FIG.glob("*.png"))))

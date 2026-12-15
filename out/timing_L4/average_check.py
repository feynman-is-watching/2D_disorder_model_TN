"""Timing + averaging check for L=4, Phi+ only, realisations r=10,11, eta 1 2 4 8 16 (PEPS and ED).

    python out/timing_L4/average_check.py out/timing_L4

For every eta and protocol (N, R, E): Bell fidelity F(t) = <Phi+|rho(t)|Phi+> per realisation, its realisation mean and
standard error (nan-aware), for PEPS (rho_loop_*) and ED (rho_N, rho_R[:, 0], rho_E) on the 56 PEPS output times, and the
largest |PEPS - ED| of the mean.  Also run times per realisation.  Writes averages.npz and prints a summary.
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1])
ETAS, RS = ["1", "2", "4", "8", "16"], [10, 11]
PHI = np.array([1, 0, 0, 1]) / np.sqrt(2)


def fid(rho):
    return np.einsum("i,...ij,j->...", PHI, rho, PHI).real


def idx(sub, full):
    k = [int(np.argmin(np.abs(full - t))) for t in sub]
    assert np.max(np.abs(full[k] - sub)) < 1e-8, "PEPS times not on the ED grid"
    return k


saved, lines, tsum = {}, [], {"peps": {r: 0.0 for r in RS}, "ed": {r: 0.0 for r in RS}}
for eta in ETAS:
    F = {("peps", p): [] for p in "NRE"} | {("ed", p): [] for p in "NRE"}
    for r in RS:
        pz = OUT / "peps/L4_hx0.5_J1_Phi+_D8" / f"eta{eta}_r{r:04d}.npz"
        ez = OUT / "ed/L4_hx0.5_J1_Phi+" / f"eta{eta}_r{r:04d}.npz"
        P = np.load(pz); t = P["times"]
        tsum["peps"][r] += json.loads(pz.with_suffix(".json").read_text())["wall_seconds"]
        for p in "NRE":
            F["peps", p].append(fid(P[f"rho_loop_{p}"]))
        if ez.exists():
            E = np.load(ez); k = idx(t, E["times"]); ke = idx(t, E["times_echo"])
            tsum["ed"][r] += json.loads(ez.with_suffix(".json").read_text())["wall_seconds"]
            F["ed", "N"].append(fid(E["rho_N"][k])); F["ed", "R"].append(fid(E["rho_R"][k, 0])); F["ed", "E"].append(fid(E["rho_E"][ke]))
    for p in "NRE":
        row = f"eta {eta:>2} {p}:"
        for m in ("peps", "ed"):
            a = np.array(F[m, p])
            if a.size == 0:
                row += f"  {m}: missing"; continue
            mean = np.nanmean(a, 0); se = np.nanstd(a, 0, ddof=1) / np.sqrt(np.sum(~np.isnan(a), 0))
            saved[f"{m}_F_{p}_eta{eta}"] = a; saved[f"{m}_mean_{p}_eta{eta}"] = mean; saved[f"{m}_se_{p}_eta{eta}"] = se
            row += f"  {m}: n={a.shape[0]} NaN={int(np.isnan(a).sum())} <F>(t_end)={mean[-1]:.4f}±{se[-1]:.4f}"
        if F["ed", p]:
            row += f"  max|PEPS-ED| of <F> = {np.nanmax(np.abs(saved[f'peps_mean_{p}_eta{eta}'] - saved[f'ed_mean_{p}_eta{eta}'])):.2e}"
        lines.append(row)
saved["times"] = t
np.savez(OUT / "averages.npz", **saved)
print("\n".join(lines))
print("\nrun time per realisation (all 5 eta, sum of single-thread wall seconds):")
for m in ("peps", "ed"):
    print(f"  {m}: " + ", ".join(f"r={r}: {tsum[m][r] / 60:.1f} min" for r in RS))
print(f"wrote {OUT / 'averages.npz'}")

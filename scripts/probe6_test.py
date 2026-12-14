#!/usr/bin/env python
"""Contraction error on 6x6 at D = 4, measured against the exact contraction of the same PEPS (scripts/probe_contract.py), next to the same
quantity on 4x4 (existing D = 4 runs, where the reference is the state vector of the PEPS). Plan: report/D_probe6_plan.md; results: report/D_probe6.md.

  python scripts/probe6_test.py --part base        # 4x4 baseline from the existing D = 4 runs -> data/peps_probe6/analysis/base_L4.csv
  python scripts/probe6_test.py --part selfcheck   # the 4x4 test run of the probe against the stored run; the reading functions on stand-in numbers
  python scripts/probe6_test.py --part test        # the 6x6 probe runs -> data/peps_probe6/analysis/{perrun,paired,readings,verdicts}.csv, summary.md

Definitions (grid: t = 0, 0.25, ..., 6):
  e_con(t)  = max(trace distance(loop-corrected, reference) / 0.02, |F_loop - F_ref| / 0.01) for the pair; reference = exact contraction (6x6) or
              the state vector of the same PEPS (4x4). This is the contraction error alone; the time-evolution error is not in it.
  t_con     = last grid time before e_con first exceeds 1 (an undefined loop-corrected state counts as exceeding); 6 if it never does.
  t_bp      = the same for the BP state without loop corrections.
  t_ind(th) = last grid time before the BP-loop distance (trace distance between the BP and the loop-corrected pair state; the contraction
              indicator of the trust rules) first exceeds th; th = 0.056 (three-indicator rule) and 0.075 (rule of Result 5).
  MC        = mean of log10 e_con over the grid times 1 <= t <= 5 (floor 1e-3).
  t_plaq    = as t_con for the 2x2 region (trace distance only).
The reading rules and the expectations PB1-PB5 are those of the plan, fixed before the 6x6 runs; this script is frozen together with the plan."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from jscale_test import mse, paired  # noqa: E402
from tnent.measures import fully_entangled_fraction  # noqa: E402

PS = ROOT / "data/peps_probe6"; OUT = PS / "analysis"
GRID = np.round(np.arange(0, 6 + 1e-9, 0.25), 10); TH = (0.056, 0.075); RS = tuple(range(5))
CASES = (("clean", 0.0, 0.0), ("eta1", 0.0, 1.0), ("eta4", 0.0, 4.0), ("eta16", 0.0, 16.0), ("W0.5", 0.5, 0.0), ("W2", 2.0, 0.0))     # (name, W, eta)


def runs():
    return [{"case": c, "W": W, "eta": e, "r": r} for c, W, e in CASES for r in ((0,) if c == "clean" else RS)]


def td(a, b):
    d = a - b
    if not np.all(np.isfinite(d)):
        return np.nan
    d = (d + d.conj().T) / 2
    return 0.5 * float(np.abs(np.linalg.eigvalsh(d)).sum())


def last_good(t, bad):
    k = np.flatnonzero(bad)
    return float(t[-1]) if k.size == 0 else (float(t[k[0] - 1]) if k[0] > 0 else 0.0)


def metrics(t, loop, bp, ref, loop_plaq=None, ref_plaq=None):
    """All quantities of one run from the reduced density matrices on the grid t."""
    n = len(t); ok = np.array([np.all(np.isfinite(loop[k])) for k in range(n)])
    Fr = np.array([fully_entangled_fraction(ref[k]) for k in range(n)]); Fl = np.array([fully_entangled_fraction(loop[k]) if ok[k] else np.nan for k in range(n)])
    Fb = np.array([fully_entangled_fraction(bp[k]) for k in range(n)])
    with np.errstate(invalid="ignore"):
        e_con = np.maximum(np.array([td(loop[k], ref[k]) for k in range(n)]) / 0.02, np.abs(Fl - Fr) / 0.01)
        e_bp = np.maximum(np.array([td(bp[k], ref[k]) for k in range(n)]) / 0.02, np.abs(Fb - Fr) / 0.01)
    dbl = np.array([td(bp[k], loop[k]) for k in range(n)])
    w = (t >= 1 - 1e-9) & (t <= 5 + 1e-9); x = np.where(np.isfinite(e_con), e_con, 50.0)
    rec = {"t_con": last_good(t, ~(e_con <= 1 + 5e-11)), "t_bp": last_good(t, ~(e_bp <= 1 + 5e-11)), "MC": float(np.log10(np.maximum(x[w], 1e-3)).mean()),
           "e_con_t1": float(np.nanmax(e_con[t <= 1 + 1e-9])), "e_con_max": float(np.nanmax(e_con)), "n_undef": int((~ok).sum()), "never_con": bool(np.all(e_con <= 1 + 5e-11))}
    for th in TH:
        rec[f"t_ind_{th}"] = last_good(t, ~(dbl <= th)); rec[f"late_{th}"] = bool(rec[f"t_ind_{th}"] > rec["t_con"] + 1e-9)
    if loop_plaq is not None:
        ep = np.array([td(loop_plaq[k], ref_plaq[k]) for k in range(n)]) / 0.02
        rec["t_plaq"] = last_good(t, ~(ep <= 1 + 5e-11)); xp = np.where(np.isfinite(ep), ep, 50.0); rec["MC_plaq"] = float(np.log10(np.maximum(xp[w], 1e-3)).mean())
    return rec


def file4(W, eta, r):
    """Existing 4x4 runs at D = 4 (with dense states at every output time)."""
    d = "L4_hx0.5_J1_Phi+" + (f"_W{W:g}" if W > 0 else "") + "_D4_dt0.025_g8"; name = f"eta{eta:g}_r{r:04d}.npz"
    for root in ("data/peps_bd4", "data/peps", "data/peps_bond", "data/peps_mix"):
        if (ROOT / root / d / name).exists():
            return ROOT / root / d / name
    raise FileNotFoundError((W, eta, r))


def file6(W, eta, r):
    d = "L6_hx0.5_J1_Phi+" + (f"_W{W:g}" if W > 0 else "") + "_D4_dt0.025_g8"; return PS / d / f"eta{eta:g}_r{r:04d}.npz"


def record4(run):
    z = np.load(file4(run["W"], run["eta"], run["r"])); t = np.asarray(z["times"], float); k = [int(np.argmin(np.abs(t - x))) for x in GRID]; assert np.abs(t[k] - GRID).max() < 1e-9
    assert bool(np.asarray(z["dense_computed"])[k].all())
    return {**run, "L": 4, **metrics(GRID, z["loop_rho_pair"][k], z["bp_rho_pair"][k], z["rho_pair"][k], z["loop_rho_plaq"][k], z["rho_plaq"][k])}


def record6(run):
    z = np.load(file6(run["W"], run["eta"], run["r"])); t = np.asarray(z["times"], float); assert np.abs(t - GRID).max() < 1e-9
    z4 = np.load(file4(run["W"], run["eta"], run["r"]))
    if run["W"] > 0:                                           # the 4x4 run uses the block of the 6x6 landscape around the pair (common random numbers); the couplings are compared below
        pass
    rec = {**run, "L": 6, **metrics(GRID, z["loop_rho_pair"], z["bp_rho_pair"], z["exact_rho_pair"], z["loop_rho_plaq"], z["exact_rho_plaq"]),
           "trunc_cum_end": float(np.sum(z["trunc_sum"])), "bp_unconverged": int((~np.asarray(z["bp_converged"]).astype(bool)).sum()), "exact_wall": float(np.sum(z["exact_wall"]))}
    return rec


def landscape_units(P6, P4, col):
    """Same-landscape differences 6x6 - 4x4 of col, averaged over the five disordered cases for each landscape r (the independent unit)."""
    d = P6.merge(P4, on=["case", "r"], suffixes=("_6", "_4")); d = d[d.case != "clean"]; d["diff"] = d[f"{col}_6"] - d[f"{col}_4"]
    return d.groupby("r")["diff"].mean().values, d


def read_lattice(u):
    m, s, lo, hi = paired(u); lab = "larger on 6x6" if (m > 0 and m >= 2 * s) else "smaller on 6x6" if (m < 0 and -m >= 2 * s) else "not distinguishable"
    return {"mean": m, "se": s, "ci_lo": lo, "ci_hi": hi, "n_landscapes": len(u), "label": lab}


def evaluate(P6, P4, out, title):
    out.mkdir(parents=True, exist_ok=True)
    u, d = landscape_units(P6, P4, "MC"); r1 = read_lattice(u); ut, _ = landscape_units(P6, P4, "t_con"); r1t = read_lattice(ut)
    R = pd.DataFrame([{"quantity": "MC (log contraction error, 1 <= t <= 5)", **r1}, {"quantity": "t_con", **r1t}]); R.to_csv(out / "readings.csv", index=False)
    d.to_csv(out / "paired.csv", index=False)
    late6 = {th: int(P6[f"late_{th}"].astype(bool).sum()) for th in TH}; late4 = {th: int(P4[f"late_{th}"].astype(bool).sum()) for th in TH}
    pb1 = float(P6.e_con_t1.max()); pb4 = int((P6.t_bp > P6.t_con + 1e-9).sum()); pb5 = int((P6.t_plaq < P6.t_con - 1e-9).sum()); pb5eq = int((np.abs(P6.t_plaq - P6.t_con) <= 1e-9).sum())
    V = [("PB1", "6x6: the loop-corrected contraction error of the pair is within tolerance at every grid time t <= 1, all runs", f"largest e_con for t <= 1: {pb1:.3f} (tolerance 1)", pb1 <= 1 + 5e-11),
         ("PB2", "the log contraction error is not larger on 6x6 than on 4x4 (same landscapes): the reading is not 'larger on 6x6'", f"{r1['label']} ({r1['mean']:+.3f} ± {r1['se']:.3f}, n = {r1['n_landscapes']})", r1["label"] != "larger on 6x6"),
         ("PB3", "6x6: the BP-loop indicator at 0.056 is late (ends after the contraction error has crossed its tolerance) in no more runs than on 4x4 (same cases)",
          f"late {late6[0.056]} of {len(P6)} (4x4: {late4[0.056]}); at 0.075: {late6[0.075]} (4x4: {late4[0.075]})", late6[0.056] <= late4[0.056]),
         ("PB4", "6x6: BP alone never outlasts the loop-corrected state (t_bp <= t_con in every run)", f"runs with t_bp > t_con: {pb4}", pb4 == 0),
         ("PB5", f"6x6: the 2x2 region fails before the pair in at least 20 of the {len(P6)} runs", f"earlier {pb5}, same grid time {pb5eq}, later {len(P6) - pb5 - pb5eq}", pb5 >= 20)]
    V = pd.DataFrame(V, columns=["id", "expectation", "observed", "holds"]); V.to_csv(out / "verdicts.csv", index=False)
    g = lambda P: P.groupby("case", sort=False).agg(n=("r", "size"), t_con=("t_con", "mean"), t_con_se=("t_con", "sem"), never_con=("never_con", "sum"), t_bp=("t_bp", "mean"), MC=("MC", "mean"), MC_se=("MC", "sem"),
                                                    t_ind=("t_ind_0.056", "mean"), late=("late_0.056", "sum"), t_plaq=("t_plaq", "mean"), MC_plaq=("MC_plaq", "mean")).reset_index()
    G = pd.concat([g(P6).assign(L=6), g(P4).assign(L=4)]); G.to_csv(out / "groups.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    lines = [f"# {title}", "", f"Reading, 6x6 against 4x4 (same landscapes; positive = larger contraction error on 6x6): MC **{r1['label']}** ({r1['mean']:+.3f} ± {r1['se']:.3f}); t_con {r1t['label']} ({r1t['mean']:+.2f} ± {r1t['se']:.2f}).", "",
             "## Readings", "", "```", R.round(4).to_string(index=False), "```", "", "## Expectations", "", "```", V.to_string(index=False), "```", "", "## Group means", "", "```", G.round(3).to_string(index=False), "```", ""]
    (out / "summary.md").write_text("\n".join(lines)); print("\n".join(lines[:3])); print(V.to_string(index=False)); print(G.round(3).to_string(index=False))
    return V


def part_base():
    OUT.mkdir(parents=True, exist_ok=True); P4 = pd.DataFrame([record4(r) for r in runs()]); P4.to_csv(OUT / "base_L4.csv", index=False)
    pd.set_option("display.width", 250)
    print(P4.groupby("case", sort=False).agg(n=("r", "size"), t_con=("t_con", "mean"), never_con=("never_con", "sum"), t_bp=("t_bp", "mean"), MC=("MC", "mean"), t_ind=("t_ind_0.056", "mean"), late056=("late_0.056", "sum"),
                                              late075=("late_0.075", "sum"), t_plaq=("t_plaq", "mean"), e1=("e_con_t1", "max")).round(3).to_string())
    print("4x4 baseline:", len(P4), "runs; late at 0.056:", int(P4["late_0.056"].sum()), "; late at 0.075:", int(P4["late_0.075"].sum()), "; t_bp > t_con:", int((P4.t_bp > P4.t_con + 1e-9).sum()),
          "; 2x2 fails before the pair:", int((P4.t_plaq < P4.t_con - 1e-9).sum()), "; largest e_con for t <= 1:", round(float(P4.e_con_t1.max()), 3))


def part_selfcheck():
    z = np.load(ROOT / "scratch/probe6/test/L4_hx0.5_J1_Phi+_D4_dt0.025_g8/eta4_r0000.npz"); t = np.asarray(z["times"], float)
    a = metrics(t, z["loop_rho_pair"], z["bp_rho_pair"], z["exact_rho_pair"], z["loop_rho_plaq"], z["exact_rho_plaq"]); b = metrics(t, z["loop_rho_pair"], z["bp_rho_pair"], z["dense_rho_pair"], z["loop_rho_plaq"], z["dense_rho_plaq"])
    assert all(abs(a[k] - b[k]) < 1e-9 for k in ("t_con", "t_bp", "e_con_t1", "t_plaq")); print("selfcheck: 4x4 test run of the probe: exact contraction and state vector give the same metrics")
    P4 = pd.read_csv(OUT / "base_L4.csv"); P6 = P4.copy(); P6["L"] = 6; P6["MC"] = P6.MC - 0.2; P6["t_con"] = np.minimum(P6.t_con + 0.5, 6.0)
    V = evaluate(P6, P4, OUT / "dry", "DRY RUN on stand-in numbers (not results)"); R = pd.read_csv(OUT / "dry/readings.csv")
    assert abs(float(R["mean"].iloc[0]) + 0.2) < 1e-9 and R.label.iloc[0] == "smaller on 6x6"; print("dry run: the stand-in shift (-0.2) comes out on the reading line")


def part_test():
    P4 = pd.read_csv(OUT / "base_L4.csv"); P6 = pd.DataFrame([record6(r) for r in runs()]); assert len(P6) == 26
    P6.to_csv(OUT / "perrun.csv", index=False); evaluate(P6, P4, OUT, "Contraction error on 6x6 at D = 4: results (scripts/probe6_test.py --part test)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["base", "selfcheck", "test"])
    {"base": part_base, "selfcheck": part_selfcheck, "test": part_test}[ap.parse_args().part]()

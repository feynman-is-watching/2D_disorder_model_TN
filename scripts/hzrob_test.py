#!/usr/bin/env python
"""Robustness of the uniform-field result of report/D_hzscan.md: does a uniform longitudinal field in the lattice without disorder extend the pair
trusted time as much as a random field of the same rms also (A) at bond dimension 4 on 4x4 and (B) on 5x5 at bond dimension 8?
(plan: report/D_hzrob_plan.md; results: report/D_hzrob.md)

  python scripts/hzrob_test.py --part selfcheck   # existing runs through the per-run code of this script against stored tables; planned runs
  python scripts/hzrob_test.py --part seen        # values known before the runs -> data/peps_hzrob/analysis/seen_{A,B}_{uniform,random}.csv
  python scripts/hzrob_test.py --part dry         # stand-in numbers through the whole evaluation (data/peps_hzrob/analysis/dry*; not results)
  python scripts/hzrob_test.py --part test        # the new runs -> data/peps_hzrob/analysis/{perrun_A_uniform,perrun_A_random,perrun_B_uniform,
                                                  #   curve_A,curve_B,groups,cells,sentences,verdicts,tolerance}.csv, summary.md
  python scripts/hzrob_test.py --part recheck     # trusted times of the new runs recomputed from the comparison tables -> recheck.csv

All runs: h_x = 0.5, uniform coupling 1, Phi+ pair, Trotter step 0.025, t <= 10.
  A  4x4, D = 4: uniform field 0.5 0.58 1 1.15 1.5 2 2.31 2.5 3 3.46 4 4.5 4.62 (no disorder; 13 runs) and the random field eta = 6 on the
     landscapes r 0..9 (10 runs).  Existing at D = 4: no field (1 run) and the random fields eta = 1, 2, 4, 8 (10, 5, 10, 10 landscapes).
  B  5x5, D = 8: uniform field 0.58 2.31 3.46 4.62 (no disorder; 4 runs).  Existing: no field (1 run) and the random fields eta = 1
     (landscapes 0 1 2) and eta = 4 (landscapes 0 1 2 5 6 7 8).
Reading (plan, section 4): per cell (random field eta <-> uniform field eta / sqrt 3) the uniform run against the mean of the random group,
two standard errors of that group, for the pair trusted time T and for the mean log error M over the window of that part
(A: 1 <= t <= 3, the window of the earlier D = 4 analysis; B: 2 <= t <= 6). A cell whose judged window holds an undefined value is read from T only.
The tolerance-averaged trusted time Tbar gets the same label beside T; it is reported and is no part of the sentences.
The per-run summaries come from scripts/curves_test.py and the labels from scripts/hzscan_test.py (imported, not edited). The reading rules and
the expectations RB1-RB10 are those of the plan, fixed before the runs; this script is frozen together with the plan."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import curves_test as cv  # noqa: E402
import hz_test as hz0  # noqa: E402  (t_scale)
import jscale_test as js  # noqa: E402  (trust_all, for the recheck)
from analyze_pilot_bond import load_run  # noqa: E402
from hzscan_test import label_q1, se  # noqa: E402  (the label of the field scan: two standard errors of the random group)
from mechanism_mix import RULE_NAMES  # noqa: E402

XS5, PS = ROOT / "data/exact_hzrob", ROOT / "data/peps_hzrob"
OUT = PS / "analysis"
RS = tuple(range(10))
A_HZ = (0.5, 0.58, 1.0, 1.15, 1.5, 2.0, 2.31, 2.5, 3.0, 3.46, 4.0, 4.5, 4.62)               # part A: uniform fields at D = 4 (all new)
B_HZ = (0.58, 2.31, 3.46, 4.62)                                                               # part B: uniform fields on 5x5 (all new)
ETA_NEW = 6.0                                                                                 # part A: the random group that is new at D = 4
MATCH_A = ((1.0, 0.58), (2.0, 1.15), (4.0, 2.31), (6.0, 3.46), (8.0, 4.62))                   # (eta of the random field, uniform field of the same rms)
MATCH_B = ((1.0, 0.58), (4.0, 2.31))
STRONG_A, STRONG_B = (2.31, 3.46, 4.62), (2.31,)                                              # the cells of the sentences
OLD_A = {1.0: RS, 2.0: tuple(range(5)), 4.0: RS, 8.0: RS}                                     # existing detuning-only groups at D = 4 (landscapes)
OLD_B = {1.0: (0, 1, 2), 4.0: (0, 1, 2, 5, 6, 7, 8)}                                          # existing detuning-only groups on 5x5
PART = {"A": {"L": 4, "D": 4, "mkey": "M_1_3", "ukey": "undef_1_3", "window": (1.0, 3.0), "match": MATCH_A, "strong": STRONG_A, "hz": A_HZ},
        "B": {"L": 5, "D": 8, "mkey": "M", "ukey": "undef_2_6", "window": (2.0, 6.0), "match": MATCH_B, "strong": STRONG_B, "hz": B_HZ}}
QC = ("M", "M_1_3", "M_3_5", "M_5_8", "M_all", "Tbar", "M_evo", "M_con")
SCALES = (0.5, 0.75, 1.0, 1.5, 2.0)                                                           # tolerance scales of the no-verdict table
RB5_FIELDS, RB9_FIELDS, RB_TOL = (0.58, 2.31, 4.62), (2.31, 3.46, 4.62), 0.25                 # order of the tolerance-averaged trusted time (expectations RB5, RB9)
RB10_MAX = 2                                                                                  # late runs of the three-indicator rule among the 27 new runs
N_NEW = len(A_HZ) + len(RS) + len(B_HZ)
assert all(abs(hz - round(eta / np.sqrt(3), 2)) < 1e-9 for eta, hz in MATCH_A + MATCH_B) and N_NEW == 27


# ---------------------------------------------------------------- files
def exact_uni4(hz):
    """Exact reference of a 4x4 run without disorder and with the uniform field hz (from the two earlier calculations)."""
    root = "data/exact_hz" if hz in (0.5, 2.31, 4.62) else "data/exact_hzscan"
    return ROOT / root / f"L4_hx0.5_J1_Phi+_hz{hz:g}" / "eta0_r0000.npz"


def paths_uni(part, hz):
    """A new run without disorder: uniform coupling 1 and uniform field hz."""
    Lx, Dx = PART[part]["L"], PART[part]["D"]; name = "eta0_r0000"; tag = f"L{Lx}_hx0.5_J1_Phi+_hz{hz:g}"; pdir = f"{tag}_D{Dx}_dt0.025_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": exact_uni4(hz) if Lx == 4 else XS5 / tag / f"{name}.npz"}


def paths_rand(r):
    """A new detuning-only run of part A: random field eta = 6 on landscape r, 4x4, D = 4 (exact reference of the field scan)."""
    name = f"eta{ETA_NEW:g}_r{r:04d}"; tag = "L4_hx0.5_J1_Phi+"; pdir = f"{tag}_D4_dt0.025_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": ROOT / "data/exact_hzscan" / tag / f"{name}.npz"}


def csv_old(part, eta, r):
    """Comparison table of an existing detuning-only run (eta = 0: the run without disorder and without field)."""
    if part == "A":
        root = "data/peps_bd4" if eta == 8.0 else ("data/peps" if r < 5 else "data/peps_mix")
        return ROOT / root / "compare" / f"L4_hx0.5_J1_Phi+_D4_dt0.025_g8_eta{eta:g}_r{r:04d}.csv"
    return ROOT / ("data/peps" if r <= 2 else "data/peps_mix") / "compare" / f"L5_hx0.5_J1_Phi+_D8_dt0.025_g8_eta{eta:g}_r{r:04d}.csv"


def all_new_files():
    return [paths_uni("A", h)["peps"] for h in A_HZ] + [paths_rand(r)["peps"] for r in RS] + [paths_uni("B", h)["peps"] for h in B_HZ]


# ---------------------------------------------------------------- per-run values
def curve(csv):
    """T, M and the other curve summaries of one run, from its comparison table (curves_test.run_record), with the number of undefined
    values of the pair error in the two judged windows."""
    rec, _L, _La, d, _w = cv.run_record(csv); t = d["t"]; _x, u, _f = cv.logerr(d["e_pair"])
    return {"T": float(rec["T_scale1"]), "never": bool(rec["never_scale1"]), "T_all": float(rec["T_all_scale1"]), "never_all": bool(rec["never_all_scale1"]),
            **{q: float(rec[q]) for q in QC}, "undef_1_3": int(u[cv.window(t, 1.0, 3.0)].sum()), "undef_2_6": int(rec["n_undef_window"]), "undef_any": int(rec["n_undef_pair"])}


def check_run(p, Lx, Dx, hz, eta, r):
    """The files are the intended run: lattice, bond dimension, Trotter step, transverse field, Bell state, coupling, field on every site, output times."""
    Pz, E = np.load(p["peps"]), np.load(p["exact"]); meta = json.loads(str(Pz["meta"])); what = (Lx, Dx, hz, eta, r)
    assert int(meta["L"]) == Lx and int(meta["D"]) == Dx and abs(float(meta["dt"]) - 0.025) < 1e-12 and float(meta["hx"]) == 0.5 and meta["bell"] == "Phi+", what
    assert float(meta["eta"]) == eta and int(meta["r"]) == r and abs(float(meta.get("hz", 0.0)) - hz) < 1e-12 and float(meta.get("bond_W", 0.0)) == 0.0, what
    assert np.allclose(Pz["J_bond"], 1.0) and (("J_bond" not in E.files) or np.allclose(E["J_bond"], 1.0)), what
    assert np.allclose(Pz["eta_field"], E["eta_field"]) and len(E["eta_field"]) == Lx * Lx and np.allclose(Pz["times"], E["times"]), what
    if eta == 0.0:
        assert np.allclose(E["eta_field"], hz), what                                                              # the field of the Hamiltonian is h_z on every site
    else:
        E4 = np.load(ROOT / f"data/exact/L4_hx0.5_J1_Phi+/eta4_r{r:04d}.npz")                                      # the same landscape u as the existing eta = 4 run
        assert hz == 0.0 and np.allclose(E["eta_field"], (eta / 4.0) * np.asarray(E4["eta_field"], float)), what


def record(p, Lx, Dx, hz, eta, r):
    """One new run: curve summaries, the two rules built from internal indicators, and bookkeeping."""
    check_run(p, Lx, Dx, hz, eta, r); c = curve(p["csv"]); run, _ = load_run(p["peps"], Lx, Dx, 0.0, r)
    rec = {"L": Lx, "D": Dx, "hz": hz, "eta": eta, "r": r, "status": "new", **c}
    for nm, _lab in RULE_NAMES:
        tr = float(run[f"t_{nm}"]); rec[f"t_{nm}"] = tr; rec[f"late_{nm}"] = bool(tr > c["T"] + 1e-9); rec[f"margin_{nm}"] = c["T"] - tr
    rec.update(wall_hours=float(run["wall_hours"]), n_loop_failed_pair=int(run["n_loop_failed"]), n_loop_failed_any=int(run["n_loop_failed_any"]), n_bp_unconverged=int(run["n_bp_unconverged"]),
               max_bond=int(run["max_bond"]))
    g = pd.read_csv(p["csv"]); e = g[g.dense.astype(bool) & (g.t <= 1.0 + 1e-9)]                         # dense output times up to t = 1: the evolution error there is mostly the Trotter error
    rec.update(td_evo_early=float(e.td_evo_pair.abs().max()), n_dense_early=int(len(e)))
    return rec


def old_uniform(part):
    """The existing run without disorder and without field of that part (curve summaries only)."""
    return pd.DataFrame([{"hz": 0.0, "status": "existing", **curve(csv_old(part, 0.0, 0))}])


def old_random(part):
    """Existing detuning-only groups of that part: eta -> one row per landscape."""
    return {eta: pd.DataFrame([{"eta": eta, "r": r, **curve(csv_old(part, eta, r))} for r in rs]) for eta, rs in (OLD_A if part == "A" else OLD_B).items()}


def groups_table(part, RG):
    return pd.DataFrame([{"part": part, "eta": eta, "rms": round(eta / np.sqrt(3), 2), "n": len(g), "never_fail": int(g.never.sum()), "T": g["T"].mean(), "T_se": se(g["T"]),
                          "M_1_3": g.M_1_3.mean(), "M_1_3_se": se(g.M_1_3), "M": g.M.mean(), "M_se": se(g.M), "Tbar": g.Tbar.mean(), "Tbar_se": se(g.Tbar), "T_all": g.T_all.mean(), "T_all_se": se(g.T_all),
                          "undef_1_3": int(g.undef_1_3.sum()), "undef_2_6": int(g.undef_2_6.sum())} for eta, g in sorted(RG.items())])


# ---------------------------------------------------------------- the reading rules of the plan
def read_cells(part, U, RG):
    """One row per cell (random field eta <-> uniform field of the same rms): T and the mean log error of that part's window."""
    P = PART[part]; mkey, ukey = P["mkey"], P["ukey"]; rows = []
    for eta, hz in P["match"]:
        u = U[np.isclose(U.hz, hz)].iloc[0]; g = RG[eta]
        row = {"part": part, "eta": eta, "hz": hz, "n": len(g), "never_random": int(g.never.sum()), "never_uniform": bool(u.never), "random_new": bool(part == "A" and eta == ETA_NEW), "strong": bool(hz in P["strong"])}
        for q, name, sign in (("T", "T", 1.0), (mkey, "M", -1.0), ("Tbar", "Tbar", 1.0)):
            m, s = float(g[q].mean()), se(g[q]); diff = sign * (float(u[q]) - m)
            row.update({f"{name}_uniform": float(u[q]), f"{name}_random": m, f"{name}_random_se": s, f"{name}_diff": diff, f"{name}_z": (diff / s if s > 0 else np.nan), f"{name}_label": label_q1(diff, s)})
        und = int(u[ukey]) + int(g[ukey].sum()); row["undefined_in_window"] = und
        if und > 0:                                                         # fixed before the runs: such a cell is read from T only
            row["M_label_with_standin"] = row["M_label"]; row["M_label"] = "not read"
        row["combined"] = row["T_label"] if row["M_label"] in ("not read", row["T_label"]) else "T and M differ"
        row["T_and_Tbar_agree"] = bool(row["T_label"] == row["Tbar_label"])      # reported beside the reading: a single run's T can jump by 0.5-1 (lesson of the field scan)
        rows.append(row)
    return pd.DataFrame(rows)


def sentences(CA, CB):
    def worse(C):
        return [f"rms {x.hz:g} ({q})" for x in C[C.strong].itertuples() for q in ("T", "M") if getattr(x, f"{q}_label") == "worse"]
    wa, wb = worse(CA), worse(CB)
    sa = ("RA: none of the cells of the three stronger strengths is 'worse' - at bond dimension 4 (4x4) the uniform field without disorder does at least as well as the random field of the same rms (rms 2.31 to 4.62)"
          if not wa else "per cell; 'worse' at: " + ", ".join(wa))
    sb = ("RB: neither T nor M is 'worse' at rms 2.31 - on 5x5 (bond dimension 8) the uniform field without disorder does at least as well as the random field of the same rms (one strength, seven landscapes)"
          if not wb else "per cell; 'worse' at: " + ", ".join(wb))
    sc = ("both: the criterion of the field scan is also met at bond dimension 4 (4x4) and on 5x5 (bond dimension 8)" if not wa and not wb
          else "not both: the result of the field scan (4x4, bond dimension 8) is not carried over as a whole; per cell")
    return pd.DataFrame([{"item": "part A (4x4, D = 4; rms 2.31, 3.46, 4.62)", "reading": sa}, {"item": "part B (5x5, D = 8; rms 2.31)", "reading": sb}, {"item": "both parts", "reading": sc}])


def verdicts(UA, RGA, CA, UB, CB, late):
    ca = lambda hz: CA[np.isclose(CA.hz, hz)].iloc[0]; cb = lambda hz: CB[np.isclose(CB.hz, hz)].iloc[0]
    ua = lambda hz: UA[np.isclose(UA.hz, hz)].iloc[0]; ub = lambda hz: UB[np.isclose(UB.hz, hz)].iloc[0]
    f = lambda x: f"T {x.T_uniform:.2f} against {x.T_random:.2f} +- {x.T_random_se:.2f} ('{x.T_label}'); M {x.M_uniform:.3f} against {x.M_random:.3f} +- {x.M_random_se:.3f} ('{x.M_label}')"
    nw = lambda x: x.T_label != "worse" and x.M_label != "worse"
    t6, t4, t8 = float(RGA[ETA_NEW]["T"].mean()), float(RGA[4.0]["T"].mean()), float(RGA[8.0]["T"].mean())
    tb5 = [float(ua(h).Tbar) for h in RB5_FIELDS]; tb9 = [float(ub(h).Tbar) for h in RB9_FIELDS]
    rows = [("RB1", "A, rms 3.46 (both sides new at D = 4): neither T nor M is 'worse'", f(ca(3.46)), nw(ca(3.46))),
            ("RB2", "A, rms 2.31 and 4.62: no 'worse' among the four labels", f(ca(2.31)) + " | " + f(ca(4.62)), nw(ca(2.31)) and nw(ca(4.62))),
            ("RB3", "A, rms 0.58: T is 'worse'", f(ca(0.58)), ca(0.58).T_label == "worse"),
            ("RB4", "A, rms 1.15: T is not 'better'", f(ca(1.15)), ca(1.15).T_label != "better"),
            ("RB5", f"A: the tolerance-averaged trusted time rises from 0.58 to 2.31 to 4.62 (each step by more than {RB_TOL:g}), and the mean T of the eta = 6 group lies between those of eta = 4 and eta = 8",
             "Tbar " + " / ".join(f"{v:.2f}" for v in tb5) + f"; eta = 6: {t6:.2f} between {t4:.2f} and {t8:.2f}", tb5[1] > tb5[0] + RB_TOL and tb5[2] > tb5[1] + RB_TOL and min(t4, t8) - 1e-9 <= t6 <= max(t4, t8) + 1e-9),
            ("RB6", "B, rms 2.31: T is not 'worse'", f(cb(2.31)), cb(2.31).T_label != "worse"),
            ("RB7", "B, rms 2.31: M is not 'worse'", f(cb(2.31)), cb(2.31).M_label != "worse"),
            ("RB8", "B, rms 0.58: T is not 'better' and M is 'worse'", f(cb(0.58)), cb(0.58).T_label != "better" and cb(0.58).M_label == "worse"),
            ("RB9", f"B: the tolerance-averaged trusted time does not fall from 2.31 to 3.46 to 4.62 (by more than {RB_TOL:g}), and 4.62 never fails",
             "Tbar " + " / ".join(f"{v:.2f}" for v in tb9) + f"; 4.62 never fails: {bool(ub(4.62).never)}", tb9[1] >= tb9[0] - RB_TOL and tb9[2] >= tb9[1] - RB_TOL and bool(ub(4.62).never)),
            ("RB10", f"the three-indicator rule is late in at most {RB10_MAX} of the {N_NEW} new runs", f"three-indicator rule {late['primary']}, rule of Result 5 {late['R0']} (of {N_NEW})", late["primary"] <= RB10_MAX)]
    return pd.DataFrame([{"id": a, "expectation": b, "observed": c_, "holds": bool(d_)} for a, b, c_, d_ in rows])


def evaluate(UA, RGA, UB, RGB, late, out, title, with_csv=True):
    CA, CB = read_cells("A", UA, RGA), read_cells("B", UB, RGB); S = sentences(CA, CB); V = verdicts(UA, RGA, CA, UB, CB, late)
    G = pd.concat([groups_table("A", RGA), groups_table("B", RGB)], ignore_index=True); C = pd.concat([CA, CB], ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    if with_csv:
        G.to_csv(out / "groups.csv", index=False); C.to_csv(out / "cells.csv", index=False); S.to_csv(out / "sentences.csv", index=False); V.to_csv(out / "verdicts.csv", index=False)
    md = [f"# {title}", ""]
    for part, U in (("A", UA), ("B", UB)):
        P = PART[part]; md += [f"## Part {part}: {P['L']}x{P['L']}, D = {P['D']} (mean log error over {P['window'][0]:g} <= t <= {P['window'][1]:g})", "",
                               "| uniform field | status | T | never fails | M (judged window) | Tbar | T with the larger regions | undefined in the window |", "|---|---|---|---|---|---|---|---|"]
        for x in U.sort_values("hz").itertuples():
            md.append(f"| {x.hz:g} | {x.status} | {x.T:.2f} | {'yes' if x.never else 'no'} | {getattr(x, P['mkey']):+.3f} | {x.Tbar:.2f} | {x.T_all:.2f} | {int(getattr(x, P['ukey']))} |")
        md += ["", "| random field eta (rms) | uniform field | n | T: uniform | random (never fail) | label | M: uniform | random | label | cell | Tbar: uniform | random | label (no part of the sentences) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in (CA if part == "A" else CB).itertuples():
            md.append(f"| {x.eta:g} ({x.hz:g}) | {x.hz:g} | {x.n} | {x.T_uniform:.2f} | {x.T_random:.2f} +- {x.T_random_se:.2f} ({x.never_random}/{x.n}) | {x.T_label} | {x.M_uniform:+.3f} | {x.M_random:+.3f} +- {x.M_random_se:.3f} | {x.M_label} | {x.combined} "
                      f"| {x.Tbar_uniform:.2f} | {x.Tbar_random:.2f} +- {x.Tbar_random_se:.2f} | {x.Tbar_label}{'' if x.T_and_Tbar_agree else ' (differs from T)'} |")
        md.append("")
    md += ["## Sentences of the plan", ""] + [f"- {x.item}: {x.reading}" for x in S.itertuples()]
    md += ["", "## Expectations", "", "| id | expectation | observed | holds |", "|---|---|---|---|"] + [f"| {x.id} | {x.expectation} | {x.observed} | {'yes' if x.holds else 'NO'} |" for x in V.itertuples()]
    md += ["", f"{int(V.holds.sum())} of {len(V)} expectations hold.", ""]
    (out / "summary.md").write_text("\n".join(md)); print("\n".join(md))
    return CA, CB, S, V


# ---------------------------------------------------------------- parts
def part_selfcheck():
    # (i) existing detuning-only groups at D = 4 through the curve summary of this script, against the stored tables of the earlier D = 4 analyses
    RGA = old_random("A"); B4 = pd.read_csv(ROOT / "data/peps_bd4/analysis/groups.csv"); M4 = pd.read_csv(ROOT / "data/peps_mix/mechanism/D4_map.csv"); d1 = 0.0
    for eta, key in ((4.0, "detuning eta = 4, J = 1 (existing)"), (8.0, "detuning eta = 8, J = 1")):
        x = B4[B4.group == key].iloc[0]; g = RGA[eta]
        d1 = max(d1, abs(g["T"].mean() - x.t_tot_loop_pair), abs(se(g["T"]) - x.t_tot_loop_pair_se), abs(g.M_1_3.mean() - x.M_1_3), abs(se(g.M_1_3) - x.M_1_3_se), abs(g.T_all.mean() - x.t_tot_loop_all)); assert int(g.never.sum()) == int(x.never_fail)
    for eta in (1.0, 4.0):
        x = M4[(M4.W == 0) & np.isclose(M4.eta, eta)].iloc[0]; g = RGA[eta]; d1 = max(d1, abs(g["T"].mean() - x.t_tot_loop_pair), abs(se(g["T"]) - x.t_tot_loop_pair_se), abs(g.T_all.mean() - x.t_tot_loop_all))
    print(f"selfcheck (i): detuning-only groups at D = 4 (eta = 1, 4, 8) against the stored tables: largest difference {d1:.1e}"); assert d1 < 1e-9
    # (ii) existing 5x5 group eta = 4 (seven landscapes) against the stored tables of the 5x5 analysis and of the error-curve comparison
    RGB = old_random("B"); K5 = pd.read_csv(ROOT / "data/peps_kind5/analysis/groups.csv"); x = K5[K5.group.str.startswith("T_1")].iloc[0]; g = RGB[4.0]
    d2 = max(abs(g["T"].mean() - x.t_tot_loop_pair), abs(se(g["T"]) - x.t_tot_loop_pair_se), abs(g.T_all.mean() - x.t_tot_loop_all))
    CP = pd.read_csv(ROOT / "data/review_20261114/curves_perrun.csv"); c5 = CP[(CP.comparison == "L5") & (CP.role == "T1")].sort_values("r")
    d2 = max(d2, float(np.abs(g.sort_values("r").M.values - c5.M.values).max()), float(np.abs(g.sort_values("r")["T"].values - c5.T_scale1.values).max())); assert len(c5) == 7
    print(f"selfcheck (ii): the 5x5 group eta = 4 (seven landscapes) against the stored tables: largest difference {d2:.1e}"); assert d2 < 1e-9
    # (iii) every existing run of the two parts has its comparison table; planned runs and their exact references
    n_old = sum(csv_old(p, eta, r).exists() for p, O in (("A", OLD_A), ("B", OLD_B)) for eta, rs in O.items() for r in rs) + int(csv_old("A", 0.0, 0).exists()) + int(csv_old("B", 0.0, 0).exists())
    f = all_new_files(); ex4 = [paths_uni("A", h)["exact"] for h in A_HZ] + [paths_rand(r)["exact"] for r in RS]
    print(f"selfcheck (iii): existing comparison tables found: {n_old} of 47; planned new PEPS runs: {len(f)} ({len(A_HZ)} + {len(RS)} at D = 4 on 4x4, {len(B_HZ)} on 5x5); already present: {sum(x.exists() for x in f)}; "
          f"exact references of the 23 runs of part A present: {sum(x.exists() for x in ex4)}; new exact calculations: {len(B_HZ)} (5x5)")
    assert n_old == 47 and len(f) == N_NEW and len(set(f)) == N_NEW and all(x.exists() for x in ex4)


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True)
    for part in ("A", "B"):
        U, RG = old_uniform(part), old_random(part); U.to_csv(OUT / f"seen_{part}_uniform.csv", index=False); pd.concat(RG.values(), ignore_index=True).to_csv(OUT / f"seen_{part}_random.csv", index=False)
        groups_table(part, RG).to_csv(OUT / f"seen_{part}_groups.csv", index=False)
        print(f"part {part}"); print(U.round(3).to_string(index=False)); print(groups_table(part, RG).round(3).to_string(index=False))


def standin(part, t, m, never, tbar, rnew=None):
    """Existing runs of a part plus stand-in values for the new ones (dry runs only)."""
    P = PART[part]; U = old_uniform(part)
    new = [{"hz": h, "status": "new", "T": a, "never": bool(n), "T_all": 1.0, P["mkey"]: b, "Tbar": c, P["ukey"]: 0} for h, a, b, n, c in zip(P["hz"], t, m, never, tbar)]
    U = pd.concat([U, pd.DataFrame(new)], ignore_index=True); RG = old_random(part)
    if rnew is not None:
        RG[ETA_NEW] = pd.DataFrame({"eta": ETA_NEW, "r": list(RS), "T": rnew[0], "never": [x >= 10 - 1e-9 for x in rnew[0]], "M_1_3": rnew[1], "M": rnew[1], "Tbar": rnew[0], "T_all": 1.0, "undef_1_3": 0, "undef_2_6": 0})
    return U, RG


def part_dry():
    """Two sets of stand-in numbers; the labels, sentences and all ten verdict lines must come out as worked out by hand below."""
    # set 1: every expectation holds.  A_HZ = 0.5 0.58 1 1.15 1.5 2 2.31 2.5 3 3.46 4 4.5 4.62
    UA, RGA = standin("A", t=(1.55, 1.55, 1.7, 1.8, 2.0, 2.4, 2.6, 2.8, 3.0, 4.5, 6.0, 8.0, 9.0), m=(0.20, 0.10, 0.0, -0.10, -0.2, -0.3, -0.45, -0.5, -0.6, -0.8, -0.9, -1.0, -1.1), never=(0,) * 13,
                      tbar=(1.6, 1.6, 1.7, 1.8, 2.0, 2.4, 2.6, 2.8, 3.0, 4.5, 6.0, 8.0, 9.0), rnew=((3.0, 3.5, 4.0, 2.5, 3.0, 3.5, 4.0, 2.5, 3.0, 3.5), (-0.5, -0.55, -0.6, -0.45, -0.5, -0.55, -0.6, -0.45, -0.5, -0.55)))
    UB, RGB = standin("B", t=(3.0, 7.5, 10.0, 10.0), m=(0.0, -0.6, -1.0, -1.3), never=(0, 0, 1, 1), tbar=(3.2, 7.5, 9.5, 10.0))
    CA, CB, S, V = evaluate(UA, RGA, UB, RGB, {"primary": 1, "R0": 2}, OUT / "dry", "stand-in numbers, set 1 (not results)")
    assert CA.T_label.tolist() == ["worse", "not distinguishable", "better", "better", "better"] and CA.M_label.tolist() == ["worse", "not distinguishable", "better", "better", "better"], (CA.T_label.tolist(), CA.M_label.tolist())
    assert CB.T_label.tolist() == ["worse", "better"] and CB.M_label.tolist() == ["worse", "better"], (CB.T_label.tolist(), CB.M_label.tolist())
    assert S.reading.iloc[0].startswith("RA") and S.reading.iloc[1].startswith("RB") and S.reading.iloc[2].startswith("both") and V.holds.tolist() == [True] * 10, (S.reading.tolist(), V.holds.tolist())
    assert abs(CA.T_z.iloc[2] - (2.6 - RGA[4.0]["T"].mean()) / se(RGA[4.0]["T"])) < 1e-9 and abs(CA.T_random.iloc[3] - 3.25) < 1e-12 and abs(CB.T_diff.iloc[1] - (7.5 - RGB[4.0]["T"].mean())) < 1e-12
    # set 2: every expectation fails
    UA, RGA = standin("A", t=(1.8, 1.9, 2.0, 2.3, 2.0, 2.0, 1.9, 2.0, 2.0, 2.0, 2.5, 3.0, 3.5), m=(-0.1, -0.1, -0.2, -0.3, -0.2, -0.2, -0.1, -0.2, -0.2, -0.3, -0.4, -0.5, -0.5), never=(0,) * 13,
                      tbar=(1.8, 2.5, 2.0, 2.3, 2.0, 2.0, 2.4, 2.0, 2.0, 2.0, 2.5, 3.0, 2.5), rnew=((7.0, 7.5, 8.0, 6.5, 7.0, 7.5, 8.0, 6.5, 7.0, 7.5), (-0.9, -0.95, -1.0, -0.85, -0.9, -0.95, -1.0, -0.85, -0.9, -0.95)))
    UB, RGB = standin("B", t=(3.4, 4.5, 4.0, 9.0), m=(-0.2, -0.1, -0.5, -1.0), never=(0, 0, 0, 0), tbar=(3.6, 5.0, 4.5, 9.0))
    CA, CB, S, V = evaluate(UA, RGA, UB, RGB, {"primary": 3, "R0": 4}, OUT / "dry2", "stand-in numbers, set 2 (not results)")
    assert CA.T_label.tolist() == ["better", "better", "worse", "worse", "worse"] and CB.T_label.tolist() == ["better", "worse"] and CB.M_label.tolist() == ["better", "worse"], (CA.T_label.tolist(), CB.T_label.tolist(), CB.M_label.tolist())
    assert S.reading.iloc[0].startswith("per cell; 'worse' at: rms 2.31 (T), rms 2.31 (M), rms 3.46 (T), rms 3.46 (M), rms 4.62 (T), rms 4.62 (M)") and S.reading.iloc[1] == "per cell; 'worse' at: rms 2.31 (T), rms 2.31 (M)", S.reading.tolist()
    assert S.reading.iloc[2].startswith("not both") and V.holds.tolist() == [False] * 10, V.holds.tolist()
    # a cell with an undefined value in its window is read from T only; ties and zero standard error
    UB3, RGB3 = standin("B", t=(3.0, 7.5, 10.0, 10.0), m=(0.0, 0.5, -1.0, -1.3), never=(0, 0, 1, 1), tbar=(3.2, 7.5, 9.5, 10.0)); UB3.loc[np.isclose(UB3.hz, 2.31), "undef_2_6"] = 3
    C3 = read_cells("B", UB3, RGB3); x = C3[np.isclose(C3.hz, 2.31)].iloc[0]
    assert x.M_label == "not read" and x.M_label_with_standin == "worse" and x.combined == "better" and x.undefined_in_window == 3 and sentences(read_cells("A", UA, RGA), C3).reading.iloc[1].startswith("RB")
    assert label_q1(0.2, 0.1) == "better" and label_q1(-0.2, 0.1) == "worse" and label_q1(0.19, 0.1) == "not distinguishable" and label_q1(0.0, 0.0) == "not distinguishable" and label_q1(0.3, 0.0) == "better"
    print("dry runs: labels, sentences and all ten verdict lines take the values worked out by hand (set 1: all hold; set 2: all fail); a cell with undefined values is read from T only")


def part_test():
    f = all_new_files(); missing = [x for x in f if not x.exists()]; assert not missing, f"{len(missing)} runs missing, e.g. {missing[0]}"
    NA = pd.DataFrame([record(paths_uni("A", h), 4, 4, h, 0.0, 0) for h in A_HZ]); NR = pd.DataFrame([record(paths_rand(r), 4, 4, 0.0, ETA_NEW, r) for r in RS])
    NB = pd.DataFrame([record(paths_uni("B", h), 5, 8, h, 0.0, 0) for h in B_HZ])
    OUT.mkdir(parents=True, exist_ok=True); NA.to_csv(OUT / "perrun_A_uniform.csv", index=False); NR.to_csv(OUT / "perrun_A_random.csv", index=False); NB.to_csv(OUT / "perrun_B_uniform.csv", index=False)
    UA = pd.concat([old_uniform("A"), NA], ignore_index=True); RGA = old_random("A"); RGA[ETA_NEW] = NR
    UB = pd.concat([old_uniform("B"), NB], ignore_index=True); RGB = old_random("B")
    late = {k: int(sum(x[f"late_{k}"].astype(bool).sum() for x in (NA, NR, NB))) for k in ("primary", "R0")}
    evaluate(UA, RGA, UB, RGB, late, OUT, "Uniform longitudinal field without disorder at bond dimension 4 and on 5x5: results (scripts/hzrob_test.py --part test)")
    UA.sort_values("hz").to_csv(OUT / "curve_A.csv", index=False); UB.sort_values("hz").to_csv(OUT / "curve_B.csv", index=False)
    # without a verdict: the pair trusted time at other tolerances
    rows = []
    for part, U, RG in (("A", UA, RGA), ("B", UB, RGB)):
        for x in U.sort_values("hz").itertuples():
            csv = paths_uni(part, x.hz)["csv"] if x.status == "new" else csv_old(part, 0.0, 0)
            for s in SCALES:
                t, c = hz0.t_scale(csv, s); rows.append({"part": part, "hz": x.hz, "eta": 0.0, "r": 0, "scale": s, "T": t, "never": bool(c)})
        for eta in sorted(RG):
            for r in RG[eta].r:
                csv = paths_rand(int(r))["csv"] if (part == "A" and eta == ETA_NEW) else csv_old(part, eta, int(r))
                for s in SCALES:
                    t, c = hz0.t_scale(csv, s); rows.append({"part": part, "hz": 0.0, "eta": eta, "r": int(r), "scale": s, "T": t, "never": bool(c)})
    pd.DataFrame(rows).to_csv(OUT / "tolerance.csv", index=False)


def part_recheck():
    """The two trusted times of every new run once more, from the comparison tables with the trusted-time code of the size control (jscale_test.trust_all)."""
    rows = []
    for name, csv in [(f"A hz{h:g}", paths_uni("A", h)["csv"]) for h in A_HZ] + [(f"A eta{ETA_NEW:g} r{r}", paths_rand(r)["csv"]) for r in RS] + [(f"B hz{h:g}", paths_uni("B", h)["csv"]) for h in B_HZ]:
        t = js.trust_all(csv); rows.append({"run": name, "T": float(t["t_tot_loop_pair"]), "T_all": float(t["t_tot_loop_all"])})
    Rc = pd.DataFrame(rows); ref = pd.concat([pd.read_csv(OUT / f"perrun_{k}.csv")[["T", "T_all"]] for k in ("A_uniform", "A_random", "B_uniform")], ignore_index=True)
    d = float(np.abs(Rc[["T", "T_all"]].values - ref.values).max())
    pd.DataFrame([{"n_runs": len(Rc), "max_abs_difference": d}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(Rc)} runs, largest difference from the tables {d:.2e}"); assert d < 1e-9 and len(Rc) == N_NEW


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=("selfcheck", "seen", "dry", "test", "recheck")); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[a.part]()

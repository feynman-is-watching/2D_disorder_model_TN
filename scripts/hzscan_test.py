#!/usr/bin/env python
"""Uniform longitudinal field in the lattice without disorder (4x4, D = 8): does a uniform field extend the trusted time as much as a random field
of the same rms, and is it worse at the field values where a single spin flip is resonant? (plan: report/D_hzscan_plan.md; results: report/D_hzscan.md)

  python scripts/hzscan_test.py --part selfcheck   # existing runs through the per-run code of this script; planned runs
  python scripts/hzscan_test.py --part seen        # values known before the runs -> data/peps_hzscan/analysis/seen_{uniform,random}.csv
  python scripts/hzscan_test.py --part dry         # stand-in numbers through the whole evaluation (data/peps_hzscan/analysis/dry*; not results)
  python scripts/hzscan_test.py --part test        # the new runs -> data/peps_hzscan/analysis/{perrun_uniform,perrun_random,curve,groups,q1,q2,
                                                   #   sentences,verdicts,tolerance}.csv, summary.md
  python scripts/hzscan_test.py --part recheck     # trusted times of the new runs recomputed from the comparison tables -> recheck.csv

Bundles (all at h_x = 0.5, Phi+ pair, Trotter step 0.025):
  A  uniform coupling 1,    uniform field 0.58 1 1.15 1.5 2 2.5 3 3.46 4 4.5   (existing: 0, 0.5, 2.31, 4.62)
  B  uniform coupling 2.45, uniform field 1.225 2.45 3.675 4.9 6.125           (existing: 0, 0.5, 4.62)
  R  uniform coupling 1, random field eta = 6 (detuning only), landscapes r 0..9  (existing detuning-only groups: eta = 1, 2, 4, 8)
Question 1 (3.1 of the plan): the uniform field against the random field of the same rms (eta = 1, 2, 4, 6, 8 <-> 0.58, 1.15, 2.31, 3.46, 4.62).
Question 2 (3.2): the resonant field value against its two neighbours (six triples).
The per-run quantities use the functions of the earlier analyses (hz_test.record_clean, jscale_test.record, mixs_test.curve_metrics,
curves_test.run_record; imported, not edited). The reading rules and the expectations SC1-SC9 are those of the plan, fixed before the runs;
this script is frozen together with the plan."""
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
import hz_test as hz0  # noqa: E402  (record_clean, t_scale, paths_clean of the previous control)
import jscale_test as js  # noqa: E402
import mixs_test as mx  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D = 4, 8
XS, PS = ROOT / "data/exact_hzscan", ROOT / "data/peps_hzscan"
OUT = PS / "analysis"; DESIGN = PS / "design"
RS = tuple(range(10)); JB = 2.45
A_NEW = (0.58, 1.0, 1.15, 1.5, 2.0, 2.5, 3.0, 3.46, 4.0, 4.5); A_OLD = (0.0, 0.5, 2.31, 4.62)
B_NEW = (1.225, 2.45, 3.675, 4.9, 6.125); B_OLD = (0.0, 0.5, 4.62)
ETA_NEW, HZ_NEW = 6.0, 3.46
MATCH = ((1.0, 0.58), (2.0, 1.15), (4.0, 2.31), (6.0, 3.46), (8.0, 4.62))                    # (eta of the random field, uniform field of the same rms)
STRONG = (2.31, 3.46, 4.62)                                                                  # the strengths of the sentence of question 1
TRIPLES = ((1.0, 0.5, 1.0, 1.5), (1.0, 1.5, 2.0, 2.5), (1.0, 2.5, 3.0, 3.46), (1.0, 3.46, 4.0, 4.5), (JB, 1.225, 2.45, 3.675), (JB, 3.675, 4.9, 6.125))
M_T, M_M = 0.5, 0.15                                                                         # margins of the resonance reading (T; mean log error)
SC4_VALUES, SC4_MIN_T, SC4_MIN_N, SC4_NEVER = (2.5, 3.0, 3.46, 4.0, 4.5), 6.0, 4, 4.5
SC8_MAX = 2
SCALES = (0.5, 0.75, 1.0, 1.5, 2.0)                                                          # tolerance scales of the no-verdict table
QC = ("M", "M_all", "Tbar", "M_evo", "M_con", "M_1_3", "M_3_5", "M_5_8")
OLD_RANDOM = {1.0: ("data/peps", "data/peps_mix"), 2.0: ("data/peps",), 4.0: ("data/peps", "data/peps_mix"), 8.0: ("data/peps", "data/peps_jscale")}   # where the existing detuning-only runs are (r 0..4; r 5..9)
assert all(abs(hz - round(eta / np.sqrt(3), 2)) < 1e-9 for eta, hz in MATCH) and HZ_NEW in A_NEW


# ---------------------------------------------------------------- files
def paths_uni(Ju, hz):
    """A new run without disorder: uniform coupling Ju and uniform field hz."""
    name = "eta0_r0000"; tag = f"L{L}_hx0.5_J{Ju:g}_Phi+_hz{hz:g}"; pdir = f"{tag}_D{D}_dt0.025_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": XS / tag / f"{name}.npz"}


def paths_rand(r):
    """A new detuning-only run: uniform coupling 1, random field eta = 6 on landscape r."""
    name = f"eta{ETA_NEW:g}_r{r:04d}"; tag = f"L{L}_hx0.5_J1_Phi+"; pdir = f"{tag}_D{D}_dt0.025_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": XS / tag / f"{name}.npz"}


def csv_old_uniform(Ju, hz):
    """Comparison table of an existing run without disorder."""
    if hz == 0.0:
        return (ROOT / "data/peps/compare/L4_hx0.5_J1_Phi+_D8_dt0.025_g8_eta0_r0000.csv") if Ju == 1.0 else js.paths(Ju, 0.0, 0)["csv"]
    return hz0.paths_clean(Ju, hz)["csv"]


def csv_old_random(eta, r):
    roots = OLD_RANDOM[eta]; root = roots[0] if r < 5 else roots[1]
    return ROOT / root / "compare" / f"L4_hx0.5_J1_Phi+_D8_dt0.025_g8_eta{eta:g}_r{r:04d}.csv"


def new_uniform():
    return [(1.0, h) for h in A_NEW] + [(JB, h) for h in B_NEW]


def all_new_files():
    return [paths_uni(Ju, h)["peps"] for Ju, h in new_uniform()] + [paths_rand(r)["peps"] for r in RS]


# ---------------------------------------------------------------- per-run values
def curve(csv):
    """T, M and the other curve summaries of one run, from its comparison table (curves_test.run_record)."""
    r = cv.run_record(csv)[0]
    return {"T": float(r["T_scale1"]), "never": bool(r["never_scale1"]), "T_all": float(r["T_all_scale1"]), **{q: float(r[q]) for q in QC}}


def record_uniform(Ju, hz, lat):
    p = paths_uni(Ju, hz); rec = hz0.record_clean(p, Ju, hz, lat); c = curve(p["csv"])
    assert abs(c["T"] - rec["t_tot_loop_pair"]) < 1e-9 and abs(c["M"] - rec["M"]) < 1e-12, (Ju, hz)
    rec.update(T=c["T"], never=c["never"], T_all=c["T_all"], M_1_3=c["M_1_3"], M_3_5=c["M_3_5"], M_5_8=c["M_5_8"], status="new")
    return rec


def record_random(r, lat):
    p = paths_rand(r); rec = js.record(p, 1.0, ETA_NEW, r, lat); Pz, E = np.load(p["peps"]), np.load(p["exact"]); meta = json.loads(str(Pz["meta"]))
    assert int(meta["D"]) == D and abs(float(meta["dt"]) - 0.025) < 1e-12 and float(meta["hx"]) == 0.5 and meta["bell"] == "Phi+" and float(meta["eta"]) == ETA_NEW and float(meta.get("hz", 0.0)) == 0.0, r
    E4 = np.load(ROOT / f"data/exact/L4_hx0.5_J1_Phi+/eta4_r{r:04d}.npz")                                   # the same landscape u of the existing eta = 4 run
    assert np.allclose(E["eta_field"], 1.5 * np.asarray(E4["eta_field"], float)) and np.allclose(Pz["eta_field"], E["eta_field"]), r
    c = curve(p["csv"]); assert abs(c["T"] - rec["t_tot_loop_pair"]) < 1e-9, r
    rec.update(**mx.curve_metrics(p["csv"]), T=c["T"], never=c["never"], T_all=c["T_all"], M_1_3=c["M_1_3"], M_3_5=c["M_3_5"], M_5_8=c["M_5_8"])
    return rec


def old_uniform():
    """Existing runs without disorder (curve summaries only)."""
    rows = [{"J_u": 1.0, "hz": h, "status": "existing", **curve(csv_old_uniform(1.0, h))} for h in A_OLD] + [{"J_u": JB, "hz": h, "status": "existing", **curve(csv_old_uniform(JB, h))} for h in B_OLD]
    return pd.DataFrame(rows)


def old_random():
    """Existing detuning-only groups: eta -> one row per landscape."""
    return {eta: pd.DataFrame([{"eta": eta, "r": r, **curve(csv_old_random(eta, r))} for r in (range(5) if len(OLD_RANDOM[eta]) == 1 else RS)]) for eta in OLD_RANDOM}


# ---------------------------------------------------------------- the reading rules of the plan
def se(v):
    v = np.asarray(v, float); return float(v.std(ddof=1) / np.sqrt(len(v)))


def label_q1(diff, s):
    """diff: uniform minus the mean of the random group, turned so that positive is better for the uniform field; s: standard error of that group.
    (If all runs of the group take the same value the standard error is 0 and the sign of the difference decides; fixed before the runs.)"""
    if s <= 0:
        return "better" if diff > 1e-12 else ("worse" if diff < -1e-12 else "not distinguishable")
    return "better" if diff >= 2 * s else ("worse" if diff <= -2 * s else "not distinguishable")


def read_q1(U, RG):
    rows = []
    for eta, hz in MATCH:
        u = U[np.isclose(U.J_u, 1.0) & np.isclose(U.hz, hz)].iloc[0]; g = RG[eta]; row = {"eta": eta, "hz": hz, "n": len(g), "never_random": int(g.never.sum()), "never_uniform": bool(u.never),
                                                                                         "uniform_new": bool(u.status == "new"), "random_new": bool(eta == ETA_NEW)}
        for q, sign in (("T", 1.0), ("M", -1.0)):
            m, s = float(g[q].mean()), se(g[q]); diff = sign * (float(u[q]) - m)
            row.update({f"{q}_uniform": float(u[q]), f"{q}_random": m, f"{q}_random_se": s, f"{q}_diff": diff, f"{q}_z": (diff / s if s > 0 else np.nan), f"{q}_label": label_q1(diff, s)})
        row["combined"] = row["T_label"] if row["T_label"] == row["M_label"] else "T and M differ"
        rows.append(row)
    return pd.DataFrame(rows)


def label_q2(xm, x0, xp, m):
    """x: larger is better. 'dip': below the lower neighbour by more than the margin; 'no sign': at or above the mean of the neighbours minus a third of the margin."""
    if min(xm, xp) - x0 > m + 1e-9:
        return "dip"
    return "no sign" if x0 >= 0.5 * (xm + xp) - m / 3 - 1e-9 else "undecided"


def read_q2(U):
    rows = []
    for Ju, lo, mid, hi in TRIPLES:
        x = [U[np.isclose(U.J_u, Ju) & np.isclose(U.hz, h)].iloc[0] for h in (lo, mid, hi)]
        T = [float(v["T"]) for v in x]; Mv = [float(v.M) for v in x]
        cens = all(t >= 10 - 1e-9 for t in T); lt = "censored" if cens else label_q2(T[0], T[1], T[2], M_T); lm = label_q2(-Mv[0], -Mv[1], -Mv[2], M_M)
        comb = lm if lt == "censored" else (lt if lt == lm else "T and M differ")
        rows.append({"J_u": Ju, "lower": lo, "resonant": mid, "upper": hi, "T_lower": T[0], "T_resonant": T[1], "T_upper": T[2], "M_lower": Mv[0], "M_resonant": Mv[1], "M_upper": Mv[2],
                     "T_below_lower_neighbour": min(T[0], T[2]) - T[1], "T_below_mean": 0.5 * (T[0] + T[2]) - T[1], "M_above_better_neighbour": Mv[1] - max(Mv[0], Mv[2]), "M_above_mean": Mv[1] - 0.5 * (Mv[0] + Mv[2]),
                     "T_label": lt, "M_label": lm, "combined": comb, "M_only": bool(lt == "censored")})
    return pd.DataFrame(rows)


def sentences(Q1, Q2):
    strong = Q1[Q1.hz.isin(STRONG)]; worse = [f"rms {x.hz:g} ({q})" for x in strong.itertuples() for q in ("T", "M") if getattr(x, f"{q}_label") == "worse"]
    s1 = ("A1: none of the six cells of the three stronger strengths is 'worse' - without any disorder the uniform field does at least as well as the random field of the same rms (rms 2.31 to 4.62)"
          if not worse else "per cell; 'worse' at: " + ", ".join(worse))
    b = Q2[np.isclose(Q2.J_u, JB)].combined.tolist()
    s2 = ("B1: both triples at coupling 2.45 read 'dip' - at the resonant field values the trusted time is shorter and the error larger than at the neighbouring values" if all(v == "dip" for v in b)
          else "B2: both triples at coupling 2.45 read 'no sign' - no worse at the resonant values than at the neighbouring values" if all(v == "no sign" for v in b) else "per cell")
    return pd.DataFrame([{"item": "question 1 (same rms, three stronger strengths)", "reading": s1}, {"item": "question 2 (resonance, coupling 2.45)", "reading": s2}])


def verdicts(U, RG, Q1, Q2, late):
    q1 = lambda hz: Q1[np.isclose(Q1.hz, hz)].iloc[0]; q2 = lambda Ju, mid: Q2[np.isclose(Q2.J_u, Ju) & np.isclose(Q2.resonant, mid)].iloc[0]
    u1 = lambda hz: U[np.isclose(U.J_u, 1.0) & np.isclose(U.hz, hz)].iloc[0]
    f1 = lambda x: f"T {x.T_uniform:.2f} against {x.T_random:.2f} +- {x.T_random_se:.2f} ('{x.T_label}'); M {x.M_uniform:.3f} against {x.M_random:.3f} +- {x.M_random_se:.3f} ('{x.M_label}')"
    f2 = lambda x: f"M {x.M_lower:.3f} / {x.M_resonant:.3f} / {x.M_upper:.3f} ('{x.M_label}'); T {x.T_lower:.2f} / {x.T_resonant:.2f} / {x.T_upper:.2f} ('{x.T_label}')"
    n6 = int(sum(float(u1(h)["T"]) >= SC4_MIN_T - 1e-9 for h in SC4_VALUES)); t6, t4, t8 = float(RG[ETA_NEW]["T"].mean()), float(RG[4.0]["T"].mean()), float(RG[8.0]["T"].mean())
    one = [q2(1.0, m_) for m_ in (1.0, 2.0, 3.0, 4.0)]; both = [f"{x.resonant:g}" for x in one if x.T_label == "dip" and x.M_label == "dip"]
    rows = [("SC1", "question 1, rms 3.46 (both sides new): neither T nor M is 'worse'", f1(q1(HZ_NEW)), q1(HZ_NEW).T_label != "worse" and q1(HZ_NEW).M_label != "worse"),
            ("SC2", "question 1, rms 0.58: T is 'worse'", f1(q1(0.58)), q1(0.58).T_label == "worse"),
            ("SC3", "question 1, rms 1.15: T is not 'better'", f1(q1(1.15)), q1(1.15).T_label != "better"),
            ("SC4", f"coupling 1: at least {SC4_MIN_N} of the five values 2.5, 3, 3.46, 4, 4.5 have T >= {SC4_MIN_T:g}, and 4.5 never fails",
             "T " + ", ".join(f"{float(u1(h)['T']):.2f}" for h in SC4_VALUES) + f"; {n6} of 5; 4.5 never fails: {bool(u1(SC4_NEVER).never)}", n6 >= SC4_MIN_N and bool(u1(SC4_NEVER).never)),
            ("SC5", "question 2, coupling 2.45, resonant value 4.9: M reads 'dip'", f2(q2(JB, 4.9)), q2(JB, 4.9).M_label == "dip"),
            ("SC6", "question 2, coupling 2.45, resonant value 2.45: M reads 'dip'", f2(q2(JB, 2.45)), q2(JB, 2.45).M_label == "dip"),
            ("SC7", "question 2, coupling 1: no triple reads 'dip' in both T and M", "both 'dip' at: " + (", ".join(both) if both else "none"), not both),
            ("SC8", f"the three-indicator rule is late in at most {SC8_MAX} of the 25 new runs", f"three-indicator rule {late['primary']}, rule of Result 5 {late['R0']} (of 25)", late["primary"] <= SC8_MAX),
            ("SC9", "the mean pair trusted time of the eta = 6 group lies between those of eta = 4 and eta = 8", f"{t6:.2f} between {t4:.2f} and {t8:.2f}", min(t4, t8) - 1e-9 <= t6 <= max(t4, t8) + 1e-9)]
    return pd.DataFrame([{"id": a, "expectation": b, "observed": c_, "holds": bool(d_)} for a, b, c_, d_ in rows])


def groups_table(RG):
    rows = []
    for eta, g in sorted(RG.items()):
        rows.append({"eta": eta, "hz_same_rms": round(eta / np.sqrt(3), 2), "n": len(g), "never_fail": int(g.never.sum()), "new": bool(eta == ETA_NEW),
                     **{q: float(g[q].mean()) for q in ("T", "M", "T_all", "Tbar", "M_all") if q in g}, **{q + "_se": se(g[q]) for q in ("T", "M", "T_all", "Tbar", "M_all") if q in g}})
    return pd.DataFrame(rows)


def evaluate(U, RG, late, out, title, with_csv=True):
    Q1, Q2 = read_q1(U, RG), read_q2(U); S, V, GT = sentences(Q1, Q2), verdicts(U, RG, Q1, Q2, late), groups_table(RG)
    if with_csv:
        out.mkdir(parents=True, exist_ok=True)
        for nm, x in (("q1", Q1), ("q2", Q2), ("sentences", S), ("verdicts", V), ("groups", GT)):
            x.to_csv(out / f"{nm}.csv", index=False)
        pd.set_option("display.width", 320); pd.set_option("display.max_columns", 80); pd.set_option("display.max_colwidth", 200)
        Uc = U.sort_values(["J_u", "hz"])[[c_ for c_ in ("J_u", "hz", "status", "T", "never", "M", "T_all", "Tbar", "M_all") if c_ in U]]
        txt = [f"# {title}", "", "Question 1 (uniform field against the random field of the same rms; 2 standard errors of the random group):", "", "```", Q1.round(3).to_string(index=False), "```", "",
               "Question 2 (resonant value against its neighbours; margins T 0.5, M 0.15):", "", "```", Q2.round(3).to_string(index=False), "```", "",
               "Sentences of the plan that apply:", "", "```", S.to_string(index=False), "```", "", "Expectations:", "", "```", V.to_string(index=False), "```", "",
               "Runs without disorder (existing and new):", "", "```", Uc.round(3).to_string(index=False), "```", "", "Detuning-only groups:", "", "```", GT.round(3).to_string(index=False), "```", ""]
        (out / "summary.md").write_text("\n".join(txt)); print("\n".join(txt))
    return Q1, Q2, S, V


# ---------------------------------------------------------------- parts
def part_selfcheck():
    lat = Lattice(L)
    # (i) existing runs without disorder with a uniform field, through hz_test.record_clean and the curve summary of this script
    CL = pd.read_csv(ROOT / "data/peps_hz/analysis/clean.csv"); dmax = 0.0
    for x in CL.itertuples():
        p = hz0.paths_clean(x.J_u, x.hz); rec = hz0.record_clean(p, x.J_u, x.hz, lat); c = curve(p["csv"])
        dmax = max(dmax, abs(rec["t_tot_loop_pair"] - x.t_tot_loop_pair), abs(rec["M"] - x.M), abs(c["T"] - x.t_tot_loop_pair), abs(c["M"] - x.M), abs(c["T_all"] - x.t_tot_loop_all))
    print(f"selfcheck (i): {len(CL)} existing runs without disorder: largest difference from the stored values {dmax:.1e}"); assert dmax < 1e-9
    # (ii) existing detuning-only runs through jscale_test.record and the curve summary: eta = 8, r 5..9 (stored in the size control)
    JP = pd.read_csv(ROOT / "data/peps_jscale/analysis/perrun.csv"); b0 = JP[JP.bundle == "b0"].sort_values("r"); d2 = 0.0
    for x in b0.itertuples():
        p = js.paths(1.0, 8.0, int(x.r)); rec = js.record(p, 1.0, 8.0, int(x.r), lat); c = curve(p["csv"])
        d2 = max(d2, abs(rec["t_tot_loop_pair"] - x.t_tot_loop_pair), abs(rec["t_tot_loop_all"] - x.t_tot_loop_all), abs(c["T"] - x.t_tot_loop_pair), abs(c["T_all"] - x.t_tot_loop_all))
    print(f"selfcheck (ii): {len(b0)} existing detuning-only runs (eta = 8, r 5..9): largest difference from the stored values {d2:.1e}"); assert d2 < 1e-9 and len(b0) == 5
    # (iii) the tables of the plan are reproduced by the functions of this script
    U, RG = old_uniform(), old_random(); KD = pd.read_csv(DESIGN / "known_clean.csv"); RD = pd.read_csv(DESIGN / "random_groups.csv"); d3 = 0.0
    for x in KD.itertuples():
        u = U[np.isclose(U.J_u, x.J_u) & np.isclose(U.hz, x.hz)].iloc[0]; d3 = max(d3, abs(u["T"] - x.T), abs(u.M - x.M), abs(u.T_all - x.T_all))
    for eta, g in RG.items():
        x = RD[np.isclose(RD.eta, eta)].iloc[0]; d3 = max(d3, abs(g["T"].mean() - x["T"]), abs(se(g["T"]) - x.T_se), abs(g.M.mean() - x.M), abs(se(g.M) - x.M_se)); assert len(g) == int(x.n) and int(g.never.sum()) == int(x.never_fail)
    print(f"selfcheck (iii): the existing values of the plan ({len(KD)} runs without disorder, {len(RG)} detuning-only groups) reproduced: largest difference {d3:.1e}"); assert d3 < 1e-9 and len(KD) == 7
    # (iv) planned runs
    f = all_new_files(); n_exist = sum(x.exists() for x in f)
    print(f"selfcheck (iv): planned new runs: {len(f)} ({len(new_uniform())} without disorder, {len(RS)} detuning-only with eta = {ETA_NEW:g}); already present: {n_exist}"); assert len(f) == 25 and len(set(f)) == 25


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True); U, RG = old_uniform(), old_random()
    U.to_csv(OUT / "seen_uniform.csv", index=False); pd.concat(RG.values(), ignore_index=True).to_csv(OUT / "seen_random.csv", index=False)
    print(U.round(3).to_string(index=False)); print(groups_table(RG).round(3).to_string(index=False))


def standin(tA, mA, neverA, tB, mB, neverB, tR, mR):
    """Existing runs plus stand-in values for the new ones (dry runs only)."""
    U = old_uniform()
    new = [{"J_u": 1.0, "hz": h, "status": "new", "T": t, "never": bool(n), "M": m_} for h, t, m_, n in zip(A_NEW, tA, mA, neverA)] + [{"J_u": JB, "hz": h, "status": "new", "T": t, "never": bool(n), "M": m_} for h, t, m_, n in zip(B_NEW, tB, mB, neverB)]
    U = pd.concat([U, pd.DataFrame(new)], ignore_index=True); RG = old_random()
    RG[ETA_NEW] = pd.DataFrame({"eta": ETA_NEW, "r": list(RS), "T": tR, "never": [t >= 10 - 1e-9 for t in tR], "M": mR})
    return U, RG


def part_dry():
    """Two sets of stand-in numbers; the labels, sentences and all nine verdict lines must come out as worked out by hand below."""
    # set 1: every expectation holds
    U, RG = standin(tA=(2.6, 2.7, 3.0, 3.5, 5.0, 7.0, 7.5, 9.0, 9.5, 10.0), mA=(0.10, 0.10, 0.05, 0.0, -0.3, -0.6, -0.7, -1.0, -1.1, -1.25), neverA=(0, 0, 0, 0, 0, 0, 0, 0, 0, 1),
                    tB=(10.0, 6.0, 10.0, 8.0, 10.0), mB=(-1.2, -0.4, -1.3, -0.6, -1.4), neverB=(1, 0, 1, 0, 1),
                    tR=(5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.0, 4.0, 6.0, 5.0), mR=(-0.4, -0.5, -0.6, -0.45, -0.55, -0.5, -0.5, -0.45, -0.55, -0.5))
    Q1, Q2, S, V = evaluate(U, RG, {"primary": 1, "R0": 2}, OUT / "dry", "stand-in numbers, set 1 (not results)")
    assert Q1.T_label.tolist() == ["worse", "worse", "better", "better", "better"] and Q1.M_label.tolist() == ["worse", "worse", "better", "better", "better"], (Q1.T_label.tolist(), Q1.M_label.tolist())
    assert Q2.T_label.tolist() == ["undecided", "undecided", "undecided", "no sign", "dip", "dip"] and Q2.M_label.tolist() == ["no sign", "no sign", "undecided", "no sign", "dip", "dip"], (Q2.T_label.tolist(), Q2.M_label.tolist())
    assert Q2.combined.tolist() == ["T and M differ", "T and M differ", "undecided", "no sign", "dip", "dip"]
    assert S.reading.iloc[0].startswith("A1") and S.reading.iloc[1].startswith("B1") and V.holds.tolist() == [True] * 9, V.holds.tolist()
    assert abs(Q1.T_z.iloc[2] - (6.90 - RG[4.0]["T"].mean()) / se(RG[4.0]["T"])) < 1e-9 and abs(Q1.T_random.iloc[3] - 7.0) < 1e-12 and abs(Q2.T_below_lower_neighbour.iloc[4] - 4.0) < 1e-12
    # set 2: every expectation fails
    U, RG = standin(tA=(3.2, 3.3, 4.2, 4.5, 3.0, 5.5, 5.8, 5.0, 7.0, 9.0), mA=(0.03, 0.02, -0.05, -0.3, 0.0, -0.5, -0.55, -0.2, -0.7, -0.9), neverA=(0,) * 10,
                    tB=(7.0, 8.0, 9.0, 9.5, 10.0), mB=(-0.6, -0.7, -0.8, -0.9, -1.0), neverB=(0, 0, 0, 0, 1),
                    tR=(10.0, 10.0, 10.0, 10.0, 10.0, 8.0, 8.0, 8.0, 8.0, 8.0), mR=(-1.0, -0.8, -0.9, -0.95, -0.85, -0.9, -0.9, -1.0, -0.8, -0.9))
    Q1, Q2, S, V = evaluate(U, RG, {"primary": 3, "R0": 4}, OUT / "dry2", "stand-in numbers, set 2 (not results)")
    assert Q1.T_label.tolist() == ["not distinguishable", "better", "better", "worse", "better"] and Q1.M_label.tolist()[3] == "worse", (Q1.T_label.tolist(), Q1.M_label.tolist())
    assert Q2.T_label.tolist()[1] == "dip" and Q2.M_label.tolist()[1] == "dip" and Q2.combined.tolist()[4:] == ["no sign", "no sign"], (Q2.T_label.tolist(), Q2.M_label.tolist(), Q2.combined.tolist())
    assert S.reading.iloc[0].startswith("per cell; 'worse' at: rms 3.46 (T), rms 3.46 (M)") and S.reading.iloc[1].startswith("B2") and V.holds.tolist() == [False] * 9, (S.reading.tolist(), V.holds.tolist())
    # a censored triple is read from M alone; exact ties
    U3 = pd.DataFrame([{"J_u": JB, "hz": h, "status": "new", "T": 10.0, "never": True, "M": m_} for h, m_ in zip((1.225, 2.45, 3.675, 4.9, 6.125), (-1.0, -0.7, -1.0, -1.0, -1.0))]
                      + [{"J_u": 1.0, "hz": h, "status": "new", "T": 5.0, "never": False, "M": 0.0} for h in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.46, 4.0, 4.5)])
    Q3 = read_q2(U3); assert Q3.T_label.tolist()[4:] == ["censored", "censored"] and Q3.combined.tolist()[4:] == ["dip", "no sign"] and Q3.M_only.tolist()[4:] == [True, True] and Q3.combined.tolist()[:4] == ["no sign"] * 4
    assert label_q2(5.0, 4.5, 6.0, 0.5) == "undecided" and label_q2(5.0, 4.49, 6.0, 0.5) == "dip" and label_q2(5.0, 5.34, 6.0, 0.5) == "no sign" and label_q2(5.0, 5.3, 6.0, 0.5) == "undecided"
    assert label_q1(0.2, 0.1) == "better" and label_q1(-0.2, 0.1) == "worse" and label_q1(0.19, 0.1) == "not distinguishable" and label_q1(0.0, 0.0) == "not distinguishable" and label_q1(0.3, 0.0) == "better"
    print("dry runs: labels, sentences and all nine verdict lines take the values worked out by hand (set 1: all hold; set 2: all fail); censored triples and ties behave as specified")


def part_test():
    lat = Lattice(L); f = all_new_files(); missing = [x for x in f if not x.exists()]; assert not missing, f"{len(missing)} runs missing, e.g. {missing[0]}"
    NU = pd.DataFrame([{"J_u": Ju, "hz": h, **{k_: v for k_, v in record_uniform(Ju, h, lat).items() if k_ not in ("J_u", "hz")}} for Ju, h in new_uniform()])
    NR = pd.DataFrame([record_random(r, lat) for r in RS])
    OUT.mkdir(parents=True, exist_ok=True); NU.to_csv(OUT / "perrun_uniform.csv", index=False); NR.to_csv(OUT / "perrun_random.csv", index=False)
    U = pd.concat([old_uniform(), NU], ignore_index=True); RG = old_random(); RG[ETA_NEW] = NR
    late = {"primary": int(NU.late_primary.astype(bool).sum() + NR.late_primary.astype(bool).sum()), "R0": int(NU.late_R0.astype(bool).sum() + NR.late_R0.astype(bool).sum())}
    evaluate(U, RG, late, OUT, "Uniform longitudinal field without disorder: results (scripts/hzscan_test.py --part test)")
    U.sort_values(["J_u", "hz"]).to_csv(OUT / "curve.csv", index=False)
    # without a verdict: the pair trusted time at other tolerances
    rows = []
    for x in U.sort_values(["J_u", "hz"]).itertuples():
        csv = paths_uni(x.J_u, x.hz)["csv"] if x.status == "new" else csv_old_uniform(x.J_u, x.hz)
        for s in SCALES:
            t, c = hz0.t_scale(csv, s); rows.append({"J_u": x.J_u, "hz": x.hz, "status": x.status, "scale": s, "T": t, "never": bool(c)})
    for eta in sorted(RG):
        for r in (RG[eta].r if "r" in RG[eta] else RS):
            csv = paths_rand(int(r))["csv"] if eta == ETA_NEW else csv_old_random(eta, int(r))
            for s in SCALES:
                t, c = hz0.t_scale(csv, s); rows.append({"J_u": 1.0, "hz": 0.0, "status": f"random eta = {eta:g}", "r": int(r), "scale": s, "T": t, "never": bool(c)})
    pd.DataFrame(rows).to_csv(OUT / "tolerance.csv", index=False)


def part_recheck():
    rows = []
    for Ju, h in new_uniform():
        t = js.trust_all(paths_uni(Ju, h)["csv"]); rows.append({"run": f"J{Ju:g} hz{h:g}", **t})
    for r in RS:
        t = js.trust_all(paths_rand(r)["csv"]); rows.append({"run": f"eta{ETA_NEW:g} r{r}", **t})
    Rc = pd.DataFrame(rows); NU = pd.read_csv(OUT / "perrun_uniform.csv"); NR = pd.read_csv(OUT / "perrun_random.csv")
    ref = pd.concat([NU[["t_tot_loop_pair", "t_tot_loop_all"]], NR[["t_tot_loop_pair", "t_tot_loop_all"]]], ignore_index=True)
    d = float(np.abs(Rc[["t_tot_loop_pair", "t_tot_loop_all"]].values - ref.values).max())
    pd.DataFrame([{"n_runs": len(Rc), "max_abs_difference": d}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(Rc)} runs, two trusted times each, largest difference from the tables {d:.2e}"); assert d < 1e-9 and len(Rc) == 25


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=("selfcheck", "seen", "dry", "test", "recheck")); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[a.part]()

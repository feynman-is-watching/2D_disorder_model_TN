#!/usr/bin/env python
"""A uniform longitudinal field added to strong coupling disorder (W = 2 and 4) on 4x4 at D = 8: does breaking the global spin-flip symmetry,
or a field as large as the random one but the same on every site, extend the trusted time? (plan: report/D_hz_plan.md; results: report/D_hz.md)

  python scripts/hz_test.py --part selfcheck   # existing runs through the per-run code of this script; planned runs
  python scripts/hz_test.py --part seen        # values known before the runs -> data/peps_hz/analysis/seen.csv
  python scripts/hz_test.py --part dry         # stand-in numbers through the whole evaluation (data/peps_hz/analysis/dry*; not results)
  python scripts/hz_test.py --part test        # the new runs -> data/peps_hz/analysis/{perrun,clean,groups,readings,paired,sentences,verdicts,
                                               #   noverdict,tolerance,line}.csv, summary.md
  python scripts/hz_test.py --part recheck     # trusted times of the new runs recomputed from the comparison tables -> recheck.csv

Arms (pair a: W = 2, pair b: W = 4; same bond landscapes r 0..9 as the coupling-only runs):
  s  small uniform field h_z = 0.5 (the size of the transverse field)                -> question 1 of the plan
  m  uniform field with the rms of the matched random field: 2.31 (a), 4.62 (b)      -> question 2
compared with c (coupling only, existing) and b (the same couplings with the random field eta = 4, 8; existing, report/D_mixs.md).
The per-run quantities use the functions of the earlier analyses (mixs_test.record, mechanism_D.analyse_run, analyze_pilot_bond.load_run,
mechanism_mix.exact_quantities, curves_test.run_record; imported, not edited). The reading rule (4.1) and the expectations HZ1-HZ7 (4.2)
are those of the plan, fixed before the runs; this script is frozen together with the plan."""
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
import jscale_test as js  # noqa: E402
import mixs_test as mx  # noqa: E402
import strength_test as st  # noqa: E402
from analyze_pilot_bond import load_run  # noqa: E402
from jscale_test import mse, paired  # noqa: E402
from mechanism_D import analyse_run  # noqa: E402
from mechanism_mix import CRITS, RULE_NAMES, exact_quantities, order_label  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D = 4, 8
XS, PS = ROOT / "data/exact_hz", ROOT / "data/peps_hz"
OUT = PS / "analysis"; DESIGN = PS / "design"
RS = tuple(range(10))
PAIRS = {"a": {"W": 2.0, "eta": 4.0, "Ju": 1.48}, "b": {"W": 4.0, "eta": 8.0, "Ju": 2.45}}
HS = 0.5; HM = {"a": 2.31, "b": 4.62}                                  # small field; rms of eta u_i (eta / sqrt 3)
ARMS = {"s": "small uniform field", "m": "uniform field of the same rms"}
hz_of = lambda k, arm: HS if arm == "s" else HM[k]
CLEAN = ((1.0, 0.5), (1.0, 2.31), (1.0, 4.62), (1.48, 0.5), (1.48, 2.31), (2.45, 0.5), (2.45, 4.62))      # (uniform coupling, field), no disorder
HZ6_RUNS, HZ6_MIN = ((1.0, 4.62), (1.48, 2.31)), 2.0                   # the two references without any resonant flip; expected gain over h_z = 0
HZ7_MAX = 3
QT = ("t_tot_loop_pair", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all"); QM = ("M", "M_evo", "M_con", "M_all", "Tbar")
SCALES = (0.5, 0.75, 1.0, 1.5, 2.0)                                    # tolerance scales of the no-verdict table
NBOOT, BOOT_SEED = 10000, 2026111503


# ---------------------------------------------------------------- files
def paths(W, hz, r):
    name = f"eta0_r{r:04d}"; tag = f"L{L}_hx0.5_J1_Phi+_W{W:g}_hz{hz:g}"; pdir = f"{tag}_D{D}_dt0.025_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": XS / tag / f"{name}.npz",
            "exact0": ROOT / "data/exact_strength" / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"{name}.npz"}       # h_x = 0 with the same couplings (a longitudinal field changes no entanglement there)


def paths_clean(Ju, hz):
    name = "eta0_r0000"; tag = f"L{L}_hx0.5_J{Ju:g}_Phi+_hz{hz:g}"; pdir = f"{tag}_D{D}_dt0.025_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": XS / tag / f"{name}.npz"}


def new_runs():
    return [{"pair": k, "arm": arm, "W": p["W"], "hz": hz_of(k, arm), "r": r} for arm in ARMS for k, p in PAIRS.items() for r in RS]


def all_new_files():
    return [paths(x["W"], x["hz"], x["r"])["peps"] for x in new_runs()] + [paths_clean(Ju, hz)["peps"] for Ju, hz in CLEAN]


def check_field(Pz, E, hz, what):
    meta = json.loads(str(Pz["meta"]))
    assert int(meta["D"]) == D and float(meta["eta"]) == 0.0 and abs(float(meta["dt"]) - 0.025) < 1e-12 and float(meta["hx"]) == 0.5 and meta["bell"] == "Phi+", what
    assert abs(float(meta.get("hz", 0.0)) - hz) < 1e-12 and np.allclose(Pz["eta_field"], hz) and np.allclose(E["eta_field"], hz), what      # the field of the Hamiltonian is h_z on every site


def record_new(run, lat):
    """One run with coupling disorder W and the uniform field h_z -> the quantities of the earlier maps plus the curve summaries."""
    p = paths(run["W"], run["hz"], run["r"]); Pz, E = np.load(p["peps"]), np.load(p["exact"]); check_field(Pz, E, run["hz"], run)
    Jc = np.asarray(np.load(st.paths_new(run["W"], run["r"])["peps"])["J_bond"], float)
    assert np.allclose(Pz["J_bond"], Jc) and np.allclose(E["J_bond"], Jc), run                       # the bond landscape of the coupling-only run
    rec = mx.record(p, run["W"], 0.0, run["r"], lat, check_onsite=False)
    rec.update(pair=run["pair"], arm=run["arm"], hz=run["hz"], **mx.curve_metrics(p["csv"]))
    assert abs(rec["T_scale1"] - rec["t_tot_loop_pair"]) < 1e-9 and abs(rec["T_all_scale1"] - rec["t_tot_loop_all"]) < 1e-9, run
    return rec


def record_clean(p, Ju, hz, lat):
    """One run without disorder: uniform coupling J_u and uniform field h_z (the per-run code of jscale_test.record with the field allowed)."""
    E = np.load(p["exact"]); t = np.asarray(E["times"], float); Pz = np.load(p["peps"]); check_field(Pz, E, hz, (Ju, hz))
    assert np.allclose(Pz["J_bond"], Ju) and (("J_bond" not in E.files) or np.allclose(E["J_bond"], Ju)), (Ju, hz)
    t0, S0v = js.baseline(Ju); s05 = float(np.interp(5.0, t0, S0v))
    o, rows = analyse_run(L, D, 0.0, 0, p["csv"], lat, t0, S0v, peps=p["peps"], exact=p["exact"])
    b = {row["criterion"]: row for row in rows}
    run, _ = load_run(p["peps"], L, D, 0.0, 0)
    rec = {"J_u": Ju, "hz": hz, "r": 0, **exact_quantities(E, js.closed_F0(Ju, t), s05)}
    for c in CRITS:
        rec[f"t_{c}"] = float(b[c]["t_good"]); rec[f"cens_{c}"] = bool(b[c]["censored"])
    rec["order"] = order_label(rec["t_evo_pair"], rec["cens_evo_pair"], rec["t_con_loop_pair"], rec["cens_con_loop_pair"])
    for nm, _lab in RULE_NAMES:
        tr = float(run[f"t_{nm}"]); rec[f"t_{nm}"] = tr
        rec[f"late_{nm}"] = bool(tr > rec["t_tot_loop_pair"] + 1e-9); rec[f"margin_{nm}"] = rec["t_tot_loop_pair"] - tr
    rec.update(ended_by=run["ended_by"], wall_hours=float(run["wall_hours"]), n_loop_failed_pair=int(run["n_loop_failed"]), n_loop_failed_any=int(run["n_loop_failed_any"]),
               n_bp_unconverged=int(run["n_bp_unconverged"]), max_bond=int(run["max_bond"]), fill_max_all_t=float(run["fill_max_all_t"]))
    rec.update(**mx.curve_metrics(p["csv"]))
    assert abs(rec["T_scale1"] - rec["t_tot_loop_pair"]) < 1e-9, (Ju, hz)
    return rec


def t_scale(csv, s):
    return cv.first_passage(cv.load(csv)["frame"], cv.PAIR, s)


# ---------------------------------------------------------------- values that exist before the new runs
def known():
    K = mx.known(); B = pd.read_csv(ROOT / "data/peps_mixs/analysis/perrun.csv")
    cols = ["r", "t_tot_loop_pair", "never_scale1", "t_tot_loop_all", *QM, "t_evo_pair", "t_con_loop_pair", "late_primary", "late_R0"]
    for k, p in PAIRS.items():
        b = B[(B.pair == k)].sort_values("r").reset_index(drop=True); assert list(b.r) == list(RS) and np.allclose(b.W, p["W"]) and np.allclose(b.eta, p["eta"])
        K[k]["b"] = b[cols]
    JC = pd.read_csv(ROOT / "data/peps_jscale/analysis/posthoc_clean.csv"); K["clean0"] = {float(x.J_u): float(x.T_pair) for x in JC.itertuples()}
    return K


def line_of_known_groups():
    """The straight line of the plan (3.2): pair trusted time against the single-flip resonant fraction over the existing ten-landscape groups with a
    longitudinal field, without the four eta = 16 groups. A description, not a criterion."""
    KG = pd.read_csv(DESIGN / "known_groups.csv"); fit = KG[(KG.field == "with a longitudinal field") & (KG.eta < 16)]; assert len(fit) == 15
    slope, icpt = np.polyfit(fit.resonant_fraction, fit["T"], 1); rsd = float(np.sqrt(((fit["T"] - icpt - slope * fit.resonant_fraction) ** 2).sum() / (len(fit) - 2)))
    return float(slope), float(icpt), rsd


def resonant_fraction(k, arm):
    FL = pd.read_csv(DESIGN / "flips.csv"); fam = f"coupling + uniform field {hz_of(k, arm):g}"
    return float(FL[(FL.pair == k) & (FL.family == fam)].resonant_fraction.iloc[0])


# ---------------------------------------------------------------- the reading rule of the plan (4.1)
def position(xz, xc, xb, rng, lower_is_better=False):
    """q = (x_uniform - x_c) / (x_random - x_c) of the group means: 0 = as with coupling disorder alone, 1 = as with the random field of the same rms.
    The landscape index r is resampled jointly for the three groups; resamples with a non-positive denominator are left out and counted.
    For M the sign is turned so that larger is better."""
    f = -1.0 if lower_is_better else 1.0; xz, xc, xb = (f * np.asarray(v, float) for v in (xz, xc, xb)); n = len(xz); assert len(xc) == n and len(xb) == n
    q0 = float((xz.mean() - xc.mean()) / (xb.mean() - xc.mean()))
    i = rng.integers(0, n, (NBOOT, n)); num = xz[i].mean(1) - xc[i].mean(1); den = xb[i].mean(1) - xc[i].mean(1); ok = den > 0
    lo, hi = float(np.quantile(num[ok] / den[ok], 0.025)), float(np.quantile(num[ok] / den[ok], 0.975))
    lab = "more than half" if lo > 0.5 else "less than half" if hi < 0.5 else "undecided"
    return {"q": q0, "q_ci_lo": lo, "q_ci_hi": hi, "boot_nonpositive_denominator": int((~ok).sum()), "label": lab}


def pair_diff(a, b, lower_is_better=False):
    f = -1.0 if lower_is_better else 1.0; d = f * (np.asarray(a, float) - np.asarray(b, float)); m, s, lo, hi = paired(d)
    return {"mean": m, "se": s, "ci_lo": lo, "ci_hi": hi, "above": bool(m > 0 and m >= 2 * s), "below": bool(m < 0 and -m >= 2 * s), "d_min": float(d.min()), "d_max": float(d.max())}


def sentences(P, Dd):
    """Which of the sentences fixed in the plan (4.1) applies."""
    comb = lambda k, arm: P[(P.pair == k) & (P.arm == arm)].combined.iloc[0]
    up = lambda k, q: bool(Dd[(Dd.pair == k) & (Dd.arm == "s") & (Dd.quantity == q) & (Dd.other == "c")].above.iloc[0])
    cs, cm = [comb(k, "s") for k in PAIRS], [comb(k, "m") for k in PAIRS]
    if all(c == "less than half" for c in cs):
        q1 = "A1: the small uniform field gives less than half of the gain of the random field at both strengths (T and M)"
    elif all(c == "more than half" for c in cs):
        q1 = "A2: the small uniform field gives more than half of the gain of the random field at both strengths (T and M)"
    elif all(up(k, q) for k in PAIRS for q in ("T", "M")):
        q1 = "A3: the small uniform field increases the trusted time at both strengths (T and M, at least 2 s.e.); its share is undecided"
    else:
        q1 = "per cell"
    q2 = ("B1: the uniform field of the same rms gives more than half of the gain of the random field at both strengths (T and M)" if all(c == "more than half" for c in cm)
          else "B2: the uniform field of the same rms gives less than half of the gain of the random field at both strengths (T and M)" if all(c == "less than half" for c in cm) else "per cell")
    if q2.startswith("B1") and q1[:2] in ("A2", "A3"):
        pic = "the symmetry picture"
    elif q2.startswith("B1") and q1.startswith("A1"):
        pic = "the size of the field (uniform is enough)"
    elif q2.startswith("B2") and q1.startswith("A1"):
        pic = "the field must differ from site to site"
    else:
        pic = "none of the three pictures of the plan as a whole (per cell)"
    return pd.DataFrame([{"item": "question 1 (small uniform field)", "reading": q1}, {"item": "question 2 (uniform field of the same rms)", "reading": q2}, {"item": "picture", "reading": pic}])


def evaluate(K, new, clean, out, title, with_csv=True):
    out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(BOOT_SEED); rows_p, rows_d, rows_g, nv = [], [], [], []
    slope, icpt, rsd = line_of_known_groups(); rows_l = []
    for k, p in PAIRS.items():
        g = K[k]
        for arm in ARMS:
            xz = new[(new.pair == k) & (new.arm == arm)].sort_values("r").reset_index(drop=True); assert list(xz.r) == list(RS), (k, arm)
            pT = position(xz.t_tot_loop_pair, g["c"].t_tot_loop_pair, g["b"].t_tot_loop_pair, rng); pM = position(xz.M, g["c"].M, g["b"].M, rng, lower_is_better=True)
            comb = pT["label"] if pT["label"] == pM["label"] else "T and M differ"
            for q, r_ in (("T", pT), ("M", pM)):
                rows_p.append({"pair": k, "W": p["W"], "arm": arm, "hz": hz_of(k, arm), "quantity": q, **r_, "combined": comb})
            for q, col, lib in (("T", "t_tot_loop_pair", False), ("M", "M", True), ("T_all", "t_tot_loop_all", False), ("Tbar", "Tbar", False), ("M_all", "M_all", True)):
                rows_d.append({"pair": k, "arm": arm, "quantity": q, "comparison": "uniform field minus coupling only (same bond landscape)", "other": "c", **pair_diff(xz[col], g["c"][col], lib)})
                rows_d.append({"pair": k, "arm": arm, "quantity": q, "comparison": "random field minus uniform field (same bond landscape)", "other": "b", **pair_diff(g["b"][col], xz[col], lib)})
            for q in ("t_evo_pair", "t_con_loop_pair"):
                d = pair_diff(xz[q], g["c"][q]); nv.append({"pair": k, "arm": arm, "what": f"uniform field minus coupling only: {q}", "mean": d["mean"], "se": d["se"]})
            nv.append({"pair": k, "arm": arm, "what": "runs in which the contraction error breaks before the evolution error", "mean": float((xz.order == "수축").sum()), "se": np.nan})
            nv.append({"pair": k, "arm": arm, "what": "distance of the exact pair fidelity from its h_x = 0 counterpart (A)", "mean": float(xz.A.mean()), "se": mse(xz.A)[1]})
            nv.append({"pair": k, "arm": arm, "what": "half-cut entropy at t = 5", "mean": float(xz.S5.mean()), "se": mse(xz.S5)[1]})
            for q, col, f in (("T", "t_tot_loop_pair", 1.0), ("M", "M", -1.0)):                       # against detuning only: different landscapes, not paired
                a, b_ = f * np.asarray(xz[col], float), f * np.asarray(g["on"][col], float)
                nv.append({"pair": k, "arm": arm, "what": f"uniform field minus detuning only (unpaired; positive = uniform better): {q}", "mean": float(a.mean() - b_.mean()),
                           "se": float(np.sqrt(a.var(ddof=1) / len(a) + b_.var(ddof=1) / len(b_)))})
            x = resonant_fraction(k, arm); tl = min(10.0, icpt + slope * x); mT, sT = mse(xz.t_tot_loop_pair)
            rows_l.append({"pair": k, "arm": arm, "resonant_fraction": x, "T_on_the_line": tl, "T_measured": mT, "T_se": sT, "measured_minus_line": mT - tl, "residual_sd_of_the_line": rsd,
                           "T_coupling_only": float(g["c"].t_tot_loop_pair.mean()), "T_random_field": float(g["b"].t_tot_loop_pair.mean())})

        def grow(label, x):
            row = {"group": label, "pair": k, "n": len(x), "never_fail": int(np.sum(np.asarray(x.t_tot_loop_pair, float) >= 10 - 1e-9))}
            for q in QT + QM:
                if q in x:
                    m, s = mse(x[q]); row[q] = m; row[q + "_se"] = s
            return row
        zs, zm = (new[(new.pair == k) & (new.arm == arm)].sort_values("r") for arm in ("s", "m"))
        rows_g += [grow(f"coupling only W = {p['W']:g} (existing)", g["c"]), grow(f"W = {p['W']:g} + uniform field {HS:g}", zs), grow(f"W = {p['W']:g} + uniform field {HM[k]:g}", zm),
                   grow(f"W = {p['W']:g} + random field eta = {p['eta']:g} (existing)", g["b"]), grow(f"detuning only eta = {p['eta']:g} (existing)", g["on"])]
    P = pd.DataFrame(rows_p); Dd = pd.DataFrame(rows_d); G = pd.DataFrame(rows_g); LN = pd.DataFrame(rows_l)
    P.to_csv(out / "readings.csv", index=False); Dd.to_csv(out / "paired.csv", index=False); G.to_csv(out / "groups.csv", index=False); LN.to_csv(out / "line.csv", index=False)
    S = sentences(P, Dd); S.to_csv(out / "sentences.csv", index=False)
    # no disorder: the uniform field alone
    cl = clean.copy(); cl["T_without_field"] = [K["clean0"][float(j)] for j in cl.J_u]; cl["gain_over_no_field"] = cl.t_tot_loop_pair - cl.T_without_field
    cl.to_csv(out / "clean_table.csv", index=False)
    # rules of the internal indicators (thresholds tuned without a longitudinal field of this kind)
    both = pd.concat([new.assign(kind="coupling disorder"), clean.assign(kind="no disorder")], ignore_index=True)
    for nm in ("primary", "R0"):
        late = both[both[f"late_{nm}"].astype(bool)]
        nv.append({"pair": "", "arm": "", "what": f"runs in which the rule '{nm}' ends later than the measured pair trusted time (of {len(both)})", "mean": float(len(late)), "se": np.nan})
    NV = pd.DataFrame(nv); NV.to_csv(out / "noverdict.csv", index=False)
    # tolerance scales (no verdict): the position q of T with the tolerances multiplied by s
    if with_csv:
        rows_t = []; rngt = np.random.default_rng(BOOT_SEED + 1)
        for k, p in PAIRS.items():
            Tc = {s: np.array([t_scale(st.paths_new(p["W"], r)["csv"], s)[0] for r in RS]) for s in SCALES}
            Tb = {s: np.array([t_scale(mx.paths(p["W"], p["eta"], r)["csv"], s)[0] for r in RS]) for s in SCALES}
            assert np.allclose(Tc[1.0], K[k]["c"].t_tot_loop_pair) and np.allclose(Tb[1.0], K[k]["b"].t_tot_loop_pair), k
            for arm in ARMS:
                for s in SCALES:
                    tz = [t_scale(paths(p["W"], hz_of(k, arm), r)["csv"], s) for r in RS]; Tz = np.array([a for a, _ in tz])
                    rows_t.append({"pair": k, "arm": arm, "scale": s, "T_coupling_only": float(Tc[s].mean()), "T_uniform": float(Tz.mean()), "T_random": float(Tb[s].mean()),
                                   "never_fail_uniform": int(sum(c for _, c in tz)), **position(Tz, Tc[s], Tb[s], rngt)})
        pd.DataFrame(rows_t).to_csv(out / "tolerance.csv", index=False)
    # expectations of the plan (4.2)
    pos = lambda k, arm, q: P[(P.pair == k) & (P.arm == arm) & (P.quantity == q)].iloc[0]
    qtxt = lambda arm, q: "; ".join(f"{k}: {pos(k, arm, q).q:.2f} [{pos(k, arm, q).q_ci_lo:.2f}, {pos(k, arm, q).q_ci_hi:.2f}]" for k in PAIRS)
    nev = {(k, arm): int(new[(new.pair == k) & (new.arm == arm)].never_scale1.astype(bool).sum()) for k in PAIRS for arm in ARMS}
    c6 = [cl[np.isclose(cl.J_u, Ju) & np.isclose(cl.hz, hz)].iloc[0] for Ju, hz in HZ6_RUNS]
    late = int(both.late_primary.astype(bool).sum()); late0 = int(both.late_R0.astype(bool).sum())
    V = [("HZ1", "question 1, T: the point estimate of q is below 0.5 at both strengths", qtxt("s", "T"), all(pos(k, "s", "T").q < 0.5 for k in PAIRS)),
         ("HZ2", "question 1, M: the point estimate of q is below 0.5 at both strengths", qtxt("s", "M"), all(pos(k, "s", "M").q < 0.5 for k in PAIRS)),
         ("HZ3", "question 2, T: the point estimate of q is above 0.5 at both strengths", qtxt("m", "T"), all(pos(k, "m", "T").q > 0.5 for k in PAIRS)),
         ("HZ4", "question 2, M: the point estimate of q is above 0.5 at both strengths", qtxt("m", "M"), all(pos(k, "m", "M").q > 0.5 for k in PAIRS)),
         ("HZ5", "runs that never fail: none with the small field at either strength, none with the same-rms field at W = 2, at least one at W = 4",
          f"small field {nev[('a', 's')]}, {nev[('b', 's')]}; same rms {nev[('a', 'm')]}, {nev[('b', 'm')]} (W = 2, 4)", nev[("a", "s")] == 0 and nev[("b", "s")] == 0 and nev[("a", "m")] == 0 and nev[("b", "m")] >= 1),
         ("HZ6", f"no disorder, the two references without a resonant flip: pair trusted time at least {HZ6_MIN:g} above the value without the field",
          "; ".join(f"(J_u {float(x.J_u):g}, h_z {float(x.hz):g}): {float(x.t_tot_loop_pair):.2f} against {float(x.T_without_field):.2f}" for x in c6), all(float(x.gain_over_no_field) >= HZ6_MIN for x in c6)),
         ("HZ7", f"the three-indicator rule is late in at most {HZ7_MAX} of the new runs", f"three-indicator rule {late}, rule of Result 5 {late0} (of {len(both)})", late <= HZ7_MAX)]
    V = pd.DataFrame(V, columns=["id", "expectation", "observed", "holds"]); V.to_csv(out / "verdicts.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    cell = lambda k, arm: f"pair {k} (W = {PAIRS[k]['W']:g}, h_z = {hz_of(k, arm):g}): T '{pos(k, arm, 'T').label}', M '{pos(k, arm, 'M').label}' -> **{pos(k, arm, 'T').combined}**"
    lines = [f"# {title}", "", "Reading (4.1), position q between coupling disorder alone (0) and the same couplings with the random field of the same rms (1).", "",
             "Question 1, small uniform field: " + "; ".join(cell(k, "s") for k in PAIRS) + ".", "", "Question 2, uniform field of the same rms: " + "; ".join(cell(k, "m") for k in PAIRS) + ".", "",
             "## Sentences of the plan that apply", "", "```", S.to_string(index=False), "```", "", "## (4.1) position q", "", "```", P.round(4).to_string(index=False), "```", "",
             "## Same-landscape differences (positive: the first group does better)", "", "```", Dd.round(4).to_string(index=False), "```", "", "## Expectations", "", "```", V.to_string(index=False), "```", "",
             "## Group means", "", "```", G.round(3).to_string(index=False), "```", "", "## No disorder: the uniform field alone", "", "```",
             cl[["J_u", "hz", "t_tot_loop_pair", "T_without_field", "gain_over_no_field", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all", "M", "never_scale1", "late_primary", "late_R0"]].round(3).to_string(index=False), "```", "",
             "## Against the line of the plan (3.2; a description)", "", "```", LN.round(3).to_string(index=False), "```", "", "## Without a verdict", "", "```", NV.round(3).to_string(index=False), "```", ""]
    (out / "summary.md").write_text("\n".join(lines)); print("\n".join(lines[:10])); print(V.to_string(index=False))
    return V, P, S


# ---------------------------------------------------------------- parts
def part_selfcheck():
    lat = Lattice(L); mx.part_selfcheck()                                                     # existing coupling-only runs through mixs_test.record
    B = pd.read_csv(ROOT / "data/peps_mixs/analysis/perrun.csv"); worst = 0.0
    for k, r in (("a", 3), ("b", 6)):                                                         # two existing runs with the random field through the per-run code
        p = PAIRS[k]; rec = mx.record_new({"pair": k, "W": p["W"], "eta": p["eta"], "r": r}, lat); x = B[(B.pair == k) & (B.r == r)].iloc[0]
        worst = max(worst, max(abs(rec[q] - float(x[q])) for q in QT + QM + ("t_primary", "t_R0", "A", "S5")))
    print(f"selfcheck: 2 existing runs with the random field through the per-run code, largest difference from the stored table {worst:.2e}"); assert worst < 1e-9
    JP = pd.read_csv(ROOT / "data/peps_jscale/analysis/perrun.csv"); K = known(); worst = 0.0
    for Ju in (1.48, 2.45):                                                                   # existing runs without disorder (h_z = 0) through record_clean
        rec = record_clean(js.paths(Ju, 0.0, 0), Ju, 0.0, lat); x = JP[(JP.bundle == "c0") & np.isclose(JP.J, Ju)].iloc[0]
        worst = max(worst, max(abs(rec[q] - float(x[q])) for q in QT + ("t_primary", "t_R0", "A", "S5")), abs(rec["t_tot_loop_pair"] - K["clean0"][Ju]))
    print(f"selfcheck: 2 existing runs without disorder through record_clean, largest difference from the stored tables {worst:.2e}"); assert worst < 1e-9
    slope, icpt, rsd = line_of_known_groups(); print(f"  line of the plan (3.2): T = {icpt:.2f} {slope:+.1f} x resonant fraction, residual s.d. {rsd:.2f}")
    for k in PAIRS:
        g = K[k]; print(f"  pair {k}: coupling only {g['c'].t_tot_loop_pair.mean():.3f}, random field {g['b'].t_tot_loop_pair.mean():.3f} ({int(g['b'].never_scale1.astype(bool).sum())} never fail), "
                        f"detuning only {g['on'].t_tot_loop_pair.mean():.3f}; M {g['c'].M.mean():+.3f}, {g['b'].M.mean():+.3f}, {g['on'].M.mean():+.3f}; resonant fraction of the arms {resonant_fraction(k, 's'):.3f}, {resonant_fraction(k, 'm'):.3f}")
    files = all_new_files(); print(f"  planned new runs: {len(files)} ({len(new_runs())} with coupling disorder, {len(CLEAN)} without); already present: {sum(f.exists() for f in files)}")
    assert len(files) == 47 and len(set(files)) == 47


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True); K = known(); rows = []
    for k, p in PAIRS.items():
        for key, nm in (("c", f"coupling only W = {p['W']:g}"), ("b", f"W = {p['W']:g} + random field eta = {p['eta']:g}"), ("on", f"detuning only eta = {p['eta']:g}")):
            x = K[k][key]; mT, sT = mse(x.t_tot_loop_pair); mM, sM = mse(x.M)
            rows.append({"pair": k, "what": nm, "n": len(x), "never_fail": int(x.never_scale1.astype(bool).sum()), "T": mT, "T_se": sT, "M": mM, "M_se": sM, "T_all": float(x.t_tot_loop_all.mean())})
        for q, col, lib in (("T", "t_tot_loop_pair", False), ("M", "M", True)):
            d = pair_diff(K[k]["b"][col], K[k]["c"][col], lib); rows.append({"pair": k, "what": f"gain of the random field, {q} (same bond landscape)", "n": 10, "T" if q == "T" else "M": d["mean"], ("T_se" if q == "T" else "M_se"): d["se"]})
    for Ju, T0 in K["clean0"].items():
        rows.append({"pair": "", "what": f"no disorder, uniform coupling {Ju:g}, no field", "n": 1, "never_fail": 0, "T": T0})
    T = pd.DataFrame(rows); T.to_csv(OUT / "seen.csv", index=False); print(T.round(3).to_string(index=False))


def _standin(K, fs, fm, clean_gain, n_late, never_m_b):
    """Stand-in numbers (not results): each arm = coupling only shifted towards the random-field run of the same landscape by a fixed fraction."""
    rows = []
    for k, p in PAIRS.items():
        g = K[k]
        for arm, frac in (("s", fs), ("m", fm)):
            for i, r in enumerate(RS):
                row = {"pair": k, "arm": arm, "hz": hz_of(k, arm), "W": p["W"], "r": r, "late_primary": bool(i < n_late and k == "a" and arm == "s"), "late_R0": bool(r == 2), "order": "시간진화", "A": 0.1, "S5": 2.0,
                       "never_scale1": bool(arm == "m" and k == "b" and i < never_m_b)}
                for q in ("t_tot_loop_pair", "t_tot_loop_all", "M", "M_all", "Tbar"):
                    row[q] = float(g["c"][q].values[i] + frac * (g["b"][q].values[i] - g["c"][q].values[i]))
                for q in ("t_evo_pair", "t_con_loop_pair"):
                    row[q] = float(g["c"][q].values[i] + 1.0)
                row["M_evo"] = row["M"]; row["M_con"] = row["M"]
                rows.append(row)
    new = pd.DataFrame(rows)
    clean = pd.DataFrame([{"J_u": Ju, "hz": hz, "r": 0, "t_tot_loop_pair": K["clean0"][Ju] + clean_gain, "t_evo_pair": 5.0, "t_con_loop_pair": 6.0, "t_tot_loop_all": 1.0, "M": 0.0, "never_scale1": False,
                           "late_primary": False, "late_R0": False} for Ju, hz in CLEAN])
    return new, clean


def part_dry():
    """Two sets of stand-in numbers through the whole evaluation, to check the reading, sentence and verdict lines by value."""
    K = known()
    new, clean = _standin(K, 0.2, 0.8, 2.5, 2, 3); V, P, S = evaluate(K, new, clean, OUT / "dry", "DRY RUN 1 on stand-in numbers (not results)", with_csv=False)
    for k in PAIRS:
        for arm, frac, lab in (("s", 0.2, "less than half"), ("m", 0.8, "more than half")):
            for q in ("T", "M"):
                x = P[(P.pair == k) & (P.arm == arm) & (P.quantity == q)].iloc[0]
                assert abs(x.q - frac) < 1e-9 and abs(x.q_ci_lo - frac) < 1e-9 and abs(x.q_ci_hi - frac) < 1e-9 and x.label == lab and x.combined == lab, (k, arm, q)
    Dd = pd.read_csv(OUT / "dry/paired.csv"); x = Dd[(Dd.pair == "a") & (Dd.arm == "s") & (Dd.quantity == "T") & (Dd.other == "c")].iloc[0]
    assert abs(x["mean"] - 0.2 * (K["a"]["b"].t_tot_loop_pair.mean() - K["a"]["c"].t_tot_loop_pair.mean())) < 1e-9
    x = Dd[(Dd.pair == "b") & (Dd.arm == "m") & (Dd.quantity == "M") & (Dd.other == "b")].iloc[0]
    assert abs(x["mean"] - 0.2 * (K["b"]["c"].M.mean() - K["b"]["b"].M.mean())) < 1e-9                                   # random minus uniform, sign turned: 0.2 of the gain remains
    assert S.reading.iloc[0].startswith("A1") and S.reading.iloc[1].startswith("B1") and S.reading.iloc[2].startswith("the size of the field")
    assert list(V.holds) == [True] * 7, V
    new, clean = _standin(K, 0.8, 0.2, 1.0, 5, 0); V, P, S = evaluate(K, new, clean, OUT / "dry2", "DRY RUN 2 on stand-in numbers (not results)", with_csv=False)
    assert S.reading.iloc[0].startswith("A2") and S.reading.iloc[1].startswith("B2") and S.reading.iloc[2].startswith("none")
    assert list(V.holds) == [False] * 7, V
    cl = pd.read_csv(OUT / "dry/clean_table.csv"); assert np.allclose(cl.gain_over_no_field, 2.5)
    LN = pd.read_csv(OUT / "dry2/line.csv"); slope, icpt, rsd = line_of_known_groups(); x = LN[(LN.pair == "a") & (LN.arm == "s")].iloc[0]          # the second set (the current `new`)
    assert abs(x.T_on_the_line - (icpt + slope * resonant_fraction("a", "s"))) < 1e-9 and abs(x.T_measured - new[(new.pair == "a") & (new.arm == "s")].t_tot_loop_pair.mean()) < 1e-9
    print("dry runs: positions, labels, sentences, the clean table and all seven verdict lines take the values put in (once all true, once all false)")


def part_test():
    K = known(); lat = Lattice(L); runs = new_runs(); assert len(runs) == 40
    new = pd.DataFrame([record_new(run, lat) for run in runs]); new.to_csv(OUT / "perrun.csv", index=False)
    clean = pd.DataFrame([record_clean(paths_clean(Ju, hz), Ju, hz, lat) for Ju, hz in CLEAN]); clean.to_csv(OUT / "clean.csv", index=False)
    evaluate(K, new, clean, OUT, "Uniform longitudinal field on strong coupling disorder: results (scripts/hz_test.py --part test)")


def part_recheck():
    per = pd.read_csv(OUT / "perrun.csv"); cl = pd.read_csv(OUT / "clean.csv"); worst = 0.0
    for x in per.itertuples():
        d = cv.load(paths(x.W, x.hz, int(x.r))["csv"]); tp, _ = cv.first_passage(d["frame"], cv.PAIR, 1.0); ta, _ = cv.first_passage(d["frame"], cv.ALL, 1.0)
        worst = max(worst, abs(tp - x.t_tot_loop_pair), abs(ta - x.t_tot_loop_all))
    for x in cl.itertuples():
        d = cv.load(paths_clean(x.J_u, x.hz)["csv"]); tp, _ = cv.first_passage(d["frame"], cv.PAIR, 1.0); ta, _ = cv.first_passage(d["frame"], cv.ALL, 1.0)
        worst = max(worst, abs(tp - x.t_tot_loop_pair), abs(ta - x.t_tot_loop_all))
    pd.DataFrame([{"n_runs": len(per) + len(cl), "max_abs_difference": worst}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(per) + len(cl)} runs, two trusted times each, largest difference from the tables {worst:.2e}"); assert worst < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "seen", "dry", "test", "recheck"])
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[ap.parse_args().part]()

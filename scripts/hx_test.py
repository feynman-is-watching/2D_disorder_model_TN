#!/usr/bin/env python
"""Other transverse fields: the matched-strength comparison (detuning eta = 2W against coupling disorder) at h_x = 0.25 and 1.0, and the
frustration control at h_x = 1.0, on 4x4 at D = 8 (plan: report/D_hx_plan.md; results: report/D_hx.md).

  python scripts/hx_test.py --part selfcheck   # existing h_x = 0.5 runs through the per-run code of this script; the reading rule on the h_x = 0.5 tables
  python scripts/hx_test.py --part seen        # values known before the runs -> data/peps_hx/analysis/seen.csv
  python scripts/hx_test.py --part dry         # stand-in numbers through the whole evaluation (data/peps_hx/analysis/dry; not results)
  python scripts/hx_test.py --part test        # the new runs -> data/peps_hx/analysis/{perrun,groups,readings,frustration,verdicts,noverdict}.csv, summary.md
  python scripts/hx_test.py --part recheck     # trusted times of the new runs recomputed from the comparison tables -> recheck.csv

The per-run quantities use the functions of the earlier analyses (mechanism_D.analyse_run, analyze_pilot_bond.load_run, mechanism_mix.exact_quantities,
curves_test; imported, not edited). The reading rules (4.1, 4.2) and the expectations HX1-HX8 (4.3) are those of the plan, fixed before the runs;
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
import jscale_test as js  # noqa: E402
import strength_test as st  # noqa: E402
from analyze_pilot_bond import load_run  # noqa: E402
from jscale_test import mse, paired, welch  # noqa: E402
from mechanism_D import analyse_run  # noqa: E402
from mechanism_mix import CRITS, RULE_NAMES, at, exact_quantities, order_label  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D = 4, 8
XS, PS = ROOT / "data/exact_hx", ROOT / "data/peps_hx"
OUT = PS / "analysis"
RS = tuple(range(10)); NEG = (0, 2, 4, 5)                     # NEG: landscapes whose pair bond is negative at W = 2 (report/D_sign.md)
HXS = (0.25, 1.0)
WIN = {0.25: (4.0, 10.0), 0.5: (2.0, 6.0), 1.0: (1.0, 3.0)}   # same-time error window 1 <= h_x t <= 3 (cut at the end of the run): 2 <= t <= 6 at h_x = 0.5
CELLS = (("q", 0.25, 4.0, 2.0), ("a", 1.0, 4.0, 2.0), ("b", 1.0, 8.0, 4.0))      # (cell, h_x, eta, W) of the matched-strength comparisons
QT = ("t_tot_loop_pair", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all"); QM = ("Mw", "M", "M_1_3", "M_all", "Tbar")
HX4_MIN, HX7_MAX = 8, 5


# ---------------------------------------------------------------- runs and files
def new_runs():
    out = []
    for hx in HXS:
        out.append({"hx": hx, "fam": "clean", "W": 0.0, "eta": 0.0, "mode": "signed", "bell": "Phi+", "r": 0})
        out += [{"hx": hx, "fam": "O", "W": 0.0, "eta": 4.0, "mode": "signed", "bell": "Phi+", "r": r} for r in RS]
        out += [{"hx": hx, "fam": "C", "W": 2.0, "eta": 0.0, "mode": "signed", "bell": "Phi+", "r": r} for r in RS]
    out += [{"hx": 1.0, "fam": "O", "W": 0.0, "eta": 8.0, "mode": "signed", "bell": "Phi+", "r": r} for r in RS]
    out += [{"hx": 1.0, "fam": "C", "W": 4.0, "eta": 0.0, "mode": "signed", "bell": "Phi+", "r": r} for r in RS]
    out += [{"hx": 1.0, "fam": "N", "W": 2.0, "eta": 0.0, "mode": "abs", "bell": "Psi+" if r in NEG else "Phi+", "r": r} for r in RS]
    for x in out:
        x["key"] = f"hx{x['hx']:g} {x['fam']} W{x['W']:g} eta{x['eta']:g} {x['bell']} r{x['r']}"
    return out


def run_of(x):
    """A row of perrun.csv -> the run dictionary."""
    return {"hx": float(x.hx), "fam": x.fam, "W": float(x.W), "eta": float(x.eta), "mode": x.mode, "bell": x.bell, "r": int(x.r)}


def tag(run):
    return "" if run["W"] == 0 else (f"_W{run['W']:g}abs" if run["mode"] == "abs" else f"_W{run['W']:g}")


def paths(run):
    name = f"eta{run['eta']:g}_r{run['r']:04d}"; xd = f"L{L}_hx{run['hx']:g}_J1_{run['bell']}{tag(run)}"; pdir = f"{xd}_D{D}_dt0.025_g8"
    p = {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": XS / xd / f"{name}.npz"}
    if run["fam"] == "C":
        p["exact0"] = ROOT / "data/exact_strength" / f"L{L}_hx0_J1_Phi+_W{run['W']:g}" / f"eta0_r{run['r']:04d}.npz"
    elif run["fam"] == "N":
        p["exact0"] = ROOT / "data/exact_sign" / f"L{L}_hx0_J1_{run['bell']}_W{run['W']:g}abs" / f"eta0_r{run['r']:04d}.npz"
    return p


def window_mean(csv, a, b):
    d = cv.load(csv); Lg, u, _fl = cv.logerr(d["e_pair"]); w = cv.window(d["t"], a, b)
    return float(Lg[w].mean()), int(u[w].sum()), int(w.sum())


def curve_metrics(csv, hx):
    rec = cv.run_record(csv)[0]; mw, nu, nw = window_mean(csv, *WIN[hx])
    return {"Mw": mw, "n_undef_window": nu, "n_window": nw, **{k: float(rec[k]) for k in ("M", "M_1_3", "M_all", "Tbar")}, "T_scale1": float(rec["T_scale1"]),
            "T_all_scale1": float(rec["T_all_scale1"]), "never_scale1": bool(rec["never_scale1"])}


def record(p, run, lat):
    """One run -> the quantities of the earlier maps (same functions, same definitions) at the transverse field of the run."""
    E = np.load(p["exact"]); t = np.asarray(E["times"], float)
    if "exact0" in p:                                         # coupling disorder: h_x = 0 with the same couplings
        E0 = np.load(p["exact0"]); assert np.allclose(E["J_bond"], E0["J_bond"]) and not np.any(E["eta_field"]), run
        t0 = np.asarray(E0["times"], float); S0v = np.asarray(E0["S_half"], float); F0 = np.asarray(E0["fef_ab"], float)
    else:                                                     # uniform coupling 1: the h_x = 0 baseline does not depend on the on-site field
        assert np.allclose(np.load(p["peps"])["J_bond"], 1.0) and ("J_bond" not in E.files or np.allclose(E["J_bond"], 1.0)), run      # exact files of stage C carry no couplings
        t0, S0v = js.baseline(1.0); F0 = js.closed_F0(1.0, t)
    o, rows = analyse_run(L, D, run["eta"], run["r"], p["csv"], lat, t0, S0v, peps=p["peps"], exact=p["exact"])
    b = {row["criterion"]: row for row in rows}
    lr, _ = load_run(p["peps"], L, D, run["W"], run["r"])
    rec = {**run, **exact_quantities(E, F0, at(t0, S0v, 5.0))}
    for c in CRITS:
        rec[f"t_{c}"] = float(b[c]["t_good"]); rec[f"cens_{c}"] = bool(b[c]["censored"])
    rec["order"] = order_label(rec["t_evo_pair"], rec["cens_evo_pair"], rec["t_con_loop_pair"], rec["cens_con_loop_pair"])
    for nm, _lab in RULE_NAMES:
        tr = float(lr[f"t_{nm}"]); rec[f"t_{nm}"] = tr
        rec[f"late_{nm}"] = bool(tr > rec["t_tot_loop_pair"] + 1e-9); rec[f"margin_{nm}"] = rec["t_tot_loop_pair"] - tr
    rec.update(ended_by=lr["ended_by"], wall_hours=float(lr["wall_hours"]), n_loop_failed_pair=int(lr["n_loop_failed"]), n_loop_failed_any=int(lr["n_loop_failed_any"]),
               n_bp_unconverged=int(lr["n_bp_unconverged"]), max_bond=int(lr["max_bond"]), fill_max_all_t=float(lr["fill_max_all_t"]))
    return rec


def expected_couplings(run):
    if run["W"] == 0:
        return np.full(24, 1.0)
    J = np.asarray(np.load(st.paths_new(run["W"], run["r"])["peps"])["J_bond"], float)      # the coupling-only run at h_x = 0.5 on the same bond landscape
    return np.abs(J) if run["mode"] == "abs" else J


def record_new(run, lat):
    p = paths(run); Pz = np.load(p["peps"]); meta = json.loads(str(Pz["meta"]))
    assert int(meta["D"]) == D and abs(float(meta["hx"]) - run["hx"]) < 1e-12 and abs(float(meta["eta"]) - run["eta"]) < 1e-12 and meta["bell"] == run["bell"], run
    assert np.allclose(Pz["J_bond"], expected_couplings(run)), run
    if run["eta"] > 0:                                        # the on-site landscape of the detuning-only run at h_x = 0.5
        assert np.allclose(Pz["eta_field"], np.load(ROOT / "data/exact" / f"L{L}_hx0.5_J1_Phi+" / f"eta{run['eta']:g}_r{run['r']:04d}.npz")["eta_field"]), run
    rec = record(p, run, lat); rec.update(curve_metrics(p["csv"], run["hx"]))
    assert abs(rec["T_scale1"] - rec["t_tot_loop_pair"]) < 1e-9 and abs(rec["T_all_scale1"] - rec["t_tot_loop_all"]) < 1e-9, run
    return rec


# ---------------------------------------------------------------- values that exist before the new runs (h_x = 0.5, D = 8)
def known():
    C = pd.read_csv(ROOT / "data/review_20261114/curves_perrun.csv"); sn = pd.read_csv(ROOT / "data/peps_sign/analysis/perrun.csv"); K = {}
    g = lambda cmp_, role: C[(C.comparison == cmp_) & (C.role == role)].sort_values("r").reset_index(drop=True)
    for nm, cmp_, role in ((("O", 4.0), "L4a", "T1"), (("O", 8.0), "L4b", "T1"), (("C", 2.0), "L4a", "Tc"), (("C", 4.0), "L4b", "Tc")):
        x = g(cmp_, role); assert list(x.r) == list(RS)
        K[nm] = pd.DataFrame({"r": x.r, "t_tot_loop_pair": x.T_scale1.astype(float), "t_tot_loop_all": x.T_all_scale1.astype(float), "Mw": x.M.astype(float), "never_scale1": x.never_scale1.astype(bool)})
    n = sn[(sn.fam == "N") & np.isclose(sn.W, 2.0)].sort_values("r").reset_index(drop=True); assert list(n.r) == list(RS)
    K[("N", 2.0)] = pd.DataFrame({"r": n.r, "t_tot_loop_pair": n.t_tot_loop_pair.astype(float), "t_tot_loop_all": n.t_tot_loop_all.astype(float), "Mw": n.M.astype(float), "never_scale1": n.cens_tot_loop_pair.astype(bool)})
    c = C[(C.comparison == "L4a") & (C.role == "clean J_u = 1")].iloc[0]; K["clean"] = {"t_tot_loop_pair": float(c.T_scale1), "Mw": float(c.M)}
    # the same model at other fields is known through the exact rescaling H -> H / J_u of the uniform-coupling runs (report/D_jscale.md): (J_u, h_x = 0.5, eta) = (1, 0.5 / J_u, eta / J_u), time x J_u
    jp = pd.read_csv(ROOT / "data/peps_jscale/analysis/perrun.csv"); rows = []
    for b in ("c0", "a1", "b1"):
        for J, x in jp[jp.bundle == b].groupby("J"):
            rows.append({"bundle": b, "J_u": float(J), "hx_over_J": 0.5 / float(J), "eta_over_J": float(x.eta.iloc[0]) / float(J), "n": len(x), "T_times_J": float(x.t_tot_loop_pair.mean() * float(J)),
                         "window_times_J": 10 * float(J), "never_fail": int(x.cens_tot_loop_pair.astype(bool).sum())})
    K["rescaled"] = pd.DataFrame(rows)
    return K


# ---------------------------------------------------------------- reading rules of the plan
def read_strength(x1, xc, x0, lower_is_better=False):
    """(4.1) x1: detuning, xc: coupling disorder of the same strength (independent landscapes), x0: no disorder at the same field (one run).
    d > 0: detuning does better; gain: how much detuning improves on no disorder."""
    x1, xc = np.asarray(x1, float), np.asarray(xc, float)
    if lower_is_better:
        d, s, df, h = welch(xc, x1); gain = float(x0 - x1.mean())
    else:
        d, s, df, h = welch(x1, xc); gain = float(x1.mean() - x0)
    splits = bool(d > 0 and d >= 2 * s); close = bool(d + h < 0.5 * gain)
    lab = "splits, below half the gain" if (splits and close) else "splits" if splits else "does not split" if close else "undecided"
    return {"d": d, "se": s, "ci_lo": d - h, "ci_hi": d + h, "gain": gain, "half_gain": 0.5 * gain, "splits": splits, "below_half_gain": close, "label": lab}


def read_frustration(xn, xs, x1, lower_is_better=False):
    """(4.2) same-bond-landscape differences, positive when removing the frustration helps; half = half of the gap between detuning and coupling disorder."""
    f = -1.0 if lower_is_better else 1.0; d = f * (np.asarray(xn, float) - np.asarray(xs, float)); m, s, lo, hi = paired(d)
    half = 0.5 * f * float(np.mean(x1) - np.mean(xs))
    if half <= 0:
        lab = "no gap to explain"; shortens = notexp = False
    else:
        shortens = bool(m > 0 and m >= 2 * s); notexp = bool(hi < half)
        lab = ("frustration shortens, below half the gap" if (shortens and notexp) else "frustration shortens" if shortens else "not explained by frustration" if notexp else "undecided")
    return {"mean": m, "se": s, "ci_lo": lo, "ci_hi": hi, "half_gap": half, "shortens": shortens, "below_half_gap": notexp, "label": lab, "d_min": float(d.min()), "d_max": float(d.max())}


def evaluate(K, new, out, title):
    out.mkdir(parents=True, exist_ok=True)
    sel = lambda hx, f, W=0.0, eta=0.0: new[np.isclose(new.hx, hx) & (new.fam == f) & np.isclose(new.W, W) & np.isclose(new.eta, eta)].sort_values("r").reset_index(drop=True)
    clean = {hx: sel(hx, "clean").iloc[0] for hx in HXS}
    rows = []
    for cell, hx, eta, W in CELLS:
        x1, xc = sel(hx, "O", eta=eta), sel(hx, "C", W=W); assert list(x1.r) == list(RS) and list(xc.r) == list(RS)
        rt = read_strength(x1.t_tot_loop_pair, xc.t_tot_loop_pair, float(clean[hx].t_tot_loop_pair)); rm = read_strength(x1.Mw, xc.Mw, float(clean[hx].Mw), lower_is_better=True)
        comb = rt["label"] if rt["label"] == rm["label"] else "T and M differ"
        for q, rr in (("T", rt), ("M", rm)):
            rows.append({"cell": cell, "hx": hx, "eta": eta, "W": W, "quantity": q, **rr, "combined": comb, "never_fail_detuning": int(x1.never_scale1.astype(bool).sum()), "never_fail_coupling": int(xc.never_scale1.astype(bool).sum())})
    # the same rule on the h_x = 0.5 tables (earlier runs)
    for cell, eta, W in (("a", 4.0, 2.0), ("b", 8.0, 4.0)):
        x1, xc = K[("O", eta)], K[("C", W)]; rt = read_strength(x1.t_tot_loop_pair, xc.t_tot_loop_pair, K["clean"]["t_tot_loop_pair"]); rm = read_strength(x1.Mw, xc.Mw, K["clean"]["Mw"], lower_is_better=True)
        comb = rt["label"] if rt["label"] == rm["label"] else "T and M differ"
        for q, rr in (("T", rt), ("M", rm)):
            rows.append({"cell": cell + " (earlier runs)", "hx": 0.5, "eta": eta, "W": W, "quantity": q, **rr, "combined": comb, "never_fail_detuning": int(x1.never_scale1.sum()), "never_fail_coupling": int(xc.never_scale1.sum())})
    R = pd.DataFrame(rows); R.to_csv(out / "readings.csv", index=False)
    xs, xn, x1 = sel(1.0, "C", W=2.0), sel(1.0, "N", W=2.0), sel(1.0, "O", eta=4.0)
    ft = read_frustration(xn.t_tot_loop_pair, xs.t_tot_loop_pair, x1.t_tot_loop_pair); fm = read_frustration(xn.Mw, xs.Mw, x1.Mw, lower_is_better=True)
    fcomb = ft["label"] if ft["label"] == fm["label"] else "T and M differ"
    F = pd.DataFrame([{"hx": 1.0, "W": 2.0, "quantity": "T", **ft, "combined": fcomb}, {"hx": 1.0, "W": 2.0, "quantity": "M", **fm, "combined": fcomb}]); F.to_csv(out / "frustration.csv", index=False)
    # group means, with the h_x = 0.5 values of the earlier runs
    rows = []
    def grow(hx, label, g):
        row = {"hx": hx, "group": label, "n": len(g), "never_fail": int(np.sum(np.asarray(g.t_tot_loop_pair, float) >= 10 - 1e-9))}
        for q in QT + QM:
            if q in g:
                m, s = mse(g[q]); row[q] = m; row[q + "_se"] = s
        return row
    for hx in (0.25, 0.5, 1.0):
        if hx == 0.5:
            rows.append({"hx": 0.5, "group": "no disorder (earlier run)", "n": 1, "never_fail": 0, "t_tot_loop_pair": K["clean"]["t_tot_loop_pair"], "Mw": K["clean"]["Mw"]})
            rows += [grow(0.5, f"detuning eta = {e:g} (earlier runs)", K[("O", e)]) for e in (4.0, 8.0)] + [grow(0.5, f"coupling only W = {W:g} (earlier runs)", K[("C", W)]) for W in (2.0, 4.0)]
            rows.append(grow(0.5, "coupling W = 2, frustration removed (earlier runs)", K[("N", 2.0)]))
            continue
        rows.append({"hx": hx, "group": "no disorder", "n": 1, "never_fail": int(clean[hx].never_scale1), **{q: float(clean[hx][q]) for q in QT + QM}})
        rows.append(grow(hx, "detuning eta = 4", sel(hx, "O", eta=4.0))); rows.append(grow(hx, "coupling only W = 2", sel(hx, "C", W=2.0)))
        if hx == 1.0:
            rows += [grow(hx, "detuning eta = 8", sel(hx, "O", eta=8.0)), grow(hx, "coupling only W = 4", sel(hx, "C", W=4.0)), grow(hx, "coupling W = 2, frustration removed", xn)]
    G = pd.DataFrame(rows); G.to_csv(out / "groups.csv", index=False)
    nv = []
    for cell, hx, eta, W in CELLS:
        x1, xc = sel(hx, "O", eta=eta), sel(hx, "C", W=W)
        for q in ("t_evo_pair", "t_con_loop_pair", "t_tot_loop_all", "Tbar", "M", "M_1_3"):
            d, s, df, h = welch(x1[q], xc[q]); nv.append({"cell": cell, "hx": hx, "what": f"detuning minus coupling disorder: {q}", "value": d, "se": s})
        nv.append({"cell": cell, "hx": hx, "what": "coupling only minus no disorder at the same field: T", "value": float(xc.t_tot_loop_pair.mean() - clean[hx].t_tot_loop_pair), "se": mse(xc.t_tot_loop_pair)[1]})
        nv.append({"cell": cell, "hx": hx, "what": "detuning minus no disorder at the same field: T", "value": float(x1.t_tot_loop_pair.mean() - clean[hx].t_tot_loop_pair), "se": mse(x1.t_tot_loop_pair)[1]})
    for q in ("t_evo_pair", "t_con_loop_pair", "t_tot_loop_all", "Tbar", "M"):
        f = -1.0 if q == "M" else 1.0; m, s, lo, hi = paired(f * (xn[q].values - xs[q].values)); nv.append({"cell": "frustration", "hx": 1.0, "what": f"frustration removed minus coupling disorder (same bond landscape; positive: removing helps): {q}", "value": m, "se": s})
    for hx in HXS:
        for fam_, lab in (("C", "coupling only"), ("O", "detuning"), ("N", "frustration removed")):
            g = new[np.isclose(new.hx, hx) & (new.fam == fam_)]
            if len(g):
                nv.append({"cell": "exact", "hx": hx, "what": f"distance of the exact pair fidelity from its h_x = 0 counterpart (A), {lab}", "value": float(g.A.mean()), "se": mse(g.A)[1]})
    NV = pd.DataFrame(nv); NV.to_csv(out / "noverdict.csv", index=False)
    rd = lambda cell, q: R[(R.cell == cell) & (R.quantity == q)].iloc[0]
    late = int(new.late_primary.astype(bool).sum()); late0 = int(new.late_R0.astype(bool).sum()); nevc = int(new[(new.fam == "C") & np.isclose(new.hx, 1.0)].never_scale1.astype(bool).sum())
    nev_q = int(sel(0.25, "O", eta=4.0).never_scale1.astype(bool).sum()); tc = {hx: float(clean[hx].t_tot_loop_pair) for hx in HXS}; t05 = K["clean"]["t_tot_loop_pair"]
    V = [("HX1", "h_x = 1, eta = 8 against W = 4: the T reading is 'splits'", f"{rd('b', 'T').label} ({rd('b', 'T').d:+.2f} ± {rd('b', 'T').se:.2f}; half the gain {rd('b', 'T').half_gain:.2f})", rd("b", "T").label == "splits"),
         ("HX2", "h_x = 1, eta = 4 against W = 2: the gap T_on - T_c is positive (point estimate)", f"{rd('a', 'T').d:+.2f} ± {rd('a', 'T').se:.2f} ({rd('a', 'T').label})", rd("a", "T").d > 0),
         ("HX3", "h_x = 0.25, eta = 4 against W = 2: the T reading is 'splits'", f"{rd('q', 'T').label} ({rd('q', 'T').d:+.2f} ± {rd('q', 'T').se:.2f}; half the gain {rd('q', 'T').half_gain:.2f})", rd("q", "T").label == "splits"),
         ("HX4", f"h_x = 0.25: at least {HX4_MIN} of the 10 detuning runs (eta = 4) never fail", f"{nev_q} of 10", nev_q >= HX4_MIN),
         ("HX5", "the trusted time without disorder falls with the field: T(0.25) > T(0.5) > T(1)", f"{tc[0.25]:.2f}, {t05:.2f}, {tc[1.0]:.2f}", tc[0.25] > t05 > tc[1.0]),
         ("HX6", "frustration control at h_x = 1 (W = 2): the T reading is 'not explained by frustration'", f"{ft['label']} ({ft['mean']:+.2f} ± {ft['se']:.2f}; half the gap {ft['half_gap']:.2f})", ft["label"] == "not explained by frustration"),
         ("HX7", f"the three-indicator rule is late in at most {HX7_MAX} of the new runs", f"three-indicator rule {late}, rule of Result 5 {late0} (of {len(new)})", late <= HX7_MAX),
         ("HX8", "h_x = 1: no coupling-only run passes up to t = 10", f"{nevc}", nevc == 0)]
    V = pd.DataFrame(V, columns=["id", "expectation", "observed", "holds"]); V.to_csv(out / "verdicts.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    lines = [f"# {title}", "", "Reading (4.1), matched strength: " + "; ".join(f"h_x = {hx:g}, eta = {eta:g} against W = {W:g}: T '{rd(c, 'T').label}', M '{rd(c, 'M').label}' -> **{rd(c, 'T').combined}**" for c, hx, eta, W in CELLS) + ".",
             f"Reading (4.2), frustration at h_x = 1 (W = 2): T '{ft['label']}', M '{fm['label']}' -> **{fcomb}**.", "",
             "## (4.1) detuning against coupling disorder of the same strength (d > 0: detuning does better)", "", "```", R.round(4).to_string(index=False), "```", "",
             "## (4.2) frustration control", "", "```", F.round(4).to_string(index=False), "```", "", "## Expectations", "", "```", V.to_string(index=False), "```", "",
             "## Group means", "", "```", G.round(3).to_string(index=False), "```", "", "## Without a verdict", "", "```", NV.round(3).to_string(index=False), "```", ""]
    (out / "summary.md").write_text("\n".join(lines)); print("\n".join(lines[:5])); print(V.to_string(index=False))
    return V


# ---------------------------------------------------------------- parts
def part_selfcheck():
    K = known(); lat = Lattice(L); sp = pd.read_csv(ROOT / "data/peps_strength/analysis/perrun.csv"); jp = pd.read_csv(ROOT / "data/peps_jscale/analysis/perrun.csv"); worst = 0.0
    for W, r in ((2.0, 1), (4.0, 6)):                          # existing coupling-only runs (h_x = 0.5) through record() of this script
        p0 = st.paths_new(W, r); run = {"hx": 0.5, "fam": "C", "W": W, "eta": 0.0, "mode": "signed", "bell": "Phi+", "r": r}
        rec = record({"csv": p0["csv"], "peps": p0["peps"], "exact": p0["exact"], "exact0": p0["exact0"]}, run, lat); x = sp[np.isclose(sp.W, W) & (sp.r == r)].iloc[0]
        worst = max(worst, max(abs(rec[q] - float(x[q])) for q in QT + ("t_primary", "t_R0", "A", "S5")))
    for r in (5, 8):                                           # existing detuning-only runs (eta = 8, J = 1, h_x = 0.5; bundle b0 of the size control)
        p0 = js.paths(1.0, 8.0, r); run = {"hx": 0.5, "fam": "O", "W": 0.0, "eta": 8.0, "mode": "signed", "bell": "Phi+", "r": r}
        rec = record({"csv": p0["csv"], "peps": p0["peps"], "exact": p0["exact"]}, run, lat); x = jp[(jp.bundle == "b0") & (jp.r == r)].iloc[0]
        worst = max(worst, max(abs(rec[q] - float(x[q])) for q in QT + ("t_primary", "t_R0", "A", "S5")))
    print(f"selfcheck: 4 existing runs (h_x = 0.5) through the per-run code, largest difference from the stored tables {worst:.2e}"); assert worst < 1e-9
    mw, nu, nw = window_mean(st.paths_new(2.0, 1)["csv"], *WIN[0.5]); x = cv.run_record(st.paths_new(2.0, 1)["csv"])[0]
    assert abs(mw - x["M"]) < 1e-12 and nw == 81; print("  the window mean of this script at h_x = 0.5 equals M of the earlier analysis (81 output times)")
    for cell, eta, W in (("a", 4.0, 2.0), ("b", 8.0, 4.0)):
        rt = read_strength(K[("O", eta)].t_tot_loop_pair, K[("C", W)].t_tot_loop_pair, K["clean"]["t_tot_loop_pair"]); rm = read_strength(K[("O", eta)].Mw, K[("C", W)].Mw, K["clean"]["Mw"], lower_is_better=True)
        print(f"  h_x = 0.5, pair {cell}: T {rt['d']:+.3f} ± {rt['se']:.3f} (half the gain {rt['half_gain']:.3f}) -> {rt['label']}; M {rm['d']:+.3f} ± {rm['se']:.3f} (half the gain {rm['half_gain']:.3f}) -> {rm['label']}")
    fr = read_frustration(K[("N", 2.0)].t_tot_loop_pair, K[("C", 2.0)].t_tot_loop_pair, K[("O", 4.0)].t_tot_loop_pair)
    print(f"  h_x = 0.5, frustration (W = 2): {fr['mean']:+.3f} ± {fr['se']:.3f} (half the gap {fr['half_gap']:.3f}) -> {fr['label']}")
    print(K["rescaled"].round(3).to_string(index=False)); print(f"  planned new runs: {len(new_runs())}")


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True); K = known(); rows = [{"what": "no disorder", "hx": 0.5, "n": 1, "T": K["clean"]["t_tot_loop_pair"], "T_se": np.nan, "Mw": K["clean"]["Mw"], "never_fail": 0}]
    for key, nm in ((("O", 4.0), "detuning eta = 4"), (("O", 8.0), "detuning eta = 8"), (("C", 2.0), "coupling only W = 2"), (("C", 4.0), "coupling only W = 4"), (("N", 2.0), "coupling W = 2, frustration removed")):
        g = K[key]; m, s = mse(g.t_tot_loop_pair); rows.append({"what": nm, "hx": 0.5, "n": len(g), "T": m, "T_se": s, "Mw": float(g.Mw.mean()), "never_fail": int(g.never_scale1.sum())})
    T = pd.DataFrame(rows); T.to_csv(OUT / "seen.csv", index=False); K["rescaled"].to_csv(OUT / "seen_rescaled.csv", index=False)
    print(T.round(3).to_string(index=False)); print(K["rescaled"].round(3).to_string(index=False))


def part_dry():
    """Stand-in numbers (not results): the h_x = 0.5 runs shifted by fixed amounts take the place of the new runs, to check the reading and verdict lines by value."""
    K = known(); rows = []
    def fake(run, src, dT, dM):
        i = run["r"] % 10; row = {**run, "late_primary": False, "late_R0": False, "never_scale1": False, "A": 0.1}
        for q in QT + ("Tbar",):
            row[q] = float(src.t_tot_loop_pair.values[i] + dT)
        for q in ("Mw", "M", "M_1_3", "M_all"):
            row[q] = float(src.Mw.values[i] + dM)
        return row
    one = pd.DataFrame({"t_tot_loop_pair": [K["clean"]["t_tot_loop_pair"]] * 10, "Mw": [K["clean"]["Mw"]] * 10})
    for run in new_runs():
        if run["fam"] == "clean":
            rows.append(fake(run, one, -1.0 if run["hx"] == 1.0 else +3.0, 0.3 if run["hx"] == 1.0 else -0.3))
        elif run["fam"] == "O":
            rows.append(fake(run, K[("O", run["eta"])], -2.0 if run["hx"] == 1.0 else +1.0, 0.2))
        elif run["fam"] == "C":
            rows.append(fake(run, K[("C", run["W"])], -1.5 if run["hx"] == 1.0 else +1.0, 0.25))
        else:
            rows.append(fake(run, K[("C", 2.0)], -1.5 + 0.2, 0.25 - 0.02))
    new = pd.DataFrame(rows); evaluate(K, new, OUT / "dry", "DRY RUN on stand-in numbers (not results)")
    R = pd.read_csv(OUT / "dry/readings.csv"); F = pd.read_csv(OUT / "dry/frustration.csv")
    base = {("a", "T"): K[("O", 4.0)].t_tot_loop_pair.mean() - K[("C", 2.0)].t_tot_loop_pair.mean(), ("b", "T"): K[("O", 8.0)].t_tot_loop_pair.mean() - K[("C", 4.0)].t_tot_loop_pair.mean()}
    assert abs(float(R[(R.cell == "a") & (R.quantity == "T")].d.iloc[0]) - (base[("a", "T")] - 0.5)) < 1e-9 and abs(float(R[(R.cell == "b") & (R.quantity == "T")].d.iloc[0]) - (base[("b", "T")] - 0.5)) < 1e-9
    assert abs(float(R[(R.cell == "q") & (R.quantity == "T")].d.iloc[0]) - base[("a", "T")]) < 1e-9
    assert abs(float(F[F.quantity == "T"]["mean"].iloc[0]) - 0.2) < 1e-9 and abs(float(F[F.quantity == "M"]["mean"].iloc[0]) - 0.02) < 1e-9
    print("dry run: the values on the reading lines equal the stand-in shifts")


def part_test():
    K = known(); lat = Lattice(L); runs = new_runs(); assert len(runs) == 72
    new = pd.DataFrame([record_new(run, lat) for run in runs]); new.to_csv(OUT / "perrun.csv", index=False)
    evaluate(K, new, OUT, "Other transverse fields: results (scripts/hx_test.py --part test)")


def part_recheck():
    per = pd.read_csv(OUT / "perrun.csv"); worst = 0.0
    for x in per.itertuples():
        d = cv.load(paths(run_of(x))["csv"]); tp, _ = cv.first_passage(d["frame"], cv.PAIR, 1.0); ta, _ = cv.first_passage(d["frame"], cv.ALL, 1.0)
        worst = max(worst, abs(tp - x.t_tot_loop_pair), abs(ta - x.t_tot_loop_all))
    pd.DataFrame([{"n_runs": len(per), "max_abs_difference": worst}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(per)} runs, two trusted times each, largest difference from perrun.csv {worst:.2e}"); assert worst < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "seen", "dry", "test", "recheck"])
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[ap.parse_args().part]()

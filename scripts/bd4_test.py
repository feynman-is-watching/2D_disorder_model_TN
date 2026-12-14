#!/usr/bin/env python
"""Bond dimension 4: the matched-strength comparison (detuning eta = 2W against coupling disorder W = 2, 4) and the control with
uniformly enlarged couplings, on 4x4 at D = 4 (plan: report/D_bd4_plan.md; results: report/D_bd4.md).

  python scripts/bd4_test.py --part selfcheck   # existing D = 4 runs recomputed; the reading rule applied to the D = 8 tables
  python scripts/bd4_test.py --part seen        # values known before the runs -> data/peps_bd4/analysis/seen.csv
  python scripts/bd4_test.py --part dry         # stand-in numbers through the whole evaluation (data/peps_bd4/analysis/dry; not results)
  python scripts/bd4_test.py --part test        # the new runs -> data/peps_bd4/analysis/{perrun,groups,readings,size,verdicts,noverdict,regression}.csv, summary.md
  python scripts/bd4_test.py --part recheck     # trusted times of the new runs recomputed from the comparison tables -> recheck.csv

Per-run quantities come from the functions of the earlier analyses (scripts/strength_test.py, scripts/jscale_test.py, scripts/curves_test.py;
imported, not edited) with their bond dimension set to 4, as scripts/mechanism_mix_D4.py did for the D = 4 map. The reading rules (4.1, 4.2)
and the expectations X1-X8 (4.3) are those of the plan, fixed before the runs; this script is frozen together with the plan."""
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
from jscale_test import g_boot, mse, paired, reading, welch  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D = 4, 4
st.D = D; js.D = D                                   # record() of both modules reads this module global (bond dimension of the runs analysed here)
PS = ROOT / "data/peps_bd4"; OUT = PS / "analysis"
XC, XJ, XO = ROOT / "data/exact_strength", ROOT / "data/exact_jscale", ROOT / "data/exact"
RS = tuple(range(10))
PAIRS = {"a": {"eta": 4.0, "W": 2.0, "Ju": 1.48}, "b": {"eta": 8.0, "W": 4.0, "Ju": 2.45}}       # matched strength eta = 2W; Ju = rms coupling at W (size control)
QT = ("t_tot_loop_pair", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all")
QM = ("M_1_3", "M", "M_all", "Tbar")                 # M_1_3: mean log10(pair error / tolerance) over 1 <= t <= 3, the same-time summary used at D = 4 (plan 4.1)
MKEY = "M_1_3"
BOOT_SEED = 2026111501
X4_MAX, X8_MAX = 1.9, 3                              # expectations X4 (mean coupling-only trusted time) and X8 (late runs of the three-indicator rule)
FAM_LABEL = {"C": "coupling only", "O": "detuning only, J = 1", "U": "detuning only, uniform J_u", "clean": "no disorder"}


# ---------------------------------------------------------------- files
def paths_c(W, r):
    name = f"eta0_r{r:04d}"; pdir = f"L{L}_hx0.5_J1_Phi+_W{W:g}_D{D}_dt0.025_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": XC / f"L{L}_hx0.5_J1_Phi+_W{W:g}" / f"{name}.npz",
            "exact0": XC / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"{name}.npz"}


def paths_u(J, eta, r):
    name = f"eta{eta:g}_r{r:04d}"; pdir = f"L{L}_hx0.5_J{J:g}_Phi+_D{D}_dt0.025_g8"; xroot = XO if J == 1.0 else XJ
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": xroot / f"L{L}_hx0.5_J{J:g}_Phi+" / f"{name}.npz"}


def csv_old_onsite(eta, r):
    """Comparison tables of the existing detuning-only runs at D = 4, J = 1: r <= 4 in data/peps (first benchmark), r >= 5 in data/peps_mix."""
    root = ROOT / ("data/peps_mix" if r >= 5 else "data/peps")
    return root / "compare" / f"L{L}_hx0.5_J1_Phi+_D{D}_dt0.025_g8_eta{eta:g}_r{r:04d}.csv"


def new_runs():
    out = []
    for k, p in PAIRS.items():
        out += [{"fam": "C", "pair": k, "J": 1.0, "W": p["W"], "eta": 0.0, "r": r} for r in RS]
        out += [{"fam": "U", "pair": k, "J": p["Ju"], "W": 0.0, "eta": p["eta"], "r": r} for r in RS]
        out.append({"fam": "clean", "pair": k, "J": p["Ju"], "W": 0.0, "eta": 0.0, "r": 0})
    out += [{"fam": "O", "pair": "b", "J": 1.0, "W": 0.0, "eta": 8.0, "r": r} for r in RS]
    return out


def curve_metrics(csv):
    rec = cv.run_record(csv)[0]
    return {k: float(rec[k]) for k in QM} | {"T_scale1": float(rec["T_scale1"]), "T_all_scale1": float(rec["T_all_scale1"]), "never_scale1": bool(rec["never_scale1"]),
                                             "n_undef_pair": int(rec["n_undef_pair"])}


def record_new(run, lat):
    """One new run -> the quantities of the earlier analyses (bond dimension 4) plus the curve summaries; bond dimension and couplings are checked."""
    p = paths_c(run["W"], run["r"]) if run["fam"] == "C" else paths_u(run["J"], run["eta"], run["r"])
    Pz = np.load(p["peps"]); meta = json.loads(str(Pz["meta"]))
    assert int(meta["D"]) == D and abs(float(meta["eta"]) - run["eta"]) < 1e-12 and abs(float(meta["dt"]) - 0.025) < 1e-12, run
    if run["fam"] == "C":
        Jx = np.asarray(np.load(ROOT / f"data/peps_strength/L{L}_hx0.5_J1_Phi+_W{run['W']:g}_D8_dt0.025_g8/eta0_r{run['r']:04d}.npz")["J_bond"], float)
        assert np.allclose(Pz["J_bond"], Jx), run                                    # the couplings of the D = 8 run on the same bond landscape
        rec = st.record(p, run["W"], run["r"], lat)
    else:
        assert np.allclose(Pz["J_bond"], run["J"]), run
        rec = js.record(p, run["J"], run["eta"], run["r"], lat)
    rec.update(fam=run["fam"], pair=run["pair"], J=run["J"], W=run["W"], eta=run["eta"], r=run["r"], **curve_metrics(p["csv"]))
    assert abs(rec["T_scale1"] - rec["t_tot_loop_pair"]) < 1e-9 and abs(rec["T_all_scale1"] - rec["t_tot_loop_all"]) < 1e-9, run      # two implementations agree
    return rec


# ---------------------------------------------------------------- values that exist before the new runs
def known():
    K = {}
    a = pd.read_csv(ROOT / "data/peps_mix/mechanism/D4_allruns.csv")
    g = a[np.isclose(a.W, 0.0) & np.isclose(a.eta, 4.0)].sort_values("r").reset_index(drop=True); assert list(g.r) == list(RS)
    cm = pd.DataFrame([curve_metrics(csv_old_onsite(4.0, r)) for r in RS])
    O4 = pd.concat([g[["r", *QT, "cens_tot_loop_pair", "late_primary", "late_R0"]], cm], axis=1)
    assert np.allclose(O4.T_scale1, O4.t_tot_loop_pair) and np.allclose(O4.T_all_scale1, O4.t_tot_loop_all)
    K["O4"] = O4                                                                        # detuning eta = 4, J = 1, D = 4, ten landscapes
    br = pd.read_csv(ROOT / "data/peps/mechanism/break_L4.csv"); rows = []
    for r in range(5):                                                                  # detuning eta = 8, J = 1, D = 4: five landscapes of the first benchmark
        row = {"r": r, **curve_metrics(csv_old_onsite(8.0, r))}
        for q in QT:
            s = br[(br.D == D) & np.isclose(br.eta, 8.0) & (br.r == r) & (br.criterion == q[2:])]; assert len(s) == 1, (r, q)
            row[q] = float(s.t_good.iloc[0])
        assert abs(row["T_scale1"] - row["t_tot_loop_pair"]) < 1e-9
        rows.append(row)
    K["O8old"] = pd.DataFrame(rows)
    K["clean1"] = curve_metrics(csv_old_onsite(0.0, 0)) | {"t_tot_loop_pair": curve_metrics(csv_old_onsite(0.0, 0))["T_scale1"]}
    cw = a[np.isclose(a.eta, 0.0) & (a.W > 0)]; K["Cweak"] = cw.groupby("W").t_tot_loop_pair.agg(["mean", "sem", "size"]).reset_index()      # coupling only W <= 1 at D = 4
    # bond dimension 8 (context, and the comparison of the two bond dimensions): group tables of the earlier analyses
    jg = pd.read_csv(ROOT / "data/peps_jscale/analysis/groups.csv").set_index("bundle"); C = pd.read_csv(ROOT / "data/review_20261114/curves_perrun.csv"); d8 = {}
    for k, cmp_, b1, bc, bu in (("a", "L4a", "J = 1 (eta = 4)", "coupling only W = 2", "a1"), ("b", "L4b", "J = 1 (eta = 8)", "coupling only W = 4", "b1")):
        m = lambda role, col: C[(C.comparison == cmp_) & (C.role == role)][col]
        d8[k] = {"T_1": float(jg.loc[b1, "t_tot_loop_pair"]), "T_1_se": float(jg.loc[b1, "t_tot_loop_pair_se"]), "T_c": float(jg.loc[bc, "t_tot_loop_pair"]), "T_c_se": float(jg.loc[bc, "t_tot_loop_pair_se"]),
                 "T_u": float(jg.loc[bu, "t_tot_loop_pair"]), "T_u_se": float(jg.loc[bu, "t_tot_loop_pair_se"]), "never_1": int(jg.loc[b1, "never_fail"]),
                 "x1": m("T1", "T_scale1").values.astype(float), "xc": m("Tc", "T_scale1").values.astype(float), "xu": m("Tu", "T_scale1").values.astype(float),
                 "m1": m("T1", MKEY).values.astype(float), "mc": m("Tc", MKEY).values.astype(float), "mu": m("Tu", MKEY).values.astype(float)}
        assert abs(d8[k]["x1"].mean() - d8[k]["T_1"]) < 1e-9 and abs(d8[k]["xc"].mean() - d8[k]["T_c"]) < 1e-9 and abs(d8[k]["xu"].mean() - d8[k]["T_u"]) < 1e-9
    c8 = C[(C.comparison == "L4a") & (C.role == "clean J_u = 1")].iloc[0]; d8["clean1"] = {"t_tot_loop_pair": float(c8.T_scale1), MKEY: float(c8[MKEY])}
    K["D8"] = d8
    return K


# ---------------------------------------------------------------- reading rules of the plan
def read_strength(x1, xc, x0, lower_is_better=False):
    """(4.1) x1: detuning, xc: coupling disorder of the same strength (independent landscapes), x0: no disorder (one run).
    d > 0 means that detuning does better than coupling disorder; gain = how much detuning improves on no disorder."""
    x1, xc = np.asarray(x1, float), np.asarray(xc, float)
    if lower_is_better:
        d, s, df, h = welch(xc, x1); gain = float(x0 - x1.mean())
    else:
        d, s, df, h = welch(x1, xc); gain = float(x1.mean() - x0)
    splits = bool(d > 0 and d >= 2 * s); close = bool(d + h < 0.5 * gain)
    lab = "splits, below half the gain" if (splits and close) else "splits" if splits else "does not split" if close else "undecided"
    return {"d": d, "se": s, "ci_lo": d - h, "ci_hi": d + h, "gain": gain, "half_gain": 0.5 * gain, "splits": splits, "below_half_gain": close, "label": lab}


def combine(lt, lm):
    return lt if lt == lm else "T and M differ"


def read_size(xu, x1, xc, lower_is_better=False):
    """(4.2) the 2 x 2 rule of the size control: (ga) enlarging the couplings makes detuning worse (same on-site landscape), (na) detuning with
    enlarged couplings still does better than coupling disorder. For M the sign is turned so that larger is better."""
    f = -1.0 if lower_is_better else 1.0; xu, x1, xc = (f * np.asarray(v, float) for v in (xu, x1, xc))
    pm, ps, lo, hi = paired(xu - x1); ud, us, df, uh = welch(xu, xc); gap = float(x1.mean() - xc.mean())
    ga, gb, resolved, lab = reading(pm, ps, ud, us, uh, gap)
    return {"paired_u_minus_1": pm, "paired_se": ps, "paired_ci_lo": lo, "paired_ci_hi": hi, "u_minus_c": ud, "u_minus_c_se": us, "u_minus_c_half": uh, "gap_1_minus_c": gap,
            "ga": ga, "gb": gb, "resolved": resolved, "label": lab}


def evaluate(K, new, out, title):
    """K: known tables; new: per-run table of the new runs. Writes the tables and the summary; returns the verdict table."""
    out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(BOOT_SEED)
    sel = lambda f, k: new[(new.fam == f) & (new.pair == k)].sort_values("r")
    O8 = new[new.fam == "O"].sort_values("r"); assert list(O8.r) == list(RS)
    x0T, x0M = float(K["clean1"]["t_tot_loop_pair"]), float(K["clean1"][MKEY])
    det = {"a": K["O4"], "b": O8}                                                      # detuning of the same strength at coupling 1
    rows_r, rows_s, rows_g = [], [], []
    for k, p in PAIRS.items():
        x1, xc, xu = det[k], sel("C", k), sel("U", k); assert list(xc.r) == list(RS) and list(xu.r) == list(RS) and list(x1.r) == list(RS)
        rt = read_strength(x1.t_tot_loop_pair, xc.t_tot_loop_pair, x0T); rm = read_strength(x1[MKEY], xc[MKEY], x0M, lower_is_better=True)
        for q, rr in (("T", rt), ("M", rm)):
            rows_r.append({"pair": k, "eta": p["eta"], "W": p["W"], "quantity": q, **rr, "combined": combine(rt["label"], rm["label"])})
        st_ = read_size(xu.t_tot_loop_pair, x1.t_tot_loop_pair, xc.t_tot_loop_pair); sm_ = read_size(xu[MKEY], x1[MKEY], xc[MKEY], lower_is_better=True)
        g0, glo, ghi, nbad = g_boot(xu.t_tot_loop_pair.values, x1.t_tot_loop_pair.values, xc.t_tot_loop_pair.values, rng)
        for q, rr in (("T", st_), ("M", sm_)):
            rows_s.append({"pair": k, "eta": p["eta"], "W": p["W"], "Ju": p["Ju"], "quantity": q, **rr, "g": g0 if q == "T" else np.nan, "g_ci_lo": glo if q == "T" else np.nan,
                           "g_ci_hi": ghi if q == "T" else np.nan, "g_boot_nonpositive_denominator": nbad if q == "T" else np.nan})
    R = pd.DataFrame(rows_r); S = pd.DataFrame(rows_s); R.to_csv(out / "readings.csv", index=False); S.to_csv(out / "size.csv", index=False)
    # group means
    def grow(label, k, g, n_known=None):
        row = {"group": label, "pair": k, "n": len(g), "never_fail": int(np.sum(np.asarray(g.t_tot_loop_pair, float) >= 10 - 1e-9))}
        for q in QT + QM:
            if q in g:
                m, s = mse(g[q]); row[q] = m; row[q + "_se"] = s
        return row
    for k, p in PAIRS.items():
        rows_g += [grow(f"detuning eta = {p['eta']:g}, J = 1" + (" (existing)" if k == "a" else ""), k, det[k]), grow(f"coupling only W = {p['W']:g}", k, sel("C", k)),
                   grow(f"detuning eta = {p['eta']:g}, uniform J_u = {p['Ju']:g}", k, sel("U", k)), grow(f"no disorder, J_u = {p['Ju']:g}", k, sel("clean", k))]
    rows_g.append({"group": "no disorder, J = 1 (existing)", "pair": "", "n": 1, "never_fail": 0, "t_tot_loop_pair": x0T, MKEY: x0M, "M": float(K["clean1"]["M"]),
                   "t_tot_loop_all": float(K["clean1"]["T_all_scale1"])})
    G = pd.DataFrame(rows_g); G.to_csv(out / "groups.csv", index=False)
    # regression: the five landscapes of detuning eta = 8 that existed before
    old = K["O8old"].set_index("r"); reg = []
    for r in range(5):
        x = O8[O8.r == r].iloc[0]
        reg.append({"r": r, **{f"{q}_old": float(old.loc[r, q]) for q in QT}, **{f"{q}_new": float(x[q]) for q in QT}, f"{MKEY}_old": float(old.loc[r, MKEY]), f"{MKEY}_new": float(x[MKEY])})
    REG = pd.DataFrame(reg); REG["max_abs_diff_T"] = np.abs(REG.t_tot_loop_pair_new - REG.t_tot_loop_pair_old); REG.to_csv(out / "regression.csv", index=False)
    # the two bond dimensions side by side, and other values without a verdict
    nv = []
    for k, p in PAIRS.items():
        d8 = K["D8"][k]; r4 = R[(R.pair == k) & (R.quantity == "T")].iloc[0]; d, s, df, h = welch(d8["x1"], d8["xc"])
        r8 = read_strength(d8["x1"], d8["xc"], K["D8"]["clean1"]["t_tot_loop_pair"])
        nv.append({"pair": k, "what": "gap T_1 - T_c at D = 8 (earlier runs)", "value": d, "se": s, "label": r8["label"]})
        nv.append({"pair": k, "what": "gap T_1 - T_c at D = 4", "value": float(r4.d), "se": float(r4.se), "label": r4.label})
        nv.append({"pair": k, "what": "gap at D = 8 minus gap at D = 4", "value": d - float(r4.d), "se": float(np.hypot(s, r4.se)), "label": ""})
        xc = sel("C", k); c8 = d8["xc"]
        pm, ps, lo, hi = paired(c8 - xc.t_tot_loop_pair.values); nv.append({"pair": k, "what": "coupling only: T at D = 8 minus T at D = 4 (same bond landscape)", "value": pm, "se": ps, "label": ""})
        x1 = det[k]; pm, ps, lo, hi = paired(d8["x1"] - x1.t_tot_loop_pair.values); nv.append({"pair": k, "what": "detuning: T at D = 8 minus T at D = 4 (same on-site landscape)", "value": pm, "se": ps, "label": ""})
        for q in ("t_evo_pair", "t_con_loop_pair", "t_tot_loop_all", "Tbar", "M"):
            if q in x1 and q in xc:
                d_, s_, df_, h_ = welch(x1[q], xc[q]); nv.append({"pair": k, "what": f"detuning minus coupling disorder: {q}", "value": d_, "se": s_, "label": ""})
        cl = sel("clean", k).iloc[0]
        nv.append({"pair": k, "what": f"coupling only minus no disorder at J_u = {p['Ju']:g} (single run): T", "value": float(xc.t_tot_loop_pair.mean() - cl.t_tot_loop_pair), "se": mse(xc.t_tot_loop_pair)[1], "label": ""})
        nv.append({"pair": k, "what": "coupling only minus no disorder at J = 1 (single run): T", "value": float(xc.t_tot_loop_pair.mean() - x0T), "se": mse(xc.t_tot_loop_pair)[1], "label": ""})
    NV = pd.DataFrame(nv); NV.to_csv(out / "noverdict.csv", index=False)
    # expectations (plan 4.3)
    rd = lambda k, q: R[(R.pair == k) & (R.quantity == q)].iloc[0]; sz = lambda k, q: S[(S.pair == k) & (S.quantity == q)].iloc[0]
    tc = {k: float(sel("C", k).t_tot_loop_pair.mean()) for k in PAIRS}; nev = {k: int(sel("C", k).never_scale1.astype(bool).sum()) for k in PAIRS}
    gapd = {k: float(NV[(NV.pair == k) & (NV.what == "gap at D = 8 minus gap at D = 4")].value.iloc[0]) for k in PAIRS}
    late = int(new.late_primary.astype(bool).sum()); late0 = int(new.late_R0.astype(bool).sum())
    V = [("X1", "T, eta = 4 against W = 2: the reading is 'splits'", f"{rd('a', 'T').label} ({rd('a', 'T').d:+.2f} ± {rd('a', 'T').se:.2f}; half the gain {rd('a', 'T').half_gain:.2f})", rd("a", "T").label == "splits"),
         ("X2", "T, eta = 8 against W = 4: the reading is 'splits'", f"{rd('b', 'T').label} ({rd('b', 'T').d:+.2f} ± {rd('b', 'T').se:.2f}; half the gain {rd('b', 'T').half_gain:.2f})", rd("b", "T").label == "splits"),
         ("X3", "M (1 <= t <= 3): the reading is 'splits' for both pairs", f"a: {rd('a', 'M').label} ({rd('a', 'M').d:+.3f} ± {rd('a', 'M').se:.3f}); b: {rd('b', 'M').label} ({rd('b', 'M').d:+.3f} ± {rd('b', 'M').se:.3f})",
          rd("a", "M").label == "splits" and rd("b", "M").label == "splits"),
         ("X4", f"coupling only at D = 4: mean pair trusted time at most {X4_MAX} at W = 2 and at W = 4", f"W = 2: {tc['a']:.2f}; W = 4: {tc['b']:.2f}", tc["a"] <= X4_MAX and tc["b"] <= X4_MAX),
         ("X5", "no coupling-only run passes up to t = 10", f"W = 2: {nev['a']}, W = 4: {nev['b']}", nev["a"] == 0 and nev["b"] == 0),
         ("X6", "size control: detuning with enlarged couplings stays above coupling disorder by at least 2 s.e. (T, both pairs)",
          f"a: {sz('a', 'T').u_minus_c:+.2f} ± {sz('a', 'T').u_minus_c_se:.2f} ({sz('a', 'T').label}); b: {sz('b', 'T').u_minus_c:+.2f} ± {sz('b', 'T').u_minus_c_se:.2f} ({sz('b', 'T').label})",
          bool(sz("a", "T").gb) and bool(sz("b", "T").gb)),
         ("X7", "the gap T_1 - T_c is larger at D = 8 than at D = 4 for both pairs (point estimates)", f"a: {gapd['a']:+.2f}; b: {gapd['b']:+.2f}", gapd["a"] > 0 and gapd["b"] > 0),
         ("X8", f"the three-indicator rule is late in at most {X8_MAX} of the new runs", f"three-indicator rule {late}, rule of Result 5 {late0} (of {len(new)})", late <= X8_MAX)]
    V = pd.DataFrame(V, columns=["id", "expectation", "observed", "holds"]); V.to_csv(out / "verdicts.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    lines = [f"# {title}", "",
             "Reading (4.1), matched strength at D = 4: " + "; ".join(f"pair {k} (eta = {p['eta']:g} against W = {p['W']:g}): T '{rd(k, 'T').label}', M '{rd(k, 'M').label}' -> **{rd(k, 'T').combined}**" for k, p in PAIRS.items()) + ".",
             "Reading (4.2), size control at D = 4: " + "; ".join(f"pair {k}: T '{sz(k, 'T').label}', M '{sz(k, 'M').label}'" for k in PAIRS) + ".", "",
             "## (4.1) detuning against coupling disorder of the same strength (d > 0: detuning does better)", "", "```", R.round(4).to_string(index=False), "```", "",
             "## (4.2) size control", "", "```", S.round(4).to_string(index=False), "```", "",
             "## Expectations", "", "```", V.to_string(index=False), "```", "", "## Group means", "", "```", G.round(3).to_string(index=False), "```", "",
             "## Regression: detuning eta = 8, r 0..4, old runs against the reruns", "", "```", REG.round(4).to_string(index=False), "```", "",
             "## Without a verdict", "", "```", NV.round(3).to_string(index=False), "```", ""]
    (out / "summary.md").write_text("\n".join(lines)); print("\n".join(lines[:5])); print(V.to_string(index=False))
    return V


# ---------------------------------------------------------------- parts
def part_selfcheck():
    K = known(); a = pd.read_csv(ROOT / "data/peps_mix/mechanism/D4_allruns.csv"); worst = 0.0
    for W in (0.25, 0.5, 1.0):                                    # coupling-only runs of the D = 4 map through the per-run code used for the new runs
        for r in (0, 5, 9):
            proot, xroot = (ROOT / "data/peps_mix", ROOT / "data/exact_mix") if r >= 5 else (ROOT / "data/peps_bond", ROOT / "data/exact_bond")
            name = f"eta0_r{r:04d}"; pdir = f"L{L}_hx0.5_J1_Phi+_W{W:g}_D{D}_dt0.025_g8"
            p = {"csv": proot / "compare" / f"{pdir}_{name}.csv", "peps": proot / pdir / f"{name}.npz", "exact": xroot / f"L{L}_hx0.5_J1_Phi+_W{W:g}" / f"{name}.npz",
                 "exact0": xroot / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"{name}.npz"}
            rec = st.record(p, W, r, Lattice(L)); x = a[np.isclose(a.W, W) & np.isclose(a.eta, 0.0) & (a.r == r)].iloc[0]
            worst = max(worst, max(abs(rec[q] - float(x[q])) for q in QT + ("t_primary", "t_R0")))
    print(f"selfcheck: 9 existing coupling-only D = 4 runs through the per-run code, largest difference from the stored map {worst:.2e}"); assert worst < 1e-9
    print(f"  detuning eta = 4 (ten landscapes, D = 4): two implementations of both trusted times agree; mean {K['O4'].t_tot_loop_pair.mean():.3f}")
    for k, p in PAIRS.items():                                    # the reading rule on the D = 8 tables
        d8 = K["D8"][k]; rt = read_strength(d8["x1"], d8["xc"], K["D8"]["clean1"]["t_tot_loop_pair"]); rm = read_strength(d8["m1"], d8["mc"], K["D8"]["clean1"][MKEY], lower_is_better=True)
        sz = read_size(d8["xu"], d8["x1"], d8["xc"])
        print(f"  D = 8, pair {k}: T {rt['d']:+.3f} ± {rt['se']:.3f} (half the gain {rt['half_gain']:.3f}) -> {rt['label']}; M {rm['d']:+.3f} ± {rm['se']:.3f} (half the gain {rm['half_gain']:.3f}) -> {rm['label']}; size control: {sz['label']}")
    print(f"  planned new runs: {len(new_runs())}")


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True); K = known(); rows = []
    rows.append({"what": "no disorder, J = 1, D = 4", "n": 1, "T": K["clean1"]["t_tot_loop_pair"], "T_se": np.nan, MKEY: K["clean1"][MKEY], MKEY + "_se": np.nan})
    for nm, g in (("detuning eta = 4, J = 1, D = 4", K["O4"]), ("detuning eta = 8, J = 1, D = 4 (r 0..4)", K["O8old"])):
        mT, sT = mse(g.t_tot_loop_pair); mM, sM = mse(g[MKEY]); rows.append({"what": nm, "n": len(g), "T": mT, "T_se": sT, MKEY: mM, MKEY + "_se": sM})
    for x in K["Cweak"].itertuples():
        rows.append({"what": f"coupling only W = {x.W:g}, D = 4", "n": int(x.size), "T": x.mean, "T_se": x.sem, MKEY: np.nan, MKEY + "_se": np.nan})
    for k in PAIRS:
        d8 = K["D8"][k]
        for nm, key in (("detuning, J = 1", "1"), ("coupling only", "c"), ("detuning, uniform J_u", "u")):
            mM, sM = mse(d8["m" + key]); rows.append({"what": f"D = 8, pair {k}: {nm}", "n": len(d8["x" + key]), "T": d8["T_" + key], "T_se": d8["T_" + key + "_se"], MKEY: mM, MKEY + "_se": sM})
    T = pd.DataFrame(rows); T.to_csv(OUT / "seen.csv", index=False); print(T.round(3).to_string(index=False))


def part_dry():
    """Stand-in numbers (not results): existing D = 4 runs shifted by fixed amounts take the place of the new runs, to check the verdict lines by value."""
    K = known(); o4 = K["O4"]; rng = np.random.default_rng(7); rows = []
    base = {q: o4[q].values.astype(float) for q in QT + QM}
    def fake(fam, k, J, W, eta, r, dT, dM):
        row = {"fam": fam, "pair": k, "J": J, "W": W, "eta": eta, "r": r, "late_primary": False, "late_R0": bool(r == 3 and fam == "C"), "never_scale1": False}
        for q in QT:
            row[q] = float(base[q][r % 10] + dT)
        for q in QM:
            row[q] = float(base[q][r % 10] + (dM if q != "Tbar" else dT))
        return row
    for k, p in PAIRS.items():
        rows += [fake("C", k, 1.0, p["W"], 0.0, r, -0.60, +0.30) for r in RS] + [fake("U", k, p["Ju"], 0.0, p["eta"], r, -0.10 + (1.0 if k == "b" else 0.0), +0.05) for r in RS]
        rows.append(fake("clean", k, p["Ju"], 0.0, 0.0, 0, -0.70, +0.50))
    rows += [fake("O", "b", 1.0, 0.0, 8.0, r, +1.50, -0.40) for r in RS]
    new = pd.DataFrame(rows)
    K["O8old"] = K["O8old"].copy()
    V = evaluate(K, new, OUT / "dry", "DRY RUN on stand-in numbers (not results)")
    R = pd.read_csv(OUT / "dry/readings.csv"); a = R[(R.pair == "a") & (R.quantity == "T")].iloc[0]; b = R[(R.pair == "b") & (R.quantity == "T")].iloc[0]
    assert abs(a.d - 0.60) < 1e-9 and abs(b.d - 2.10) < 1e-9, (a.d, b.d)            # the shifts put in: detuning minus coupling disorder
    am = R[(R.pair == "a") & (R.quantity == "M")].iloc[0]; assert abs(am.d - 0.30) < 1e-9
    S = pd.read_csv(OUT / "dry/size.csv"); sa = S[(S.pair == "a") & (S.quantity == "T")].iloc[0]; assert abs(sa.paired_u_minus_1 + 0.10) < 1e-9 and abs(sa.u_minus_c - 0.50) < 1e-9
    print("dry run: the values on the reading and verdict lines equal the stand-in shifts")


def part_test():
    K = known(); lat = Lattice(L); runs = new_runs(); assert len(runs) == 52
    new = pd.DataFrame([record_new(run, lat) for run in runs])
    new.to_csv(OUT / "perrun.csv", index=False)
    evaluate(K, new, OUT, "Bond dimension 4: results (scripts/bd4_test.py --part test)")


def part_recheck():
    per = pd.read_csv(OUT / "perrun.csv"); worst = 0.0
    for x in per.itertuples():
        p = paths_c(x.W, int(x.r)) if x.fam == "C" else paths_u(x.J, x.eta, int(x.r)); d = cv.load(p["csv"])
        tp, _ = cv.first_passage(d["frame"], cv.PAIR, 1.0); ta, _ = cv.first_passage(d["frame"], cv.ALL, 1.0)
        worst = max(worst, abs(tp - x.t_tot_loop_pair), abs(ta - x.t_tot_loop_all))
    pd.DataFrame([{"n_runs": len(per), "max_abs_difference": worst}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(per)} runs, two trusted times each, largest difference from perrun.csv {worst:.2e}"); assert worst < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "seen", "dry", "test", "recheck"])
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[ap.parse_args().part]()

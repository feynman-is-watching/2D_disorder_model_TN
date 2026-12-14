#!/usr/bin/env python
"""Strong coupling disorder together with detuning of the same strength (W = 2 with eta = 4, W = 4 with eta = 8) on 4x4 at D = 8:
where does the trusted time sit between coupling disorder alone and detuning alone? (plan: report/D_mixs_plan.md; results: report/D_mixs.md)

  python scripts/mixs_test.py --part selfcheck   # existing coupling-only runs through the per-run code of this script; known tables
  python scripts/mixs_test.py --part seen        # values known before the runs -> data/peps_mixs/analysis/seen.csv
  python scripts/mixs_test.py --part dry         # stand-in numbers through the whole evaluation (data/peps_mixs/analysis/dry; not results)
  python scripts/mixs_test.py --part test        # the new runs -> data/peps_mixs/analysis/{perrun,groups,readings,paired,verdicts,noverdict}.csv, summary.md
  python scripts/mixs_test.py --part recheck     # trusted times of the new runs recomputed from the comparison tables -> recheck.csv

The per-run quantities use the functions of the earlier analyses (mechanism_D.analyse_run, analyze_pilot_bond.load_run, mechanism_mix.exact_quantities,
curves_test.run_record; imported, not edited). The reading rule (4.1) and the expectations MS1-MS7 (4.2) are those of the plan, fixed before the runs;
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
import strength_test as st  # noqa: E402
from analyze_pilot_bond import load_run  # noqa: E402
from jscale_test import mse, paired  # noqa: E402
from mechanism_D import analyse_run  # noqa: E402
from mechanism_mix import CRITS, RULE_NAMES, at, exact_quantities, order_label  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D = 4, 8
XS, PS = ROOT / "data/exact_mixs", ROOT / "data/peps_mixs"
OUT = PS / "analysis"
RS = tuple(range(10))
PAIRS = {"a": {"W": 2.0, "eta": 4.0, "cmp": "L4a"}, "b": {"W": 4.0, "eta": 8.0, "cmp": "L4b"}}
QT = ("t_tot_loop_pair", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all"); QM = ("M", "M_evo", "M_con", "M_all", "Tbar")
NBOOT, BOOT_SEED = 10000, 2026111502
MS4_MAX, MS7_MAX = 1.0, 2


# ---------------------------------------------------------------- files
def paths(W, eta, r):
    name = f"eta{eta:g}_r{r:04d}"; pdir = f"L{L}_hx0.5_J1_Phi+_W{W:g}_D{D}_dt0.025_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": XS / f"L{L}_hx0.5_J1_Phi+_W{W:g}" / f"{name}.npz",
            "exact0": ROOT / "data/exact_strength" / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"eta0_r{r:04d}.npz",          # h_x = 0 with the same couplings (an on-site field changes no entanglement there)
            "exact_onsite": ROOT / "data/exact" / f"L{L}_hx0.5_J1_Phi+" / f"{name}.npz"}                          # detuning-only run on the same on-site landscape


def new_runs():
    return [{"pair": k, "W": p["W"], "eta": p["eta"], "r": r} for k, p in PAIRS.items() for r in RS]


def curve_metrics(csv):
    rec = cv.run_record(csv)[0]
    return {k: float(rec[k]) for k in QM} | {"T_scale1": float(rec["T_scale1"]), "T_all_scale1": float(rec["T_all_scale1"]), "never_scale1": bool(rec["never_scale1"]),
                                             "n_undef_window": int(rec["n_undef_window"]), "n_undef_pair": int(rec["n_undef_pair"])}


def record(p, W, eta, r, lat, check_onsite=True):
    """One run with coupling disorder W and on-site field eta -> the quantities of the earlier maps (same functions, same definitions)."""
    E, E0 = np.load(p["exact"]), np.load(p["exact0"])
    assert np.allclose(E["J_bond"], E0["J_bond"]) and not np.any(E0["eta_field"]), (W, eta, r)
    if check_onsite and eta > 0:
        assert np.allclose(E["eta_field"], np.load(p["exact_onsite"])["eta_field"]), (W, eta, r)                 # the on-site landscape of the detuning-only run
    t0 = np.asarray(E0["times"], float); S0v = np.asarray(E0["S_half"], float); F0 = np.asarray(E0["fef_ab"], float)
    o, rows = analyse_run(L, D, eta, r, p["csv"], lat, t0, S0v, peps=p["peps"], exact=p["exact"])
    b = {row["criterion"]: row for row in rows}
    run, _ = load_run(p["peps"], L, D, W, r)
    J = np.asarray(E["J_bond"], float)
    rec = {"W": W, "eta": eta, "r": r, **exact_quantities(E, F0, at(t0, S0v, 5.0)), "n_negative": int((J < 0).sum())}
    for c in CRITS:
        rec[f"t_{c}"] = float(b[c]["t_good"]); rec[f"cens_{c}"] = bool(b[c]["censored"])
    rec["order"] = order_label(rec["t_evo_pair"], rec["cens_evo_pair"], rec["t_con_loop_pair"], rec["cens_con_loop_pair"])
    for nm, _lab in RULE_NAMES:
        tr = float(run[f"t_{nm}"]); rec[f"t_{nm}"] = tr
        rec[f"late_{nm}"] = bool(tr > rec["t_tot_loop_pair"] + 1e-9); rec[f"margin_{nm}"] = rec["t_tot_loop_pair"] - tr
    rec.update(ended_by=run["ended_by"], wall_hours=float(run["wall_hours"]), n_loop_failed_pair=int(run["n_loop_failed"]), n_loop_failed_any=int(run["n_loop_failed_any"]),
               n_bp_unconverged=int(run["n_bp_unconverged"]), max_bond=int(run["max_bond"]), fill_max_all_t=float(run["fill_max_all_t"]))
    return rec


def record_new(run, lat):
    p = paths(run["W"], run["eta"], run["r"]); Pz = np.load(p["peps"]); meta = json.loads(str(Pz["meta"]))
    assert int(meta["D"]) == D and abs(float(meta["eta"]) - run["eta"]) < 1e-12 and abs(float(meta["dt"]) - 0.025) < 1e-12, run
    Jc = np.asarray(np.load(st.paths_new(run["W"], run["r"])["peps"])["J_bond"], float); assert np.allclose(Pz["J_bond"], Jc), run      # the bond landscape of the coupling-only run
    rec = record(p, run["W"], run["eta"], run["r"], lat)
    rec.update(pair=run["pair"], **curve_metrics(p["csv"]))
    assert abs(rec["T_scale1"] - rec["t_tot_loop_pair"]) < 1e-9 and abs(rec["T_all_scale1"] - rec["t_tot_loop_all"]) < 1e-9, run
    return rec


# ---------------------------------------------------------------- values that exist before the new runs
def known():
    K = {}; C = pd.read_csv(ROOT / "data/review_20261114/curves_perrun.csv"); sp = pd.read_csv(ROOT / "data/peps_strength/analysis/perrun.csv")
    for k, p in PAIRS.items():
        g = {}
        for role, key in (("T1", "on"), ("Tc", "c"), ("Tu", "u")):
            x = C[(C.comparison == p["cmp"]) & (C.role == role)].sort_values("r").reset_index(drop=True); assert list(x.r) == list(RS), (k, role)
            g[key] = x[["r", "T_scale1", "never_scale1", "T_all_scale1", *QM]].rename(columns={"T_scale1": "t_tot_loop_pair", "T_all_scale1": "t_tot_loop_all"})
        s = sp[np.isclose(sp.W, p["W"])].sort_values("r").reset_index(drop=True); assert np.allclose(s.t_tot_loop_pair, g["c"].t_tot_loop_pair)
        g["c"] = g["c"].assign(t_evo_pair=s.t_evo_pair.values, t_con_loop_pair=s.t_con_loop_pair.values)
        K[k] = g
    c8 = C[(C.comparison == "L4a") & (C.role == "clean J_u = 1")].iloc[0]; K["clean1"] = {"t_tot_loop_pair": float(c8.T_scale1), "M": float(c8.M)}
    return K


# ---------------------------------------------------------------- the reading rule of the plan (4.1)
def position(xb, xc, xo, rng, lower_is_better=False):
    """p = (x_both - x_c) / (x_on - x_c) of the group means: 0 = as with coupling disorder alone, 1 = as with detuning alone. The landscape index r
    (one bond landscape and one on-site landscape) is resampled jointly for the three groups; resamples with a non-positive denominator are left out
    and counted. For M the sign is turned so that larger is better."""
    f = -1.0 if lower_is_better else 1.0; xb, xc, xo = (f * np.asarray(v, float) for v in (xb, xc, xo)); n = len(xb); assert len(xc) == n and len(xo) == n
    p0 = float((xb.mean() - xc.mean()) / (xo.mean() - xc.mean()))
    i = rng.integers(0, n, (NBOOT, n)); num = xb[i].mean(1) - xc[i].mean(1); den = xo[i].mean(1) - xc[i].mean(1); ok = den > 0
    lo, hi = float(np.quantile(num[ok] / den[ok], 0.025)), float(np.quantile(num[ok] / den[ok], 0.975))
    lab = "detuning side" if lo > 0.5 else "coupling side" if hi < 0.5 else "undecided"
    return {"p": p0, "p_ci_lo": lo, "p_ci_hi": hi, "boot_nonpositive_denominator": int((~ok).sum()), "label": lab}


def pair_diff(a, b, lower_is_better=False):
    f = -1.0 if lower_is_better else 1.0; d = f * (np.asarray(a, float) - np.asarray(b, float)); m, s, lo, hi = paired(d)
    return {"mean": m, "se": s, "ci_lo": lo, "ci_hi": hi, "above": bool(m > 0 and m >= 2 * s), "below": bool(m < 0 and -m >= 2 * s), "d_min": float(d.min()), "d_max": float(d.max())}


def evaluate(K, new, out, title):
    out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(BOOT_SEED); rows_p, rows_d, rows_g = [], [], []
    for k, p in PAIRS.items():
        xb = new[new.pair == k].sort_values("r").reset_index(drop=True); assert list(xb.r) == list(RS)
        g = K[k]; pT = position(xb.t_tot_loop_pair, g["c"].t_tot_loop_pair, g["on"].t_tot_loop_pair, rng); pM = position(xb.M, g["c"].M, g["on"].M, rng, lower_is_better=True)
        comb = pT["label"] if pT["label"] == pM["label"] else "T and M differ"
        for q, r_ in (("T", pT), ("M", pM)):
            rows_p.append({"pair": k, "W": p["W"], "eta": p["eta"], "quantity": q, **r_, "combined": comb})
        for q, col, lib in (("T", "t_tot_loop_pair", False), ("M", "M", True), ("T_all", "t_tot_loop_all", False), ("Tbar", "Tbar", False), ("M_all", "M_all", True)):
            for other, lab in (("c", "both minus coupling only (same bond landscape)"), ("on", "both minus detuning only (same on-site landscape)"), ("u", "both minus detuning with uniform enlarged couplings (same on-site landscape)")):
                rows_d.append({"pair": k, "quantity": q, "comparison": lab, "other": other, **pair_diff(xb[col], g[other][col], lib)})
        def grow(label, x):
            row = {"group": label, "pair": k, "n": len(x), "never_fail": int(np.sum(np.asarray(x.t_tot_loop_pair, float) >= 10 - 1e-9))}
            for q in QT + QM:
                if q in x:
                    m, s = mse(x[q]); row[q] = m; row[q + "_se"] = s
            return row
        rows_g += [grow(f"coupling only W = {p['W']:g} (existing)", g["c"]), grow(f"both: W = {p['W']:g} and eta = {p['eta']:g}", xb), grow(f"detuning only eta = {p['eta']:g} (existing)", g["on"]),
                   grow(f"detuning only eta = {p['eta']:g}, uniform enlarged couplings (existing)", g["u"])]
    P = pd.DataFrame(rows_p); Dd = pd.DataFrame(rows_d); G = pd.DataFrame(rows_g)
    P.to_csv(out / "readings.csv", index=False); Dd.to_csv(out / "paired.csv", index=False); G.to_csv(out / "groups.csv", index=False)
    nv = []
    for k in PAIRS:
        xb = new[new.pair == k].sort_values("r")
        for q in ("t_evo_pair", "t_con_loop_pair"):
            d = pair_diff(xb[q], K[k]["c"][q]); nv.append({"pair": k, "what": f"both minus coupling only: {q}", "mean": d["mean"], "se": d["se"]})
        nv.append({"pair": k, "what": "runs of 'both' in which the contraction error breaks before the evolution error", "mean": float((xb.order == "수축").sum()), "se": np.nan})
        nv.append({"pair": k, "what": "distance of the exact pair fidelity from its h_x = 0 counterpart (A), both", "mean": float(xb.A.mean()), "se": mse(xb.A)[1]})
        nv.append({"pair": k, "what": "half-cut entropy at t = 5, both", "mean": float(xb.S5.mean()), "se": mse(xb.S5)[1]})
    NV = pd.DataFrame(nv); NV.to_csv(out / "noverdict.csv", index=False)
    pos = lambda k, q: P[(P.pair == k) & (P.quantity == q)].iloc[0]; dd = lambda k, q, o: Dd[(Dd.pair == k) & (Dd.quantity == q) & (Dd.other == o)].iloc[0]
    nev = {k: int(new[new.pair == k].never_scale1.astype(bool).sum()) for k in PAIRS}; nev_on = {k: int(K[k]["on"].never_scale1.astype(bool).sum()) for k in PAIRS}
    late = int(new.late_primary.astype(bool).sum()); late0 = int(new.late_R0.astype(bool).sum())
    V = [("MS1", "T: the point estimate of the position p is above 0.5 for both pairs", f"a: {pos('a', 'T').p:.2f} [{pos('a', 'T').p_ci_lo:.2f}, {pos('a', 'T').p_ci_hi:.2f}]; b: {pos('b', 'T').p:.2f} [{pos('b', 'T').p_ci_lo:.2f}, {pos('b', 'T').p_ci_hi:.2f}]",
          pos("a", "T").p > 0.5 and pos("b", "T").p > 0.5),
         ("MS2", "T: both is above coupling only by at least 2 s.e. (same bond landscape), both pairs", f"a: {dd('a', 'T', 'c')['mean']:+.2f} ± {dd('a', 'T', 'c').se:.2f}; b: {dd('b', 'T', 'c')['mean']:+.2f} ± {dd('b', 'T', 'c').se:.2f}",
          bool(dd("a", "T", "c").above) and bool(dd("b", "T", "c").above)),
         ("MS3", "T: the mean of both minus detuning only (same on-site landscape) is not positive, both pairs", f"a: {dd('a', 'T', 'on')['mean']:+.2f} ± {dd('a', 'T', 'on').se:.2f}; b: {dd('b', 'T', 'on')['mean']:+.2f} ± {dd('b', 'T', 'on').se:.2f}",
          dd("a", "T", "on")["mean"] <= 0 and dd("b", "T", "on")["mean"] <= 0),
         ("MS4", f"T: the mean of both minus detuning with uniform enlarged couplings is below {MS4_MAX} in absolute value, both pairs",
          f"a: {dd('a', 'T', 'u')['mean']:+.2f} ± {dd('a', 'T', 'u').se:.2f}; b: {dd('b', 'T', 'u')['mean']:+.2f} ± {dd('b', 'T', 'u').se:.2f}", abs(dd("a", "T", "u")["mean"]) < MS4_MAX and abs(dd("b", "T", "u")["mean"]) < MS4_MAX),
         ("MS5", "W = 4 with eta = 8: the number of runs that never fail is at most that of detuning only", f"both {nev['b']}, detuning only {nev_on['b']} (W = 2 with eta = 4: {nev['a']}, {nev_on['a']})", nev["b"] <= nev_on["b"]),
         ("MS6", "M: the reading of each pair is the same as for T", f"a: T '{pos('a', 'T').label}', M '{pos('a', 'M').label}'; b: T '{pos('b', 'T').label}', M '{pos('b', 'M').label}'",
          pos("a", "T").label == pos("a", "M").label and pos("b", "T").label == pos("b", "M").label),
         ("MS7", f"the three-indicator rule is late in at most {MS7_MAX} of the new runs", f"three-indicator rule {late}, rule of Result 5 {late0} (of {len(new)})", late <= MS7_MAX)]
    V = pd.DataFrame(V, columns=["id", "expectation", "observed", "holds"]); V.to_csv(out / "verdicts.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    lines = [f"# {title}", "", "Reading (4.1), position between coupling disorder alone (0) and detuning alone (1): " + "; ".join(
        f"pair {k} (W = {p['W']:g} with eta = {p['eta']:g}): T '{pos(k, 'T').label}', M '{pos(k, 'M').label}' -> **{pos(k, 'T').combined}**" for k, p in PAIRS.items()) + ".", "",
             "## (4.1) position p", "", "```", P.round(4).to_string(index=False), "```", "", "## Same-landscape differences (positive: 'both' does better)", "", "```", Dd.round(4).to_string(index=False), "```", "",
             "## Expectations", "", "```", V.to_string(index=False), "```", "", "## Group means", "", "```", G.round(3).to_string(index=False), "```", "", "## Without a verdict", "", "```", NV.round(3).to_string(index=False), "```", ""]
    (out / "summary.md").write_text("\n".join(lines)); print("\n".join(lines[:4])); print(V.to_string(index=False))
    return V


# ---------------------------------------------------------------- parts
def part_selfcheck():
    K = known(); sp = pd.read_csv(ROOT / "data/peps_strength/analysis/perrun.csv"); lat = Lattice(L); worst = 0.0
    for W in (2.0, 4.0):                                          # existing coupling-only runs through record() of this script (eta = 0)
        for r in (0, 3, 7):
            p0 = st.paths_new(W, r); p = {"csv": p0["csv"], "peps": p0["peps"], "exact": p0["exact"], "exact0": p0["exact0"]}
            rec = record(p, W, 0.0, r, lat, check_onsite=False); x = sp[np.isclose(sp.W, W) & (sp.r == r)].iloc[0]
            worst = max(worst, max(abs(rec[q] - float(x[q])) for q in QT + ("t_primary", "t_R0", "A", "S5")))
    print(f"selfcheck: 6 existing coupling-only runs through the per-run code, largest difference from the stored table {worst:.2e}"); assert worst < 1e-9
    for k, p in PAIRS.items():
        g = K[k]; print(f"  pair {k}: coupling only {g['c'].t_tot_loop_pair.mean():.3f}, detuning only {g['on'].t_tot_loop_pair.mean():.3f} ({int(g['on'].never_scale1.astype(bool).sum())} never fail), "
                        f"uniform enlarged {g['u'].t_tot_loop_pair.mean():.3f}; M {g['c'].M.mean():+.3f}, {g['on'].M.mean():+.3f}, {g['u'].M.mean():+.3f}")
    print(f"  planned new runs: {len(new_runs())}")


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True); K = known(); rows = []
    for k, p in PAIRS.items():
        for key, nm in (("c", f"coupling only W = {p['W']:g}"), ("on", f"detuning only eta = {p['eta']:g}"), ("u", f"detuning only eta = {p['eta']:g}, uniform enlarged couplings")):
            x = K[k][key]; mT, sT = mse(x.t_tot_loop_pair); mM, sM = mse(x.M)
            rows.append({"pair": k, "what": nm, "n": len(x), "never_fail": int(x.never_scale1.astype(bool).sum()), "T": mT, "T_se": sT, "M": mM, "M_se": sM, "T_all": float(x.t_tot_loop_all.mean())})
    rows.append({"pair": "", "what": "no disorder", "n": 1, "never_fail": 0, "T": K["clean1"]["t_tot_loop_pair"], "T_se": np.nan, "M": K["clean1"]["M"], "M_se": np.nan, "T_all": np.nan})
    T = pd.DataFrame(rows); T.to_csv(OUT / "seen.csv", index=False); print(T.round(3).to_string(index=False))


def part_dry():
    """Stand-in numbers (not results): 'both' = coupling only shifted towards detuning only by a fixed fraction, to check the reading and verdict lines by value."""
    K = known(); rows = []
    for k, p in PAIRS.items():
        g = K[k]; frac = 0.7 if k == "a" else 0.3
        for i, r in enumerate(RS):
            row = {"pair": k, "W": p["W"], "eta": p["eta"], "r": r, "late_primary": False, "late_R0": bool(r == 2), "never_scale1": False, "order": "시간진화", "A": 0.1, "S5": 2.0}
            for q in ("t_tot_loop_pair", "t_tot_loop_all", "M", "M_all", "Tbar"):
                row[q] = float(g["c"][q].mean() + frac * (g["on"][q].mean() - g["c"][q].mean()))
            for q in ("t_evo_pair", "t_con_loop_pair"):
                row[q] = float(g["c"][q].values[i] + 1.0)
            row["M_evo"] = row["M"]; row["M_con"] = row["M"]
            rows.append(row)
    new = pd.DataFrame(rows); evaluate(K, new, OUT / "dry", "DRY RUN on stand-in numbers (not results)")
    P = pd.read_csv(OUT / "dry/readings.csv")
    for k, frac in (("a", 0.7), ("b", 0.3)):
        for q in ("T", "M"):
            assert abs(float(P[(P.pair == k) & (P.quantity == q)].p.iloc[0]) - frac) < 1e-9, (k, q)
    Dd = pd.read_csv(OUT / "dry/paired.csv"); x = Dd[(Dd.pair == "a") & (Dd.quantity == "T") & (Dd.other == "c")].iloc[0]
    assert abs(x["mean"] - 0.7 * (K["a"]["on"].t_tot_loop_pair.mean() - K["a"]["c"].t_tot_loop_pair.mean())) < 1e-9
    print("dry run: the positions on the reading lines equal the stand-in fractions (0.7 and 0.3)")


def part_test():
    K = known(); lat = Lattice(L); runs = new_runs(); assert len(runs) == 20
    new = pd.DataFrame([record_new(run, lat) for run in runs]); new.to_csv(OUT / "perrun.csv", index=False)
    evaluate(K, new, OUT, "Strong coupling disorder with detuning: results (scripts/mixs_test.py --part test)")


def part_recheck():
    per = pd.read_csv(OUT / "perrun.csv"); worst = 0.0
    for x in per.itertuples():
        d = cv.load(paths(x.W, x.eta, int(x.r))["csv"]); tp, _ = cv.first_passage(d["frame"], cv.PAIR, 1.0); ta, _ = cv.first_passage(d["frame"], cv.ALL, 1.0)
        worst = max(worst, abs(tp - x.t_tot_loop_pair), abs(ta - x.t_tot_loop_all))
    pd.DataFrame([{"n_runs": len(per), "max_abs_difference": worst}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(per)} runs, two trusted times each, largest difference from perrun.csv {worst:.2e}"); assert worst < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "seen", "dry", "test", "recheck"])
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[ap.parse_args().part]()

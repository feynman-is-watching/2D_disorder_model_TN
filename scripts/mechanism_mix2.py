#!/usr/bin/env python
"""Combined coupling + on-site disorder on 4x4, D = 8: the new landscapes r = 5..9 (report/D_mix_plan2.md, predictions N1-N8) and
the pooled analysis over the ten landscapes r = 0..9.

New runs (scripts/bench_D_mix2.sh), all under data/peps_mix and data/exact_mix: the nine mixed points W in {0.25, 0.5, 1} x
eta in {1, 4, 16}, the coupling-only edge (eta = 0) and the on-site-only edge (W = 0; exact references of step C in data/exact).
The values of r = 0..4 are read from data/peps_mix/mechanism/allruns_L4.csv and perrun_L4.csv (scripts/mechanism_mix.py), which
this script does not rewrite. Every run is analysed with the same code as before (mechanism_D.analyse_run, analyze_pilot_bond.load_run,
helpers of mechanism_mix); a self-check rebuilds the 45 mixed runs and the 15 coupling-only runs of r = 0..4 and compares them with
the stored tables.

Statistics: the independent unit is the landscape. "new" = r 5..9 (n = 5 per grid point; the pre-registered checks use only these),
"old" = r 0..4, "all" = r 0..9 (n = 10). Grid points are never pooled. The two batches are independent sets of landscapes, so their
means are compared with z = (m_new - m_old) / sqrt(se_new^2 + se_old^2) (plan section 5: |z| > 2 is reported).

Outputs in data/peps_mix/mechanism/: perrun_L4_new.csv, points_L4_new.csv, break_L4_new.csv, allruns_L4_r0-9.csv, map_L4_new.csv,
map_L4_all.csv, paired_L4_r.csv (sample = old | new | all), consistency_L4.csv, pred_L4_new.csv, rules_L4_new.csv,
rule_end_L4_new.csv, fill_groups_L4_new.csv, cost_L4_new.csv, summary_L4_new.md; figure report/figures/X2_mix_map_L4_n10.png.

  python scripts/mechanism_mix2.py            (add --no-selfcheck to skip the r 0..4 comparison)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from analyze_pilot_bond import load_run  # noqa: E402
from mechanism_D import analyse_run, load_S0  # noqa: E402
from mechanism_mix import (ALL_COLS, CRITS, D, ETAS, L, PAIR_COLS, RULE_NAMES, WS, at, exact_quantities, fmt, mse, order_label,  # noqa: E402
                           read_rss)
from tnent.lattice import Lattice  # noqa: E402

XM, PM = ROOT / "data/exact_mix", ROOT / "data/peps_mix"
OUT = PM / "mechanism"
RS_OLD, RS_NEW = tuple(range(5)), tuple(range(5, 10))
COMBOS = [(W, eta) for W in WS for eta in (0.0,) + ETAS] + [(0.0, eta) for eta in ETAS]   # the 15 grid points that have a landscape
FILL_LO, FILL_HI = 0.52, 0.66          # prediction N8
ORDERS = ("시간진화", "수축", "동시", "둘 다 검열")


def family(W, eta):
    return "결합 + on-site" if (W > 0 and eta > 0) else ("결합만" if W > 0 else ("on-site만" if eta > 0 else "무질서 없음"))


def locate(W, eta, r):
    """Files of one run. r >= 5: everything in the mix trees (exact reference of W = 0 in data/exact). r <= 4: the mixed points in the
    mix trees, the coupling-only edge in data/peps_bond / data/exact_bond, the on-site-only edge in data/peps / data/exact."""
    name = f"eta{eta:g}_r{r:04d}"; wtag = f"_W{W:g}" if W > 0 else ""
    pdir = f"L{L}_hx0.5_J1_Phi+{wtag}_D{D}_dt0.025_g8"
    if r >= 5 or (W > 0 and eta > 0):
        proot, xroot = PM, (XM if W > 0 else ROOT / "data/exact")
    elif W > 0:
        proot, xroot = ROOT / "data/peps_bond", ROOT / "data/exact_bond"
    else:
        proot, xroot = ROOT / "data/peps", ROOT / "data/exact"
    return {"csv": proot / "compare" / f"{pdir}_{name}.csv", "peps": proot / pdir / f"{name}.npz", "exact": xroot / f"L{L}_hx0.5_J1_Phi+{wtag}" / f"{name}.npz",
            "exact0": (xroot / f"L{L}_hx0_J1_Phi+{wtag}" / f"{name}.npz") if W > 0 else None}


def run_record(W, eta, r, lat, S0u):
    """One run -> (record, per-time table, break rows). The same quantities as scripts/mechanism_mix.py writes to perrun_L4.csv."""
    p = locate(W, eta, r)
    E = np.load(p["exact"]); t = np.asarray(E["times"], float)
    q_extra = {}
    if W > 0:
        E0 = np.load(p["exact0"])
        assert np.allclose(E["J_bond"], E0["J_bond"]) and np.allclose(E["eta_field"], E0["eta_field"]), (W, eta, r)
        t0 = np.asarray(E0["times"], float); S0t, S0v = t0, np.asarray(E0["S_half"], float)
        F0 = np.asarray(E0["fef_ab"], float); s05 = at(t0, S0v, 5.0)
        Eb0 = np.load(locate(W, 0.0, r)["exact0"])         # the same couplings without the field
        assert np.allclose(E["J_bond"], Eb0["J_bond"]), (W, eta, r)
        q_extra["hx0_field_effect"] = float(np.abs(np.asarray(E0["fef_ab"]) - np.asarray(Eb0["fef_ab"])).max())
    else:
        S0t, S0v = S0u; F0 = (1 + np.abs(np.cos(2 * t)) ** 6) / 2; s05 = float(np.interp(5.0, S0t, S0v))
        q_extra["hx0_field_effect"] = np.nan
    if eta > 0:                                             # the same site landscape as the on-site-only run of this r
        Es = np.load(locate(0.0, eta, r)["exact"])
        assert np.allclose(E["eta_field"], Es["eta_field"]), (W, eta, r)
    o, rows = analyse_run(L, D, eta, r, p["csv"], lat, S0t, S0v, peps=p["peps"], exact=p["exact"])
    o.insert(3, "W", W)
    for row in rows:
        row["W"] = W
    b = {row["criterion"]: row for row in rows}
    run, _ = load_run(p["peps"], L, D, W, r)
    q = exact_quantities(E, F0, s05); q.update(q_extra)
    g = o.sort_values("t")
    rec = {"W": W, "eta": eta, "r": r, **q}
    for c in CRITS:
        rec[f"t_{c}"] = float(b[c]["t_good"]); rec[f"cens_{c}"] = bool(b[c]["censored"])
    rec["order"] = order_label(rec["t_evo_pair"], rec["cens_evo_pair"], rec["t_con_loop_pair"], rec["cens_con_loop_pair"])
    rec["con_td_T3"] = float(np.nanmax(g.td_loop_pair.values[g.t.values <= 3.0 + 1e-9])); rec["evo_td_T3"] = float(np.nanmax(g.td_evo_pair.values[g.t.values <= 3.0 + 1e-9]))
    for nm, _lab in RULE_NAMES:
        tr = float(run[f"t_{nm}"]); rec[f"t_{nm}"] = tr
        sub = g[g.t <= tr + 1e-9]
        rec[f"late_{nm}"] = bool(tr > rec["t_tot_loop_pair"] + 1e-9); rec[f"margin_{nm}"] = rec["t_tot_loop_pair"] - tr
        rec[f"max_dF_within_{nm}"] = float(sub.loop_dfef_ab.max()) if sub.loop_dfef_ab.notna().all() else np.nan
        rec[f"max_td_within_{nm}"] = float(sub.td_looptot_pair.max()) if sub.td_looptot_pair.notna().all() else np.nan
    rec["ended_by"] = run["ended_by"]; rec["n_loop_failed_pair"] = int(run["n_loop_failed"]); rec["n_loop_failed_any"] = int(run["n_loop_failed_any"]); rec["n_bp_unconverged"] = int(run["n_bp_unconverged"])
    rec["wall_hours"] = float(run["wall_hours"])
    for c in ("dS_max_good", "bond_fill_max_good", "bond_dS_max_run_good", "S_half_good"):
        rec[f"tg_{c}"] = float(b["evo_pair"].get(c, np.nan))
    for reg in ("tri", "plaq", "line4"):
        rec[f"n_undef_{reg}"] = int(run.get(f"n_loop_failed_{reg}", 0))
    rec["first_undef_t"] = float(run["first_any_failure_t_after0"]); rec["n_undef_at_t0"] = int(run["n_loop_failed_any_at_t0"])
    rec["fill_max_all_t"] = float(run["fill_max_all_t"])

    def undefined_only(crit, cols):
        row = b[crit]
        if row["censored"]:
            return False
        k = int(np.argmin(np.abs(g.t.values - row["t_bad"])))
        return not any(np.isfinite(g[c].values[k]) and g[c].values[k] > tol for c, tol in cols)
    rec["tpair_first_violation_undefined"] = undefined_only("tot_loop_pair", PAIR_COLS)
    rec["tall_first_violation_undefined"] = undefined_only("tot_loop_all", ALL_COLS)
    rec["early_td_evo"] = float(np.nanmax(g.td_evo_pair.values[g.t.values <= 1.0 + 1e-9]))
    return rec, o, rows


def selfcheck(lat, S0u):
    """Rebuild r = 0..4 with run_record and compare with what scripts/mechanism_mix.py stored."""
    old = pd.read_csv(OUT / f"perrun_L{L}.csv"); allr = pd.read_csv(OUT / f"allruns_L{L}.csv")
    worst = 0.0; bad = []
    recs = pd.DataFrame([run_record(W, eta, r, lat, S0u)[0] for W in WS for eta in ETAS for r in RS_OLD])
    m = old.merge(recs, on=["W", "eta", "r"], suffixes=("_o", "_n")); assert len(m) == len(old) == 45
    for c in old.columns:
        if c in ("W", "eta", "r"):
            continue
        x, y = m[c + "_o"], m[c + "_n"]
        if x.dtype.kind in "fiu":
            xv, yv = x.values.astype(float), y.values.astype(float)
            if not np.array_equal(np.isnan(xv), np.isnan(yv)):
                bad.append(c)
            elif np.isfinite(xv).any():
                worst = max(worst, float(np.nanmax(np.abs(xv - yv))))
        elif not (x.astype(str) == y.astype(str)).all():
            bad.append(c)
    nb = 0
    for W in WS:                                            # coupling-only edge of r 0..4 through the same path
        for r in RS_OLD:
            rec = run_record(W, 0.0, r, lat, S0u)[0]
            ref = allr[np.isclose(allr.W, W) & np.isclose(allr.eta, 0.0) & (allr.r == r)].iloc[0]
            for c in [f"t_{k}" for k in CRITS] + ["A", "S5", "dS5", "F155", "con_td_T3"]:
                worst = max(worst, abs(float(rec[c]) - float(ref[c])))
            if rec["order"] != ref["order"]:
                bad.append(f"order W{W:g} r{r}")
            nb += 1
    return {"n_mixed": len(m), "n_bond_only": nb, "max_abs_diff": worst, "mismatched": bad}


def paired_rows(get, sample, rs):
    rows = []
    for col in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "S5", "S10", "A", "con_td_T3", "dS5"):
        for W in WS:
            for eta in ETAS:
                comps = [("minus_onsite_only", get(W, eta, col, rs) - get(0.0, eta, col, rs)), ("minus_bond_only", get(W, eta, col, rs) - get(W, 0.0, col, rs))]
                if col in ("t_tot_loop_pair", "t_tot_loop_all"):
                    comps.append(("minus_midpoint", get(W, eta, col, rs) - 0.5 * (get(0.0, eta, col, rs) + get(W, 0.0, col, rs))))
                for lab, d in comps:
                    d = d.dropna(); m, s, n = mse(d.values)
                    both_c = np.nan
                    if col.startswith("t_") and lab != "minus_midpoint":
                        cc = "cens_" + col[2:]; ref = (0.0, eta) if lab == "minus_onsite_only" else (W, 0.0)
                        both_c = int((get(W, eta, cc, rs).astype(bool) & get(ref[0], ref[1], cc, rs).astype(bool)).sum())
                    tq = float(stats.t.ppf(0.975, n - 1)) if n > 1 else np.nan
                    rows.append({"sample": sample, "quantity": col, "W": W, "eta": eta, "comparison": lab, "mean_diff": m, "se": s, "n": n, "min": float(d.min()) if n else np.nan,
                                 "max": float(d.max()) if n else np.nan, "both_censored": both_c, "ci95_lo": m - tq * s, "ci95_hi": m + tq * s})
    return rows


def map_rows(ALL, rs, clean):
    QUANT = (("t_tot_loop_pair", "cens_tot_loop_pair"), ("t_tot_loop_all", "cens_tot_loop_all"), ("t_evo_pair", "cens_evo_pair"), ("t_con_loop_pair", "cens_con_loop_pair"),
             ("A", None), ("S5", None), ("S10", None), ("F155", None), ("F0_155", None), ("con_td_T3", None), ("S0_5", None), ("dS5", None))
    rows = []
    for W in (0.0,) + WS:
        for eta in (0.0,) + ETAS:
            g = clean if (W == 0 and eta == 0) else ALL[np.isclose(ALL.W, W) & np.isclose(ALL.eta, eta) & ALL.r.isin(rs)]
            if not len(g):
                continue
            row = {"W": W, "eta": eta, "n": len(g), "family": family(W, eta)}
            for col, cen in QUANT:
                m, s, _ = mse(g[col]); row[col] = m; row[col + "_se"] = s
                if cen:
                    row[col + "_censored"] = int(g[cen].astype(bool).sum())
            for k in ORDERS:
                row["order_" + k] = int((g.order == k).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-selfcheck", action="store_true")
    args = ap.parse_args(argv)
    lat = Lattice(L); S0u = load_S0(L)
    OUT.mkdir(parents=True, exist_ok=True)
    sc = None if args.no_selfcheck else selfcheck(lat, S0u)

    # ---- the new runs
    pts, brk, recs, missing = [], [], [], []
    for W, eta in COMBOS:
        for r in RS_NEW:
            p = locate(W, eta, r)
            if not all(p[k] is None or p[k].exists() for k in ("csv", "peps", "exact", "exact0")):
                missing.append((W, eta, r)); continue
            rec, o, rows = run_record(W, eta, r, lat, S0u)
            rec["family"] = family(W, eta); recs.append(rec); pts.append(o); brk.extend(rows)
    if not recs:
        raise SystemExit("no new runs found")
    N = pd.DataFrame(recs)
    pd.concat(pts, ignore_index=True).to_csv(OUT / f"points_L{L}_new.csv", index=False); pd.DataFrame(brk).to_csv(OUT / f"break_L{L}_new.csv", index=False)
    N.to_csv(OUT / f"perrun_L{L}_new.csv", index=False)

    # ---- all landscapes: r 0..4 from the stored table, r 5..9 from the new runs
    keep = ["family", "W", "eta", "r"] + [f"t_{c}" for c in CRITS] + [f"cens_{c}" for c in CRITS] + ["order", "A", "S5", "S0_5", "dS5", "S10", "F155", "F0_155", "C155", "con_td_T3"]
    OLD = pd.read_csv(OUT / f"allruns_L{L}.csv")[keep]
    clean = OLD[np.isclose(OLD.W, 0.0) & np.isclose(OLD.eta, 0.0)].iloc[:1]            # no disorder: one calculation
    OLD = OLD[~(np.isclose(OLD.W, 0.0) & np.isclose(OLD.eta, 0.0))]
    ALL = pd.concat([OLD.assign(batch="old"), N[keep].assign(batch="new")], ignore_index=True)
    ALL.sort_values(["W", "eta", "r"]).to_csv(OUT / f"allruns_L{L}_r0-9.csv", index=False)

    def get(W, eta, col, rs):
        g = ALL[np.isclose(ALL.W, W) & np.isclose(ALL.eta, eta) & ALL.r.isin(rs)]
        return g.set_index("r")[col]
    RS_ALL = RS_OLD + RS_NEW
    MAPN = map_rows(ALL, RS_NEW, clean); MAPN.to_csv(OUT / f"map_L{L}_new.csv", index=False)
    MAPA = map_rows(ALL, RS_ALL, clean); MAPA.to_csv(OUT / f"map_L{L}_all.csv", index=False)
    MAPO = map_rows(ALL, RS_OLD, clean)
    mpn = lambda W, eta: MAPN[np.isclose(MAPN.W, W) & np.isclose(MAPN.eta, eta)].iloc[0]   # noqa: E731
    mpa = lambda W, eta: MAPA[np.isclose(MAPA.W, W) & np.isclose(MAPA.eta, eta)].iloc[0]   # noqa: E731
    mpo = lambda W, eta: MAPO[np.isclose(MAPO.W, W) & np.isclose(MAPO.eta, eta)].iloc[0]   # noqa: E731
    PA = pd.DataFrame(paired_rows(get, "old", RS_OLD) + paired_rows(get, "new", RS_NEW) + paired_rows(get, "all", RS_ALL)); PA.to_csv(OUT / f"paired_L{L}_r.csv", index=False)
    pa = lambda s, col, W, eta, lab: PA[(PA["sample"] == s) & (PA.quantity == col) & np.isclose(PA.W, W) & np.isclose(PA.eta, eta) & (PA.comparison == lab)].iloc[0]   # noqa: E731

    # ---- consistency of the two batches (independent landscapes)
    cons = []
    for (q, W, eta, lab), g in PA[PA["sample"].isin(["old", "new"])].groupby(["quantity", "W", "eta", "comparison"]):
        o_, n_ = g[g["sample"] == "old"].iloc[0], g[g["sample"] == "new"].iloc[0]
        den = np.sqrt(np.nan_to_num(o_.se) ** 2 + np.nan_to_num(n_.se) ** 2)
        cons.append({"kind": "paired difference", "quantity": q, "W": W, "eta": eta, "comparison": lab, "old": o_.mean_diff, "old_se": o_.se, "new": n_.mean_diff, "new_se": n_.se,
                     "new_minus_old": n_.mean_diff - o_.mean_diff, "z": (n_.mean_diff - o_.mean_diff) / den if den > 0 else np.nan})
    for col in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "A", "S5", "dS5", "F155", "con_td_T3"):
        for W, eta in COMBOS:
            o_, n_ = mpo(W, eta), mpn(W, eta)
            den = np.sqrt(np.nan_to_num(o_[col + "_se"]) ** 2 + np.nan_to_num(n_[col + "_se"]) ** 2)
            cons.append({"kind": "grid-point mean", "quantity": col, "W": W, "eta": eta, "comparison": "", "old": o_[col], "old_se": o_[col + "_se"], "new": n_[col], "new_se": n_[col + "_se"],
                         "new_minus_old": n_[col] - o_[col], "z": (n_[col] - o_[col]) / den if den > 0 else np.nan})
    CONS = pd.DataFrame(cons); CONS.to_csv(OUT / f"consistency_L{L}.csv", index=False)

    # ---- fullest-bond filling at the last time the dense PEPS passes the pair criterion (prediction N8)
    fg = []
    for W, eta in COMBOS:
        g = N[np.isclose(N.W, W) & np.isclose(N.eta, eta)]; u = g[~g.cens_evo_pair]
        fg.append({"W": W, "eta": eta, "family": family(W, eta), "n_runs": len(g), "n_broken": len(u), "t_g_mean": float(u.t_evo_pair.mean()) if len(u) else np.nan,
                   "fill_mean": float(u.tg_bond_fill_max_good.mean()) if len(u) else np.nan, "fill_sd": float(u.tg_bond_fill_max_good.std(ddof=1)) if len(u) > 1 else np.nan,
                   "fill_min": float(u.tg_bond_fill_max_good.min()) if len(u) else np.nan, "fill_max": float(u.tg_bond_fill_max_good.max()) if len(u) else np.nan,
                   "H1_mean": float((u.tg_dS_max_good / (L * np.log(D))).mean()) if len(u) else np.nan,
                   "in_range": bool(FILL_LO <= u.tg_bond_fill_max_good.mean() <= FILL_HI) if len(u) >= 2 else None})
    FG = pd.DataFrame(fg); FG.to_csv(OUT / f"fill_groups_L{L}_new.csv", index=False)

    # ---- the pre-registered predictions N1-N8 (report/D_mix_plan2.md section 4), from the new landscapes only
    pred = []
    for W in WS:
        for eta in (4.0, 16.0):
            mid = 0.5 * (mpn(0.0, eta).t_tot_loop_pair + mpn(W, 0.0).t_tot_loop_pair); val = mpn(W, eta).t_tot_loop_pair
            pred.append({"prediction": "N1a", "W": W, "eta": eta, "value": val, "reference": mid, "criterion": "mean T_pair > midpoint of the two pure values", "holds": bool(val > mid),
                         "detail": f"on-site only {mpn(0.0, eta).t_tot_loop_pair:.2f}, coupling only {mpn(W, 0.0).t_tot_loop_pair:.2f}"})
    for W in (0.25, 0.5):
        x = pa("new", "t_tot_loop_pair", W, 4.0, "minus_onsite_only")
        pred.append({"prediction": "N1b", "W": W, "eta": 4.0, "value": x.mean_diff, "reference": 1.0, "criterion": "|paired mean of T_pair(W, 4) - T_pair(0, 4)| <= 1.0", "holds": bool(abs(x.mean_diff) <= 1.0), "detail": f"SE {x.se:.2f}, n {int(x.n)}"})
        c_on, c_mix = get(0.0, 16.0, "cens_tot_loop_pair", RS_NEW).astype(bool), get(W, 16.0, "cens_tot_loop_pair", RS_NEW).astype(bool)
        lost = int((c_on & ~c_mix.reindex(c_on.index)).sum())
        pred.append({"prediction": "N1c", "W": W, "eta": 16.0, "value": lost, "reference": 1, "criterion": "of the landscapes that never violate with on-site disorder only, at most one violates when coupling disorder is added",
                     "holds": bool(lost <= 1), "detail": f"on-site only never violates in {int(c_on.sum())} of {len(c_on)}; with coupling disorder {int(c_mix.sum())} of {len(c_mix)}"})
    for W in WS:
        a1, a4, a16, a0 = (mpn(W, e).A for e in (1.0, 4.0, 16.0, 0.0))
        pred.append({"prediction": "N2", "W": W, "eta": np.nan, "value": a16, "reference": 0.5 * a0, "criterion": "A(W,16) < A(W,4) < A(W,1) and A(W,16) <= A(W,0)/2", "holds": bool(a16 < a4 < a1 and a16 <= 0.5 * a0),
                     "detail": f"A(W, 0 / 1 / 4 / 16) = {a0:.3f} / {a1:.3f} / {a4:.3f} / {a16:.3f}"})
    for W in WS:
        for eta in (4.0, 16.0):
            x = pa("new", "dS5", W, eta, "minus_onsite_only"); raw = pa("new", "S5", W, eta, "minus_onsite_only")
            pred.append({"prediction": "N3", "W": W, "eta": eta, "value": x.mean_diff, "reference": 0.0, "criterion": "paired mean of dS(5; W, eta) - dS(5; 0, eta) <= 0", "holds": bool(x.mean_diff <= 0.0),
                         "detail": f"SE {x.se:.2f}; raw S_half(5) difference {raw.mean_diff:+.2f} ± {raw.se:.2f} (original criterion <= +0.3: {'holds' if raw.mean_diff <= 0.3 else 'fails'})"})
    for eta in (4.0, 16.0):
        mid = 0.5 * (mpn(0.0, eta).t_tot_loop_all + mpn(0.25, 0.0).t_tot_loop_all); val = mpn(0.25, eta).t_tot_loop_all
        pred.append({"prediction": "N4", "W": 0.25, "eta": eta, "value": val, "reference": mid, "criterion": "mean T_all > midpoint of the two pure values", "holds": bool(val > mid),
                     "detail": f"on-site only {mpn(0.0, eta).t_tot_loop_all:.2f}, coupling only {mpn(0.25, 0.0).t_tot_loop_all:.2f}"})
    nlp = int(N.late_primary.sum()); nl0 = int(N.late_R0.sum()); worst0 = float((-N.margin_R0[N.late_R0]).max()) if nl0 else 0.0; worstp = float((-N.margin_primary[N.late_primary]).max()) if nlp else 0.0
    pred.append({"prediction": "N5a", "W": np.nan, "eta": np.nan, "value": nlp, "reference": 0, "criterion": "primary rule never later than T_pair", "holds": bool(nlp == 0), "detail": f"{len(N)} runs; largest lateness {worstp:.2f}"})
    pred.append({"prediction": "N5b", "W": np.nan, "eta": np.nan, "value": nl0, "reference": 4, "criterion": "on-site pair rule late in at most 4 runs and by at most 0.10", "holds": bool(nl0 <= 4 and worst0 <= 0.10 + 1e-9), "detail": f"{len(N)} runs; largest lateness {worst0:.2f}"})
    d6 = [pa("new", "t_con_loop_pair", W, 1.0, "minus_onsite_only") for W in WS]
    pred.append({"prediction": "N6", "W": np.nan, "eta": 1.0, "value": int(sum(x.mean_diff < -0.5 for x in d6)), "reference": 2, "criterion": "contraction break time at eta = 1: paired mean difference negative for all three W and below -0.5 for at least two",
                 "holds": bool(all(x.mean_diff < 0 for x in d6) and sum(x.mean_diff < -0.5 for x in d6) >= 2), "detail": " / ".join(f"{x.mean_diff:+.2f} ± {x.se:.2f}" for x in d6)})
    for eta in (1.0, 4.0):
        g = N[(N.family == "결합 + on-site") & np.isclose(N.eta, eta)]; k = int((g.order == "시간진화").sum())
        pred.append({"prediction": "N7", "W": np.nan, "eta": eta, "value": k, "reference": 10, "criterion": "mixed family: evolution breaks first in at least 10 of 15 runs", "holds": bool(k >= 10),
                     "detail": " / ".join(f"{o} {int((g.order == o).sum())}" for o in ORDERS) + f" (n {len(g)})"})
    g = N[N.family == "결합만"]; k = int((g.order == "수축").sum())
    pred.append({"prediction": "N7", "W": np.nan, "eta": 0.0, "value": k, "reference": 8, "criterion": "coupling only: contraction breaks first in at least 8 of 15 runs", "holds": bool(k >= 8),
                 "detail": " / ".join(f"{o} {int((g.order == o).sum())}" for o in ORDERS) + f" (n {len(g)})"})
    elig = FG[FG.n_broken >= 2]; n_out = int((~elig.in_range.astype(bool)).sum())
    pred.append({"prediction": "N8", "W": np.nan, "eta": np.nan, "value": n_out, "reference": 1, "criterion": f"group means of the fullest-bond filling at the break within {FILL_LO}-{FILL_HI}; wrong if two or more groups fall outside",
                 "holds": bool(n_out <= 1), "detail": f"{len(elig)} groups with at least two broken runs; means {elig.fill_mean.min():.3f}-{elig.fill_mean.max():.3f}" if len(elig) else "no eligible group"})
    PR = pd.DataFrame(pred); PR.to_csv(OUT / f"pred_L{L}_new.csv", index=False)

    # ---- rules on the new landscapes (thresholds unchanged), by family and in total
    rr = []
    for fam, g in [("전체", N)] + [(f, N[N.family == f]) for f in ("결합 + on-site", "결합만", "on-site만")]:
        unc = g[~g.cens_tot_loop_pair]
        for nm, lab in RULE_NAMES:
            late = g[g[f"late_{nm}"]]; full = g[g[f"t_{nm}"] >= 10.0 - 1e-9]
            rr.append({"family": fam, "rule": nm, "label": lab, "n_runs": len(g), "n_late": len(late), "max_lateness": float((-late[f"margin_{nm}"]).max()) if len(late) else 0.0,
                       "n_rule_to_tmax": len(full), "n_rule_to_tmax_actual_censored": int(full.cens_tot_loop_pair.sum()), "t_rule_median": float(g[f"t_{nm}"].median()) if len(g) else np.nan,
                       "t_rule_min": float(g[f"t_{nm}"].min()) if len(g) else np.nan, "n_actual_uncensored": len(unc),
                       "margin_unc_min": float(unc[f"margin_{nm}"].min()) if len(unc) else np.nan, "margin_unc_median": float(unc[f"margin_{nm}"].median()) if len(unc) else np.nan,
                       "margin_unc_max": float(unc[f"margin_{nm}"].max()) if len(unc) else np.nan,
                       "max_dF_within": float(g[f"max_dF_within_{nm}"].max()) if len(g) else np.nan, "max_td_within": float(g[f"max_td_within_{nm}"].max()) if len(g) else np.nan})
    RU = pd.DataFrame(rr); RU.to_csv(OUT / f"rules_L{L}_new.csv", index=False)
    RE = pd.crosstab([N.family, N.W, N.eta], N.ended_by).reset_index(); RE.to_csv(OUT / f"rule_end_L{L}_new.csv", index=False)

    # ---- cost
    rss = read_rss(PM / "logs/rss_new.log"); cost = N[["family", "W", "eta", "r", "wall_hours"]].copy(); sysmem = []
    if len(rss):
        pk = (rss.groupby(["W", "eta", "r"]).kB.max() / 2 ** 20).rename("peak_GiB").reset_index(); ns = rss.groupby(["W", "eta", "r"]).size().rename("n_samples").reset_index()
        cost = cost.merge(pk, on=["W", "eta", "r"], how="left").merge(ns, on=["W", "eta", "r"], how="left")
    lp = PM / "logs/rss_new.log"
    if lp.exists():
        for line in lp.read_text().splitlines():
            m = re.match(r"(\S+) system MemAvailable_kB (\d+) nproc (\d+)", line)
            if m:
                sysmem.append({"utc": m.group(1), "avail_GiB": int(m.group(2)) / 2 ** 20, "nproc": int(m.group(3))})
    SM = pd.DataFrame(sysmem); cost.to_csv(OUT / f"cost_L{L}_new.csv", index=False)
    drv = {}
    lg = PM / "logs/L4_new.log"
    if lg.exists():
        txt = lg.read_text()
        for key, pat in (("start", "start on"), ("exact_done", "exact done"), ("peps_done", "PEPS runs done"), ("all_done", "ALL DONE")):
            m = re.search(r"\[(\S+)\] [^\n]*" + pat, txt)
            if m:
                drv[key] = m.group(1)
        drv["n_failed"] = len(re.findall(r"^FAILED", txt, flags=re.M)) + len(re.findall(r"^(compare failed|missing PEPS file)", txt, flags=re.M))
        drv["exact_wall"] = [float(x) for x in re.findall(r"^hx0\.5 [^\n]*wall ([\d.]+)s", txt, flags=re.M)]; drv["exact0_wall"] = [float(x) for x in re.findall(r"^hx0 [^\n]*wall ([\d.]+)s", txt, flags=re.M)]

    # ================================================================= summary
    lines = [f"# 결합 + on-site 무질서 4×4 (D = {D}): 새 지형 r 5..9와 열 지형 합친 분석 (scripts/mechanism_mix2.py; 계획과 사전 예측 report/D_mix_plan2.md)\n",
             f"새 실행 {len(N)}건(함께 {int((N.family == '결합 + on-site').sum())}, 결합만 {int((N.family == '결합만').sum())}, on-site만 {int((N.family == 'on-site만').sum())})" + (f"; **누락 {len(missing)}건: {missing}**" if missing else "") + ". "
             "표의 값은 지형별 평균 ± 표준오차; 괄호 = t = 10까지 기준을 안 어긴 실행 수(10으로 셈).\n"]
    if sc is not None:
        lines.append(f"자기 점검: r 0..4의 함께 넣은 {sc['n_mixed']}건과 결합만 {sc['n_bond_only']}건을 이 스크립트의 경로로 다시 계산해 저장된 표와 견줌 — 최대 차이 {sc['max_abs_diff']:.1e}, 어긋난 열 {sc['mismatched'] if sc['mismatched'] else '없음'}.\n")
    fe = N.hx0_field_effect.dropna()
    lines.append(f"h_x = 0에서 on-site 장이 쌍 fidelity를 바꾸지 않음: 최대 차이 {fe.max():.1e} ({len(fe)}건). loop 보정이 정의되지 않은 출력 시각: 쌍 RDM {int(N.n_loop_failed_pair.sum())}개, 네 영역 중 하나라도 {int(N.n_loop_failed_any.sum())}개({int((N.n_loop_failed_any > 0).sum())}개 실행; t = 0에서 {int(N.n_undef_at_t0.sum())}개); "
                 f"정의되지 않은 값만으로 첫 위반이 정해진 실행: 쌍 기준 {int(N.tpair_first_violation_undefined.sum())}건, 4-사이트 포함 기준 {int(N.tall_first_violation_undefined.sum())}건. BP 미수렴 {int(N.n_bp_unconverged.sum())}개. "
                 f"t ≤ 1의 PEPS–정확 쌍 trace distance 최대: " + ", ".join(f"η = {e:g}: {N[np.isclose(N.eta, e)].early_td_evo.max():.1e}" for e in (0.0,) + ETAS) + ".\n")

    def table(MAP, col, title, nd=2, cen=True):
        mp = lambda W, eta: MAP[np.isclose(MAP.W, W) & np.isclose(MAP.eta, eta)].iloc[0]   # noqa: E731
        out = [f"### {title}\n", "| W \\ η | " + " | ".join(f"{e:g}" for e in (0.0,) + ETAS) + " |", "|---|" + "---|" * (len(ETAS) + 1)]
        for W in (0.0,) + WS:
            cells = []
            for eta in (0.0,) + ETAS:
                x = mp(W, eta); c = f" ({int(x[col + '_censored'])})" if cen and x.get(col + "_censored", 0) else ""
                cells.append(fmt(x[col], x[col + "_se"], nd) + c)
            out.append(f"| {W:g} | " + " | ".join(cells) + " |")
        return out + [""]
    TABS = (("t_tot_loop_pair", "쌍 신뢰 시각 T_pair", 2, True), ("t_tot_loop_all", "4-사이트 포함 신뢰 시각 T_all", 2, True), ("t_evo_pair", "시간진화 오차의 깨짐 시각 (쌍)", 2, True),
            ("t_con_loop_pair", "loop 보정 수축 오차의 깨짐 시각 (쌍)", 2, True), ("con_td_T3", "loop 보정 쌍 수축 오차, t ≤ 3 최댓값", 4, False), ("A", "교환 극한과의 차이 A (정확 계산)", 3, False),
            ("S5", "반분할 엔트로피 S_half(5) (정확 계산)", 2, False), ("dS5", "초과 얽힘 dS(5) = S_half(5) − S0(5)", 2, False), ("F155", "쌍 fidelity F(1.55) (정확 계산)", 3, False), ("F0_155", "교환 극한 F0(1.55)", 3, False))
    for MAP, ttl in ((MAPN, "새 지형 r 5..9 (n = 5)"), (MAPA, "열 지형 r 0..9 (n = 10)")):
        lines.append(f"## 지도: {ttl}\n")
        for col, t_, nd, cen in TABS:
            lines += table(MAP, col, t_, nd, cen)
        mp = lambda W, eta, MAP=MAP: MAP[np.isclose(MAP.W, W) & np.isclose(MAP.eta, eta)].iloc[0]   # noqa: E731
        lines += ["### 먼저 깨진 채널 (0.05 격자; 시간진화 / 수축 / 동시 / 둘 다 검열)\n", "| W \\ η | " + " | ".join(f"{e:g}" for e in (0.0,) + ETAS) + " |", "|---|" + "---|" * (len(ETAS) + 1)]
        for W in (0.0,) + WS:
            lines.append(f"| {W:g} | " + " | ".join(" / ".join(str(int(mp(W, eta)['order_' + k])) for k in ORDERS) for eta in (0.0,) + ETAS) + " |")
        lines.append("")

    lines += ["## 지형별 쌍 신뢰 시각, r 0..9 (* = t = 10까지 안 어김)\n", "| W | η | " + " | ".join(f"r = {r}" if r == 0 else str(r) for r in RS_ALL) + " |", "|---|---|" + "---|" * len(RS_ALL)]
    for W in (0.0,) + WS:
        for eta in (0.0,) + ETAS:
            if W == 0 and eta == 0:
                continue
            v, c = get(W, eta, "t_tot_loop_pair", RS_ALL), get(W, eta, "cens_tot_loop_pair", RS_ALL)
            lines.append(f"| {W:g} | {eta:g} | " + " | ".join((f"{v[r]:.2f}" + ("*" if bool(c[r]) else "")) if r in v.index else "–" for r in RS_ALL) + " |")

    names = {"t_tot_loop_pair": "T_pair", "t_tot_loop_all": "T_all", "t_evo_pair": "시간진화 (쌍)", "t_con_loop_pair": "수축 loop (쌍)", "S5": "S_half(5)", "dS5": "dS(5)", "A": "A", "con_td_T3": "수축 오차 t ≤ 3"}
    lines += ["", "## 같은 지형의 짝지은 차이: r 0..4 / r 5..9 / 열 지형 (평균 ± SE; 대괄호 = 95% 구간, t 분포; 중괄호 = 두 쪽이 다 검열된 실행 수)\n",
              "| 양 | 비교 | W | η | r 0..4 (n = 5) | r 5..9 (n = 5) | r 0..9 (n = 10) |", "|---|---|---|---|---|---|---|"]
    for col in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "S5", "dS5", "A", "con_td_T3"):
        nd = 2 if col.startswith("t_") or col in ("S5", "dS5") else (3 if col == "A" else 4)
        for lab, txt in (("minus_onsite_only", "− on-site만"), ("minus_bond_only", "− 결합만")) + ((("minus_midpoint", "− 중간값"),) if col in ("t_tot_loop_pair", "t_tot_loop_all") else ()):
            for W in WS:
                for eta in ETAS:
                    cells = []
                    for s in ("old", "new", "all"):
                        x = pa(s, col, W, eta, lab)
                        cells.append(f"{fmt(x.mean_diff, x.se, nd, sign=True)}" + (f" [{x.ci95_lo:+.{nd}f}, {x.ci95_hi:+.{nd}f}]" if s == "all" else "") + (f" {{{int(x.both_censored)}}}" if np.isfinite(x.both_censored) and x.both_censored else ""))
                    lines.append(f"| {names[col]} | {txt} | {W:g} | {eta:g} | " + " | ".join(cells) + " |")

    big = CONS[CONS.z.abs() > 2]
    lines += ["", "## 두 표본(r 0..4, r 5..9)의 일치 (계획서 5절: 같은 양의 평균이 두 표준오차 넘게 다르면 적는다)\n",
              f"견준 항목 {len(CONS)}개(짝지은 차이 {int((CONS.kind == 'paired difference').sum())}, 격자점 평균 {int((CONS.kind == 'grid-point mean').sum())}) 가운데 |z| > 2인 항목 {len(big)}개.\n"]
    if len(big):
        lines += ["| 종류 | 양 | W | η | 비교 | r 0..4 | r 5..9 | 차이 | z |", "|---|---|---|---|---|---|---|---|---|"]
        for x in big.sort_values("z", key=np.abs, ascending=False).itertuples():
            lines.append(f"| {x.kind} | {x.quantity} | {x.W:g} | {x.eta:g} | {x.comparison} | {x.old:.3f} ± {x.old_se:.3f} | {x.new:.3f} ± {x.new_se:.3f} | {x.new_minus_old:+.3f} | {x.z:+.1f} |")

    lines += ["", "## 사전 예측의 대조 (계획서 4절; 새 지형 r 5..9만; 정식 검정이 아니다)\n", "| 예측 | W | η | 기준 | 값 | 기준값 | 맞음 | 비고 |", "|---|---|---|---|---|---|---|---|"]
    for x in PR.itertuples():
        w = "–" if not np.isfinite(x.W) else f"{x.W:g}"; e = "–" if not np.isfinite(x.eta) else f"{x.eta:g}"
        lines.append(f"| {x.prediction} | {w} | {e} | {x.criterion} | {x.value:.3f} | {x.reference:.3f} | {'예' if x.holds else '**아니오**'} | {x.detail} |")
    lines.append("\n예측별 맞은 수: " + "; ".join(f"{k} {int(g.holds.sum())}/{len(g)}" for k, g in PR.groupby("prediction")) + ".")

    lines += ["", "## 규칙 (문턱 그대로) 대 측정한 쌍 신뢰 시각: 새 지형 75건\n",
              "| 계열 | 규칙 | 늦은 실행 (가장 늦은 정도) | 규칙이 t = 10까지 통과 (그중 실제로도 안 어김) | 규칙 시각 중앙값 [최소] | 여유 = 실제 − 규칙 (실제가 10 전에 끝난 실행): 최소 / 중앙값 / 최대 | 규칙 시각 안의 실제 오차: 최대 \\|ΔF\\| / 거리 |", "|---|---|---|---|---|---|---|"]
    for x in RU.itertuples():
        lines.append(f"| {x.family} | {x.label} | {x.n_late} / {x.n_runs} ({x.max_lateness:.2f}) | {x.n_rule_to_tmax} ({x.n_rule_to_tmax_actual_censored}) | {x.t_rule_median:.2f} [{x.t_rule_min:.2f}] | "
                     f"{x.margin_unc_min:+.2f} / {x.margin_unc_median:+.2f} / {x.margin_unc_max:+.2f} (n {x.n_actual_uncensored}) | {x.max_dF_within:.4f} / {x.max_td_within:.4f} |")
    late = N[N.late_R0 | N.late_R1 | N.late_R2 | N.late_primary]
    lines.append("\n늦은 실행: " + ("; ".join(f"W = {x.W:g} η = {x.eta:g} r = {x.r}: 실제 {x.t_tot_loop_pair:.2f}, on-site 쌍 규칙 {x.t_R0:.2f}, 조인 쌍 규칙 {x.t_R1:.2f}, 가장 찬 bond 규칙 {x.t_R2:.2f}, 주 규칙 {x.t_primary:.2f} (끝낸 조건: {x.ended_by})" for x in late.itertuples()) if len(late) else "없음") + ".")
    lines += ["", "주 규칙을 끝낸 조건 (실행 수):\n", "| 계열 | W | η | " + " | ".join(c for c in RE.columns if c not in ("family", "W", "eta")) + " |", "|---|---|---|" + "---|" * (len(RE.columns) - 3)]
    for x in RE.itertuples(index=False):
        d = dict(zip(RE.columns, x))
        lines.append(f"| {d['family']} | {d['W']:g} | {d['eta']:g} | " + " | ".join(str(int(v)) for k, v in d.items() if k not in ("family", "W", "eta")) + " |")
    lines += ["", "주 규칙 시각과 측정한 쌍 신뢰 시각 (지형 r별; 규칙 / 실제, * = 끝까지 안 어김):\n", "| W | η | " + " | ".join(f"r = {r}" if r == RS_NEW[0] else str(r) for r in RS_NEW) + " |", "|---|---|" + "---|" * len(RS_NEW)]
    for W, eta in sorted(COMBOS):
        g = N[np.isclose(N.W, W) & np.isclose(N.eta, eta)].set_index("r")
        lines.append(f"| {W:g} | {eta:g} | " + " | ".join((f"{g.t_primary[r]:.2f} / {g.t_tot_loop_pair[r]:.2f}" + ("*" if bool(g.cens_tot_loop_pair[r]) else "")) if r in g.index else "–" for r in RS_NEW) + " |")

    lines += ["", "## 깨지는 시각의 지표: 새 지형 (PEPS 상태의 쌍 기준이 마지막으로 통과한 시각 t_g; 검열 제외)\n",
              "| 계열 | W | η | 깨진 실행 | t_g 평균 | 가장 찬 bond의 채움: 평균 ± 표본 sd [최소, 최대] | 반분할 초과의 누적 최대 ÷ L ln D | N8 범위 안 |", "|---|---|---|---|---|---|---|---|"]
    for x in FG.sort_values(["W", "eta"]).itertuples():
        if x.n_broken:
            lines.append(f"| {x.family} | {x.W:g} | {x.eta:g} | {x.n_broken} / {x.n_runs} | {x.t_g_mean:.2f} | {x.fill_mean:.3f}" + (f" ± {x.fill_sd:.3f}" if np.isfinite(x.fill_sd) else "") + f" [{x.fill_min:.3f}, {x.fill_max:.3f}] | {x.H1_mean:.3f} | "
                         + ("–" if x.in_range is None else ("예" if x.in_range else "**아니오**")) + " |")
        else:
            lines.append(f"| {x.family} | {x.W:g} | {x.eta:g} | 0 / {x.n_runs} | – | – | – | – |")
    u = N[~N.cens_evo_pair]; cn = N[N.cens_evo_pair]
    lines.append(f"\n깨진 {len(u)}건의 t_g에서 채움은 실행별 {u.tg_bond_fill_max_good.min():.3f}–{u.tg_bond_fill_max_good.max():.3f} (중앙값 {u.tg_bond_fill_max_good.median():.3f}); "
                 + (f"끝까지 안 깨진 {len(cn)}건이 t ≤ 10에서 닿은 최댓값은 {cn.fill_max_all_t.min():.3f}–{cn.fill_max_all_t.max():.3f} (중앙값 {cn.fill_max_all_t.median():.3f})." if len(cn) else "끝까지 안 깨진 실행 없음."))

    bad_runs = N[N.n_loop_failed_any > 0]
    if len(bad_runs):
        lines += ["", "## loop 보정 RDM이 정의되지 않은 실행\n", "| W | η | r | 3-사이트 | 2×2 | 4-사이트 줄 | 처음 정의되지 않은 시각 | T_all | T_pair |", "|---|---|---|---|---|---|---|---|---|"]
        for x in bad_runs.itertuples():
            lines.append(f"| {x.W:g} | {x.eta:g} | {x.r} | {x.n_undef_tri} | {x.n_undef_plaq} | {x.n_undef_line4} | {x.first_undef_t:.2f} | {x.t_tot_loop_all:.2f} | {x.t_tot_loop_pair:.2f} |")

    lines += ["", "## 비용\n"]
    if drv.get("start"):
        lines.append(f"드라이버(UTC): 시작 {drv.get('start')}, 정확 계산 끝 {drv.get('exact_done')}, PEPS 끝 {drv.get('peps_done')}, 비교까지 끝 {drv.get('all_done')}; 로그의 실패 줄 {drv.get('n_failed')}개. "
                     + (f"정확 계산 실행당 {min(drv['exact_wall']):.0f}–{max(drv['exact_wall']):.0f} s (h_x = 0.5, {len(drv['exact_wall'])}건), {min(drv['exact0_wall']):.0f}–{max(drv['exact0_wall']):.0f} s (h_x = 0, {len(drv['exact0_wall'])}건)." if drv.get("exact_wall") else "") + "\n")
    lines.append(f"PEPS 실행당 벽시계 시간: 최소 {cost.wall_hours.min():.2f}, 중앙값 {cost.wall_hours.median():.2f}, 최대 {cost.wall_hours.max():.2f} h; 합 {cost.wall_hours.sum():.1f} 프로세스·시간 ({len(cost)}건).\n")
    if "peak_GiB" in cost:
        lines.append(f"프로세스별 최대 상주 메모리(VmHWM 표본의 최댓값; kB는 1024 바이트): 최소 {cost.peak_GiB.min():.2f}, 중앙값 {cost.peak_GiB.median():.2f}, 최대 {cost.peak_GiB.max():.2f} GiB (표본이 있는 {int(cost.peak_GiB.notna().sum())}건).\n")
        lines += ["| 계열 | 실행 수 | 벽시계 시간 (h): 최소–최대 | 최대 메모리 (GiB): 최소 / 중앙값 / 최대 |", "|---|---|---|---|"]
        for fam, g in cost.groupby("family"):
            lines.append(f"| {fam} | {len(g)} | {g.wall_hours.min():.2f}–{g.wall_hours.max():.2f} | {g.peak_GiB.min():.2f} / {g.peak_GiB.median():.2f} / {g.peak_GiB.max():.2f} |")
    if len(SM):
        k = SM.avail_GiB.idxmin()
        lines.append(f"\n기계 전체의 사용 가능 메모리(MemAvailable, 2분 간격 표본 {len(SM)}개): 최소 {SM.avail_GiB.min():.1f} GiB ({SM.utc[k]}, 그때 PEPS 프로세스 {int(SM.nproc[k])}개); 표본에서 본 동시 프로세스 수의 최댓값 {int(SM.nproc.max())}.")

    # ---- figure: the pooled map, same design as X1 (one-hue ramp for W, grey reference for W = 0)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        COL = {0.0: "#8a8a86", 0.25: "#86b6ef", 0.5: "#2a78d6", 1.0: "#104281"}; MK = {0.0: "o", 0.25: "s", 0.5: "^", 1.0: "D"}
        INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
        plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
        fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.8))
        etas_all = (0.0,) + ETAS; xs = np.arange(len(etas_all)); off = {0.0: -0.12, 0.25: -0.04, 0.5: 0.04, 1.0: 0.12}

        def style(ax, title):
            ax.set_title(title, fontsize=10.5, loc="left", color=INK); ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

        def series(ax, col):
            for W in (0.0,) + WS:
                y = [mpa(W, e)[col] for e in etas_all]; s = [np.nan_to_num(mpa(W, e)[col + "_se"]) for e in etas_all]
                ax.errorbar(xs + off[W], y, yerr=s, color=COL[W], marker=MK[W], markersize=8, markeredgecolor="white", markeredgewidth=1.3, linewidth=2, elinewidth=1, capsize=2.5,
                            label=("on-site disorder only (W = 0)" if W == 0 else f"coupling disorder W = {W:g}"), zorder=3)
            ax.set_xticks(xs); ax.set_xticklabels([f"{e:g}" for e in etas_all]); ax.set_xlabel("on-site disorder strength η")

        ax = axs[0, 0]; series(ax, "t_tot_loop_pair"); style(ax, "(a) pair trust time T_pair (loop-corrected PEPS against exact)")
        ax.set_ylabel("t J"); ax.set_ylim(0, 10.9); ax.legend(fontsize=8.5, frameon=False, loc="upper left")
        nc = [int(mpa(W, 16.0).t_tot_loop_pair_censored) for W in (0.0,) + WS]
        ax.text(3.25, 0.45, f"at η = 16: {min(nc)}" + (f"–{max(nc)}" if max(nc) != min(nc) else "") + " of 10 runs never violate\nup to t = 10 (counted as 10)", fontsize=8.5, color=MUTED, va="bottom", ha="right")

        ax = axs[0, 1]; style(ax, "(b) change of T_pair when coupling disorder is added (same landscape)")
        ax.axhspan(-1.0, 1.0, color="#f0efec", zorder=0); ax.axhline(0.0, color=MUTED, linewidth=0.8, zorder=1)
        xe = np.arange(len(ETAS)); o3 = {0.25: -0.2, 0.5: 0.0, 1.0: 0.2}; ymin, ymax = -2.1, 2.4
        for W in WS:
            for i, eta in enumerate(ETAS):
                for rs, filled in ((RS_OLD, True), (RS_NEW, False)):
                    d = (get(W, eta, "t_tot_loop_pair", rs) - get(0.0, eta, "t_tot_loop_pair", rs)).dropna().values
                    ymin, ymax = min(ymin, d.min() - 0.3) if len(d) else ymin, max(ymax, d.max() + 0.6) if len(d) else ymax
                    ax.plot(np.full(len(d), xe[i] + o3[W] + (-0.045 if filled else 0.045)) + np.linspace(-0.03, 0.03, len(d)), d, linestyle="none", marker=MK[W], markersize=4.5, color=COL[W], alpha=0.6,
                            markerfacecolor=(COL[W] if filled else "white"), markeredgecolor=COL[W], markeredgewidth=0.9, zorder=2)
                x = pa("all", "t_tot_loop_pair", W, eta, "minus_onsite_only")
                ax.errorbar([xe[i] + o3[W]], [x.mean_diff], yerr=[x.se], color=COL[W], marker=MK[W], markersize=9, markeredgecolor="white", markeredgewidth=1.3, elinewidth=1.2, capsize=3, zorder=4, label=(f"W = {W:g}" if i == 0 else None))
        ax.set_xticks(xe); ax.set_xticklabels([f"{e:g}" for e in ETAS]); ax.set_xlabel("on-site disorder strength η"); ax.set_ylabel("T_pair(W, η) − T_pair(0, η)")
        ymax = max(ymax + 0.9, 3.3); ymin = min(ymin, -2.6)
        ax.set_xlim(-0.5, 2.6); ax.set_ylim(ymin, ymax)
        ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=3, title="small marks: the landscapes (filled r 0–4, open r 5–9); large: mean of 10 ± SE", title_fontsize=8.5)
        ax.text(-0.46, ymin + 0.12, "shaded band: ±1.0, the tolerance\nset in advance for the mean at η = 4,\nW ≤ 0.5 (each batch of five)", fontsize=8, color=MUTED, va="bottom", ha="left")
        lost = sorted({int(r) for W in WS for r in RS_ALL if bool(get(0.0, 16.0, "cens_tot_loop_pair", RS_ALL)[r]) and not bool(get(W, 16.0, "cens_tot_loop_pair", RS_ALL)[r])})
        if lost:
            ax.text(2.56, -1.7, "η = 16, landscape r = " + ", ".join(str(r) for r in lost) + ": never violates\nwith on-site disorder only, violates\nbefore t = 10 once W is added", fontsize=8, color=MUTED, va="top", ha="right")

        ax = axs[1, 0]; series(ax, "t_tot_loop_all"); style(ax, "(c) trust time including the 3- and 4-site regions, T_all"); ax.set_ylabel("t J"); ax.set_ylim(0, 10.9)
        ax = axs[1, 1]; series(ax, "A"); style(ax, "(d) distance from the commuting limit, time average of |F − F0| (exact)"); ax.set_ylabel("mean |F − F0| over t ≤ 10"); ax.set_ylim(0, 0.31)
        fig.suptitle(f"4×4 lattice, bond dimension D = {D}: coupling disorder W together with on-site disorder η  (means over the same 10 landscapes ± SE)", fontsize=11.5, x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(ROOT / "report/figures/X2_mix_map_L4_n10.png", dpi=150, facecolor="white"); plt.close(fig)
        lines.append("\n그림: report/figures/X2_mix_map_L4_n10.png")
        ref = OUT / f"perrun_L{L}_r0-4ref.csv"
        if ref.exists():      # r 0..4 of all three families through the same code path (scratch/rules_reference_r0-4.py)
            O = pd.read_csv(ref)
            FCOL = {"결합 + on-site": "#2a78d6", "결합만": "#eb6834", "on-site만": "#1baf7a"}; FMK = {"결합 + on-site": "o", "결합만": "s", "on-site만": "^"}
            FLAB = {"결합 + on-site": "coupling + on-site disorder", "결합만": "coupling disorder only", "on-site만": "on-site disorder only"}
            fig, axs = plt.subplots(1, 2, figsize=(12.5, 6.0), sharex=True, sharey=True)
            for ax, nm, ttl in ((axs[0], "R0", "(a) on-site pair rule (thresholds 1e−4, 0.075)"), (axs[1], "primary", "(b) primary rule (earlier of joined pair rule and fullest-bond rule)")):
                ax.fill_between([0, 10.6], [0, 10.6], [10.6, 10.6], color="#f0efec", zorder=0); ax.plot([0, 10.6], [0, 10.6], color=MUTED, linewidth=0.8, zorder=1)
                for fam in ("결합 + on-site", "결합만", "on-site만"):
                    for frame, filled in ((O, True), (N, False)):
                        g = frame[frame.family == fam]
                        ax.plot(g.t_tot_loop_pair, g[f"t_{nm}"], linestyle="none", marker=FMK[fam], markersize=6.5, color=FCOL[fam], markerfacecolor=(FCOL[fam] if filled else "white"), markeredgecolor=FCOL[fam], markeredgewidth=1.1,
                                alpha=0.85, zorder=3 if not filled else 2, label=(FLAB[fam] if filled else None))
                style(ax, ttl); ax.set_xlim(0, 10.6); ax.set_ylim(0, 10.6); ax.set_aspect("equal"); ax.grid(axis="x", color=GRID, linewidth=0.8)
                ax.set_xlabel("measured pair trust time T_pair (10 = never violated up to t = 10)")
                nl_o, nl_n = int(O[f"late_{nm}"].sum()), int(N[f"late_{nm}"].sum()); wl = float((-N[f"margin_{nm}"][N[f"late_{nm}"]]).max()) if nl_n else 0.0
                lt = pd.concat([O[O[f"late_{nm}"]], N[N[f"late_{nm}"]]])
                if len(lt):
                    ax.plot(lt.t_tot_loop_pair, lt[f"t_{nm}"], linestyle="none", marker="o", markersize=13, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.3, zorder=5)
                ax.text(0.35, 10.2, "rule ends after the measured trust time (unsafe side)\n" + f"late runs: {nl_o} of {len(O)} on r 0–4 (filled; thresholds tuned there),\n{nl_n} of {len(N)} on the new landscapes r 5–9 (open)"
                        + (f", by at most {wl:.2f} (ringed)" if nl_n else ""), fontsize=8.5, color=MUTED, va="top")
            axs[0].set_ylabel("time allowed by the rule"); axs[0].legend(fontsize=8.5, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62))
            fig.suptitle(f"4×4, D = {D}: time allowed by the internal-indicator rules against the measured pair trust time (thresholds unchanged)", fontsize=11.5, x=0.02, ha="left")
            fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(ROOT / "report/figures/X3_mix_rules_L4.png", dpi=150, facecolor="white"); plt.close(fig)
            lines.append("그림: report/figures/X3_mix_rules_L4.png")
    except Exception as exc:  # pragma: no cover
        lines.append(f"\n(그림 생략: {exc})")
    text = "\n".join(lines) + "\n"
    (OUT / f"summary_L{L}_new.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

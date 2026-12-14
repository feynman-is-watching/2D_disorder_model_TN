#!/usr/bin/env python
"""Coupling disorder together with on-site disorder (report/D_mix_plan.md): the 4x4 map (W, eta) at D = 8 and the pre-registered
predictions M1-M5.

Combined runs: data/exact_mix, data/peps_mix (scripts/bench_D_mix.sh). The two edges of the map are the pure families on the same
landscapes r = 0..4: on-site only (W = 0; data/exact, data/peps/mechanism/{break,points}_L4.csv) and coupling only (eta = 0;
data/exact_bond, data/peps_bond/mechanism/{break,points}_L4.csv). The site landscape and the bond landscape of a realisation r are
independent random streams, and the same r is used at every grid point, so differences along W at fixed eta and along eta at fixed
W are paired over r. The independent unit is the landscape (five of them): every statistic is per grid point with n = 5; grid
points are never pooled with sd / sqrt(points x 5).

Definitions as in report/D_bond.md: break time = last output time before the criterion is first violated (an undefined value is a
violation; never violated up to t = 10 -> 10, flagged as censored). T_pair: loop-corrected pair RDM against exact (|dF| <= 0.01,
trace distance <= 0.02). T_all: pair criterion plus |dC_ab| <= 0.01 and the 3-site, 2x2 and 4-site-line distances <= 0.02.
A = mean over the stored times t <= 10 of |F(t) - F0(t)|, F0 = h_x = 0 evolution with the same couplings (for W = 0 the closed form
(1 + |cos 2t|^6) / 2). Rule times as in scripts/analyze_pilot_bond.py (thresholds unchanged).

History: the version of this script written before any PEPS result existed (2026-11-11 10:16 KST; prediction checks M1-M5, map,
paired differences) is kept as review/mechanism_mix_asof_20261111_before_results.py. Added after the results were seen (all
descriptive; the prediction table is computed exactly as before): per-landscape table, excess entropy over the commuting limit
(S0_5, dS5), t-intervals of the paired differences, rule details, undefined loop RDMs, cost and memory, bond filling of the runs
that never violate, and the redesigned figure.

Outputs in data/peps_mix/mechanism/: points_L4.csv, break_L4.csv, perrun_L4.csv, allruns_L4.csv, map_L4.csv, paired_L4.csv,
pred_L4.csv, rules_L4.csv, rule_end_L4.csv, cost_L4.csv, summary_L4.md; figure report/figures/X1_mix_map_L4.png.

  python scripts/mechanism_mix.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from analyze_pilot_bond import load_run  # noqa: E402  rule times R0, R1, R2, primary from the PEPS file alone
from mechanism_D import analyse_run, load_S0  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D = 4, 8
WS, ETAS, RS = (0.25, 0.5, 1.0), (1.0, 4.0, 16.0), range(5)
XM, PM = ROOT / "data/exact_mix", ROOT / "data/peps_mix"
OUT = PM / "mechanism"
CRITS = ("evo_pair", "con_bp_pair", "con_loop_pair", "con_loop_plaq", "tot_loop_pair", "tot_loop_all")
F_TOL, TD_TOL = 0.01, 0.02
RULE_NAMES = (("R0", "on-site 쌍 규칙"), ("R1", "조인 쌍 규칙"), ("R2", "가장 찬 bond 규칙"), ("primary", "주 규칙"))
PAIR_COLS = (("td_looptot_pair", TD_TOL), ("loop_dfef_ab", F_TOL))
ALL_COLS = PAIR_COLS + (("loop_dC_ab", F_TOL), ("td_looptot_tri", TD_TOL), ("td_looptot_plaq", TD_TOL), ("td_looptot_line4", TD_TOL))


def mse(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x)
    return (float(x.mean()) if n else np.nan), (float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan), n


def fmt(m, s, nd=2, sign=False):
    if not np.isfinite(m):
        return "–"
    a = f"{m:+.{nd}f}" if sign else f"{m:.{nd}f}"
    return f"{a} ± {s:.{nd}f}" if np.isfinite(s) and s > 1e-12 else a


def at(t, y, x):
    return float(y[int(np.argmin(np.abs(t - x)))])


def exact_quantities(E, F0, S0_5):
    t = np.asarray(E["times"], float); F = np.asarray(E["fef_ab"], float); S = np.asarray(E["S_half"], float)
    s5 = at(t, S, 5.0)
    return {"A": float(np.mean(np.abs(F - F0))), "S5": s5, "S0_5": float(S0_5), "dS5": s5 - float(S0_5), "S10": float(S[-1]), "F155": at(t, F, 1.55),
            "F0_155": at(t, F0, 1.55), "C155": at(t, np.asarray(E["C_ab"], float), 1.55)}


def order_label(te, ce, tc, cc):
    return "둘 다 검열" if (ce and cc) else ("시간진화" if (cc or (not ce and te < tc)) else ("수축" if (ce or tc < te) else "동시"))


def read_rss(path: Path) -> pd.DataFrame:
    """Samples of the per-process high-water mark written by scripts/bench_D_mix.sh (VmHWM, kB of 1024 bytes)."""
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) >= 9 and p[-2] == "VmHWM_kB":
                rows.append({"utc": p[0], "pid": int(p[1]), "W": float(p[3][1:]), "eta": float(p[4][3:]), "r": int(p[5][1:]), "kB": int(p[-1])})
    return pd.DataFrame(rows)


def read_driver_log(path: Path) -> dict:
    out = {"exact_wall": [], "exact0_wall": []}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"\[(\S+)\] (.*)", line)
        if m:
            for key, pat in (("start", "start on"), ("exact_done", "exact done"), ("peps_done", "PEPS runs done"), ("all_done", "ALL DONE")):
                if pat in m.group(2):
                    out[key] = m.group(1)
        w = re.match(r"hx(\S+) W\S+ eta\S+ r\d+: done .*wall ([\d.]+)s", line)
        if w:
            out["exact_wall" if w.group(1) == "0.5" else "exact0_wall"].append(float(w.group(2)))
    return out


def main():
    lat = Lattice(L)
    OUT.mkdir(parents=True, exist_ok=True)
    pts, brk, runs, missing = [], [], [], []
    for W in WS:
        for eta in ETAS:
            for r in RS:
                tag = f"L{L}_hx0.5_J1_Phi+_W{W:g}"; name = f"eta{eta:g}_r{r:04d}"
                csv = PM / "compare" / f"{tag}_D{D}_dt0.025_g8_{name}.csv"; peps = PM / f"{tag}_D{D}_dt0.025_g8" / f"{name}.npz"
                exact = XM / tag / f"{name}.npz"; exact0 = XM / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"{name}.npz"
                if not (csv.exists() and peps.exists() and exact.exists() and exact0.exists()):
                    missing.append((W, eta, r)); continue
                E, E0 = np.load(exact), np.load(exact0)
                assert np.allclose(E["J_bond"], E0["J_bond"]) and np.allclose(E["eta_field"], E0["eta_field"])
                # the same landscapes as the two pure families
                Eb = np.load(ROOT / "data/exact_bond" / tag / f"eta0_r{r:04d}.npz"); Es = np.load(ROOT / "data/exact" / f"L{L}_hx0.5_J1_Phi+" / f"{name}.npz")
                assert np.allclose(E["J_bond"], Eb["J_bond"]) and np.allclose(E["eta_field"], Es["eta_field"]), (W, eta, r)
                t0 = np.asarray(E0["times"], float)
                o, rows = analyse_run(L, D, eta, r, csv, lat, t0, np.asarray(E0["S_half"], float), peps=peps, exact=exact)
                o.insert(3, "W", W)
                for row in rows:
                    row["W"] = W
                pts.append(o); brk.extend(rows)
                b = {row["criterion"]: row for row in rows}
                run, _ = load_run(peps, L, D, W, r)
                q = exact_quantities(E, np.asarray(E0["fef_ab"], float), at(t0, np.asarray(E0["S_half"], float), 5.0))
                # h_x = 0: the on-site field must not change the pair fidelity (closed form of the couplings alone)
                Eb0 = np.load(ROOT / "data/exact_bond" / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"eta0_r{r:04d}.npz")
                q["hx0_field_effect"] = float(np.abs(np.asarray(E0["fef_ab"]) - np.asarray(Eb0["fef_ab"])).max())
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
                # ---- added after the results were seen (descriptive)
                for reg in ("tri", "plaq", "line4"):
                    rec[f"n_undef_{reg}"] = int(run.get(f"n_loop_failed_{reg}", 0))
                rec["first_undef_t"] = float(run["first_any_failure_t_after0"]); rec["n_undef_at_t0"] = int(run["n_loop_failed_any_at_t0"])
                rec["fill_max_all_t"] = float(run["fill_max_all_t"])

                def undefined_only(crit, cols):
                    """True if at the first violation of the criterion no finite value is above its tolerance (only undefined ones)."""
                    row = b[crit]
                    if row["censored"]:
                        return False
                    k = int(np.argmin(np.abs(g.t.values - row["t_bad"])))
                    return not any(np.isfinite(g[c].values[k]) and g[c].values[k] > tol for c, tol in cols)
                rec["tpair_first_violation_undefined"] = undefined_only("tot_loop_pair", PAIR_COLS)
                rec["tall_first_violation_undefined"] = undefined_only("tot_loop_all", ALL_COLS)
                runs.append(rec)
    if not runs:
        raise SystemExit("no combined runs found")
    pts = pd.concat(pts, ignore_index=True); brk = pd.DataFrame(brk); R = pd.DataFrame(runs)
    pts.to_csv(OUT / f"points_L{L}.csv", index=False); brk.to_csv(OUT / f"break_L{L}.csv", index=False); R.to_csv(OUT / f"perrun_L{L}.csv", index=False)

    # ---- the two edges on the same landscapes
    on_b = pd.read_csv(ROOT / "data/peps/mechanism/break_L4.csv"); on_b = on_b[(on_b.D == D) & (on_b.r <= 4)]
    bo_b = pd.read_csv(ROOT / "data/peps_bond/mechanism/break_L4.csv"); bo_b = bo_b[(bo_b.D == D) & (bo_b.r <= 4)]
    on_p = pd.read_csv(ROOT / "data/peps/mechanism/points_L4.csv"); on_p = on_p[(on_p.D == D) & (on_p.r <= 4)]
    bo_p = pd.read_csv(ROOT / "data/peps_bond/mechanism/points_L4.csv"); bo_p = bo_p[(bo_p.D == D) & (bo_p.r <= 4)]
    S0t, S0v = load_S0(L); s0_uniform = float(np.interp(5.0, S0t, S0v))     # uniform couplings: ln 2 + 3 H2(cos^2 5)
    edge = []
    for eta in (0.0,) + ETAS:        # W = 0 column (eta = 0: one calculation, the five r are identical)
        for r in RS:
            fe = ROOT / "data/exact" / f"L{L}_hx0.5_J1_Phi+" / f"eta{eta:g}_r{r:04d}.npz"
            if not fe.exists():
                continue
            E = np.load(fe); t = np.asarray(E["times"], float)
            rec = {"W": 0.0, "eta": eta, "r": r, **exact_quantities(E, (1 + np.abs(np.cos(2 * t)) ** 6) / 2, s0_uniform)}
            for c in CRITS:
                x = on_b[(on_b.eta == eta) & (on_b.r == r) & (on_b.criterion == c)]
                rec[f"t_{c}"] = float(x.t_good.iloc[0]) if len(x) else np.nan; rec[f"cens_{c}"] = bool(x.censored.iloc[0]) if len(x) else False
            g = on_p[(on_p.eta == eta) & (on_p.r == r)]
            rec["con_td_T3"] = float(np.nanmax(g.td_loop_pair.values[g.t.values <= 3.0 + 1e-9])) if len(g) else np.nan
            rec["order"] = order_label(rec["t_evo_pair"], rec["cens_evo_pair"], rec["t_con_loop_pair"], rec["cens_con_loop_pair"])
            edge.append(rec)
    for W in WS:                     # eta = 0 row
        for r in RS:
            E = np.load(ROOT / "data/exact_bond" / f"L{L}_hx0.5_J1_Phi+_W{W:g}" / f"eta0_r{r:04d}.npz"); E0 = np.load(ROOT / "data/exact_bond" / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"eta0_r{r:04d}.npz")
            rec = {"W": W, "eta": 0.0, "r": r, **exact_quantities(E, np.asarray(E0["fef_ab"], float), at(np.asarray(E0["times"], float), np.asarray(E0["S_half"], float), 5.0))}
            for c in CRITS:
                x = bo_b[(bo_b.W == W) & (bo_b.r == r) & (bo_b.criterion == c)]
                rec[f"t_{c}"] = float(x.t_good.iloc[0]); rec[f"cens_{c}"] = bool(x.censored.iloc[0])
            g = bo_p[(bo_p.W == W) & (bo_p.r == r)]
            rec["con_td_T3"] = float(np.nanmax(g.td_loop_pair.values[g.t.values <= 3.0 + 1e-9]))
            rec["order"] = order_label(rec["t_evo_pair"], rec["cens_evo_pair"], rec["t_con_loop_pair"], rec["cens_con_loop_pair"])
            edge.append(rec)
    Ed = pd.DataFrame(edge)
    ALL = pd.concat([R.assign(family="결합 + on-site"), Ed.assign(family=np.where(Ed.W == 0, "on-site만", "결합만"))], ignore_index=True)
    keep = ["family", "W", "eta", "r"] + [f"t_{c}" for c in CRITS] + [f"cens_{c}" for c in CRITS] + ["order", "A", "S5", "S0_5", "dS5", "S10", "F155", "F0_155", "C155", "con_td_T3"]
    ALL[keep].sort_values(["W", "eta", "r"]).to_csv(OUT / f"allruns_L{L}.csv", index=False)
    get = lambda W, eta, col: ALL[np.isclose(ALL.W, W) & np.isclose(ALL.eta, eta)].set_index("r")[col]   # noqa: E731

    # ---- map: per grid point, n = 5
    QUANT = (("t_tot_loop_pair", "cens_tot_loop_pair"), ("t_tot_loop_all", "cens_tot_loop_all"), ("t_evo_pair", "cens_evo_pair"), ("t_con_loop_pair", "cens_con_loop_pair"),
             ("A", None), ("S5", None), ("S10", None), ("F155", None), ("F0_155", None), ("con_td_T3", None), ("S0_5", None), ("dS5", None))
    maprows = []
    for W in (0.0,) + WS:
        for eta in (0.0,) + ETAS:
            g = ALL[np.isclose(ALL.W, W) & np.isclose(ALL.eta, eta)]
            if not len(g):
                continue
            row = {"W": W, "eta": eta, "n": len(g), "family": g.family.iloc[0]}
            for col, cen in QUANT:
                m, s, _ = mse(g[col]); row[col] = m; row[col + "_se"] = s
                if cen:
                    row[col + "_censored"] = int(g[cen].sum())
            for k in ("시간진화", "수축", "동시", "둘 다 검열"):
                row["order_" + k] = int((g.order == k).sum())
            maprows.append(row)
    MAP = pd.DataFrame(maprows); MAP.to_csv(OUT / f"map_L{L}.csv", index=False)
    mp = lambda W, eta: MAP[np.isclose(MAP.W, W) & np.isclose(MAP.eta, eta)].iloc[0]   # noqa: E731

    # ---- paired differences over the landscapes: along W at fixed eta (against on-site only) and along eta at fixed W (against coupling only)
    prow = []
    for col in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "S5", "S10", "A", "con_td_T3", "dS5"):
        for W in WS:
            for eta in ETAS:
                for ref, lab in (((0.0, eta), "minus_onsite_only"), ((W, 0.0), "minus_bond_only")):
                    d = (get(W, eta, col) - get(ref[0], ref[1], col)).dropna()
                    m, s, n = mse(d.values)
                    both_c = np.nan
                    if col.startswith("t_"):
                        cc = "cens_" + col[2:]
                        both_c = int((get(W, eta, cc).astype(bool) & get(ref[0], ref[1], cc).astype(bool)).sum())
                    tq = float(stats.t.ppf(0.975, n - 1)) if n > 1 else np.nan
                    prow.append({"quantity": col, "W": W, "eta": eta, "comparison": lab, "mean_diff": m, "se": s, "n": n, "min": float(d.min()), "max": float(d.max()), "both_censored": both_c,
                                 "ci95_lo": m - tq * s, "ci95_hi": m + tq * s})
    # added after the results were seen: the mixed value against the midpoint of the two pure values on the same landscape
    # (the per-landscape form of the M1a / M4 comparison; descriptive)
    for col in ("t_tot_loop_pair", "t_tot_loop_all"):
        for W in WS:
            for eta in ETAS:
                d = (get(W, eta, col) - 0.5 * (get(0.0, eta, col) + get(W, 0.0, col))).dropna()
                m, s, n = mse(d.values); tq = float(stats.t.ppf(0.975, n - 1)) if n > 1 else np.nan
                prow.append({"quantity": col, "W": W, "eta": eta, "comparison": "minus_midpoint", "mean_diff": m, "se": s, "n": n, "min": float(d.min()), "max": float(d.max()), "both_censored": np.nan,
                             "ci95_lo": m - tq * s, "ci95_hi": m + tq * s})
    PA = pd.DataFrame(prow); PA.to_csv(OUT / f"paired_L{L}.csv", index=False)
    pa = lambda col, W, eta, lab: PA[(PA.quantity == col) & np.isclose(PA.W, W) & np.isclose(PA.eta, eta) & (PA.comparison == lab)].iloc[0]   # noqa: E731

    # ---- the pre-registered predictions (report/D_mix_plan.md section 3)
    pred = []
    # M1 (a): six points with eta = 4, 16
    for W in WS:
        for eta in (4.0, 16.0):
            mid = 0.5 * (mp(0.0, eta).t_tot_loop_pair + mp(W, 0.0).t_tot_loop_pair); val = mp(W, eta).t_tot_loop_pair
            pred.append({"prediction": "M1a", "W": W, "eta": eta, "value": val, "reference": mid, "criterion": "mean T_pair > midpoint of the two pure values", "holds": bool(val > mid),
                         "detail": f"on-site only {mp(0.0, eta).t_tot_loop_pair:.2f}, coupling only {mp(W, 0.0).t_tot_loop_pair:.2f}"})
    for W in (0.25, 0.5):
        x = pa("t_tot_loop_pair", W, 4.0, "minus_onsite_only")
        pred.append({"prediction": "M1b", "W": W, "eta": 4.0, "value": x.mean_diff, "reference": 1.0, "criterion": "|paired mean of T_pair(W, 4) - T_pair(0, 4)| <= 1.0", "holds": bool(abs(x.mean_diff) <= 1.0), "detail": f"SE {x.se:.2f}, n {int(x.n)}"})
        nc = int(mp(W, 16.0).t_tot_loop_pair_censored)
        pred.append({"prediction": "M1c", "W": W, "eta": 16.0, "value": nc, "reference": 3, "criterion": "at least 3 of 5 runs never violate up to t = 10", "holds": bool(nc >= 3), "detail": f"on-site only {int(mp(0.0, 16.0).t_tot_loop_pair_censored)} of 5"})
    # M2
    for W in WS:
        a1, a4, a16, a0 = (mp(W, e).A for e in (1.0, 4.0, 16.0, 0.0))
        pred.append({"prediction": "M2", "W": W, "eta": np.nan, "value": a16, "reference": 0.5 * a0, "criterion": "A(W,16) < A(W,4) < A(W,1) and A(W,16) <= A(W,0)/2", "holds": bool(a16 < a4 < a1 and a16 <= 0.5 * a0),
                     "detail": f"A(W, 0 / 1 / 4 / 16) = {a0:.3f} / {a1:.3f} / {a4:.3f} / {a16:.3f}"})
    # M3
    for W in WS:
        for eta in (4.0, 16.0):
            x = pa("S5", W, eta, "minus_onsite_only")
            pred.append({"prediction": "M3", "W": W, "eta": eta, "value": x.mean_diff, "reference": 0.3, "criterion": "paired mean of S_half(5; W, eta) - S_half(5; 0, eta) <= 0.3", "holds": bool(x.mean_diff <= 0.3), "detail": f"SE {x.se:.2f}"})
    # M4
    for eta in (4.0, 16.0):
        mid = 0.5 * (mp(0.0, eta).t_tot_loop_all + mp(0.25, 0.0).t_tot_loop_all); val = mp(0.25, eta).t_tot_loop_all
        pred.append({"prediction": "M4", "W": 0.25, "eta": eta, "value": val, "reference": mid, "criterion": "mean T_all > midpoint of the two pure values", "holds": bool(val > mid),
                     "detail": f"on-site only {mp(0.0, eta).t_tot_loop_all:.2f}, coupling only {mp(0.25, 0.0).t_tot_loop_all:.2f}"})
    # M5
    nlp = int(R.late_primary.sum()); nl0 = int(R.late_R0.sum()); worst0 = float((-R.margin_R0[R.late_R0]).max()) if nl0 else 0.0
    pred.append({"prediction": "M5", "W": np.nan, "eta": np.nan, "value": nlp, "reference": 0, "criterion": "primary rule never later than T_pair", "holds": bool(nlp == 0), "detail": f"{len(R)} runs"})
    pred.append({"prediction": "M5", "W": np.nan, "eta": np.nan, "value": nl0, "reference": 4, "criterion": "on-site pair rule late in at most 4 runs and by at most 0.10", "holds": bool(nl0 <= 4 and worst0 <= 0.10 + 1e-9), "detail": f"largest lateness {worst0:.2f}"})
    PR = pd.DataFrame(pred); PR.to_csv(OUT / f"pred_L{L}.csv", index=False)

    # ---- rules in detail (descriptive; thresholds unchanged)
    unc = R[~R.cens_tot_loop_pair]
    rr = []
    for nm, lab in RULE_NAMES:
        late = R[R[f"late_{nm}"]]; full = R[R[f"t_{nm}"] >= 10.0 - 1e-9]
        rr.append({"rule": nm, "label": lab, "n_runs": len(R), "n_late": len(late), "max_lateness": float((-late[f"margin_{nm}"]).max()) if len(late) else 0.0,
                   "n_rule_to_tmax": len(full), "n_rule_to_tmax_actual_censored": int(full.cens_tot_loop_pair.sum()),
                   "t_rule_mean": float(R[f"t_{nm}"].mean()), "t_rule_median": float(R[f"t_{nm}"].median()), "t_rule_min": float(R[f"t_{nm}"].min()), "t_rule_max": float(R[f"t_{nm}"].max()),
                   "n_actual_uncensored": len(unc), "margin_unc_min": float(unc[f"margin_{nm}"].min()), "margin_unc_median": float(unc[f"margin_{nm}"].median()), "margin_unc_max": float(unc[f"margin_{nm}"].max()),
                   "max_dF_within": float(R[f"max_dF_within_{nm}"].max()), "max_td_within": float(R[f"max_td_within_{nm}"].max())})
    RU = pd.DataFrame(rr); RU.to_csv(OUT / f"rules_L{L}.csv", index=False)
    RE = pd.crosstab([R.W, R.eta], R.ended_by).reset_index(); RE.to_csv(OUT / f"rule_end_L{L}.csv", index=False)

    # ---- cost: wall time from the run files, memory from the sampled high-water marks
    rss = read_rss(PM / "logs/rss.log"); drv = read_driver_log(PM / "logs/L4.log")
    cost = R[["W", "eta", "r", "wall_hours"]].copy()
    if len(rss):
        pk = (rss.groupby(["W", "eta", "r"]).kB.max() / 2 ** 20).rename("peak_GiB").reset_index()
        ns = rss.groupby(["W", "eta", "r"]).size().rename("n_samples").reset_index()
        cost = cost.merge(pk, on=["W", "eta", "r"], how="left").merge(ns, on=["W", "eta", "r"], how="left")
    cost.to_csv(OUT / f"cost_L{L}.csv", index=False)

    # ---- summary
    lines = [f"# 결합 + on-site 무질서: 4×4 지도 (D = {D}; scripts/mechanism_mix.py; 계획과 사전 예측 report/D_mix_plan.md)\n",
             f"섞은 계열 실행 {len(R)}건" + (f"; 누락 {missing}" if missing else "") + ". 격자점마다 다섯 지형(r 0..4)의 평균 ± 표준오차; 괄호 = t = 10까지 기준을 안 어긴 실행 수(10으로 셈). "
             "W = 0 열은 on-site만, η = 0 행은 결합만의 기존 실행이다(η = 0·W = 0은 지형이 없는 계산 하나).\n",
             f"h_x = 0에서 on-site 장이 쌍 fidelity를 바꾸지 않음: 섞은 계열 {len(R)}건의 최대 차이 {R.hx0_field_effect.max():.1e}. loop 보정이 정의되지 않은 출력 시각: 쌍 RDM {int(R.n_loop_failed_pair.sum())}개, 네 영역 중 하나라도 {int(R.n_loop_failed_any.sum())}개; BP 미수렴 {int(R.n_bp_unconverged.sum())}개. "
             f"실행당 벽시계 시간 {R.wall_hours.min():.2f}–{R.wall_hours.max():.2f} h.\n"]

    def table(col, title, nd=2, cen=True):
        out = [f"## {title}\n", "| W \\ η | " + " | ".join(f"{e:g}" for e in (0.0,) + ETAS) + " |", "|---|" + "---|" * (len(ETAS) + 1)]
        for W in (0.0,) + WS:
            cells = []
            for eta in (0.0,) + ETAS:
                x = mp(W, eta)
                c = f" ({int(x[col + '_censored'])})" if cen and x.get(col + "_censored", 0) else ""
                cells.append(fmt(x[col], x[col + "_se"], nd) + c)
            out.append(f"| {W:g} | " + " | ".join(cells) + " |")
        return out + [""]
    lines += table("t_tot_loop_pair", "쌍 신뢰 시각 T_pair (총오차)")
    lines += table("t_tot_loop_all", "4-사이트 포함 신뢰 시각 T_all")
    lines += table("t_evo_pair", "시간진화 오차의 깨짐 시각 (쌍; PEPS 상태 대 정확)")
    lines += table("t_con_loop_pair", "loop 보정 수축 오차의 깨짐 시각 (쌍; loop 보정 RDM 대 같은 PEPS의 정확 수축)")
    lines += table("con_td_T3", "loop 보정 쌍 수축 오차, t ≤ 3 최댓값", nd=4, cen=False)
    lines += table("A", "교환 극한과의 차이 A = 시간 평균 |F − F0| (정확 계산)", nd=3, cen=False)
    lines += table("S5", "반분할 엔트로피 S_half(t = 5) (정확 계산)", cen=False)
    lines += table("F155", "쌍 fidelity F(t = 1.55) (정확 계산)", nd=3, cen=False)
    lines += table("F0_155", "같은 결합의 교환 극한 F0(t = 1.55)", nd=3, cen=False)
    lines += ["## 먼저 깨진 채널 (0.05 격자; 시간진화 / 수축 / 동시 / 둘 다 검열)\n", "| W \\ η | " + " | ".join(f"{e:g}" for e in (0.0,) + ETAS) + " |", "|---|" + "---|" * (len(ETAS) + 1)]
    for W in (0.0,) + WS:
        lines.append(f"| {W:g} | " + " | ".join(" / ".join(str(int(mp(W, eta)['order_' + k])) for k in ("시간진화", "수축", "동시", "둘 다 검열")) for eta in (0.0,) + ETAS) + " |")
    lines += ["", "## 같은 지형의 짝지은 차이 (평균 ± SE, n = 5; 대괄호 = 실행별 최소·최대; 중괄호 = 두 쪽이 다 검열된 실행 수)\n",
              "| 양 | 비교 | W | η = 1 | 4 | 16 |", "|---|---|---|---|---|---|"]
    names = {"t_tot_loop_pair": "T_pair", "t_tot_loop_all": "T_all", "t_evo_pair": "시간진화 (쌍)", "t_con_loop_pair": "수축 loop (쌍)", "S5": "S_half(5)", "A": "A", "con_td_T3": "수축 오차 t ≤ 3"}
    for col in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "S5", "A", "con_td_T3"):
        nd = 2 if col.startswith("t_") or col == "S5" else (3 if col == "A" else 4)
        for lab, txt in (("minus_onsite_only", "− on-site만 (같은 η)"), ("minus_bond_only", "− 결합만 (같은 W)")):
            for W in WS:
                cells = []
                for eta in ETAS:
                    x = pa(col, W, eta, lab)
                    cells.append(f"{fmt(x.mean_diff, x.se, nd, sign=True)} [{x['min']:+.{nd}f}, {x['max']:+.{nd}f}]" + (f" {{{int(x.both_censored)}}}" if np.isfinite(x.both_censored) and x.both_censored else ""))
                lines.append(f"| {names[col]} | {txt} | {W:g} | " + " | ".join(cells) + " |")
    lines += ["", "## 사전 예측의 대조 (계획서 3절; 정식 검정이 아니다)\n", "| 예측 | W | η | 기준 | 값 | 기준값 | 맞음 | 비고 |", "|---|---|---|---|---|---|---|---|"]
    for x in PR.itertuples():
        w = "–" if not np.isfinite(x.W) else f"{x.W:g}"; e = "–" if not np.isfinite(x.eta) else f"{x.eta:g}"
        lines.append(f"| {x.prediction} | {w} | {e} | {x.criterion} | {x.value:.3f} | {x.reference:.3f} | {'예' if x.holds else '**아니오**'} | {x.detail} |")
    lines.append("\n예측별 맞은 수: " + "; ".join(f"{k} {int(g.holds.sum())}/{len(g)}" for k, g in PR.groupby("prediction")) + ".")
    lines += ["", "## 규칙 (문턱 그대로) 대 실제 쌍 신뢰 시각, 섞은 계열 45건\n", "| 규칙 | 늦은 실행 | 규칙 시각: 평균 [최소, 최대] | 여유(실제 − 규칙): 평균 [최소, 최대] | 규칙 시각 안의 최대 \\|ΔF\\| | 최대 거리 |", "|---|---|---|---|---|---|"]
    for nm, lab in RULE_NAMES:
        lines.append(f"| {lab} | {int(R['late_' + nm].sum())} / {len(R)} | {R['t_' + nm].mean():.2f} [{R['t_' + nm].min():.2f}, {R['t_' + nm].max():.2f}] | {R['margin_' + nm].mean():.2f} [{R['margin_' + nm].min():.2f}, {R['margin_' + nm].max():.2f}] | "
                     f"{R['max_dF_within_' + nm].max():.4f} | {R['max_td_within_' + nm].max():.4f} |")
    late = R[R.late_R0 | R.late_R1 | R.late_R2 | R.late_primary]
    if len(late):
        lines.append("\n늦은 실행: " + "; ".join(f"W = {x.W:g} η = {x.eta:g} r = {x.r}: 실제 {x.t_tot_loop_pair:.2f}, R0 {x.t_R0:.2f}, R1 {x.t_R1:.2f}, R2 {x.t_R2:.2f}" for x in late.itertuples()))
    lines += ["", "## 깨지는 시각의 지표 (PEPS 상태의 쌍 기준이 마지막으로 통과한 시각 t_g; 검열 제외; 평균 ± 표본 sd)\n", "| W | η | n | t_g | 반분할 초과의 누적 최대 ÷ L ln D | 가장 찬 bond의 채움 | 가장 큰 bond 초과의 누적 최대 ÷ ln D |", "|---|---|---|---|---|---|---|"]
    cap = L * np.log(D)
    for (W, eta), g in R.groupby(["W", "eta"]):
        u = g[~g.cens_evo_pair]
        if len(u):
            sd = lambda x: (f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.mean():.3f}")   # noqa: E731
            lines.append(f"| {W:g} | {eta:g} | {len(u)} | {u.t_evo_pair.mean():.2f} | {sd(u.tg_dS_max_good / cap)} | {sd(u.tg_bond_fill_max_good)} | {sd(u.tg_bond_dS_max_run_good / np.log(D))} |")
        else:
            lines.append(f"| {W:g} | {eta:g} | 0 | – | – | – | – |")

    # ================= added after the results were seen (descriptive; not part of the pre-registered checks) =================
    lines += ["", "# 결과를 본 뒤에 더한 표 (서술용; 사전 예측의 대조는 위 표 그대로다)\n"]

    # per-landscape values
    def per_landscape(col, cen, title):
        out = [f"## {title} (지형 r별; * = t = 10까지 안 어김)\n", "| W | η | r = 0 | 1 | 2 | 3 | 4 |", "|---|---|---|---|---|---|---|"]
        for W in (0.0,) + WS:
            for eta in (0.0,) + ETAS:
                v, c = get(W, eta, col), get(W, eta, cen)
                out.append(f"| {W:g} | {eta:g} | " + " | ".join((f"{v[r]:.2f}" + ("*" if bool(c[r]) else "")) if r in v.index and np.isfinite(v[r]) else "–" for r in RS) + " |")
        return out + [""]
    lines += per_landscape("t_tot_loop_pair", "cens_tot_loop_pair", "쌍 신뢰 시각 T_pair")
    lines += per_landscape("t_tot_loop_all", "cens_tot_loop_all", "4-사이트 포함 신뢰 시각 T_all")

    # t-intervals of the paired differences of T_pair against on-site only
    lines += ["## T_pair의 짝지은 차이 (섞은 계열 − on-site만, 같은 η): 평균 ± SE와 95% 구간 (t 분포, 자유도 4)\n",
              "두 쪽이 다 검열된 실행은 차이 0으로 들어가므로, 그런 실행이 있는 점(η = 16)의 구간은 정보가 거의 없다.\n",
              "| W | η | 평균 ± SE | 95% 구간 | 두 쪽 다 검열 |", "|---|---|---|---|---|"]
    for W in WS:
        for eta in ETAS:
            x = pa("t_tot_loop_pair", W, eta, "minus_onsite_only")
            lines.append(f"| {W:g} | {eta:g} | {fmt(x.mean_diff, x.se, 2, sign=True)} | [{x.ci95_lo:+.2f}, {x.ci95_hi:+.2f}] | {int(x.both_censored)} / {int(x.n)} |")

    lines += ["", "## 섞은 값 − 두 순수 계열의 중간값 (같은 지형에서 뺀 차이; 평균 ± SE, 대괄호 = 실행별 최소·최대, n = 5)\n",
              "M1(a)·M4가 평균끼리 견준 것을 지형별로 다시 쓴 것이다(서술용).\n", "| 양 | W | η = 1 | 4 | 16 |", "|---|---|---|---|---|"]
    for col, nm in (("t_tot_loop_pair", "T_pair"), ("t_tot_loop_all", "T_all")):
        for W in WS:
            cells = []
            for eta in ETAS:
                x = pa(col, W, eta, "minus_midpoint")
                cells.append(f"{fmt(x.mean_diff, x.se, 2, sign=True)} [{x['min']:+.2f}, {x['max']:+.2f}]")
            lines.append(f"| {nm} | {W:g} | " + " | ".join(cells) + " |")

    # excess entropy over the commuting limit at t = 5 (post hoc reading of M3)
    lines += ["", "## M3의 사후 점검: t = 5의 교환 극한 기준선과 초과 얽힘 (정확 계산)\n",
              f"S0(5) = 같은 결합의 h_x = 0 진화가 t = 5에서 갖는 반분할 엔트로피(on-site 장과 무관). 고른 결합은 ln 2 + 3 H2(cos² 5) = {s0_uniform:.3f}. dS(5) = S_half(5) − S0(5).\n"]
    lines += table("S0_5", "교환 극한의 반분할 엔트로피 S0(t = 5)", cen=False)
    lines += table("dS5", "초과 얽힘 dS(5) = S_half(5) − S0(5)", cen=False)
    lines += ["| 양 | 비교 | W | η = 1 | 4 | 16 |", "|---|---|---|---|---|---|"]
    for W in WS:
        cells = []
        for eta in ETAS:
            x = pa("dS5", W, eta, "minus_onsite_only")
            cells.append(f"{fmt(x.mean_diff, x.se, 2, sign=True)} [{x['min']:+.2f}, {x['max']:+.2f}]")
        lines.append(f"| dS(5) | − on-site만 (같은 η) | {W:g} | " + " | ".join(cells) + " |")

    # rules in detail
    lines += ["", "## 규칙의 세부 (문턱 그대로; 섞은 계열 45건)\n",
              f"실제 쌍 신뢰 시각이 t = 10 전에 끝난 실행 {len(unc)}건, 끝까지 안 어긴 실행 {len(R) - len(unc)}건.\n",
              "| 규칙 | 늦은 실행 (가장 늦은 정도) | 규칙이 t = 10까지 통과한 실행 (그중 실제로도 안 어긴 실행) | 규칙 시각 중앙값 | 여유(실제 − 규칙), 실제가 10 전에 끝난 실행만: 최소 / 중앙값 / 최대 |", "|---|---|---|---|---|"]
    for x in RU.itertuples():
        lines.append(f"| {x.label} | {x.n_late} / {x.n_runs} ({x.max_lateness:.2f}) | {x.n_rule_to_tmax} ({x.n_rule_to_tmax_actual_censored}) | {x.t_rule_median:.2f} | {x.margin_unc_min:+.2f} / {x.margin_unc_median:+.2f} / {x.margin_unc_max:+.2f} |")
    lines += ["", "주 규칙을 끝낸 조건 (실행 수):\n", "| W | η | " + " | ".join(c for c in RE.columns if c not in ("W", "eta")) + " |", "|---|---|" + "---|" * (len(RE.columns) - 2)]
    for x in RE.itertuples(index=False):
        d = x._asdict() if hasattr(x, "_asdict") else dict(zip(RE.columns, x))
        lines.append(f"| {d['W']:g} | {d['eta']:g} | " + " | ".join(str(int(v)) for k, v in zip(RE.columns, x) if k not in ("W", "eta")) + " |")
    lines += ["", "주 규칙 시각 (지형 r별):\n", "| W | η | r = 0 | 1 | 2 | 3 | 4 |", "|---|---|---|---|---|---|---|"]
    for W in WS:
        for eta in ETAS:
            v = R[np.isclose(R.W, W) & np.isclose(R.eta, eta)].set_index("r").t_primary
            lines.append(f"| {W:g} | {eta:g} | " + " | ".join(f"{v[r]:.2f}" for r in RS) + " |")

    # undefined loop-corrected RDMs
    bad_runs = R[R.n_loop_failed_any > 0]
    lines += ["", "## loop 보정 RDM이 정의되지 않은 출력 시각\n",
              f"쌍 RDM {int(R.n_loop_failed_pair.sum())}개; 3-사이트 {int(R.n_undef_tri.sum())}개, 2×2 {int(R.n_undef_plaq.sum())}개, 4-사이트 줄 {int(R.n_undef_line4.sum())}개(네 영역 중 하나라도: {int(R.n_loop_failed_any.sum())}개 시각, {len(bad_runs)}개 실행; t = 0에서 {int(R.n_undef_at_t0.sum())}개). "
              f"정의되지 않은 값만으로 첫 위반이 정해진 실행: 쌍 기준 {int(R.tpair_first_violation_undefined.sum())}건, 4-사이트 포함 기준 {int(R.tall_first_violation_undefined.sum())}건.\n"]
    if len(bad_runs):
        lines += ["| W | η | r | 3-사이트 | 2×2 | 4-사이트 줄 | 처음 정의되지 않은 시각 | T_all | T_pair |", "|---|---|---|---|---|---|---|---|---|"]
        for x in bad_runs.itertuples():
            lines.append(f"| {x.W:g} | {x.eta:g} | {x.r} | {x.n_undef_tri} | {x.n_undef_plaq} | {x.n_undef_line4} | {x.first_undef_t:.2f} | {x.t_tot_loop_all:.2f} | {x.t_tot_loop_pair:.2f} |")

    # bond filling: runs that break against runs that never violate
    u = R[~R.cens_evo_pair]; cn = R[R.cens_evo_pair]
    lines += ["", "## 가장 찬 bond의 채움: 깨진 실행과 끝까지 안 깨진 실행\n",
              f"PEPS 상태의 쌍 기준이 t = 10 전에 깨진 실행 {len(u)}건: 마지막 통과 시각 t_g의 채움은 실행별 {u.tg_bond_fill_max_good.min():.3f}–{u.tg_bond_fill_max_good.max():.3f} (중앙값 {u.tg_bond_fill_max_good.median():.3f}). "
              + (f"끝까지 안 깨진 실행 {len(cn)}건: t ≤ 10 전체에서 채움의 최댓값은 실행별 {cn.fill_max_all_t.min():.3f}–{cn.fill_max_all_t.max():.3f} (중앙값 {cn.fill_max_all_t.median():.3f})." if len(cn) else "") + "\n"]

    # cost
    lines += ["", "## 비용\n"]
    if drv.get("start"):
        lines.append(f"드라이버(UTC): 시작 {drv.get('start')}, 정확 계산 끝 {drv.get('exact_done')}, PEPS 끝 {drv.get('peps_done')}, 비교까지 끝 {drv.get('all_done')}. "
                     f"정확 계산 실행당 {min(drv['exact_wall']):.0f}–{max(drv['exact_wall']):.0f} s (h_x = 0.5, {len(drv['exact_wall'])}건), {min(drv['exact0_wall']):.0f}–{max(drv['exact0_wall']):.0f} s (h_x = 0, {len(drv['exact0_wall'])}건).\n")
    lines.append(f"PEPS 실행당 벽시계 시간: 최소 {cost.wall_hours.min():.2f}, 중앙값 {cost.wall_hours.median():.2f}, 최대 {cost.wall_hours.max():.2f} h; 합 {cost.wall_hours.sum():.1f} 프로세스·시간 ({len(cost)}건 동시, 단일 스레드).\n")
    if "peak_GiB" in cost:
        lines.append(f"프로세스별 최대 상주 메모리(VmHWM 표본의 최댓값; kB는 1024 바이트): 최소 {cost.peak_GiB.min():.2f}, 중앙값 {cost.peak_GiB.median():.2f}, 최대 {cost.peak_GiB.max():.2f} GiB; 45개 프로세스의 최댓값을 모두 더하면 {cost.peak_GiB.sum():.1f} GiB "
                     f"(각 프로세스의 최댓값이 같은 순간에 난 것은 아니므로 동시 사용량의 상한이다). 표본 {len(rss)}개, {rss.utc.min()} – {rss.utc.max()} (2분 간격; 마지막 표본 뒤의 최댓값은 빠진다).\n")
        lines += ["| W | η | 벽시계 시간 (h): 최소–최대 | 최대 메모리 (GiB): 최소–최대 |", "|---|---|---|---|"]
        for (W, eta), g in cost.groupby(["W", "eta"]):
            lines.append(f"| {W:g} | {eta:g} | {g.wall_hours.min():.2f}–{g.wall_hours.max():.2f} | {g.peak_GiB.min():.2f}–{g.peak_GiB.max():.2f} |")

    # ---- figure: W is an ordered series -> one-hue ramp (validated: light->dark, single hue), W = 0 as the neutral reference
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        COL = {0.0: "#8a8a86", 0.25: "#86b6ef", 0.5: "#2a78d6", 1.0: "#104281"}
        MK = {0.0: "o", 0.25: "s", 0.5: "^", 1.0: "D"}
        INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
        plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
        fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.8))
        etas_all = (0.0,) + ETAS; xs = np.arange(len(etas_all)); off = {0.0: -0.12, 0.25: -0.04, 0.5: 0.04, 1.0: 0.12}

        def style(ax, title):
            ax.set_title(title, fontsize=10.5, loc="left", color=INK)
            ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

        def series(ax, col):
            for W in (0.0,) + WS:
                y = [mp(W, e)[col] for e in etas_all]; s = [np.nan_to_num(mp(W, e)[col + "_se"]) for e in etas_all]
                ax.errorbar(xs + off[W], y, yerr=s, color=COL[W], marker=MK[W], markersize=8, markeredgecolor="white", markeredgewidth=1.3, linewidth=2, elinewidth=1, capsize=2.5,
                            label=("on-site disorder only (W = 0)" if W == 0 else f"coupling disorder W = {W:g}"), zorder=3)
            ax.set_xticks(xs); ax.set_xticklabels([f"{e:g}" for e in etas_all]); ax.set_xlabel("on-site disorder strength η")

        ax = axs[0, 0]; series(ax, "t_tot_loop_pair"); style(ax, "(a) pair trust time T_pair (loop-corrected PEPS against exact)")
        ax.set_ylabel("t J"); ax.set_ylim(0, 10.9); ax.legend(fontsize=8.5, frameon=False, loc="upper left")
        nc = [int(mp(W, 16.0).t_tot_loop_pair_censored) for W in (0.0,) + WS]
        ax.text(1.2, 8.45, (f"at η = 16: {min(nc)} of 5 runs never violate\nup to t = 10 (counted as 10)" if min(nc) == max(nc) else "runs that never violate up to t = 10\nare counted as 10"), fontsize=8.5, color=MUTED, va="bottom")

        ax = axs[0, 1]; style(ax, "(b) change of T_pair when coupling disorder is added (same landscape)")
        ax.axhspan(-1.0, 1.0, color="#f0efec", zorder=0); ax.axhline(0.0, color=MUTED, linewidth=0.8, zorder=1)
        xe = np.arange(len(ETAS)); o3 = {0.25: -0.2, 0.5: 0.0, 1.0: 0.2}
        for W in WS:
            for i, eta in enumerate(ETAS):
                d = (get(W, eta, "t_tot_loop_pair") - get(0.0, eta, "t_tot_loop_pair")).dropna().values
                ax.plot(np.full(len(d), xe[i] + o3[W]) + np.linspace(-0.045, 0.045, len(d)), d, linestyle="none", marker=MK[W], markersize=4.5, color=COL[W], alpha=0.55, markeredgecolor="none", zorder=2)
                m, s, _ = mse(d)
                ax.errorbar([xe[i] + o3[W]], [m], yerr=[s], color=COL[W], marker=MK[W], markersize=9, markeredgecolor="white", markeredgewidth=1.3, elinewidth=1.2, capsize=3, zorder=4,
                            label=(f"W = {W:g}" if i == 0 else None))
        ax.set_xticks(xe); ax.set_xticklabels([f"{e:g}" for e in ETAS]); ax.set_xlabel("on-site disorder strength η"); ax.set_ylabel("T_pair(W, η) − T_pair(0, η)")
        ax.set_ylim(-2.1, 2.4); ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=3, title="small marks: the 5 landscapes; large: mean ± SE", title_fontsize=8.5)
        ax.set_xlim(-0.5, 2.6)
        ax.text(-0.46, -1.12, "shaded band: ±1.0, the tolerance\nset in advance for the mean\nat η = 4, W ≤ 0.5", fontsize=8, color=MUTED, va="top", ha="left")
        ax.text(2.0, -1.12, "η = 16: 4 of 5 landscapes\nnever violate in either case\n(difference 0)", fontsize=8, color=MUTED, ha="center", va="top")

        ax = axs[1, 0]; series(ax, "t_tot_loop_all"); style(ax, "(c) trust time including the 3- and 4-site regions, T_all")
        ax.set_ylabel("t J"); ax.set_ylim(0, 10.9)

        ax = axs[1, 1]; series(ax, "A"); style(ax, "(d) distance from the commuting limit, time average of |F − F0| (exact)")
        ax.set_ylabel("mean |F − F0| over t ≤ 10"); ax.set_ylim(0, 0.31)
        fig.suptitle(f"4×4 lattice, bond dimension D = {D}: coupling disorder W together with on-site disorder η  (means over the same 5 landscapes ± SE)", fontsize=11.5, x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(ROOT / "report/figures/X1_mix_map_L4.png", dpi=150, facecolor="white"); plt.close(fig)
        lines.append("\n그림: report/figures/X1_mix_map_L4.png")
    except Exception as exc:  # pragma: no cover
        lines.append(f"\n(그림 생략: {exc})")
    text = "\n".join(lines) + "\n"
    (OUT / f"summary_L{L}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

"""Strength-versus-kind test: coupling disorder with W > 1 (plan and predictions: report/D_strength_plan.md).
4x4, D = 8, coupling disorder only (no on-site field), W = 2 and 4, landscapes r 0..9, Trotter step 0.025.

  python scripts/strength_test.py --part selfcheck   # the per-run code reproduces the stored values of existing runs (W = 1, r 0..9)
  python scripts/strength_test.py --part seen        # values known before the new runs      -> data/peps_strength/analysis/seen.csv
  python scripts/strength_test.py --part test        # the new runs                          -> perrun, map, paired, matched, verdicts, summary
  python scripts/strength_test.py --part recheck     # trusted times recomputed from the comparison tables with separate code

The per-run quantities come from the functions the earlier maps use (mechanism_D.analyse_run, analyze_pilot_bond.load_run,
mechanism_mix.exact_quantities), so the definitions are identical. The criteria G1-G8 are those of the plan, fixed before the runs;
they are comparisons with numbers written in advance, not statistical tests."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from analyze_pilot_bond import load_run  # noqa: E402
from mechanism_D import analyse_run  # noqa: E402
from mechanism_mix import CRITS, RULE_NAMES, at, exact_quantities, order_label  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D = 4, 8
XS, PS = ROOT / "data/exact_strength", ROOT / "data/peps_strength"
OUT = PS / "analysis"
MIX = ROOT / "data/peps_mix/mechanism"
WS_NEW, RS = (2.0, 4.0), tuple(range(10))
F_TOL, TD_TOL = 0.01, 0.02
QUANT = ("t_tot_loop_pair", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all", "A")


def paths_new(W, r, dt=0.025):
    name = f"eta0_r{r:04d}"; pdir = f"L{L}_hx0.5_J1_Phi+_W{W:g}_D{D}_dt{dt:g}_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz",
            "exact": XS / f"L{L}_hx0.5_J1_Phi+_W{W:g}" / f"{name}.npz", "exact0": XS / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"{name}.npz"}


def paths_old(W, r):
    """Existing coupling-only runs (W <= 1): r <= 4 in the bond trees, r >= 5 in the mix trees."""
    name = f"eta0_r{r:04d}"; pdir = f"L{L}_hx0.5_J1_Phi+_W{W:g}_D{D}_dt0.025_g8"
    proot, xroot = (ROOT / "data/peps_mix", ROOT / "data/exact_mix") if r >= 5 else (ROOT / "data/peps_bond", ROOT / "data/exact_bond")
    return {"csv": proot / "compare" / f"{pdir}_{name}.csv", "peps": proot / pdir / f"{name}.npz",
            "exact": xroot / f"L{L}_hx0.5_J1_Phi+_W{W:g}" / f"{name}.npz", "exact0": xroot / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"{name}.npz"}


def record(p, W, r, lat):
    """One coupling-only run -> the quantities of the earlier maps (same functions, same definitions)."""
    E, E0 = np.load(p["exact"]), np.load(p["exact0"])
    assert np.allclose(E["J_bond"], E0["J_bond"]) and not np.any(E["eta_field"]), (W, r)
    t0 = np.asarray(E0["times"], float); S0v = np.asarray(E0["S_half"], float); F0 = np.asarray(E0["fef_ab"], float)
    o, rows = analyse_run(L, D, 0.0, r, p["csv"], lat, t0, S0v, peps=p["peps"], exact=p["exact"])
    b = {row["criterion"]: row for row in rows}
    run, _ = load_run(p["peps"], L, D, W, r)
    J = np.asarray(E["J_bond"], float)
    rec = {"W": W, "r": r, **exact_quantities(E, F0, at(t0, S0v, 5.0)),
           "J_min_abs": float(np.abs(J).min()), "J_max_abs": float(np.abs(J).max()), "n_negative": int((J < 0).sum())}
    for c in CRITS:
        rec[f"t_{c}"] = float(b[c]["t_good"]); rec[f"cens_{c}"] = bool(b[c]["censored"])
    rec["order"] = order_label(rec["t_evo_pair"], rec["cens_evo_pair"], rec["t_con_loop_pair"], rec["cens_con_loop_pair"])
    g = o.sort_values("t")
    rec["evo_td_T3"] = float(np.nanmax(g.td_evo_pair.values[g.t.values <= 3.0 + 1e-9])); rec["con_td_T3"] = float(np.nanmax(g.td_loop_pair.values[g.t.values <= 3.0 + 1e-9]))
    for nm, _lab in RULE_NAMES:
        tr = float(run[f"t_{nm}"]); rec[f"t_{nm}"] = tr
        rec[f"late_{nm}"] = bool(tr > rec["t_tot_loop_pair"] + 1e-9); rec[f"margin_{nm}"] = rec["t_tot_loop_pair"] - tr
    rec.update(ended_by=run["ended_by"], wall_hours=float(run["wall_hours"]), n_loop_failed_pair=int(run["n_loop_failed"]), n_loop_failed_any=int(run["n_loop_failed_any"]),
               n_bp_unconverged=int(run["n_bp_unconverged"]), max_bond=int(run["max_bond"]), fill_max_all_t=float(run["fill_max_all_t"]))
    return rec


def trust(g, cols):
    """Separate implementation: last output time before the first violation of every (column, tolerance); an undefined value is a violation."""
    g = g.sort_values("t"); bad = np.zeros(len(g), bool)
    for c, tol in cols:
        v = g[c].abs().values
        bad |= ~(v <= tol + 1e-12)
    if not bad.any():
        return 10.0
    i = int(np.argmax(bad)); return float(g.t.values[i - 1]) if i > 0 else 0.0


PAIR = (("td_looptot_pair", TD_TOL), ("loop_dfef_ab", F_TOL))
ALL = PAIR + (("loop_dC_ab", F_TOL), ("td_looptot_tri", TD_TOL), ("td_looptot_plaq", TD_TOL), ("td_looptot_line4", TD_TOL))
EVO = (("td_evo_pair", TD_TOL), ("dfef_ab", F_TOL))


def trust_all(csv):
    g = pd.read_csv(csv)
    return {"t_tot_loop_pair": trust(g, PAIR), "t_tot_loop_all": trust(g, ALL), "t_evo_pair": trust(g, EVO)}


def mse(v):
    v = np.asarray(v, float); return float(v.mean()), (float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"))


def ci95(d):
    d = np.asarray(d, float); m, s = mse(d); h = float(stats.t.ppf(0.975, len(d) - 1) * s)
    return m, s, m - h, m + h


def stored():
    return pd.read_csv(MIX / "allruns_L4_r0-9.csv")


def part_selfcheck():
    lat = Lattice(L); st = stored(); new = pd.read_csv(MIX / "perrun_L4_new.csv"); worst = 0.0; n = 0
    for r in RS:
        p = paths_old(1.0, r)
        if not all(q.exists() for q in p.values()):
            print(f"  r {r}: files missing, skipped"); continue
        rec = record(p, 1.0, r, lat); n += 1
        s = st[(np.isclose(st.W, 1.0)) & (np.isclose(st.eta, 0.0)) & (st.r == r)].iloc[0]
        for c in CRITS:
            worst = max(worst, abs(rec[f"t_{c}"] - float(s[f"t_{c}"]))); assert rec[f"cens_{c}"] == (str(s[f"cens_{c}"]).lower() == "true"), (r, c)
        worst = max(worst, abs(rec["A"] - float(s["A"])))
        ind = trust_all(p["csv"])
        for c, v in ind.items():
            worst = max(worst, abs(v - float(s[c])))
        if r >= 5:
            q = new[(np.isclose(new.W, 1.0)) & (np.isclose(new.eta, 0.0)) & (new.r == r)].iloc[0]
            for nm, _lab in RULE_NAMES:
                worst = max(worst, abs(rec[f"t_{nm}"] - float(q[f"t_{nm}"])))
    print(f"selfcheck: {n} existing runs (W = 1), largest difference from the stored values {worst:.2e}")
    assert n == 10 and worst < 1e-9
    return worst


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True); st = stored(); rows = []
    for W, eta in ((0.25, 0.0), (0.5, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 4.0), (0.0, 16.0)):
        g = st[np.isclose(st.W, W) & np.isclose(st.eta, eta)]; assert len(g) == 10
        row = {"source": "ten landscapes", "W": W, "eta": eta, "n": 10, "never_fail": int(g.cens_tot_loop_pair.astype(str).str.lower().eq("true").sum())}
        for qn in QUANT:
            row[qn], row[qn + "_se"] = mse(g[qn])
        rows.append(row)
    on = pd.read_csv(ROOT / "data/peps/mechanism/break_L4.csv")
    for eta in (0.5, 2.0, 8.0):
        g = on[(on.D == D) & np.isclose(on.eta, eta)]
        row = {"source": "five landscapes", "W": 0.0, "eta": eta, "n": 5, "never_fail": int(g[g.criterion == "tot_loop_pair"].censored.astype(str).str.lower().eq("true").sum())}
        for qn in QUANT[:4]:
            v = g[g.criterion == qn[2:]].t_good; assert len(v) == 5
            row[qn], row[qn + "_se"] = mse(v)
        rows.append(row)
    t = pd.DataFrame(rows); t["eta_eff"] = np.sqrt(t.eta ** 2 + (2 * t.W) ** 2); t.to_csv(OUT / "seen.csv", index=False)
    print(t.round(3).to_string(index=False))
    return t


def part_test():
    OUT.mkdir(parents=True, exist_ok=True); lat = Lattice(L)
    assert part_selfcheck() < 1e-9
    seen = part_seen(); st = stored()
    recs = [record(paths_new(W, r), W, r, lat) for W in WS_NEW for r in RS]
    per = pd.DataFrame(recs); per.to_csv(OUT / "perrun.csv", index=False)
    old = st[np.isclose(st.W, 1.0) & np.isclose(st.eta, 0.0)].sort_values("r")
    get = lambda W, qn: (old[qn].values if W == 1.0 else per[np.isclose(per.W, W)].sort_values("r")[qn].values).astype(float)
    # group means
    rows = []
    for W in WS_NEW:
        g = per[np.isclose(per.W, W)]; assert len(g) == 10
        row = {"W": W, "eta_eff": 2 * W, "n": 10, "never_fail": int(g.cens_tot_loop_pair.sum()), "never_fail_all": int(g.cens_tot_loop_all.sum())}
        for qn in QUANT:
            row[qn], row[qn + "_se"] = mse(g[qn])
        for nm, _lab in RULE_NAMES:
            row[f"late_{nm}"] = int(g[f"late_{nm}"].sum()); row[f"t_{nm}"] = float(g[f"t_{nm}"].mean())
        row["order_evolution_first"] = int((g.order == "시간진화").sum()); row["order_contraction_first"] = int((g.order == "수축").sum())
        row["wall_hours_min"], row["wall_hours_max"] = float(g.wall_hours.min()), float(g.wall_hours.max())
        rows.append(row)
    mp = pd.DataFrame(rows); mp.to_csv(OUT / "map.csv", index=False)
    # paired in W (the same bond landscapes scaled by W)
    rows = []
    for qn in QUANT:
        for Wa, Wb in ((2.0, 1.0), (4.0, 2.0), (4.0, 1.0)):
            d = get(Wa, qn) - get(Wb, qn); m, s, lo, hi = ci95(d)
            rows.append({"quantity": qn, "W_a": Wa, "W_b": Wb, "mean_diff": m, "se": s, "ci95_lo": lo, "ci95_hi": hi, "min": float(d.min()), "max": float(d.max()), "n": len(d)})
    pr = pd.DataFrame(rows); pr.to_csv(OUT / "paired.csv", index=False)
    # against on-site disorder of the same eta_eff = 2W (independent random streams: unpaired)
    ref = lambda eta: seen[(seen.W == 0) & np.isclose(seen.eta, eta)].iloc[0]
    rows = []
    for W in WS_NEW:
        o = ref(2 * W); c = mp[np.isclose(mp.W, W)].iloc[0]
        for qn in QUANT[:4]:
            d = c[qn] - o[qn]; s = float(np.hypot(c[qn + "_se"], o[qn + "_se"]))
            rows.append({"W": W, "eta": 2 * W, "quantity": qn, "coupling": c[qn], "coupling_se": c[qn + "_se"], "onsite": o[qn], "onsite_se": o[qn + "_se"], "onsite_n": int(o["n"]),
                         "diff": d, "diff_se": s, "reading": ("difference" if abs(d) > 2 * s else ("indistinguishable" if 2 * s <= 1.5 else "not resolved"))})
    mt = pd.DataFrame(rows); mt.to_csv(OUT / "matched.csv", index=False)
    # verdicts of the plan
    T = {W: float(mp[np.isclose(mp.W, W)].t_tot_loop_pair.iloc[0]) for W in WS_NEW}; T1 = float(old.t_tot_loop_pair.mean())
    pd_ = lambda qn, Wa, Wb: pr[(pr.quantity == qn) & (pr.W_a == Wa) & (pr.W_b == Wb)].iloc[0]
    mid = lambda qn, eta: 0.5 * (float(old[qn].mean()) + float(ref(eta)[qn]))
    nf = {W: int(mp[np.isclose(mp.W, W)].never_fail.iloc[0]) for W in WS_NEW}
    v = []
    a, b = pd_("t_tot_loop_pair", 2.0, 1.0), pd_("t_tot_loop_pair", 4.0, 2.0)
    v.append(("G1a", "T(2) - T(1) > 0 by at least 2 SE (paired)", f"{a.mean_diff:+.2f} ± {a.se:.2f}", bool(a.mean_diff >= 2 * a.se and a.mean_diff > 0)))
    v.append(("G1b", "T(4) - T(2) > 0 by at least 2 SE (paired)", f"{b.mean_diff:+.2f} ± {b.se:.2f}", bool(b.mean_diff >= 2 * b.se and b.mean_diff > 0)))
    v.append(("G2a", f"T(2) >= {mid('t_tot_loop_pair', 4.0):.2f} (midpoint of W = 1 and on-site eta = 4)", f"{T[2.0]:.2f}", bool(T[2.0] >= mid("t_tot_loop_pair", 4.0))))
    v.append(("G2b", f"T(4) >= {mid('t_tot_loop_pair', 8.0):.2f} (midpoint of W = 1 and on-site eta = 8)", f"{T[4.0]:.2f}", bool(T[4.0] >= mid("t_tot_loop_pair", 8.0))))
    v.append(("G3a", "at W = 4 at least 3 of 10 runs never fail", f"{nf[4.0]} of 10", bool(nf[4.0] >= 3)))
    v.append(("G3b", "at W = 2 at most 2 of 10 runs never fail", f"{nf[2.0]} of 10", bool(nf[2.0] <= 2)))
    for W in WS_NEW:
        m = mt[np.isclose(mt.W, W) & (mt.quantity == "t_tot_loop_pair")].iloc[0]
        v.append((f"G4 W={W:g}", f"T({W:g}) against on-site eta = {2 * W:g} (unpaired)", f"{m['diff']:+.2f} ± {m.diff_se:.2f}: {m.reading}", bool(m.reading == "indistinguishable")))
    for tag, W, eta in (("G5a", 2.0, 4.0), ("G5b", 4.0, 8.0)):
        x = float(mp[np.isclose(mp.W, W)].t_evo_pair.iloc[0]); v.append((tag, f"evolution-error break time at W = {W:g} >= {mid('t_evo_pair', eta):.2f}", f"{x:.2f}", bool(x >= mid("t_evo_pair", eta))))
    for tag, W, eta in (("G6a", 2.0, 4.0), ("G6b", 4.0, 8.0)):
        x = float(mp[np.isclose(mp.W, W)].t_tot_loop_all.iloc[0]); v.append((tag, f"trusted time including the 3-4-site regions at W = {W:g} >= {mid('t_tot_loop_all', eta):.2f}", f"{x:.2f}", bool(x >= mid("t_tot_loop_all", eta))))
    a, b = pd_("A", 2.0, 1.0), pd_("A", 4.0, 2.0)
    v.append(("G7", "A(2) < A(1) and A(4) < A(2) (paired means)", f"{a.mean_diff:+.3f} ± {a.se:.3f}, {b.mean_diff:+.3f} ± {b.se:.3f}", bool(a.mean_diff < 0 and b.mean_diff < 0)))
    late = int(per.late_primary.sum()); v.append(("G8", "three-indicator rule late in 0 of 20 runs", f"{late} of {len(per)} (two-indicator rule: {int(per.late_R0.sum())})", bool(late == 0)))
    vd = pd.DataFrame(v, columns=["id", "criterion", "observed", "holds"]); vd.to_csv(OUT / "verdicts.csv", index=False)
    g1 = bool(vd[vd.id.isin(["G1a", "G1b", "G2a", "G2b"])].holds.all())
    kind = bool(T[2.0] < T1 + 0.6 and T[4.0] < T1 + 0.6)
    reading = "strength" if g1 else ("kind" if kind else "intermediate")
    lines = ["# Strength-versus-kind test: results (scripts/strength_test.py --part test)", "",
             f"Reading by the rule of the plan: **{reading}** (T(1) = {T1:.2f}, T(2) = {T[2.0]:.2f}, T(4) = {T[4.0]:.2f}).", "", "## Group means", "", "```", mp.round(3).to_string(index=False), "```", "",
             "## Paired differences in W (same bond landscapes)", "", "```", pr.round(3).to_string(index=False), "```", "", "## Against on-site disorder of the same eta_eff (unpaired)", "", "```",
             mt.round(3).to_string(index=False), "```", "", "## Criteria", "", "```", vd.to_string(index=False), "```", "", "## Per run", "", "```",
             per[["W", "r", "t_tot_loop_pair", "cens_tot_loop_pair", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all", "order", "A", "t_primary", "late_primary", "t_R0", "late_R0", "J_min_abs", "J_max_abs", "n_negative", "wall_hours"]].round(3).to_string(index=False), "```", ""]
    (OUT / "summary.md").write_text("\n".join(lines)); print("\n".join(lines))


def part_recheck():
    per = pd.read_csv(OUT / "perrun.csv"); worst = 0.0
    for _, row in per.iterrows():
        ind = trust_all(paths_new(row.W, int(row.r))["csv"])
        for c, x in ind.items():
            worst = max(worst, abs(x - float(row[c])))
    pd.DataFrame([{"n_runs": len(per), "max_abs_difference": worst}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(per)} runs, three trusted times each, largest difference from perrun.csv {worst:.2e}")
    assert worst < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "seen", "test", "recheck"]); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "seen": part_seen, "test": part_test, "recheck": part_recheck}[a.part]()

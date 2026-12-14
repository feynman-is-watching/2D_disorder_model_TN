"""Coupling-size control: detuning only, with the uniform coupling J_u enlarged to the size of the disordered couplings of the
coupling-only runs (plan and predictions: report/D_jscale_plan.md).  4x4, D = 8, h_x = 0.5, Trotter step 0.025.

  python scripts/jscale_test.py --part selfcheck   # the per-run code and the separate trusted-time code reproduce stored values of existing runs
  python scripts/jscale_test.py --part seen        # values known before the new runs     -> data/peps_jscale/analysis/seen.csv, scenarios.csv
  python scripts/jscale_test.py --part dry         # the evaluation code on stand-in numbers -> data/peps_jscale/analysis/dry/ (not results)
  python scripts/jscale_test.py --part test        # the new runs                          -> perrun, groups, contrasts, readings, verdicts, summary
  python scripts/jscale_test.py --part recheck     # trusted times of the new runs recomputed from the comparison tables with separate code

Bundles (J_u, eta, landscapes): a1 (1.48, 4, r 0..9), a2 (1.22, 4, r 0..9), b1 (2.45, 8, r 0..9), b2 (2.07, 8, r 0..9),
b0 (1, 8, r 5..9: the J = 1 baseline at eta = 8 completed to ten landscapes), c0 (no disorder at the four J_u).
Notation of the plan: T_u = new runs, T_1 = the same eta at J = 1 (same on-site landscapes: paired), T_c = coupling disorder only at
eta = 2W (independent landscapes: unpaired).  The per-run quantities come from the functions of the earlier maps
(mechanism_D.analyse_run, analyze_pilot_bond.load_run, mechanism_mix.exact_quantities).  The reading rule (4.1) and the criteria
Y1-Y10 (4.2) are those of the plan, fixed before the runs; they are comparisons with numbers written in advance, not statistical tests."""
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
from mechanism_D import analyse_run, load_S0  # noqa: E402
from mechanism_mix import CRITS, RULE_NAMES, exact_quantities, order_label  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D = 4, 8
XS, PS = ROOT / "data/exact_jscale", ROOT / "data/peps_jscale"
OUT = PS / "analysis"
MIX = ROOT / "data/peps_mix/mechanism"
F_TOL, TD_TOL = 0.01, 0.02
RS = tuple(range(10))
BUNDLES = {"a1": (1.48, 4.0, RS), "a2": (1.22, 4.0, RS), "b1": (2.45, 8.0, RS), "b2": (2.07, 8.0, RS), "b0": (1.0, 8.0, tuple(range(5, 10)))}
CLEAN = (1.22, 1.48, 2.07, 2.45)                           # c0: no disorder, one run per coupling
MATCH = {"a1": 2.0, "a2": 2.0, "b1": 4.0, "b2": 4.0}       # the coupling-only W a bundle is compared with (eta = 2W)
MAIN = ("a1", "b1")                                        # uniform coupling = rms coupling of the coupling-only landscapes
QS = ("t_tot_loop_pair", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all")
FORECAST = {"a1": (3.6, 4.1), "b1": (3.6, 4.7)}            # point forecasts of the plan for the pair trusted time
NBOOT, BOOT_SEED = 10000, 20261113


def truthy(v):
    return str(v).lower() == "true"


def closed_F0(J, t):
    """Fully entangled fraction of the pair at h_x = 0 with uniform coupling J (six bonds leave the pair)."""
    return (1 + np.abs(np.cos(2 * J * np.asarray(t, float))) ** 6) / 2


def paths(J, eta, r):
    name = f"eta{eta:g}_r{r:04d}"; pdir = f"L{L}_hx0.5_J{J:g}_Phi+_D{D}_dt0.025_g8"
    xroot = ROOT / "data/exact" if J == 1.0 else XS
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": xroot / f"L{L}_hx0.5_J{J:g}_Phi+" / f"{name}.npz"}


def paths_old_onsite(eta, r):
    """Existing detuning-only runs at J = 1: r >= 5 in the mix tree, r <= 4 in data/peps."""
    name = f"eta{eta:g}_r{r:04d}"; pdir = f"L{L}_hx0.5_J1_Phi+_D{D}_dt0.025_g8"; proot = ROOT / ("data/peps_mix" if r >= 5 else "data/peps")
    return {"csv": proot / "compare" / f"{pdir}_{name}.csv", "peps": proot / pdir / f"{name}.npz", "exact": ROOT / "data/exact" / f"L{L}_hx0.5_J1_Phi+" / f"{name}.npz"}


_BASE = {}


def baseline(J):
    """Half-cut entropy of the h_x = 0 evolution with uniform coupling J (an on-site field does not change it)."""
    if J not in _BASE:
        if J == 1.0:
            _BASE[J] = load_S0(L)
        else:
            E0 = np.load(XS / f"L{L}_hx0_J{J:g}_Phi+" / "eta0_r0000.npz"); t0 = np.asarray(E0["times"], float)
            assert np.allclose(E0["J_bond"], J) and not np.any(E0["eta_field"]), J
            assert np.abs(np.asarray(E0["fef_ab"], float) - closed_F0(J, t0)).max() < 1e-8, J          # the closed form used for A
            _BASE[J] = (t0, np.asarray(E0["S_half"], float))
    return _BASE[J]


def record(p, J, eta, r, lat):
    """One detuning-only run with uniform coupling J -> the quantities of the earlier maps (same functions, same definitions)."""
    E = np.load(p["exact"]); t = np.asarray(E["times"], float)
    if "J_bond" in E.files:
        assert np.allclose(E["J_bond"], J), (J, eta, r)
    assert np.abs(np.asarray(E["eta_field"], float)).max() <= eta + 1e-12, (J, eta, r)
    Pz = np.load(p["peps"]); assert np.allclose(Pz["J_bond"], J), (J, eta, r)        # the bond-entropy baseline of the rules uses these couplings
    t0, S0v = baseline(J); s05 = float(np.interp(5.0, t0, S0v))
    o, rows = analyse_run(L, D, eta, r, p["csv"], lat, t0, S0v, peps=p["peps"], exact=p["exact"])
    b = {row["criterion"]: row for row in rows}
    run, _ = load_run(p["peps"], L, D, 0.0, r)
    rec = {"J": J, "eta": eta, "r": r, **exact_quantities(E, closed_F0(J, t), s05)}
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


# ---------------------------------------------------------------- separate implementation of the trusted times
def trust(g, cols):
    """Last output time before the first violation of every (column, tolerance); an undefined value is a violation."""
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


# ---------------------------------------------------------------- statistics
def mse(v):
    v = np.asarray(v, float); return float(v.mean()), (float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"))


def paired(d):
    """Mean, s.e. and 95% t interval of same-landscape differences."""
    d = np.asarray(d, float); m, s = mse(d); h = float(stats.t.ppf(0.975, len(d) - 1) * s)
    return m, s, m - h, m + h


def welch(a, b):
    """Difference of two independent group means: value, s.e., Welch degrees of freedom, half-width of the 95% interval."""
    a, b = np.asarray(a, float), np.asarray(b, float); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    d = float(a.mean() - b.mean()); s = float(np.sqrt(va + vb))
    df = float((va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))) if s > 0 else float(len(a) + len(b) - 2)
    return d, s, df, float(stats.t.ppf(0.975, df) * s)


def g_boot(Tu, T1, Tc, rng):
    """g = (T_1 - T_u) / (T_1 - T_c) of the group means; on-site landscapes (T_1, T_u together) and bond landscapes (T_c) resampled
    separately. Resamples with a non-positive denominator are left out and counted."""
    Tu, T1, Tc = (np.asarray(v, float) for v in (Tu, T1, Tc)); n, m = len(Tu), len(Tc)
    g0 = float((T1.mean() - Tu.mean()) / (T1.mean() - Tc.mean()))
    i = rng.integers(0, n, (NBOOT, n)); j = rng.integers(0, m, (NBOOT, m))
    num = T1[i].mean(1) - Tu[i].mean(1); den = T1[i].mean(1) - Tc[j].mean(1); ok = den > 0
    gs = num[ok] / den[ok]
    return g0, float(np.quantile(gs, 0.025)), float(np.quantile(gs, 0.975)), int((~ok).sum())


def reading(pm, ps, ud, us, uh, gap):
    """The 2 x 2 rule of the plan (4.1). pm, ps: paired T_u - T_1; ud, us, uh: unpaired T_u - T_c with its 95% half-width; gap = T_1 - T_c."""
    ga = bool(pm < 0 and abs(pm) >= 2 * ps)                  # (ga) enlarging the coupling shortens the trusted time
    gb = bool(ud > 0 and ud >= 2 * us)                       # (na) still longer than coupling disorder
    lab = "size" if (ga and not gb) else ("kind" if (gb and not ga) else ("both" if (ga and gb) else "undecided"))
    resolved = bool(gap > 0 and uh <= 0.5 * gap)
    if lab == "size" and not resolved:
        lab = "undecided (resolution)"
    return ga, gb, resolved, lab


# ---------------------------------------------------------------- values that exist before the new runs
def known():
    st = pd.read_csv(MIX / "allruns_L4_r0-9.csv"); on = pd.read_csv(ROOT / "data/peps/mechanism/break_L4.csv"); sp = pd.read_csv(ROOT / "data/peps_strength/analysis/perrun.csv")
    cols = lambda g: pd.DataFrame({"r": g.r.values.astype(int), **{q: g[q].values.astype(float) for q in QS}, **{"cens_" + q[2:]: [truthy(v) for v in g["cens_" + q[2:]]] for q in QS}})
    K = {}
    g = st[np.isclose(st.W, 0.0) & np.isclose(st.eta, 4.0)].sort_values("r"); assert list(g.r) == list(RS)
    K[("onsite", 4.0)] = cols(g)
    for eta in (2.0, 8.0):                                   # five landscapes of the first benchmark (r 0..4)
        rows = []
        for r in range(5):
            row = {"r": r}
            for q in QS:
                s = on[(on.D == D) & np.isclose(on.eta, eta) & (on.r == r) & (on.criterion == q[2:])]; assert len(s) == 1, (eta, r, q)
                row[q] = float(s.t_good.iloc[0]); row["cens_" + q[2:]] = truthy(s.censored.iloc[0])
            rows.append(row)
        K[("onsite", eta)] = pd.DataFrame(rows)
    for W in (2.0, 4.0):
        g = sp[np.isclose(sp.W, W)].sort_values("r"); assert list(g.r) == list(RS)
        K[("coupling", W)] = cols(g)
    s = on[(on.D == D) & np.isclose(on.eta, 0.0) & (on.criterion == "tot_loop_pair")]; assert s.t_good.nunique() == 1
    K["clean"] = float(s.t_good.iloc[0])
    return K


def part_seen(verbose=True):
    OUT.mkdir(parents=True, exist_ok=True); K = known(); rows = []
    for (fam, x), g in ((k, v) for k, v in K.items() if k != "clean"):
        row = {"family": fam, "W": x if fam == "coupling" else 0.0, "eta": x if fam == "onsite" else 0.0, "J": 1.0, "n": len(g), "never_fail": int(g.cens_tot_loop_pair.sum())}
        for q in QS:
            row[q], row[q + "_se"] = mse(g[q])
        rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(OUT / "seen.csv", index=False)
    # where a new value would fall under three simple assumptions (arithmetic on the table above, not predictions)
    T2, T4, T8 = (float(K[("onsite", e)].t_tot_loop_pair.mean()) for e in (2.0, 4.0, 8.0))
    sc = []
    for b in ("a1", "a2", "b1", "b2"):
        J, eta, _ = BUNDLES[b]; T1 = T4 if eta == 4.0 else T8; e = eta / J; assert 2.0 <= e <= 4.0
        sc.append({"bundle": b, "J": J, "eta": eta, "independent_of_coupling": T1, "time_x_field_depends_on_eta_over_J": T2 + (e - 2.0) / 2.0 * (T4 - T2),
                   "time_x_coupling_depends_on_eta_over_field": T1 / J, "coupling_only": float(K[("coupling", MATCH[b])].t_tot_loop_pair.mean())})
    sc = pd.DataFrame(sc); sc.to_csv(OUT / "scenarios.csv", index=False)
    if verbose:
        print(t.round(3).to_string(index=False)); print(); print(sc.round(2).to_string(index=False)); print(f"no disorder, J = 1: {K['clean']:.2f}")
    return K


# ---------------------------------------------------------------- self-check on existing runs
def part_selfcheck():
    lat = Lattice(L); st = pd.read_csv(MIX / "allruns_L4_r0-9.csv"); new = pd.read_csv(MIX / "perrun_L4_new.csv"); worst = 0.0
    sel = lambda df, eta, r: df[np.isclose(df.W, 0.0) & np.isclose(df.eta, eta) & (df.r == r)].iloc[0]
    n = 0
    for r in range(5, 10):                                   # detuning only, eta = 4, J = 1: the whole record through record()
        rec = record(paths_old_onsite(4.0, r), 1.0, 4.0, r, lat); n += 1; s = sel(st, 4.0, r); q = sel(new, 4.0, r)
        for c in CRITS:
            worst = max(worst, abs(rec[f"t_{c}"] - float(s[f"t_{c}"]))); assert rec[f"cens_{c}"] == truthy(s[f"cens_{c}"]), (r, c)
        worst = max(worst, abs(rec["A"] - float(s["A"])))
        for nm, _lab in RULE_NAMES:
            worst = max(worst, abs(rec[f"t_{nm}"] - float(q[f"t_{nm}"])))
    m = 0
    for r in RS:                                             # detuning only, eta = 4, J = 1: trusted times with the separate code
        ind = trust_all(paths_old_onsite(4.0, r)["csv"]); s = sel(st, 4.0, r); m += 1
        for c, v in ind.items():
            worst = max(worst, abs(v - float(s[c])))
    K = known(); k8 = 0
    for r in range(5):                                       # detuning only, eta = 8, J = 1, r 0..4
        ind = trust_all(paths_old_onsite(8.0, r)["csv"]); s = K[("onsite", 8.0)]; s = s[s.r == r].iloc[0]; k8 += 1
        for c, v in ind.items():
            worst = max(worst, abs(v - float(s[c])))
    kc = 0
    for W in (2.0, 4.0):                                     # coupling only, W = 2 and 4
        for r in RS:
            pdir = f"L{L}_hx0.5_J1_Phi+_W{W:g}_D{D}_dt0.025_g8"; ind = trust_all(ROOT / "data/peps_strength/compare" / f"{pdir}_eta0_r{r:04d}.csv")
            s = K[("coupling", W)]; s = s[s.r == r].iloc[0]; kc += 1
            for c, v in ind.items():
                worst = max(worst, abs(v - float(s[c])))
    print(f"selfcheck: {n} full records (eta = 4, J = 1, r 5..9), trusted times of {m} + {k8} detuning-only and {kc} coupling-only runs; largest difference from the stored values {worst:.2e}")
    assert (n, m, k8, kc) == (5, 10, 5, 20) and worst < 1e-9
    return worst


# ---------------------------------------------------------------- evaluation (also run on stand-in numbers by --part dry)
def evaluate(per, K, out, title):
    out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(BOOT_SEED)
    per = per.copy(); per.to_csv(out / "perrun.csv", index=False)
    bun = lambda b: per[per.bundle == b].sort_values("r")
    for b, (J, eta, rs) in BUNDLES.items():
        assert list(bun(b).r) == list(rs), b
    T1tab = {4.0: K[("onsite", 4.0)].sort_values("r"),
             8.0: pd.concat([K[("onsite", 8.0)], bun("b0")[["r"] + list(QS) + ["cens_" + q[2:] for q in QS]]], ignore_index=True).sort_values("r")}
    for eta, g in T1tab.items():
        assert list(g.r) == list(RS), eta
    # group means
    rows = []
    for b, (J, eta, rs) in BUNDLES.items():
        g = bun(b); row = {"bundle": b, "J": J, "eta": eta, "n": len(g), "never_fail": int(g.cens_tot_loop_pair.sum()), "never_fail_all": int(g.cens_tot_loop_all.sum())}
        for q in QS + ("A",):
            row[q], row[q + "_se"] = mse(g[q])
        for nm, _lab in RULE_NAMES:
            row[f"late_{nm}"] = int(g[f"late_{nm}"].sum()); row[f"t_{nm}"] = float(g[f"t_{nm}"].mean())
        row["order_evolution_first"] = int((g.order == "시간진화").sum()); row["order_contraction_first"] = int((g.order == "수축").sum())
        row["wall_hours_min"], row["wall_hours_max"] = float(g.wall_hours.min()), float(g.wall_hours.max())
        rows.append(row)
    for eta, g in T1tab.items():
        row = {"bundle": f"J = 1 (eta = {eta:g})", "J": 1.0, "eta": eta, "n": len(g), "never_fail": int(g.cens_tot_loop_pair.sum()), "never_fail_all": int(g.cens_tot_loop_all.sum())}
        for q in QS:
            row[q], row[q + "_se"] = mse(g[q])
        rows.append(row)
    for W in (2.0, 4.0):
        g = K[("coupling", W)]; row = {"bundle": f"coupling only W = {W:g}", "J": 1.0, "eta": 0.0, "n": len(g), "never_fail": int(g.cens_tot_loop_pair.sum()), "never_fail_all": int(g.cens_tot_loop_all.sum())}
        for q in QS:
            row[q], row[q + "_se"] = mse(g[q])
        rows.append(row)
    cl = per[per.bundle == "c0"].sort_values("J"); assert list(cl.J) == list(CLEAN)
    for _, c in cl.iterrows():
        rows.append({"bundle": "c0", "J": c.J, "eta": 0.0, "n": 1, "never_fail": int(c.cens_tot_loop_pair), "never_fail_all": int(c.cens_tot_loop_all), **{q: float(c[q]) for q in QS}, "A": float(c.A),
                     **{f"late_{nm}": int(c[f"late_{nm}"]) for nm, _lab in RULE_NAMES}, **{f"t_{nm}": float(c[f"t_{nm}"]) for nm, _lab in RULE_NAMES}})
    gp = pd.DataFrame(rows); gp.to_csv(out / "groups.csv", index=False)
    # contrasts: T_u - T_1 (same on-site landscapes) and T_u - T_c (independent landscapes), every quantity
    rows, rd = [], []
    for b in ("a1", "a2", "b1", "b2"):
        J, eta, _ = BUNDLES[b]; W = MATCH[b]; u, o, c = bun(b), T1tab[eta], K[("coupling", W)]
        for q in QS:
            pm, ps, plo, phi = paired(u[q].values - o[q].values); ud, us, df, uh = welch(u[q].values, c[q].values)
            gap = float(o[q].mean() - c[q].mean())
            rows.append({"bundle": b, "J": J, "eta": eta, "W": W, "quantity": q, "T_u": float(u[q].mean()), "T_u_se": mse(u[q])[1], "T_1": float(o[q].mean()), "T_1_se": mse(o[q])[1],
                         "T_c": float(c[q].mean()), "T_c_se": mse(c[q])[1], "paired_Tu_minus_T1": pm, "paired_se": ps, "paired_ci_lo": plo, "paired_ci_hi": phi,
                         "Tu_minus_Tc": ud, "unpaired_se": us, "welch_df": df, "unpaired_ci_half": uh, "gap_T1_minus_Tc": gap,
                         "paired_min": float((u[q].values - o[q].values).min()), "paired_max": float((u[q].values - o[q].values).max())})
            if q == "t_tot_loop_pair":
                ga, gb, res, lab = reading(pm, ps, ud, us, uh, gap); g0, glo, ghi, nbad = g_boot(u[q].values, o[q].values, c[q].values, rng)
                rd.append({"bundle": b, "main": b in MAIN, "J": J, "eta": eta, "W": W, "T_u": float(u[q].mean()), "T_u_se": mse(u[q])[1], "never_fail_u": int(u.cens_tot_loop_pair.sum()),
                           "T_1": float(o[q].mean()), "never_fail_1": int(o.cens_tot_loop_pair.sum()), "T_c": float(c[q].mean()),
                           "ga_shorter_than_J1": ga, "gb_longer_than_coupling": gb, "resolution_ok": res, "reading": lab,
                           "g": g0, "g_ci_lo": glo, "g_ci_hi": ghi, "g_boot_nonpositive_denominator": nbad,
                           "paired_Tu_minus_T1": pm, "paired_se": ps, "Tu_minus_Tc": ud, "unpaired_se": us, "unpaired_ci_half": uh, "gap_T1_minus_Tc": gap})
    ct = pd.DataFrame(rows); ct.to_csv(out / "contrasts.csv", index=False); rd = pd.DataFrame(rd); rd.to_csv(out / "readings.csv", index=False)
    R = {x.bundle: x for _, x in rd.iterrows()}; C = lambda b, q: ct[(ct.bundle == b) & (ct.quantity == q)].iloc[0]
    main = [R[b].reading for b in MAIN]; overall = main[0] if main[0] == main[1] else "per bundle (the two main bundles read differently)"
    # criteria Y1-Y10 of the plan
    v = []
    for tag, b in (("Y1", "a1"), ("Y2", "b1")):
        v.append((tag, f"{b}: T_u - T_1 negative by at least 2 s.e. (paired)", f"{R[b].paired_Tu_minus_T1:+.2f} ± {R[b].paired_se:.2f}", bool(R[b].ga_shorter_than_J1)))
    for tag, b in (("Y3", "a1"), ("Y4", "b1")):
        lo, hi = FORECAST[b]
        v.append((tag, f"{b}: T_u - T_c below 2 s.e. (unpaired); point forecast T_u in {lo}-{hi}", f"{R[b].Tu_minus_Tc:+.2f} ± {R[b].unpaired_se:.2f}; T_u = {R[b].T_u:.2f} ({'inside' if lo <= R[b].T_u <= hi else 'outside'} the point forecast)",
                  bool(not R[b].gb_longer_than_coupling)))
    v.append(("Y5", "g >= 0.5 in a1 and b1 (point estimates)", f"{R['a1'].g:.2f} [{R['a1'].g_ci_lo:.2f}, {R['a1'].g_ci_hi:.2f}], {R['b1'].g:.2f} [{R['b1'].g_ci_lo:.2f}, {R['b1'].g_ci_hi:.2f}]", bool(R["a1"].g >= 0.5 and R["b1"].g >= 0.5)))
    y6, txt = True, []
    for rms, mab, eta in (("a1", "a2", 4.0), ("b1", "b2", 8.0)):
        d1 = float((bun(rms).t_tot_loop_pair.values - bun(mab).t_tot_loop_pair.values).mean()); d2 = float((bun(mab).t_tot_loop_pair.values - T1tab[eta].t_tot_loop_pair.values).mean())
        y6 &= bool(d1 <= 0 and d2 <= 0); txt.append(f"eta = {eta:g}: T_u(rms) - T_u(mean |J|) = {d1:+.2f}, T_u(mean |J|) - T_1 = {d2:+.2f}")
    v.append(("Y6", "larger coupling, shorter trusted time: T_u(rms) <= T_u(mean |J|) <= T_1 at eta = 4 and 8 (same-landscape means)", "; ".join(txt), y6))
    nb1, nb0 = int(bun("b1").cens_tot_loop_pair.sum()), int(bun("b0").cens_tot_loop_pair.sum())
    v.append(("Y7", "runs that never fail: b1 at most 2 of 10, b0 at least 2 of 5", f"b1 {nb1} of 10, b0 {nb0} of 5", bool(nb1 <= 2 and nb0 >= 2)))
    v.append(("Y8", "no disorder (c0): pair trusted time within 1.4-3.0 at all four J_u", ", ".join(f"J_u {c.J:g}: {c.t_tot_loop_pair:.2f}" for _, c in cl.iterrows()), bool(((cl.t_tot_loop_pair >= 1.4) & (cl.t_tot_loop_pair <= 3.0)).all())))
    e = [C(b, "t_evo_pair") for b in MAIN]
    v.append(("Y9", "evolution-error break time: T_u - T_1 negative by at least 2 s.e. (paired) in a1 and b1", ", ".join(f"{x.paired_Tu_minus_T1:+.2f} ± {x.paired_se:.2f}" for x in e),
              bool(all(x.paired_Tu_minus_T1 < 0 and abs(x.paired_Tu_minus_T1) >= 2 * x.paired_se for x in e))))
    late = int(per.late_primary.sum())
    v.append(("Y10", "three-indicator rule late in at most 2 of the new runs", f"{late} of {len(per)} (two-indicator rule: {int(per.late_R0.sum())})", bool(late <= 2)))
    vd = pd.DataFrame(v, columns=["id", "criterion", "observed", "holds"]); vd.to_csv(out / "verdicts.csv", index=False)
    show = ["bundle", "J", "eta", "r", "t_tot_loop_pair", "cens_tot_loop_pair", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all", "order", "A", "t_primary", "late_primary", "t_R0", "late_R0", "wall_hours"]
    lines = [f"# {title}", "", f"Reading by the rule of the plan (4.1): a1 **{R['a1'].reading}**, b1 **{R['b1'].reading}**; together: **{overall}**.", "",
             "## Readings (pair trusted time)", "", "```", rd.round(3).to_string(index=False), "```", "", "## Group means", "", "```", gp.round(3).to_string(index=False), "```", "",
             "## Contrasts (T_u - T_1 paired over on-site landscapes; T_u - T_c unpaired, Welch)", "", "```", ct.round(3).to_string(index=False), "```", "",
             "## Criteria", "", "```", vd.to_string(index=False), "```", "", "## Per run", "", "```", per[show].round(3).to_string(index=False), "```", ""]
    (out / "summary.md").write_text("\n".join(lines)); print("\n".join(lines))
    return rd, vd


def part_test():
    lat = Lattice(L)
    assert part_selfcheck() < 1e-9
    K = part_seen(verbose=False); recs = []
    for b, (J, eta, rs) in BUNDLES.items():
        for r in rs:
            recs.append({"bundle": b, **record(paths(J, eta, r), J, eta, r, lat)})
    for J in CLEAN:
        recs.append({"bundle": "c0", **record(paths(J, 0.0, 0), J, 0.0, 0, lat)})
    evaluate(pd.DataFrame(recs), K, OUT, "Coupling-size control: results (scripts/jscale_test.py --part test)")


def part_dry():
    """Runs evaluate() on stand-in numbers built from existing runs, to check before the results exist that it runs end to end.
    The stand-ins are existing J = 1 values divided by the coupling; nothing here is a result."""
    K = part_seen(verbose=False); st = pd.read_csv(MIX / "allruns_L4_r0-9.csv"); recs = []
    src = {4.0: st[np.isclose(st.W, 0.0) & np.isclose(st.eta, 4.0)].sort_values("r"), 8.0: st[np.isclose(st.W, 0.0) & np.isclose(st.eta, 16.0)].sort_values("r")}
    for b, (J, eta, rs) in BUNDLES.items():
        for r in rs:
            s = src[eta][src[eta].r == r].iloc[0]; rec = {"bundle": b, "J": J, "eta": eta, "r": r, "A": float(s.A), "order": s.order, "wall_hours": 1.0}
            for q in QS:
                rec[q] = round(float(s[q]) / J / 0.05) * 0.05; rec["cens_" + q[2:]] = bool(truthy(s["cens_" + q[2:]]) and J == 1.0)
            for nm, _lab in RULE_NAMES:
                rec[f"t_{nm}"] = 1.0; rec[f"late_{nm}"] = False
            recs.append(rec)
    for J in CLEAN:
        rec = {"bundle": "c0", "J": J, "eta": 0.0, "r": 0, "A": 0.3, "order": "수축", "wall_hours": 1.0}
        for q in QS:
            rec[q] = 2.0; rec["cens_" + q[2:]] = False
        for nm, _lab in RULE_NAMES:
            rec[f"t_{nm}"] = 1.0; rec[f"late_{nm}"] = False
        recs.append(rec)
    evaluate(pd.DataFrame(recs), K, OUT / "dry", "DRY RUN on stand-in numbers (not results): scripts/jscale_test.py --part dry")


def part_recheck():
    per = pd.read_csv(OUT / "perrun.csv"); worst = 0.0
    for _, row in per.iterrows():
        ind = trust_all(paths(float(row.J), float(row.eta), int(row.r))["csv"])
        for c, x in ind.items():
            worst = max(worst, abs(x - float(row[c])))
    pd.DataFrame([{"n_runs": len(per), "max_abs_difference": worst}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(per)} runs, three trusted times each, largest difference from perrun.csv {worst:.2e}")
    assert worst < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "seen", "dry", "test", "recheck"]); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[a.part]()

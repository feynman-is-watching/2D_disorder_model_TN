"""5x5 repeat of the two headline comparisons (plan and predictions: report/D_kind5_plan.md).  D = 8, h_x = 0.5, Trotter step 0.025,
landscapes r = 0 1 2 5 6 7 8 (those with an existing 5x5 run of on-site disorder only, eta = 4).

  python scripts/kind5_test.py --part selfcheck   # the per-run code and the separate trusted-time code reproduce stored values of existing 5x5 runs
  python scripts/kind5_test.py --part seen        # values known before the new runs       -> data/peps_kind5/analysis/seen.csv
  python scripts/kind5_test.py --part dry         # the evaluation code on stand-in numbers -> data/peps_kind5/analysis/dry/ (not results)
  python scripts/kind5_test.py --part test        # the new runs -> perrun, groups, contrasts, readings, verdicts, checks, noverdict, tolerance, summary
  python scripts/kind5_test.py --part recheck     # trusted times of the new runs recomputed from the comparison tables with separate code

Bundles: k1 = coupling disorder only, W = 2 (7 runs); k2 = on-site disorder only, eta = 4, uniform coupling J_u = 1.4 (7 runs);
k0 = no disorder at J_u = 1.14 and 1.4 (2 runs).  Notation of the plan: T_1 = on-site only, eta = 4, J = 1 (existing runs),
T_c = k1, T_u = k2, T_0(J) = no disorder at coupling J.  Every run goes through mechanism_mix2.run_record, the per-run code of the
earlier 5x5 rounds; the statistics and the 2 x 2 rule of the coupling-size control are imported from scripts/jscale_test.py.
The reading rules (4.1) and the criteria Z1-Z11 (4.2) are those of the plan, fixed before the runs; they are comparisons with
numbers written in advance, not statistical tests.  On 5x5 the dense PEPS state exists every 0.5 in time, so the evolution-only and
contraction-only break times are on a 0.5 grid; the trusted times of the total error are on the 0.05 grid."""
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
import mechanism_mix2 as m2  # noqa: E402
from jscale_test import g_boot, mse, paired, reading, welch  # noqa: E402  (frozen script of the 4x4 control: imported, not edited)
from mechanism_D import load_S0  # noqa: E402
from mechanism_mix import CRITS, RULE_NAMES, exact_quantities  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D = 5, 8
RS = (0, 1, 2, 5, 6, 7, 8)
W2, ETA, JU, JM = 2.0, 4.0, 1.4, 1.14
XK, PK = ROOT / "data/exact_kind5", ROOT / "data/peps_kind5"
XM, PM = ROOT / "data/exact_mix", ROOT / "data/peps_mix"
OUT = PK / "analysis"
MIX = PM / "mechanism"
F_TOL, TD_TOL = 0.01, 0.02
QS = ("t_tot_loop_pair", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all")
GAP4_HALF = 1.0425                                   # half of T_1 - T_c on 4x4 (5.385 - 3.300 = 2.085): threshold of "not replicated"
FORECAST = {"T_c": (3.3, 4.3), "T_u": (5.0, 6.0)}    # point forecasts of the plan (pair trusted time)
T0_FLOOR = 0.30                                      # Z7: T_0(1.14) >= T_0(1) - 0.30
EARLY_TD = 0.005                                     # Trotter check: evolution error at the dense times t <= 1
BOOT_SEED = 20261114
SCALES = (0.5, 0.75, 1.0, 1.5, 2.0)


def truthy(v):
    return str(v).lower() == "true"


def closed_F0(J, t):
    """Fully entangled fraction of the pair at h_x = 0 with uniform coupling J (six bonds leave the pair)."""
    return (1 + np.abs(np.cos(2 * J * np.asarray(t, float))) ** 6) / 2


def pdir(J, W):
    return f"L{L}_hx0.5_J{J:g}_Phi+" + (f"_W{W:g}" if W else "") + f"_D{D}_dt0.025_g8"


def paths_new(J, W, eta, r):
    """Files of this plan. exact0: the h_x = 0 run with the same couplings (W > 0), or the disorder-free h_x = 0 run at the uniform coupling J."""
    name = f"eta{eta:g}_r{r:04d}"; x = "L%d_hx{}_J%g_Phi+%s" % (L, J, f"_W{W:g}" if W else "")
    return {"csv": PK / "compare" / f"{pdir(J, W)}_{name}.csv", "peps": PK / pdir(J, W) / f"{name}.npz", "exact": XK / x.format("0.5") / f"{name}.npz",
            "exact0": XK / x.format("0") / (f"{name}.npz" if W else "eta0_r0000.npz")}


def paths_old(W, eta, r):
    """Existing 5x5 runs of the fifth round (r = 5..8): all three families live in the mix trees; the on-site-only exact reference is the step-C file."""
    name = f"eta{eta:g}_r{r:04d}"; wtag = f"_W{W:g}" if W > 0 else ""; d = f"L{L}_hx0.5_J1_Phi+{wtag}_D{D}_dt0.025_g8"
    return {"csv": PM / "compare" / f"{d}_{name}.csv", "peps": PM / d / f"{name}.npz", "exact": (XM if W > 0 else ROOT / "data/exact") / f"L{L}_hx0.5_J1_Phi+{wtag}" / f"{name}.npz",
            "exact0": (XM / f"L{L}_hx0_J1_Phi+{wtag}" / f"{name}.npz") if W > 0 else None}


def old_csv(W, eta, r):
    """Comparison table of an existing 5x5 run: r <= 2 in the first benchmarks (data/peps, data/peps_bond), r >= 5 in the mix tree."""
    wtag = f"_W{W:g}" if W > 0 else ""; name = f"L{L}_hx0.5_J1_Phi+{wtag}_D{D}_dt0.025_g8_eta{eta:g}_r{r:04d}.csv"
    root = PM if r >= 5 else (ROOT / "data/peps_bond" if W > 0 else ROOT / "data/peps")
    return root / "compare" / name


_BASE = {}


def baseline(J, p0=None):
    """Half-cut entropy of the h_x = 0 evolution with uniform coupling J (an on-site field does not change it)."""
    if J not in _BASE:
        if J == 1.0:
            _BASE[J] = load_S0(L)
        else:
            E0 = np.load(p0); t0 = np.asarray(E0["times"], float)
            assert np.allclose(E0["J_bond"], J) and not np.any(E0["eta_field"]), J
            assert np.abs(np.asarray(E0["fef_ab"], float) - closed_F0(J, t0)).max() < 1e-8, J          # the closed form used for A
            _BASE[J] = (t0, np.asarray(E0["S_half"], float))
    return _BASE[J]


def record(p_of, J, W, eta, r, lat):
    """One run -> the record of mechanism_mix2.run_record. p_of(W, eta, r) gives the file locations. For a uniform coupling J != 1 the
    h_x = 0 baseline and the closed form of the h_x = 0 pair fidelity are those of J (run_record itself assumes J = 1 there)."""
    m2.L = L; m2.locate = p_of; assert m2.D == D
    p = p_of(W, eta, r); Pz = np.load(p["peps"]); E = np.load(p["exact"])
    if W == 0:
        assert np.allclose(Pz["J_bond"], J) and (("J_bond" not in E.files) or np.allclose(E["J_bond"], J)), (J, eta, r)
        S0u = baseline(J, p["exact0"])
    else:
        assert J == 1.0; S0u = baseline(1.0)
    rec, _o, _rows = m2.run_record(W, eta, r, lat, S0u)
    if W == 0 and J != 1.0:
        t = np.asarray(E["times"], float); rec.update(exact_quantities(E, closed_F0(J, t), float(np.interp(5.0, *S0u))))
    rec["J"] = J
    return rec


# ---------------------------------------------------------------- separate implementation of the trusted times
PAIR = (("td_looptot_pair", TD_TOL), ("loop_dfef_ab", F_TOL))
ALL = PAIR + (("loop_dC_ab", F_TOL), ("td_looptot_tri", TD_TOL), ("td_looptot_plaq", TD_TOL), ("td_looptot_line4", TD_TOL))
EVO = (("td_evo_pair", TD_TOL), ("dfef_ab", F_TOL))


def trust(g, cols, scale=1.0, dense_only=False):
    """(last output time before the first violation of any (column, tolerance x scale), never violated). An undefined value is a
    violation. dense_only: only the output times at which the dense state exists (evolution error on 5x5)."""
    g = g.sort_values("t")
    if dense_only:
        g = g[g.dense.astype(bool)]
    bad = np.zeros(len(g), bool)
    for c, tol in cols:
        bad |= ~(g[c].abs().values <= scale * tol + 1e-12)
    if not bad.any():
        return float(g.t.values[-1]), True
    i = int(np.argmax(bad)); return (float(g.t.values[i - 1]) if i > 0 else 0.0), False


def trust_all(csv):
    g = pd.read_csv(csv)
    return {"t_tot_loop_pair": trust(g, PAIR)[0], "t_tot_loop_all": trust(g, ALL)[0], "t_evo_pair": trust(g, EVO, dense_only=True)[0]}


# ---------------------------------------------------------------- values that exist before the new runs
def known():
    both = pd.concat([pd.read_csv(MIX / "perrun_L5.csv"), pd.read_csv(MIX / "L5b_perrun.csv")], ignore_index=True)
    def fam(W, eta):
        g = both[np.isclose(both.W, W) & np.isclose(both.eta, eta)].sort_values("r")
        out = pd.DataFrame({"r": g.r.values.astype(int), **{q: g[q].values.astype(float) for q in QS}, **{"cens_" + q[2:]: [truthy(v) for v in g["cens_" + q[2:]]] for q in QS}})
        return out
    K = {"T1": fam(0.0, 4.0), "C05": fam(0.5, 0.0)}
    assert list(K["T1"].r) == list(RS) and list(K["C05"].r) == list(RS)
    cl = both[np.isclose(both.W, 0.0) & np.isclose(both.eta, 0.0)]; assert len(cl) == 1
    K["clean1"] = {q: float(cl[q].iloc[0]) for q in QS}
    g4 = pd.read_csv(ROOT / "data/peps_jscale/analysis/groups.csv"); g4 = g4.set_index("bundle")
    gap4 = float(g4.loc["J = 1 (eta = 4)", "t_tot_loop_pair"] - g4.loc["coupling only W = 2", "t_tot_loop_pair"])
    assert abs(gap4 / 2 - GAP4_HALF) < 1e-9, gap4
    s4 = pd.read_csv(ROOT / "data/peps_strength/analysis/perrun.csv"); s4 = s4[np.isclose(s4.W, W2) & s4.r.isin(RS)].sort_values("r")
    j4 = pd.read_csv(ROOT / "data/peps_jscale/analysis/perrun.csv"); j4 = j4[(j4.bundle == "a1") & j4.r.isin(RS)].sort_values("r")
    assert list(s4.r) == list(RS) and list(j4.r) == list(RS)
    K["L4_c"] = s4.t_tot_loop_pair.values.astype(float); K["L4_u"] = j4.t_tot_loop_pair.values.astype(float)     # 4x4: coupling only W = 2; control at J_u = 1.48
    return K


def part_seen(verbose=True):
    OUT.mkdir(parents=True, exist_ok=True); K = known(); rows = []
    for key, lab in (("T1", "on-site only, eta = 4, J = 1"), ("C05", "coupling only, W = 0.5")):
        g = K[key]; row = {"condition": lab, "n": len(g), "never_fail": int(g.cens_tot_loop_pair.sum())}
        for q in QS:
            row[q], row[q + "_se"] = mse(g[q])
        rows.append(row)
    rows.append({"condition": "no disorder, J = 1", "n": 1, "never_fail": 0, **K["clean1"]})
    t = pd.DataFrame(rows); t.to_csv(OUT / "seen.csv", index=False)
    if verbose:
        print(t.round(3).to_string(index=False)); print("on-site only, eta = 4, per landscape:", dict(zip(K["T1"].r, K["T1"].t_tot_loop_pair)))
    return K


# ---------------------------------------------------------------- self-check on existing 5x5 runs
def part_selfcheck():
    lat = Lattice(L); st = pd.read_csv(MIX / "L5b_perrun.csv"); K = known(); worst = 0.0; n = 0
    for W, eta in ((0.0, ETA), (0.5, 0.0)):                 # full records of r = 5..8 through record(): uniform J = 1, and coupling disorder
        for r in (5, 6, 7, 8):
            rec = record(paths_old, 1.0, W, eta, r, lat); n += 1
            s = st[np.isclose(st.W, W) & np.isclose(st.eta, eta) & (st.r == r)].iloc[0]
            for c in CRITS:
                worst = max(worst, abs(rec[f"t_{c}"] - float(s[f"t_{c}"]))); assert rec[f"cens_{c}"] == truthy(s[f"cens_{c}"]), (W, eta, r, c)
            worst = max(worst, abs(rec["A"] - float(s["A"])), abs(rec["early_td_evo"] - float(s["early_td_evo"])))
            assert rec["order"] == s["order"], (W, eta, r)
            for nm, _lab in RULE_NAMES:
                worst = max(worst, abs(rec[f"t_{nm}"] - float(s[f"t_{nm}"])))
    m = 0
    for W, eta, key in ((0.0, ETA, "T1"), (0.5, 0.0, "C05")):   # trusted times of all seven landscapes with the separate code
        for r in RS:
            ind = trust_all(old_csv(W, eta, r)); s = K[key]; s = s[s.r == r].iloc[0]; m += 1
            for c, v in ind.items():
                worst = max(worst, abs(v - float(s[c])))
    print(f"selfcheck: {n} full records (r 5..8: on-site only eta = 4, coupling only W = 0.5), trusted times of {m} runs with the separate code; "
          f"largest difference from the stored values {worst:.2e}")
    assert (n, m) == (8, 14) and worst < 1e-9
    return worst


# ---------------------------------------------------------------- evaluation (also run on stand-in numbers by --part dry)
def replication(d, s, half):
    """Reading (1) of the plan for d = T_1 - T_c with standard error s and 95% half-width `half`."""
    if d > 0 and d >= 2 * s:
        return "replicated"
    if d + half < GAP4_HALF:
        return "not replicated"
    return "undecided"


def evaluate(per, K, out, title, tol=None):
    out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(BOOT_SEED)
    per = per.copy(); per.to_csv(out / "perrun.csv", index=False)
    k1, k2 = per[per.bundle == "k1"].sort_values("r"), per[per.bundle == "k2"].sort_values("r"); k0 = per[per.bundle == "k0"].sort_values("J")
    assert list(k1.r) == list(RS) and list(k2.r) == list(RS) and list(np.round(k0.J, 2)) == [JM, JU]
    T1, C05 = K["T1"], K["C05"]; T0 = {1.0: K["clean1"]["t_tot_loop_pair"], JM: float(k0.t_tot_loop_pair.iloc[0]), JU: float(k0.t_tot_loop_pair.iloc[1])}
    # group means
    rows = []
    for lab, g, new in (("k1: coupling only W = 2", k1, True), ("k2: on-site only eta = 4, J_u = 1.4", k2, True), ("T_1: on-site only eta = 4, J = 1", T1, False), ("coupling only W = 0.5", C05, False)):
        row = {"group": lab, "n": len(g), "never_fail": int(g.cens_tot_loop_pair.sum()), "never_fail_all": int(g.cens_tot_loop_all.sum())}
        for q in QS:
            row[q], row[q + "_se"] = mse(g[q])
        if new:
            row["A"], row["A_se"] = mse(g.A)
            for nm, _lab in RULE_NAMES:
                row[f"late_{nm}"] = int(g[f"late_{nm}"].sum()); row[f"t_{nm}"] = float(g[f"t_{nm}"].mean())
            for o in ("시간진화", "수축", "동시", "둘 다 검열"):
                row["order_" + o] = int((g.order == o).sum())
            row["wall_hours_min"], row["wall_hours_max"] = float(g.wall_hours.min()), float(g.wall_hours.max())
        rows.append(row)
    for _, c in k0.iterrows():
        rows.append({"group": f"k0: no disorder, J_u = {c.J:g}", "n": 1, "never_fail": int(c.cens_tot_loop_pair), "never_fail_all": int(c.cens_tot_loop_all), **{q: float(c[q]) for q in QS}, "A": float(c.A),
                     **{f"late_{nm}": int(c[f"late_{nm}"]) for nm, _lab in RULE_NAMES}, **{f"t_{nm}": float(c[f"t_{nm}"]) for nm, _lab in RULE_NAMES}})
    rows.append({"group": "no disorder, J = 1", "n": 1, "never_fail": 0, **K["clean1"]})
    gp = pd.DataFrame(rows); gp.to_csv(out / "groups.csv", index=False)
    # contrasts for every quantity: (1) T_1 - T_c unpaired; (2) T_u - T_1 paired over the on-site landscapes, T_u - T_c unpaired
    rows = []
    for q in QS:
        d1, s1, df1, h1 = welch(T1[q].values, k1[q].values)
        pm, ps, plo, phi = paired(k2[q].values - T1[q].values); ud, us, dfu, uh = welch(k2[q].values, k1[q].values)
        rows.append({"quantity": q, "T_1": float(T1[q].mean()), "T_1_se": mse(T1[q])[1], "T_c": float(k1[q].mean()), "T_c_se": mse(k1[q])[1], "T_u": float(k2[q].mean()), "T_u_se": mse(k2[q])[1],
                     "T1_minus_Tc": d1, "T1_minus_Tc_se": s1, "T1_minus_Tc_df": df1, "T1_minus_Tc_ci_half": h1,
                     "paired_Tu_minus_T1": pm, "paired_se": ps, "paired_ci_lo": plo, "paired_ci_hi": phi,
                     "paired_min": float((k2[q].values - T1[q].values).min()), "paired_max": float((k2[q].values - T1[q].values).max()),
                     "Tu_minus_Tc": ud, "unpaired_se": us, "welch_df": dfu, "unpaired_ci_half": uh})
    ct = pd.DataFrame(rows); ct.to_csv(out / "contrasts.csv", index=False); C = ct.set_index("quantity")
    c = C.loc["t_tot_loop_pair"]; gap = float(c.T_1 - c.T_c)
    r1 = replication(float(c.T1_minus_Tc), float(c.T1_minus_Tc_se), float(c.T1_minus_Tc_ci_half))
    ga, gb, res, lab2 = reading(float(c.paired_Tu_minus_T1), float(c.paired_se), float(c.Tu_minus_Tc), float(c.unpaired_se), float(c.unpaired_ci_half), gap)
    g0, glo, ghi, nbad = g_boot(k2.t_tot_loop_pair.values, T1.t_tot_loop_pair.values, k1.t_tot_loop_pair.values, rng)
    both_hold = bool(r1 == "replicated" and lab2 in ("kind", "both"))
    rd = pd.DataFrame([{"reading_1_strength": r1, "T1_minus_Tc": float(c.T1_minus_Tc), "T1_minus_Tc_se": float(c.T1_minus_Tc_se), "T1_minus_Tc_ci_half": float(c.T1_minus_Tc_ci_half),
                        "reading_2_size": lab2, "ga_shorter_than_J1": ga, "gb_longer_than_coupling": gb, "resolution_ok": res,
                        "g": g0, "g_ci_lo": glo, "g_ci_hi": ghi, "g_boot_nonpositive_denominator": nbad, "sentence_allowed": both_hold,
                        "T_1": float(c.T_1), "T_c": float(c.T_c), "T_u": float(c.T_u), "T0_J1": T0[1.0], "T0_Jm": T0[JM], "T0_Ju": T0[JU]}])
    rd.to_csv(out / "readings.csv", index=False)
    # criteria Z1-Z11 of the plan
    new = pd.concat([k1, k2, k0]); a = C.loc["t_tot_loop_all"]; v = []
    inside = lambda x, key: "inside" if FORECAST[key][0] <= x <= FORECAST[key][1] else "outside"   # noqa: E731
    v.append(("Z1", "reading (1) is 'replicated': T_1 - T_c positive by at least 2 s.e. (unpaired)",
              f"{c.T1_minus_Tc:+.2f} ± {c.T1_minus_Tc_se:.2f} (95% half-width {c.T1_minus_Tc_ci_half:.2f}): {r1}; T_c = {c.T_c:.2f} ({inside(c.T_c, 'T_c')} the point forecast {FORECAST['T_c'][0]}-{FORECAST['T_c'][1]})", r1 == "replicated"))
    v.append(("Z2", "(na) holds: T_u - T_c positive by at least 2 s.e. (unpaired)",
              f"{c.Tu_minus_Tc:+.2f} ± {c.unpaired_se:.2f}; T_u = {c.T_u:.2f} ({inside(c.T_u, 'T_u')} the point forecast {FORECAST['T_u'][0]}-{FORECAST['T_u'][1]})", bool(gb)))
    v.append(("Z3", "(ga) does not hold: T_u - T_1 is not negative by 2 s.e. (paired)", f"{c.paired_Tu_minus_T1:+.2f} ± {c.paired_se:.2f} [{c.paired_ci_lo:+.2f}, {c.paired_ci_hi:+.2f}]", bool(not ga)))
    v.append(("Z4", "g < 0.5 (point estimate)", f"{g0:.2f} [{glo:.2f}, {ghi:.2f}]", bool(g0 < 0.5)))
    v.append(("Z5", "|T_c - T_0(1.4)| <= 2 s.e. of T_c", f"T_c - T_0(1.4) = {c.T_c - T0[JU]:+.2f}; s.e. of T_c {c.T_c_se:.2f}; T_0(1.4) = {T0[JU]:.2f}", bool(abs(c.T_c - T0[JU]) <= 2 * c.T_c_se)))
    v.append(("Z6", "T_u - T_0(1.4) >= 2 s.e. of T_u", f"{c.T_u - T0[JU]:+.2f}; s.e. of T_u {c.T_u_se:.2f}", bool(c.T_u - T0[JU] >= 2 * c.T_u_se)))
    v.append(("Z7", f"T_0(1.4) >= T_0(1) and T_0(1.14) >= T_0(1) - {T0_FLOOR}", f"T_0(1) = {T0[1.0]:.2f}, T_0(1.14) = {T0[JM]:.2f}, T_0(1.4) = {T0[JU]:.2f}",
              bool(T0[JU] >= T0[1.0] - 1e-9 and T0[JM] >= T0[1.0] - T0_FLOOR - 1e-9)))
    n1, n2 = int(k1.cens_tot_loop_pair.sum()), int(k2.cens_tot_loop_pair.sum())
    v.append(("Z8", "runs that never fail: k1 none of 7, k2 at most 1 of 7", f"k1 {n1} of 7, k2 {n2} of 7", bool(n1 == 0 and n2 <= 1)))
    da = -float(a.T1_minus_Tc)
    v.append(("Z9a", "trusted time with the 3- and 4-site regions: T_c - T_1 negative by at least 2 s.e. (unpaired)", f"{da:+.2f} ± {a.T1_minus_Tc_se:.2f}", bool(da < 0 and abs(da) >= 2 * a.T1_minus_Tc_se)))
    v.append(("Z9b", "trusted time with the 3- and 4-site regions: mean same-landscape difference T_u - T_1 negative (sign only)", f"{a.paired_Tu_minus_T1:+.2f} ± {a.paired_se:.2f}", bool(a.paired_Tu_minus_T1 < 0)))
    ne = int((k1.order == "시간진화").sum())
    v.append(("Z10", "k1: the evolution error breaks the pair criterion first (0.5 grid) in at least 5 of 7 runs",
              f"evolution first {ne}, contraction first {int((k1.order == '수축').sum())}, same time {int((k1.order == '동시').sum())}, neither {int((k1.order == '둘 다 검열').sum())}", bool(ne >= 5)))
    lp, l0 = int(new.late_primary.sum()), int(new.late_R0.sum())
    v.append(("Z11", "three-indicator rule late in at most 1 of the 16 new runs, on-site pair rule in at most 3", f"three-indicator rule {lp} of {len(new)}, on-site pair rule {l0}", bool(lp <= 1 and l0 <= 3)))
    vd = pd.DataFrame(v, columns=["id", "criterion", "observed", "holds"]); vd.to_csv(out / "verdicts.csv", index=False)
    # design check (not a prediction): Trotter step, from the evolution error at the dense times t <= 1
    ck = pd.DataFrame([{"check": f"evolution error (pair trace distance) at the dense times t <= 1 at most {EARLY_TD} in all new runs", "largest": float(new.early_td_evo.max()),
                        "runs_above": int((new.early_td_evo > EARLY_TD).sum()), "passes": bool((new.early_td_evo <= EARLY_TD).all())}])
    ck.to_csv(out / "checks.csv", index=False)
    # reported without a verdict
    nv = []
    for q in QS:
        pm, ps, plo, phi = paired(k1[q].values - C05[q].values)
        nv.append({"comparison": "coupling only, W = 2 minus W = 0.5 (same bond landscapes)", "quantity": q, "mean": pm, "se": ps, "ci_lo": plo, "ci_hi": phi})
    for lab, x, y in (("coupling only W = 2: 5x5 minus 4x4 (same landscape index)", k1.t_tot_loop_pair.values, K["L4_c"]),
                      ("on-site eta = 4 at the rms coupling: 5x5 (J_u = 1.4) minus 4x4 (J_u = 1.48), same landscape index", k2.t_tot_loop_pair.values, K["L4_u"])):
        pm, ps, plo, phi = paired(x - y); nv.append({"comparison": lab, "quantity": "t_tot_loop_pair", "mean": pm, "se": ps, "ci_lo": plo, "ci_hi": phi})
    nvd = pd.DataFrame(nv); nvd.to_csv(out / "noverdict.csv", index=False)
    if tol is not None:
        tol.to_csv(out / "tolerance.csv", index=False)
    show = ["bundle", "J", "W", "eta", "r", "t_tot_loop_pair", "cens_tot_loop_pair", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all", "order", "A", "t_primary", "late_primary", "t_R0", "late_R0", "early_td_evo", "wall_hours"]
    lines = [f"# {title}", "", f"Reading (1), matched strength: **{r1}**.  Reading (2), matched coupling size: **{lab2}**.  The sentence of the plan (4.1) is {'allowed' if both_hold else 'not allowed'}.", "",
             "## Readings (pair trusted time)", "", "```", rd.round(3).T.to_string(header=False), "```", "", "## Group means", "", "```", gp.round(3).to_string(index=False), "```", "",
             "## Contrasts", "", "```", ct.round(3).T.to_string(), "```", "", "## Criteria", "", "```", vd.to_string(index=False), "```", "",
             "## Design check (Trotter step)", "", "```", ck.to_string(index=False), "```", "", "## Reported without a verdict", "", "```", nvd.round(3).to_string(index=False), "```", ""]
    if tol is not None:
        lines += ["## Readings with every tolerance scaled (no verdict)", "", "```", tol.round(3).to_string(index=False), "```", ""]
    lines += ["## Per run", "", "```", per[[s for s in show if s in per.columns]].round(3).to_string(index=False), "```", ""]
    (out / "summary.md").write_text("\n".join(lines)); print("\n".join(lines))
    return rd, vd


def tolerance_table():
    """Readings (1) and (2) with both tolerances of the pair criterion multiplied by a common factor (reported without a verdict)."""
    rows = []
    for sc in SCALES:
        t1 = np.array([trust(pd.read_csv(old_csv(0.0, ETA, r)), PAIR, sc)[0] for r in RS])
        tc = np.array([trust(pd.read_csv(paths_new(1.0, W2, 0.0, r)["csv"]), PAIR, sc)[0] for r in RS])
        tu = np.array([trust(pd.read_csv(paths_new(JU, 0.0, ETA, r)["csv"]), PAIR, sc)[0] for r in RS])
        d1, s1, _df, h1 = welch(t1, tc); pm, ps, _lo, _hi = paired(tu - t1); ud, us, _d, uh = welch(tu, tc)
        ga, gb, _res, lab2 = reading(pm, ps, ud, us, uh, float(t1.mean() - tc.mean()))
        rows.append({"tolerance_scale": sc, "T_1": t1.mean(), "T_c": tc.mean(), "T_u": tu.mean(), "never_1": int((t1 >= 10 - 1e-9).sum()), "never_c": int((tc >= 10 - 1e-9).sum()), "never_u": int((tu >= 10 - 1e-9).sum()),
                     "T1_minus_Tc": d1, "T1_minus_Tc_se": s1, "reading_1": replication(d1, s1, h1), "paired_Tu_minus_T1": pm, "paired_se": ps, "Tu_minus_Tc": ud, "unpaired_se": us, "reading_2": lab2})
    return pd.DataFrame(rows)


def part_test():
    lat = Lattice(L)
    assert part_selfcheck() < 1e-9
    K = part_seen(verbose=False); recs = []
    for r in RS:
        recs.append({"bundle": "k1", **record(lambda W, eta, rr: paths_new(1.0, W, eta, rr), 1.0, W2, 0.0, r, lat)})
    for r in RS:
        recs.append({"bundle": "k2", **record(lambda W, eta, rr: paths_new(JU, 0.0, eta, rr), JU, 0.0, ETA, r, lat)})
    for J in (JM, JU):
        recs.append({"bundle": "k0", **record(lambda W, eta, rr, J=J: paths_new(J, 0.0, eta, rr), J, 0.0, 0.0, 0, lat)})
    per = pd.DataFrame(recs)
    for x in per.itertuples():                                 # the stored scale-1 values agree with the separate code used for the tolerance table
        assert abs(trust(pd.read_csv(paths_new(float(x.J), float(x.W), float(x.eta), int(x.r))["csv"]), PAIR)[0] - x.t_tot_loop_pair) < 1e-9
    evaluate(per, K, OUT, "5x5 repeat of the headline comparisons: results (scripts/kind5_test.py --part test)", tol=tolerance_table())


def part_dry():
    """Runs evaluate() on stand-in numbers built from existing runs, to check before the results exist that it runs end to end.
    Stand-ins: k1 = the stored coupling-only W = 0.5 values, k2 = the stored on-site values scaled by 0.9; nothing here is a result."""
    K = part_seen(verbose=False); recs = []
    def base(bundle, J, W, eta, r, src, f):
        rec = {"bundle": bundle, "J": J, "W": W, "eta": eta, "r": r, "A": 0.2, "order": "시간진화", "wall_hours": 1.0, "early_td_evo": 0.0001}
        for q in QS:
            rec[q] = round(float(src[q]) * f / 0.05) * 0.05; rec["cens_" + q[2:]] = False
        for nm, _lab in RULE_NAMES:
            rec[f"t_{nm}"] = 1.0; rec[f"late_{nm}"] = False; rec[f"margin_{nm}"] = rec["t_tot_loop_pair"] - 1.0
        return rec
    for r in RS:
        recs.append(base("k1", 1.0, W2, 0.0, r, K["C05"][K["C05"].r == r].iloc[0], 1.0))
    for r in RS:
        recs.append(base("k2", JU, 0.0, ETA, r, K["T1"][K["T1"].r == r].iloc[0], 0.9))
    for J in (JM, JU):
        recs.append(base("k0", J, 0.0, 0.0, 0, K["clean1"], 1.1))
    evaluate(pd.DataFrame(recs), K, OUT / "dry", "DRY RUN on stand-in numbers (not results): scripts/kind5_test.py --part dry")


def part_recheck():
    per = pd.read_csv(OUT / "perrun.csv"); worst = 0.0
    for _, row in per.iterrows():
        ind = trust_all(paths_new(float(row.J), float(row.W), float(row.eta), int(row.r))["csv"])
        for c, x in ind.items():
            worst = max(worst, abs(x - float(row[c])))
    pd.DataFrame([{"n_runs": len(per), "max_abs_difference": worst}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(per)} runs, three trusted times each, largest difference from perrun.csv {worst:.2e}")
    assert worst < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "seen", "dry", "test", "recheck"]); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[a.part]()

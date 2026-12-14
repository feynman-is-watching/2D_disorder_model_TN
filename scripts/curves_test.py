#!/usr/bin/env python
"""Tolerance-free comparison of the headline groups: error-versus-time curves (report/D_curves_plan.md). No new runs: the comparison
tables of finished runs (data/peps*/compare/*.csv) are summarised differently.
  python scripts/curves_test.py --part check       files, columns, time grids (no error value is read out)
  python scripts/curves_test.py --part selfcheck   the first-passage code at tolerance scale 1 against the stored trusted times (known values)
  python scripts/curves_test.py --part test        curves, summaries, contrasts, readings, expectations E1-E6 -> data/review_20261114/curves_*.csv
Definitions (plan, section 3): e(t) = max(td/0.02, |dF|/0.01) of the loop-corrected pair state against the exact state; L = log10 e
(floor 1e-3; undefined -> 50); M = mean of L over the output times 2 <= t <= 6; Tbar = mean over the tolerance scales 2^(k/6), k = -6..6,
of the trusted time T(s). Contrasts: (1) same strength, (ga) coupling size (paired), (na) what remains; 2-s.e. rule.
The statistics are those of scripts/jscale_test.py (imported; that script is frozen and is not edited)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from jscale_test import g_boot, mse, paired, welch  # noqa: E402

OUT = ROOT / "data/review_20261114"
TD_TOL, F_TOL = 0.02, 0.01
E_FLOOR, E_UNDEF = 1e-3, 50.0
WIN, WINS, WIN_ALL = (2.0, 6.0), ((1.0, 3.0), (3.0, 5.0), (5.0, 8.0)), (1.0, 3.0)
LEVELS = 2.0 ** (np.arange(-6, 7) / 6.0)            # 0.5 ... 2, 13 levels (Tbar)
LEVELS_WIDE = 2.0 ** (np.arange(-12, 13) / 6.0)     # 0.25 ... 4, 25 levels (display)
BOOT_SEED = 2026111402
PAIR = (("td_looptot_pair", TD_TOL), ("loop_dfef_ab", F_TOL))
ALL = PAIR + (("loop_dC_ab", F_TOL), ("td_looptot_tri", TD_TOL), ("td_looptot_plaq", TD_TOL), ("td_looptot_line4", TD_TOL))
RS5, RS4 = (0, 1, 2, 5, 6, 7, 8), tuple(range(10))


# ---------------------------------------------------------------- files
def f5_new(J, W, eta, r):
    return ROOT / "data/peps_kind5/compare" / (f"L5_hx0.5_J{J:g}_Phi+" + (f"_W{W:g}" if W else "") + f"_D8_dt0.025_g8_eta{eta:g}_r{r:04d}.csv")


def f5_old(W, eta, r):
    """existing 5x5 runs: r <= 2 first benchmarks (data/peps on-site, data/peps_bond coupling), r >= 5 the mix tree"""
    name = "L5_hx0.5_J1_Phi+" + (f"_W{W:g}" if W else "") + f"_D8_dt0.025_g8_eta{eta:g}_r{r:04d}.csv"
    root = ROOT / "data/peps_mix" if r >= 5 else (ROOT / "data/peps_bond" if W else ROOT / "data/peps")
    return root / "compare" / name


def f4_u(J, eta, r):
    return ROOT / "data/peps_jscale/compare" / f"L4_hx0.5_J{J:g}_Phi+_D8_dt0.025_g8_eta{eta:g}_r{r:04d}.csv"


def f4_1(eta, r):
    """detuning only at J = 1 on 4x4: r <= 4 first benchmark; r >= 5 the mix tree (eta = 4) or the coupling-size run (eta = 8)"""
    name = f"L4_hx0.5_J1_Phi+_D8_dt0.025_g8_eta{eta:g}_r{r:04d}.csv"
    if r <= 4:
        return ROOT / "data/peps/compare" / name
    return (ROOT / "data/peps_mix/compare" if eta == 4.0 else ROOT / "data/peps_jscale/compare") / name


def f4_c(W, r):
    return ROOT / "data/peps_strength/compare" / f"L4_hx0.5_J1_Phi+_W{W:g}_D8_dt0.025_g8_eta0_r{r:04d}.csv"


COMP = {
    "L5": {"title": "5x5: eta = 4 against W = 2", "L": 5, "eta": 4.0, "W": 2.0, "Ju": 1.4, "rs": RS5,
           "T1": [f5_old(0, 4.0, r) for r in RS5], "Tu": [f5_new(1.4, 0, 4.0, r) for r in RS5], "Tc": [f5_new(1.0, 2.0, 0.0, r) for r in RS5],
           "extra": {"coupling only W = 0.5": [f5_old(0.5, 0.0, r) for r in RS5]},
           "clean": {1.0: f5_old(0, 0.0, 0), 1.14: f5_new(1.14, 0, 0.0, 0), 1.4: f5_new(1.4, 0, 0.0, 0)}},
    "L4a": {"title": "4x4: eta = 4 against W = 2", "L": 4, "eta": 4.0, "W": 2.0, "Ju": 1.48, "rs": RS4,
            "T1": [f4_1(4.0, r) for r in RS4], "Tu": [f4_u(1.48, 4.0, r) for r in RS4], "Tc": [f4_c(2.0, r) for r in RS4],
            "extra": {"on-site eta = 4, J_u = 1.22": [f4_u(1.22, 4.0, r) for r in RS4]},
            "clean": {1.0: f4_1(0.0, 0), 1.22: f4_u(1.22, 0.0, 0), 1.48: f4_u(1.48, 0.0, 0)}},
    "L4b": {"title": "4x4: eta = 8 against W = 4", "L": 4, "eta": 8.0, "W": 4.0, "Ju": 2.45, "rs": RS4,
            "T1": [f4_1(8.0, r) for r in RS4], "Tu": [f4_u(2.45, 8.0, r) for r in RS4], "Tc": [f4_c(4.0, r) for r in RS4],
            "extra": {"on-site eta = 8, J_u = 2.07": [f4_u(2.07, 8.0, r) for r in RS4]},
            "clean": {1.0: f4_1(0.0, 0), 2.07: f4_u(2.07, 0.0, 0), 2.45: f4_u(2.45, 0.0, 0)}},
}
ROLE_LABEL = {"T1": "on-site only, J = 1", "Tu": "on-site only, uniform J_u", "Tc": "coupling disorder only"}


# ---------------------------------------------------------------- one run
def load(csv):
    g = pd.read_csv(csv).sort_values("t"); t = g.t.values.astype(float)
    assert len(t) == 201 and abs(t[0]) < 1e-12 and abs(t[-1] - 10.0) < 1e-9 and np.allclose(np.diff(t), 0.05), csv
    col = lambda c: g[c].values.astype(float)
    dense = g.dense.astype(bool).values
    with np.errstate(invalid="ignore"):
        e_pair = np.maximum(np.abs(col("td_looptot_pair")) / TD_TOL, np.abs(col("loop_dfef_ab")) / F_TOL)        # NaN if either is undefined
        e_all = e_pair.copy()
        for c, tol in ALL[2:]:
            e_all = np.maximum(e_all, np.abs(col(c)) / tol)
        e_evo = np.where(dense, np.maximum(np.abs(col("td_evo_pair")) / TD_TOL, np.abs(col("dfef_ab")) / F_TOL), np.nan)
        e_con = np.where(dense, np.maximum(np.abs(col("td_loop_pair")) / TD_TOL, np.abs(col("loop_dfef_ab") - col("dfef_ab")) / F_TOL), np.nan)
    return {"t": t, "dense": dense, "e_pair": e_pair, "e_all": e_all, "e_evo": e_evo, "e_con": e_con, "frame": g}


def logerr(e):
    """log10 of the normalised error; undefined -> E_UNDEF, values below the floor -> E_FLOOR. Returns (L, undefined mask, floored mask)."""
    u = ~np.isfinite(e); x = np.where(u, E_UNDEF, e); fl = x < E_FLOOR
    return np.log10(np.maximum(x, E_FLOOR)), u, fl


def window(t, a, b):
    return (t >= a - 1e-9) & (t <= b + 1e-9)


def first_passage(frame, cols, s):
    """(last output time before the first violation of any (column, tolerance x s), never violated); an undefined value is a
    violation. Identical to the trusted-time code of the earlier analyses at s = 1."""
    t = frame.t.values.astype(float); bad = np.zeros(len(t), bool)
    for c, tol in cols:
        bad |= ~(np.abs(frame[c].values.astype(float)) <= s * tol + 1e-12)
    if not bad.any():
        return float(t[-1]), True
    i = int(np.argmax(bad)); return (float(t[i - 1]) if i > 0 else 0.0), False


def run_record(csv):
    d = load(csv); t = d["t"]; rec = {}
    L, u, fl = logerr(d["e_pair"]); w = window(t, *WIN)
    rec.update(M=float(L[w].mean()), n_window=int(w.sum()), n_undef_window=int(u[w].sum()), n_floor_window=int(fl[w].sum()), n_undef_pair=int(u.sum()))
    for a, b in WINS:
        ww = window(t, a, b); rec[f"M_{a:g}_{b:g}"] = float(L[ww].mean())
    La, ua, _fa = logerr(d["e_all"]); wa = window(t, *WIN_ALL)
    rec.update(M_all=float(La[wa].mean()), n_undef_all_window=int(ua[wa].sum()))
    for nm in ("evo", "con"):                                # dense output times only
        e = d[f"e_{nm}"]; ww = w & d["dense"]; Ld, ud, fd = logerr(e[ww])
        rec[f"M_{nm}"] = float(Ld.mean()); rec[f"n_{nm}_window"] = int(ww.sum()); rec[f"n_undef_{nm}"] = int(ud.sum()); rec[f"n_floor_{nm}"] = int(fd.sum())
    Ts = [first_passage(d["frame"], PAIR, s) for s in LEVELS]
    rec.update(Tbar=float(np.mean([a for a, _ in Ts])), n_levels_never=int(sum(c for _, c in Ts)))
    t1, c1 = first_passage(d["frame"], PAIR, 1.0); ta, ca = first_passage(d["frame"], ALL, 1.0)
    rec.update(T_scale1=t1, never_scale1=c1, T_all_scale1=ta, never_all_scale1=ca)
    wide = [first_passage(d["frame"], PAIR, s) for s in LEVELS_WIDE]
    return rec, L, La, d, wide


# ---------------------------------------------------------------- statistics
def label_2x2(pm, ps, ud, us):
    """2 x 2 rule of the plan (section 4) on 'longer is better' variables: pm, ps = paired x_u - x_1; ud, us = unpaired x_u - x_c."""
    ga = bool(pm < 0 and abs(pm) >= 2 * ps); gb = bool(ud > 0 and ud >= 2 * us)
    return ga, gb, ("size" if (ga and not gb) else ("kind" if (gb and not ga) else ("both" if (ga and gb) else "undecided")))


def contrast_set(x1, xu, xc, rng):
    """x: 'longer is better' (trusted times, or minus the mean log error). Same-strength contrast x_1 - x_c (Welch), coupling-size
    contrast x_u - x_1 (paired), remaining contrast x_u - x_c (Welch), share g = (x_1 - x_u)/(x_1 - x_c) with a bootstrap interval."""
    x1, xu, xc = (np.asarray(v, float) for v in (x1, xu, xc))
    kd, ks, kdf, kh = welch(x1, xc); pm, ps, plo, phi = paired(xu - x1); ud, us, udf, uh = welch(xu, xc)
    ga, gb, lab = label_2x2(pm, ps, ud, us); g0, glo, ghi, nbad = g_boot(xu, x1, xc, rng)
    return {"kind": kd, "kind_se": ks, "kind_ci_half": kh, "kind_holds": bool(kd > 0 and kd >= 2 * ks), "size": pm, "size_se": ps, "size_ci_lo": plo, "size_ci_hi": phi,
            "size_min": float((xu - x1).min()), "size_max": float((xu - x1).max()), "rest": ud, "rest_se": us, "rest_ci_half": uh, "ga": ga, "gb": gb, "label": lab,
            "g": g0, "g_ci_lo": glo, "g_ci_hi": ghi, "g_boot_nonpositive_denominator": nbad,
            "x1": float(x1.mean()), "x1_se": mse(x1)[1], "xu": float(xu.mean()), "xu_se": mse(xu)[1], "xc": float(xc.mean()), "xc_se": mse(xc)[1]}


METRICS = (("M", -1.0, "mean log10 normalised pair error, 2 <= t <= 6 (main)"), ("Tbar", 1.0, "tolerance-averaged pair trusted time, scales 0.5-2"),
           ("M_1_3", -1.0, "mean log10 pair error, 1 <= t <= 3"), ("M_3_5", -1.0, "mean log10 pair error, 3 <= t <= 5"), ("M_5_8", -1.0, "mean log10 pair error, 5 <= t <= 8"),
           ("M_all", -1.0, "mean log10 error with the 3- and 4-site regions, 1 <= t <= 3"), ("M_evo", -1.0, "mean log10 evolution-only pair error, 2 <= t <= 6 (dense times)"),
           ("M_con", -1.0, "mean log10 contraction-only pair error, 2 <= t <= 6 (dense times)"), ("T_scale1", 1.0, "pair trusted time at the nominal tolerance (known)"))


# ---------------------------------------------------------------- parts
def part_check():
    for k, c in COMP.items():
        fs = c["T1"] + c["Tu"] + c["Tc"] + [f for v in c["extra"].values() for f in v] + list(c["clean"].values())
        miss = [str(f) for f in fs if not Path(f).exists()]; assert not miss, miss
        need = {"t", "dense", "td_looptot_pair", "loop_dfef_ab", "loop_dC_ab", "td_looptot_tri", "td_looptot_plaq", "td_looptot_line4", "td_evo_pair", "dfef_ab", "td_loop_pair"}
        for f in fs:
            assert need <= set(pd.read_csv(f, nrows=0).columns), f
            t = pd.read_csv(f, usecols=["t"]).t.values; assert len(t) == 201 and np.allclose(np.diff(np.sort(t)), 0.05), f
        print(f"{k}: {len(fs)} files, columns and time grid as expected")


def stored_values():
    """Trusted times already on file (pair, and with the 3- and 4-site regions), keyed by the comparison table."""
    import kind5_test as k5
    import jscale_test as js
    S = {}
    p5 = pd.read_csv(ROOT / "data/peps_kind5/analysis/perrun.csv")
    for x in p5.itertuples():
        S[f5_new(float(x.J), float(x.W), float(x.eta), int(x.r))] = (x.t_tot_loop_pair, x.t_tot_loop_all)
    K5 = k5.known()
    for i, r in enumerate(RS5):
        S[f5_old(0, 4.0, r)] = (K5["T1"].t_tot_loop_pair.values[i], K5["T1"].t_tot_loop_all.values[i]); S[f5_old(0.5, 0.0, r)] = (K5["C05"].t_tot_loop_pair.values[i], K5["C05"].t_tot_loop_all.values[i])
    S[f5_old(0, 0.0, 0)] = (K5["clean1"]["t_tot_loop_pair"], K5["clean1"]["t_tot_loop_all"])
    pj = pd.read_csv(ROOT / "data/peps_jscale/analysis/perrun.csv")
    for x in pj.itertuples():
        S[f4_u(float(x.J), float(x.eta), int(x.r))] = (x.t_tot_loop_pair, x.t_tot_loop_all)      # a1 a2 b1 b2, b0 (J = 1, eta = 8, r 5..9), c0
    K4 = js.known()
    for (fam, v), tab in ((k, K4[k]) for k in K4 if isinstance(k, tuple)):
        for x in tab.itertuples():
            f = f4_1(v, int(x.r)) if fam == "onsite" else f4_c(v, int(x.r))
            S[f] = (x.t_tot_loop_pair, x.t_tot_loop_all)
    on = pd.read_csv(ROOT / "data/peps/mechanism/break_L4.csv"); c0 = on[(on.D == 8) & np.isclose(on.eta, 0.0) & (on.r == 0)]      # no disorder, J = 1, 4x4
    S[f4_1(0.0, 0)] = (float(c0[c0.criterion == "tot_loop_pair"].t_good.iloc[0]), float(c0[c0.criterion == "tot_loop_all"].t_good.iloc[0]))
    return S


def part_selfcheck():
    S = stored_values(); worst = 0.0; n = 0; missing = []
    for k, c in COMP.items():
        fs = c["T1"] + c["Tu"] + c["Tc"] + [f for v in c["extra"].values() for f in v] + list(c["clean"].values())
        for f in fs:
            if f not in S:
                missing.append(str(f)); continue
            fr = pd.read_csv(f).sort_values("t"); tp = first_passage(fr, PAIR, 1.0)[0]; ta = first_passage(fr, ALL, 1.0)[0]
            worst = max(worst, abs(tp - S[f][0]), abs(ta - S[f][1])); n += 1
    print(f"selfcheck: {n} runs, pair trusted time and trusted time with the 3- and 4-site regions at tolerance scale 1; largest difference from the stored values {worst:.2e}")
    print("runs without a stored value (not checked):", missing if missing else "none")
    assert worst < 1e-9
    return n, worst, missing


def part_test():
    OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(BOOT_SEED)
    per, tim, lev, con, tcon = [], [], [], [], []
    summary = ["# Error-versus-time curves: results (scripts/curves_test.py --part test)", ""]
    for k, c in COMP.items():
        groups = {"T1": c["T1"], "Tu": c["Tu"], "Tc": c["Tc"], **{f"extra: {nm}": fs for nm, fs in c["extra"].items()}}
        store = {}
        for role, fs in groups.items():
            recs, Ls, Las, wides, evo, conn = [], [], [], [], [], []
            for r, f in zip(c["rs"], fs):
                rec, L, La, d, wide = run_record(f); rec.update(comparison=k, role=role, r=r, file=str(Path(f).relative_to(ROOT))); recs.append(rec); Ls.append(L); Las.append(La); wides.append(wide)
                evo.append(np.where(d["dense"], logerr(d["e_evo"])[0], np.nan)); conn.append(np.where(d["dense"], logerr(d["e_con"])[0], np.nan)); t = d["t"]; dense = d["dense"]
            per += recs; Ls, Las, evo, conn = (np.array(v) for v in (Ls, Las, evo, conn)); store[role] = {"recs": pd.DataFrame(recs), "L": Ls, "La": Las}
            n = len(fs)
            with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore")
                sL, sA, sE, sC = (A.std(axis=0, ddof=1) / np.sqrt(n) for A in (Ls, Las, evo, conn)); mE, mC = evo.mean(axis=0), conn.mean(axis=0)
            for i, ti in enumerate(t):
                tim.append({"comparison": k, "role": role, "t": ti, "n": n, "mean_L": Ls[:, i].mean(), "se_L": sL[i], "min_L": Ls[:, i].min(), "max_L": Ls[:, i].max(),
                            "mean_L_all": Las[:, i].mean(), "se_L_all": sA[i], "mean_L_evo": mE[i] if dense[i] else np.nan, "se_L_evo": sE[i] if dense[i] else np.nan,
                            "mean_L_con": mC[i] if dense[i] else np.nan, "se_L_con": sC[i] if dense[i] else np.nan})
            for j, s in enumerate(LEVELS_WIDE):
                v = np.array([w_[j][0] for w_ in wides]); nv = int(sum(w_[j][1] for w_ in wides)); m, e = mse(v)
                lev.append({"comparison": k, "role": role, "scale": s, "n": n, "T_mean": m, "T_se": e, "never": nv})
        for J, f in c["clean"].items():
            rec, L, La, d, wide = run_record(f); rec.update(comparison=k, role=f"clean J_u = {J:g}", r=0, file=str(Path(f).relative_to(ROOT))); per.append(rec)
            for i, ti in enumerate(d["t"]):
                tim.append({"comparison": k, "role": f"clean J_u = {J:g}", "t": ti, "n": 1, "mean_L": L[i], "mean_L_all": La[i]})
            for j, s in enumerate(LEVELS_WIDE):
                lev.append({"comparison": k, "role": f"clean J_u = {J:g}", "scale": s, "n": 1, "T_mean": wide[j][0], "never": int(wide[j][1])})
        R1, Ru, Rc = store["T1"]["recs"], store["Tu"]["recs"], store["Tc"]["recs"]
        for name, sign, desc in METRICS:
            cs = contrast_set(sign * R1[name].values, sign * Ru[name].values, sign * Rc[name].values, rng)
            row = {"comparison": k, "metric": name, "description": desc, "is_log_error": sign < 0, "mean_1": float(R1[name].mean()), "se_1": mse(R1[name])[1], "mean_u": float(Ru[name].mean()), "se_u": mse(Ru[name])[1],
                   "mean_c": float(Rc[name].mean()), "se_c": mse(Rc[name])[1]}
            row.update({kk: vv for kk, vv in cs.items() if kk not in ("x1", "x1_se", "xu", "xu_se", "xc", "xc_se")})
            if sign < 0:     # for log errors report the coupling-size contrast as M_u - M_1 (positive = larger error); kind = M_c - M_1 and rest = M_c - M_u already have that sign
                row["size"], row["size_ci_lo"], row["size_ci_hi"], row["size_min"], row["size_max"] = -cs["size"], -cs["size_ci_hi"], -cs["size_ci_lo"], -cs["size_max"], -cs["size_min"]
            con.append(row)
        # time-resolved contrasts of the pair error (positive = larger error)
        L1, Lu, Lc = store["T1"]["L"], store["Tu"]["L"], store["Tc"]["L"]
        for i, ti in enumerate(t):
            kd, ks, _a, _b = welch(Lc[:, i], L1[:, i]); pm, ps, _c, _d = paired(Lu[:, i] - L1[:, i]); ud, us, _e, _f = welch(Lc[:, i], Lu[:, i])
            tcon.append({"comparison": k, "t": ti, "kind": kd, "kind_se": ks, "size": pm, "size_se": ps, "rest": ud, "rest_se": us})
    per = pd.DataFrame(per); tim = pd.DataFrame(tim); lev = pd.DataFrame(lev); con = pd.DataFrame(con); tcon = pd.DataFrame(tcon)
    per.to_csv(OUT / "curves_perrun.csv", index=False); tim.to_csv(OUT / "curves_time.csv", index=False); lev.to_csv(OUT / "curves_levels.csv", index=False)
    con.to_csv(OUT / "curves_contrasts.csv", index=False); tcon.to_csv(OUT / "curves_timecontrast.csv", index=False)
    # expectations E1-E6 of the plan
    C = lambda k, m: con[(con.comparison == k) & (con.metric == m)].iloc[0]
    ks = list(COMP)
    e1 = [bool(C(k, "M").kind_holds) for k in ks]; e2 = [bool(C(k, "M").gb) for k in ks]; e3 = [bool(C(k, "M").ga) for k in ks]
    g4 = [float(C(k, "M").g) for k in ("L5", "L4a")]
    e5a = [bool(C(k, "Tbar").gb) for k in ks]; e5b = [float(C(k, "Tbar")["size"]) for k in ("L5", "L4a")]     # fixed after the results: .size is the length of the row, not the column
    a5, a4 = C("L5", "M_all"), C("L4a", "M_all")
    fmt = lambda v: ", ".join(f"{k} {'yes' if x else 'no'}" for k, x in zip(ks, v))
    V = [("E1", "(1) holds on M in all three comparisons", fmt(e1), all(e1)),
         ("E2", "(na) holds on M in all three comparisons", fmt(e2), all(e2)),
         ("E3", "(ga) holds on M in at least two of the three comparisons", fmt(e3), sum(e3) >= 2),
         ("E4", "point estimate of g_M between 0.2 and 0.6 for 5x5 and 4x4 (ga)", f"L5 {g4[0]:.2f}, L4a {g4[1]:.2f}", all(0.2 <= g <= 0.6 for g in g4)),
         ("E5", "Tbar: (na) holds in all three; point estimate of T_u - T_1 negative for 5x5 and 4x4 (ga)", f"(na): {fmt(e5a)}; T_u - T_1: L5 {e5b[0]:+.2f}, L4a {e5b[1]:+.2f}", all(e5a) and all(v < 0 for v in e5b)),
         ("E6", "error with the 3- and 4-site regions: 5x5 (na) yes and (ga) no; 4x4 (ga) yes and (na) no",
          f"L5 (ga) {'yes' if a5.ga else 'no'}, (na) {'yes' if a5.gb else 'no'}; L4a (ga) {'yes' if a4.ga else 'no'}, (na) {'yes' if a4.gb else 'no'}", bool(a5.gb and not a5.ga and a4.ga and not a4.gb))]
    V = pd.DataFrame(V, columns=["id", "expectation", "observed", "holds"]); V.to_csv(OUT / "curves_verdicts.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    show = con[["comparison", "metric", "mean_1", "mean_u", "mean_c", "kind", "kind_se", "kind_holds", "size", "size_se", "ga", "rest", "rest_se", "gb", "label", "g", "g_ci_lo", "g_ci_hi"]]
    summary += ["## Contrasts (log errors: positive = larger error; times: T_1 - T_c, T_u - T_1, T_u - T_c)", "", "```", show.round(3).to_string(index=False), "```", "",
                "## Expectations", "", "```", V.to_string(index=False), "```", "",
                "## Undefined and floored values in the windows", "", "```",
                per.groupby(["comparison", "role"])[["n_undef_window", "n_floor_window", "n_undef_all_window", "n_undef_pair", "n_floor_evo", "n_floor_con", "n_levels_never"]].sum().to_string(), "```", ""]
    (OUT / "curves_summary.md").write_text("\n".join(summary)); print("\n".join(summary))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["check", "selfcheck", "test"]); a = ap.parse_args()
    {"check": part_check, "selfcheck": part_selfcheck, "test": part_test}[a.part]()

#!/usr/bin/env python
"""Longitudinal field with the sizes of the landscape and one sign, h_i = eta |u_i|: the reading rules of report/D_absfield_plan.md.

  --part selfcheck   existing values reproduced by the functions of this script; the planned files counted
  --part seen        the values known before the runs (three of the four cells, the 'independent sites' estimate)
  --part dry         stand-in numbers: labels, sentences and verdict lines must take the values worked out by hand
  --part exact       the exact runs: position q', the four cells, the estimate, tables without a verdict        (after step 2 of the driver)
  --part peps        the PEPS runs: position q' from the error curves, rules, tolerance table                    (after step 4 of the driver)
  --part recheck     trusted times of the new PEPS runs through a separate implementation

Definitions (plan, sections 2 and 3)
  field   h_i = eta |u_i| (u: the site landscape of realisation r): the random field eta u_i of the same landscape with every sign made +
  cells   uniform field h = eta / sqrt 3 (one run) | sign only random: h s_i, p = 1/2 (the sign-random study) | size only random: eta |u_i| (here)
          | sign and size random: eta u_i (the random field).  The three random cells use the same landscapes.
  q'      (mean of the size-random group - mean of the random-field group) / (uniform-field value - mean of the random-field group);
          interval (10,000 resamples of the landscapes, both groups together) and labels from binary_test.position:
          'uniform side' if the lower end > 0.5, 'random side' if the upper end < 0.5, otherwise 'undecided'; zero excluded if the lower end > 0
  main verdicts: q' of F1, each field size (exact, landscapes r 0..99); second: q' of -M (PEPS, r 0..9)
  G_r     'independent sites' estimate: mean over the pair and its six neighbours of f(eta |u_i|); f = F1 of the uniform field against the
          field, linear between the computed field values (14 earlier values and 5, 6, 7, 8 of this study), constant beyond the last one
Exact per-run values, the position and the PEPS per-run values come from the frozen script of the sign-random study (scripts/binary_test.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import binary_test as bt  # noqa: E402  (xvals, bloch_product, position, pdiff, se, exact_group, exact_random, exact_uniform, peps_record, peps_old_*)
from tnent import Lattice, landscape  # noqa: E402

L, D, MS = bt.L, bt.D, bt.MS
XS = ROOT / "data/exact_absfield"; PSD = ROOT / "data/peps_absfield"; OUT = PSD / "analysis"; DESIGN = PSD / "design"; BIN = ROOT / "data/peps_binary/analysis"
HS, ETA, RX, RP, R20, QX, QP, SCALES = bt.HS, bt.ETA, bt.RX, bt.RP, bt.R20, bt.QX, bt.QP, bt.SCALES
UNI_NEW = (5.0, 6.0, 7.0, 8.0)                                         # uniform-field values added for the curve f
UNI_OLD = {0.0: "data/exact/L4_hx0.5_J1_Phi+/eta0_r0000.npz", **{h: f"data/exact_hz/L4_hx0.5_J1_Phi+_hz{h:g}/eta0_r0000.npz" for h in (0.5, 2.31, 4.62)},
           **{h: f"data/exact_hzscan/L4_hx0.5_J1_Phi+_hz{h:g}/eta0_r0000.npz" for h in (0.58, 1.0, 1.15, 1.5, 2.0, 2.5, 3.0, 3.46, 4.0, 4.5)}}
SEED = 2026112431; HX = 0.5
AB1_MAX, AB2_LO, AB2_HI, AB4_MIN, AB5_MIN, AB8_MAX = 0.35, 0.15, 0.60, 0.7, 0.7, 1
KNOWN_SIGN = {2.31: "random side", 4.62: "uniform side"}             # labels of the sign-random study (p = 1/2, exact F1): the sentences below build on them
N_EXACT = len(HS) * len(RX) * 2 + len(UNI_NEW); N_PEPS = len(HS) * len(RP)
assert N_EXACT == 404 and N_PEPS == 20 and len(UNI_OLD) == 14
se, position, pdiff = bt.se, bt.position, bt.pdiff


# ---------------------------------------------------------------- files
def exact_path(h, r, bell="Phi+"):
    return XS / f"L{L}_hx0.5_J1_{bell}_etaabs" / f"eta{ETA[h]:g}_r{r:04d}.npz"


def uniform_new_path(hz):
    return XS / f"L{L}_hx0.5_J1_Phi+_hz{hz:g}" / "eta0_r0000.npz"


def peps_paths(h, r):
    pdir = f"L{L}_hx0.5_J1_Phi+_etaabs_D{D}_dt0.025_g8"; name = f"eta{ETA[h]:g}_r{r:04d}"
    return {"csv": PSD / "compare" / f"{pdir}_{name}.csv", "peps": PSD / pdir / f"{name}.npz", "exact": exact_path(h, r)}


def exact_files():
    return [exact_path(h, r, b) for h in HS for r in RX for b in ("Phi+", "none")] + [uniform_new_path(hz) for hz in UNI_NEW]


def peps_jobs():
    return [(h, r) for h in HS for r in RP]


def local_sites(lat):
    a, b = lat.pair(); nb = {i: [] for i in range(lat.N)}
    for i, j in lat.bonds():
        nb[i].append(j); nb[j].append(i)
    loc = sorted({a, b} | set(nb[a]) | set(nb[b])); assert len(loc) == 8
    return loc


# ---------------------------------------------------------------- per-run values
def check_file(z, h, r, bell, lat, what):
    """The file holds the run of the plan: field eta |u| of landscape r, couplings 1, Bell state, transverse field."""
    m = json.loads(str(z["meta"])); f = ETA[h] * np.abs(landscape(lat, MS, r))
    assert float(m["hx"]) == 0.5 and float(m["J"]) == 1.0 and float(m["eta"]) == ETA[h] and float(m.get("hz", 0.0)) == 0.0 and float(m.get("hs", 0.0)) == 0.0 and m["bell"] == bell and int(m["r"]) == r, what
    assert m["eta_mode"] == "abs" and np.array_equal(np.asarray(z["eta_field"], float), f) and (f >= 0).all() and np.allclose(np.asarray(z["J_bond"], float), 1.0), what
    return f


def size_group(h, rs, lat):
    """Per-landscape values of the size-random cell: the run with the Bell pair and the run without it (same field)."""
    loc = local_sites(lat); rows = []
    for r in rs:
        z = np.load(exact_path(h, r)); f = check_file(z, h, r, "Phi+", lat, (h, r)); zc = np.load(exact_path(h, r, "none")); check_file(zc, h, r, "none", lat, (h, r, "none"))
        rows.append({"h": h, "eta": ETA[h], "r": r, **bt.xvals(z), "P155": bt.bloch_product(zc), "n_negative_in_landscape": int((landscape(lat, MS, r) < 0).sum()), "min_local_field": float(f[loc].min()),
                     "n_local_below_hx": int((f[loc] < HX).sum())})
    return pd.DataFrame(rows)


def uniform_curve(with_new=True):
    """F1 of the uniform field against the field (lattice without disorder): frame h, F1, source."""
    rows = []
    for h in sorted(UNI_OLD):
        z = np.load(ROOT / UNI_OLD[h], allow_pickle=True); assert np.allclose(np.asarray(z["eta_field"], float), h), h
        rows.append({"h": h, **bt.xvals(z), "source": "earlier"})
    if with_new:
        for h in UNI_NEW:
            z = np.load(uniform_new_path(h)); m = json.loads(str(z["meta"]))
            assert np.allclose(np.asarray(z["eta_field"], float), h) and float(m["hz"]) == h and float(m["eta"]) == 0.0 and m["bell"] == "Phi+" and m.get("eta_mode", "signed") == "signed", h
            rows.append({"h": h, **bt.xvals(z), "source": "this study"})
    return pd.DataFrame(rows).sort_values("h").reset_index(drop=True)


def estimate(h, cur, lat, rs=RX):
    """G_r of the plan for the landscapes rs (the same number for the random field and the size-random field: only |h_i| enters)."""
    loc = local_sites(lat); mag = ETA[h] * np.abs(np.array([landscape(lat, MS, r) for r in rs]))
    f = lambda x: np.interp(np.asarray(x, float), cur.h.values, cur.F1.values)
    return f(mag[:, loc]).mean(1), float((mag > cur.h.max()).mean()), float(f(ETA[h] / 2))


def peps_record(h, r, lat):
    P = peps_paths(h, r); z = np.load(P["peps"]); m = json.loads(str(z["meta"])); f = check_file(z, h, r, "Phi+", lat, (h, r, "peps"))
    assert int(m["D"]) == D and abs(float(m["dt"]) - 0.025) < 1e-12 and np.array_equal(np.asarray(np.load(P["exact"])["eta_field"], float), f), (h, r)
    rec = bt.js.record(P, 1.0, ETA[h], r, lat); c = bt.hs.curve(P["csv"]); ep, _epi, fli = bt.hb.episode(P["csv"])
    assert abs(c["T"] - rec["t_tot_loop_pair"]) < 1e-9 and abs(c["T_all"] - rec["t_tot_loop_all"]) < 1e-9, (h, r)
    e0 = float(bt.hb.cv.load(P["csv"])["e_pair"][0])
    rec.update(h=h, **c, crossing=ep["label"], jump_after=ep["jump_after"], n_fail_intervals=ep["n_fail_intervals"], n_pass=ep["n_pass"], n_undef=ep["n_undef"], undef_t0=bool(not np.isfinite(e0)),
               fail_intervals="; ".join(f"{a_:.2f}-{b_:.2f}" for a_, b_, _ in fli))
    return rec


# ---------------------------------------------------------------- the reading rules of the plan
def pos(xm, xr, xu, rng, sign=1.0):
    x = position(xm, xr, xu, rng, sign); x["size"] = x.pop("binary"); x["zero_excluded"] = bool(x["q_lo"] > 0.0)
    return x


def cell_sentence(h, label):
    """The sentence of section 3.1 of the plan for one field size (the label of the sign-random study is known)."""
    if label == "undecided":
        return f"h = {h:g}: undecided (label and interval only)"
    if KNOWN_SIGN[h] == "uniform side":
        return (f"h = {h:g}: scattering the sizes alone brought the first revival to the side of the random field; scattering the signs alone did not" if label == "random side"
                else f"h = {h:g}: with only one of the two scattered (sign or size) the first revival stayed on the side of the uniform field")
    return (f"h = {h:g}: scattering either one alone (sign or size) brought the first revival to the side of the random field" if label == "random side"
            else f"h = {h:g}: only the field with scattered signs went to the side of the random field; with only the sizes scattered it stayed on the side of the uniform field")


def evaluate_exact(U, RD, SG, B, cur, lat, out, title, with_csv=True):
    """U: h -> exact values of the uniform field; RD: h -> frame of the random field; SG: h -> frame of the sign-random group (p = 1/2); B: h -> frame of the size-random group
    (all on the landscapes RX); cur: uniform-field curve for the estimate."""
    rng = np.random.default_rng(SEED); Q, CL, PD, LS, ES = [], [], [], [], []; sp = lambda a, b: float(stats.spearmanr(a, b).statistic) if np.ptp(a) > 0 and np.ptp(b) > 0 else float("nan")
    for h in HS:
        g = B[h].sort_values("r").reset_index(drop=True); rd = RD[h].sort_values("r").reset_index(drop=True); sg = SG[h].sort_values("r").reset_index(drop=True)
        assert g.r.tolist() == rd.r.tolist() == sg.r.tolist() == list(RX); keep = (g.r != R20).values
        for q_, sn in QX:
            Q.append({"h": h, "quantity": q_, "landscapes": "all", **pos(g[q_], rd[q_], U[h][q_], rng, sn)})
            Q.append({"h": h, "quantity": q_, "landscapes": "without 20", **pos(g[q_][keep], rd[q_][keep], U[h][q_], rng, sn)})
        Q.append({"h": h, "quantity": "F155", "landscapes": "all", **pos(g["F155"], rd["F155"], U[h]["F155"], rng, 1.0)})
        for name, x in (("uniform field", None), ("sign only random (p = 1/2)", sg), ("size only random", g), ("sign and size random (random field)", rd)):
            if x is None:
                CL.append({"h": h, "cell": name, "n": 1, **{q_: float(U[h][q_]) for q_, _ in QX}, "C155": float(U[h]["C155"])})
            else:
                CL.append({"h": h, "cell": name, "n": len(x), **{q_: float(x[q_].mean()) for q_, _ in QX}, **{q_ + "_se": se(x[q_]) for q_, _ in QX}, "F1_sd": float(x["F1"].std(ddof=1)), "F1_without_20": float(x["F1"][keep].mean()),
                           "C155": float(x["C155"].mean()), "P155": float(x["P155"].mean()) if "P155" in x else np.nan,
                           "rho_P_C": sp(x["P155"], x["C155"]) if "P155" in x else np.nan})
        Fu = float(U[h]["F1"]); Fm, Fr, Fs = g["F1"].values, rd["F1"].values, sg["F1"].values
        PD.append({"h": h, "contrast": "size only random minus random field (same landscapes): the sign effect at random size", **pdiff(Fm, Fr)})
        PD.append({"h": h, "contrast": "uniform minus sign only random: the sign effect at uniform size", **pdiff(Fu - Fs, np.zeros(len(Fs)))})
        PD.append({"h": h, "contrast": "uniform minus size only random: the size effect at one sign", **pdiff(Fu - Fm, np.zeros(len(Fm)))})
        PD.append({"h": h, "contrast": "sign only random minus random field (same landscapes): the size effect at random sign", **pdiff(Fs, Fr)})
        PD.append({"h": h, "contrast": "interaction I = (uniform - sign only random) - (size only random - random field)", **pdiff((Fu - Fs) - (Fm - Fr), np.zeros(len(Fm)))})
        PD.append({"h": h, "contrast": "size only random minus sign only random (same landscapes)", **pdiff(Fm, Fs)})
        LS.append({"h": h, "spearman_size_random": sp(Fm, Fr), "spearman_sign_random": sp(Fs, Fr), "spearman_size_sign": sp(Fm, Fs), "n_size_above_random": int((Fm > Fr + 1e-12).sum()), "n_size_above_uniform": int((Fm > Fu + 1e-12).sum()),
                   "sd_size": float(Fm.std(ddof=1)), "sd_random": float(Fr.std(ddof=1)), "sd_sign": float(Fs.std(ddof=1)), "sd_size_minus_random": float((Fm - Fr).std(ddof=1)),
                   "landscape20_size_minus_random": float(Fm[~keep][0] - Fr[~keep][0])})
        G, above, f_mean = estimate(h, cur, lat); gap = Fu - Fr.mean()
        ES.append({"h": h, "curve_points": len(cur), "curve_end": float(cur.h.max()), "share_of_sites_above_curve_end": above, "G_mean": float(G.mean()), "G_se": se(G), "G_minus_size": float((G - Fm).mean()), "G_minus_size_se": se(G - Fm),
                   "G_minus_random": float((G - Fr).mean()), "G_minus_random_se": se(G - Fr), "spearman_G_size": sp(G, Fm), "spearman_G_random": sp(G, Fr), "q_if_size_equals_G": float((G.mean() - Fr.mean()) / gap),
                   "F1_uniform_at_mean_field": f_mean, "mean_field": ETA[h] / 2, "size_minus_uniform_at_mean_field": float(Fm.mean() - f_mean)})
        B[h] = g.assign(G=G, F1_random=Fr, F1_sign_random=Fs)
    Q, CL, PD, LS, ES = (pd.DataFrame(x) for x in (Q, CL, PD, LS, ES))
    qm = lambda h, qn="F1", ls="all": Q[np.isclose(Q.h, h) & (Q.quantity == qn) & (Q.landscapes == ls)].iloc[0]
    pdm = lambda h, key: PD[np.isclose(PD.h, h) & PD.contrast.str.startswith(key)].iloc[0]; lsm = lambda h: LS[np.isclose(LS.h, h)].iloc[0]; esm = lambda h: ES[np.isclose(ES.h, h)].iloc[0]
    S = pd.DataFrame([{"item": f"main verdict (exact, F1), h = {h:g}", "label": qm(h)["label"], "zero_excluded": bool(qm(h)["zero_excluded"]), "reading": cell_sentence(h, qm(h)["label"])} for h in HS])
    fq = lambda x: f"q' = {x['q']:.2f} [{x['q_lo']:.2f}, {x['q_hi']:.2f}] ('{x['label']}')"
    V = pd.DataFrame([
        {"id": "AB1", "expectation": f"h = 4.62: q' of F1 <= {AB1_MAX:g} (point estimate)", "observed": fq(qm(4.62)), "holds": bool(qm(4.62)["q"] <= AB1_MAX)},
        {"id": "AB2", "expectation": f"h = 2.31: q' of F1 between {AB2_LO:g} and {AB2_HI:g} (point estimate)", "observed": fq(qm(2.31)), "holds": bool(AB2_LO <= qm(2.31)["q"] <= AB2_HI)},
        {"id": "AB3", "expectation": "both field sizes: the 95% interval of q' lies above 0", "observed": "; ".join(f"h = {h:g}: lower end {qm(h)['q_lo']:+.3f}" for h in HS), "holds": bool(all(qm(h)["q_lo"] > 0 for h in HS))},
        {"id": "AB4", "expectation": f"both field sizes: Spearman correlation of F1 between the size-random field and the random field over the landscapes >= {AB4_MIN:g}",
         "observed": "; ".join(f"h = {h:g}: {lsm(h)['spearman_size_random']:+.2f}" for h in HS), "holds": bool(all(lsm(h)["spearman_size_random"] >= AB4_MIN for h in HS))},
        {"id": "AB5", "expectation": f"both field sizes: the estimate G is above the size-random mean (mean G - mean F1 > 0) and its Spearman correlation with F1 is >= {AB5_MIN:g}",
         "observed": "; ".join(f"h = {h:g}: {esm(h)['G_minus_size']:+.3f} +- {esm(h)['G_minus_size_se']:.3f}, {esm(h)['spearman_G_size']:+.2f}" for h in HS),
         "holds": bool(all(esm(h)["G_minus_size"] > 0 and esm(h)["spearman_G_size"] >= AB5_MIN for h in HS))},
        {"id": "AB6", "expectation": "h = 2.31: interaction I > 0 (the sign effect is smaller when the sizes are scattered)", "observed": f"{pdm(2.31, 'interaction')['mean']:+.3f} +- {pdm(2.31, 'interaction')['se']:.3f}",
         "holds": bool(pdm(2.31, "interaction")["mean"] > 0)}])
    if with_csv:
        out.mkdir(parents=True, exist_ok=True)
        for nm, x in (("exact_q", Q), ("exact_cells", CL), ("exact_paired", PD), ("exact_landscape", LS), ("exact_estimate", ES), ("exact_sentences", S), ("exact_verdicts", V), ("exact_curve", cur)):
            x.to_csv(out / f"{nm}.csv", index=False)
        pd.concat(B.values(), ignore_index=True).to_csv(out / "exact_perrun.csv", index=False)
        pd.set_option("display.width", 320); pd.set_option("display.max_columns", 80); pd.set_option("display.max_colwidth", 200)
        Qm = Q[(Q.quantity == "F1")][["h", "landscapes", "q", "q_lo", "q_hi", "label", "zero_excluded", "one_inside", "size", "random", "uniform", "boot_left_out"]]
        txt = [f"# {title}", "", "Main verdict: position q' of the first-revival fidelity F1 between the random field (0) and the uniform field (1):", "", "```", Qm.round(3).to_string(index=False), "```", "",
               "Sentences of the plan that apply:", "", "```", S.to_string(index=False), "```", "", "Expectations:", "", "```", V.to_string(index=False), "```", "",
               "The four cells (means over the landscapes):", "", "```", CL[["h", "cell", "n", "F1", "F1_se", "F1_sd", "F1_without_20", "C1", "F2", "F3", "Cbar", "S5", "tail", "C155", "P155", "rho_P_C"]].round(3).to_string(index=False), "```", "",
               "Differences of F1 (effects of the sign and of the size, interaction):", "", "```", PD.round(4).to_string(index=False), "```", "", "Landscape by landscape:", "", "```", LS.round(3).to_string(index=False), "```", "",
               "'Independent sites' estimate G:", "", "```", ES.round(4).T.to_string(), "```", "", "Uniform-field curve F1(h):  " + "  ".join(f"{a:g}: {b:.3f}" for a, b in zip(cur.h, cur.F1)), "",
               "Position q' in the other quantities (no verdict; all landscapes):", "", "```", Q[(Q.quantity != "F1") & (Q.landscapes == "all")][["h", "quantity", "q", "q_lo", "q_hi", "label", "size", "random", "uniform"]].round(3).to_string(index=False), "```", ""]
        (out / "exact_summary.md").write_text("\n".join(txt)); print("\n".join(txt))
    return Q, S, V, PD, LS, ES


def evaluate_peps(PU, PR, PS, PB, out, title, with_csv=True):
    """PU: h -> curve values of the uniform field; PR: h -> frame of the random field; PS: h -> frame of the sign-random group (p = 1/2); PB: h -> frame of the size-random group (landscapes RP)."""
    rng = np.random.default_rng(SEED + 1); Q, GR, PD = [], [], []
    for h in HS:
        g = PB[h].sort_values("r").reset_index(drop=True); rd = PR[h].sort_values("r").reset_index(drop=True); sg = PS[h].sort_values("r").reset_index(drop=True); assert g.r.tolist() == rd.r.tolist() == sg.r.tolist() == list(RP)
        for q_, sn in QP:
            if q_ in g and q_ in rd and np.all(np.isfinite(g[q_])) and np.all(np.isfinite(rd[q_])):
                Q.append({"h": h, "quantity": q_, **pos(g[q_], rd[q_], PU[h][q_], rng, sn)})
        for q_ in ("M", "Tbar", "T", "T_all"):
            PD.append({"h": h, "quantity": q_, "contrast": "size only random minus random field (same landscapes)", **pdiff(g[q_], rd[q_])})
            PD.append({"h": h, "quantity": q_, "contrast": "size only random minus sign only random (same landscapes)", **pdiff(g[q_], sg[q_])})
        GR.append({"h": h, "group": "uniform field", "n": 1, "never_fail": int(bool(PU[h]["never"])), **{q_: float(PU[h][q_]) for q_, _ in QP if q_ in PU[h]}})
        for name, x in (("sign only random (p = 1/2)", sg), ("size only random", g), (f"random field eta = {ETA[h]:g}", rd)):
            GR.append({"h": h, "group": name, "n": len(x), "never_fail": int(x.never.astype(bool).sum()), **{q_: float(x[q_].mean()) for q_, _ in QP if q_ in x}, **{q_ + "_se": se(x[q_]) for q_, _ in QP if q_ in x}})
    Q, GR, PD = pd.DataFrame(Q), pd.DataFrame(GR), pd.DataFrame(PD)
    allnew = pd.concat(PB.values(), ignore_index=True); n_new = len(allnew)
    late = {"primary": int(allnew.late_primary.astype(bool).sum()), "R0": int(allnew.late_R0.astype(bool).sum())}
    qm = lambda h, qn="M": Q[np.isclose(Q.h, h) & (Q.quantity == qn)].iloc[0]
    fq = lambda x: f"q' = {x['q']:.2f} [{x['q_lo']:.2f}, {x['q_hi']:.2f}] ('{x['label']}')"
    S = pd.DataFrame([{"item": "second verdict (PEPS, -M)", "reading": "PEPS error at equal times: " + ", ".join(f"h = {h:g}: '{qm(h)['label']}'" for h in HS)}])
    V = pd.DataFrame([
        {"id": "AB7", "expectation": "h = 4.62: q' of -M < 0.5 (PEPS, point estimate)", "observed": fq(qm(4.62)), "holds": bool(qm(4.62)["q"] < 0.5)},
        {"id": "AB8", "expectation": f"the three-indicator rule is late in at most {AB8_MAX} of the {N_PEPS} new PEPS runs", "observed": f"three-indicator rule {late['primary']}, rule of Result 5 {late['R0']} (of {n_new})",
         "holds": bool(late["primary"] <= AB8_MAX)}])
    if with_csv:
        out.mkdir(parents=True, exist_ok=True)
        for nm, x in (("peps_q", Q), ("peps_groups", GR), ("peps_paired", PD), ("peps_sentences", S), ("peps_verdicts", V)):
            x.to_csv(out / f"{nm}.csv", index=False)
        pd.set_option("display.width", 320); pd.set_option("display.max_columns", 80); pd.set_option("display.max_colwidth", 200)
        cross = allnew.groupby(["h", "crossing"]).size().rename("runs").reset_index() if "crossing" in allnew else pd.DataFrame()
        txt = [f"# {title}", "", "Second verdict: position q' between the random field (0) and the uniform field (1), from the PEPS error (M) and, without a verdict, the other quantities:", "", "```",
               Q[["h", "quantity", "q", "q_lo", "q_hi", "label", "zero_excluded", "one_inside", "size", "random", "uniform", "boot_left_out"]].round(3).to_string(index=False), "```", "",
               "Sentence of the plan that applies:", "", "```", S.to_string(index=False), "```", "", "Expectations:", "", "```", V.to_string(index=False), "```", "",
               "Groups:", "", "```", GR[[c_ for c_ in ("h", "group", "n", "never_fail", "T", "T_se", "Tbar", "Tbar_se", "M", "M_se", "T_all", "T_all_se", "M_all", "M_evo", "M_con") if c_ in GR]].round(3).to_string(index=False), "```", "",
               "Same-landscape differences:", "", "```", PD.round(3).to_string(index=False), "```", "",
               "How the runs cross the pair criterion (hzbd_test.classify: 'present' = abrupt):", "", "```", cross.to_string(index=False), "```", ""]
        (out / "peps_summary.md").write_text("\n".join(txt)); print("\n".join(txt))
    return Q, S, V


# ---------------------------------------------------------------- parts
def part_selfcheck():
    lat = Lattice(L)
    assert bt.Path(bt.__file__).read_bytes() == (ROOT / "review/binary_test_asof_20261124_before_results.py").read_bytes(), "scripts/binary_test.py differs from its frozen copy"
    # (i) the tables of the sign-random study, re-read from the files through the functions used here
    BG = pd.read_csv(BIN / "exact_groups.csv"); BQ = pd.read_csv(BIN / "exact_q.csv"); d1 = 0.0
    for h in HS:
        u = bt.exact_uniform(h); rd = bt.exact_random(h); sg = bt.exact_group(h, "landscape", 0.5, RX, lat)
        g = lambda name: BG[np.isclose(BG.h, h) & BG.group.str.startswith(name)].iloc[0]; q = BQ[np.isclose(BQ.h, h) & np.isclose(BQ.p, 0.5) & (BQ.quantity == "F1") & (BQ.landscapes == "all")].iloc[0]
        d1 = max(d1, abs(u["F1"] - g("uniform").F1), abs(rd["F1"].mean() - g("random").F1), abs(sg["F1"].mean() - g("sign-random p = 0.5").F1), abs(se(sg["F1"]) - g("sign-random p = 0.5").F1_se),
                 abs((sg["F1"].mean() - rd["F1"].mean()) / (u["F1"] - rd["F1"].mean()) - q.q))
        assert q.label == KNOWN_SIGN[h], (h, q.label)
    print(f"selfcheck (i): F1 of the three existing cells and the position of the sign-random study re-read from the files: largest difference {d1:.1e}; its labels are {KNOWN_SIGN}"); assert d1 < 1e-12
    # (ii) the design values of the plan (estimate from the 14 earlier field values)
    E4 = pd.read_csv(DESIGN / "estimate_L4.csv").set_index("h_rms"); C4 = pd.read_csv(DESIGN / "cells_L4.csv").set_index("h_rms"); cur = uniform_curve(with_new=False); d2 = 0.0
    for h in HS:
        G, above, _ = estimate(h, cur, lat); rd = bt.exact_random(h)
        d2 = max(d2, abs(G.mean() - E4.loc[h].estimate_G8_mean), abs((G - rd["F1"].values).mean() - E4.loc[h].G8_minus_random_mean), abs(above - E4.loc[h].share_of_sites_above_curve_end), abs(rd["F1"].mean() - C4.loc[h].F1_random))
    print(f"selfcheck (ii): the 'independent sites' estimate of the plan reproduced from the 14 earlier field values: largest difference {d2:.1e}"); assert d2 < 1e-12 and len(cur) == 14
    # (iii) the position: identical to the uniform value -> 1, identical to the random group -> 0, zero excluded or not
    rng = np.random.default_rng(1); xr = bt.exact_random(2.31)["F1"].values; xu = bt.exact_uniform(2.31)["F1"]
    a = pos(np.full(len(xr), xu), xr, xu, rng); b = pos(xr, xr, xu, rng); c = pos(xr + 0.25 * (xu - xr.mean()), xr, xu, rng)
    assert abs(a["q"] - 1) < 1e-12 and a["label"] == "uniform side" and a["zero_excluded"] and abs(b["q"]) < 1e-12 and b["label"] == "random side" and not b["zero_excluded"]
    assert abs(c["q"] - 0.25) < 1e-12 and c["label"] == "random side" and c["zero_excluded"] and abs(c["size"] - (xr.mean() + 0.25 * (xu - xr.mean()))) < 1e-12
    print("selfcheck (iii): position q' = 1 for the uniform value, 0 for the random group (zero not excluded), 0.25 with zero excluded")
    # (iv) PEPS: the three existing cells
    PGb = pd.read_csv(BIN / "peps_groups.csv"); d4 = 0.0
    for h in HS:
        pu = bt.peps_old_uniform(h); pr = bt.peps_old_random(h); ps = pd.DataFrame([bt.peps_record(h, "landscape", 0.5, r, lat) for r in RP]); g = lambda name: PGb[np.isclose(PGb.h, h) & PGb.group.str.startswith(name)].iloc[0]
        d4 = max(d4, abs(pu["M"] - g("uniform").M), abs(pr["M"].mean() - g("random").M), abs(ps["M"].mean() - g("sign-random p = 0.5").M), abs(ps["T"].mean() - g("sign-random p = 0.5")["T"]), abs(pr["T"].mean() - g("random")["T"]))
    print(f"selfcheck (iv): PEPS values of the three existing cells re-read from the files: largest difference {d4:.1e}"); assert d4 < 1e-12
    # (v) landscape 20 and the planned files
    U_ = np.array([landscape(lat, MS, r) for r in RX]); neg = (U_ < 0).sum(1); assert int(neg[R20]) == 0 and int((neg == 0).sum()) == 1
    fx = exact_files(); fp = [peps_paths(*j)["peps"] for j in peps_jobs()]
    print(f"selfcheck (v): landscape 20 is the only one of r 0..99 without a negative site; planned runs: {len(fx)} exact ({sum(x.exists() for x in fx)} present), {len(fp)} PEPS ({sum(x.exists() for x in fp)} present)")
    assert len(fx) == N_EXACT and len(set(fx)) == N_EXACT and len(fp) == N_PEPS and len(set(fp)) == N_PEPS


def part_seen():
    lat = Lattice(L); OUT.mkdir(parents=True, exist_ok=True); rows = []; cur = uniform_curve(with_new=False)
    for h in HS:
        u = bt.exact_uniform(h); rd = bt.exact_random(h); sg = bt.exact_group(h, "landscape", 0.5, RX, lat); pu = bt.peps_old_uniform(h); pr = bt.peps_old_random(h)
        ps = pd.DataFrame([bt.peps_record(h, "landscape", 0.5, r, lat) for r in RP]); G, above, f_mean = estimate(h, cur, lat)
        rows.append({"h": h, "what": "uniform field (one run)", **{q_: u[q_] for q_, _ in QX}, **{q_: pu[q_] for q_, _ in QP}})
        rows.append({"h": h, "what": "sign only random, p = 1/2: exact mean over r 0..99, PEPS mean over r 0..9", **{q_: float(sg[q_].mean()) for q_, _ in QX}, **{q_: float(ps[q_].mean()) for q_, _ in QP}})
        rows.append({"h": h, "what": f"random field eta = {ETA[h]:g}: exact mean over r 0..99, PEPS mean over r 0..9", **{q_: float(rd[q_].mean()) for q_, _ in QX}, **{q_: float(pr[q_].mean()) for q_, _ in QP}})
        rows.append({"h": h, "what": "estimate G for the missing cell (14 earlier field values; mean over r 0..99)", "F1": float(G.mean())})
    S = pd.DataFrame(rows); S.to_csv(OUT / "seen.csv", index=False); pd.set_option("display.width", 300); print(S.round(3).to_string(index=False))


def _standin_exact(q_by_h, slope, shuffle, lat, cur):
    """Real uniform, random-field and sign-random values; size-random groups with a prescribed position q' of every quantity (dry runs only).
    The landscape dependence of F1 follows the estimate G (slope) or a fixed permutation of it (shuffle)."""
    U = {h: bt.exact_uniform(h) for h in HS}; RD = {h: bt.exact_random(h) for h in HS}; SG = {h: bt.exact_group(h, "landscape", 0.5, RX, lat) for h in HS}; B = {}
    for h in HS:
        rd = RD[h]; G, _, _ = estimate(h, cur, lat); z = G - G.mean()
        if shuffle:
            z = z[np.random.default_rng(11).permutation(len(z))]
        g = rd[["h", "r"]].copy()
        for q_, _sn in QX:
            g[q_] = rd[q_].mean() + q_by_h[h] * (U[h][q_] - rd[q_].mean()) + (slope * z if q_ == "F1" else 0.0)
        g["F155"] = rd["F155"].mean() + q_by_h[h] * (U[h]["F155"] - rd["F155"].mean()); g["C155"] = rd["C155"].values; g["P155"] = rd["C155"].values * 0.99
        B[h] = g; assert abs(g["F1"].mean() - (rd["F1"].mean() + q_by_h[h] * (U[h]["F1"] - rd["F1"].mean()))) < 1e-12
    return U, RD, SG, B


def _standin_peps(qM, n_late, lat):
    PU = {h: bt.peps_old_uniform(h) for h in HS}; PR = {h: bt.peps_old_random(h) for h in HS}; PS = {h: pd.DataFrame([bt.peps_record(h, "landscape", 0.5, r, lat) for r in RP]) for h in HS}; PB = {}
    for h in HS:
        g = PR[h].copy()
        for q_, _sn in QP:
            g[q_] = PR[h][q_] + qM[h] * (PU[h][q_] - PR[h][q_].mean())
        g["never"] = False; g["late_primary"] = False; g["late_R0"] = False; g["crossing"] = "absent"; PB[h] = g
    PB[HS[0]].loc[PB[HS[0]].index[:n_late], "late_primary"] = True
    return PU, PR, PS, PB


def part_dry():
    """Stand-in numbers; every label, sentence and verdict line must come out as worked out by hand."""
    lat = Lattice(L); cur = uniform_curve(with_new=False); gap = {h: bt.exact_uniform(h)["F1"] - bt.exact_random(h)["F1"].mean() for h in HS}
    qsign = {h: float((bt.exact_group(h, "landscape", 0.5, RX, lat)["F1"].mean() - bt.exact_random(h)["F1"].mean()) / gap[h]) for h in HS}
    qm = lambda Q, h, qn="F1": Q[np.isclose(Q.h, h) & (Q.quantity == qn) & (Q.landscapes == "all")].iloc[0]
    # set 1: all six expectations hold; both field sizes on the side of the random field
    Q, S, V, PD, LS, ES = evaluate_exact(*_standin_exact({2.31: 0.30, 4.62: 0.10}, 0.5, False, lat, cur), cur, lat, OUT / "dry", "stand-in numbers, set 1 (not results)")
    assert abs(qm(Q, 2.31)["q"] - 0.30) < 1e-9 and qm(Q, 2.31)["label"] == "random side" and abs(qm(Q, 4.62)["q"] - 0.10) < 1e-9 and qm(Q, 4.62)["label"] == "random side" and qm(Q, 4.62)["zero_excluded"]
    assert V.holds.tolist() == [True] * 6, V.to_string()
    assert S.reading.iloc[0] == "h = 2.31: scattering either one alone (sign or size) brought the first revival to the side of the random field"
    assert S.reading.iloc[1] == "h = 4.62: scattering the sizes alone brought the first revival to the side of the random field; scattering the signs alone did not"
    i1 = PD[np.isclose(PD.h, 2.31) & PD.contrast.str.startswith("interaction")].iloc[0]; assert abs(i1["mean"] - gap[2.31] * (1 - qsign[2.31] - 0.30)) < 1e-9          # I = gap (1 - q_sign - q')
    assert abs(qm(Q, 4.62, "S5")["q"] - 0.10) < 1e-9 and abs(qm(Q, 2.31, "F155")["q"] - 0.30) < 1e-9                                                       # 'smaller is better' quantities are turned
    e1 = ES[np.isclose(ES.h, 2.31)].iloc[0]; assert abs(e1.G_minus_size - (e1.G_mean - qm(Q, 2.31)["size"])) < 1e-12 and e1.spearman_G_size > 0.999 and abs(e1.q_if_size_equals_G - 0.6894) < 1e-3
    # set 2: AB1, AB2, AB4, AB5, AB6 fail; both field sizes on the side of the uniform field / undecided
    Q, S, V, PD, LS, ES = evaluate_exact(*_standin_exact({2.31: 0.90, 4.62: 0.50}, 0.5, True, lat, cur), cur, lat, OUT / "dry2", "stand-in numbers, set 2 (not results)")
    assert V.holds.tolist() == [False, False, True, False, False, False], V.to_string()
    assert qm(Q, 2.31)["label"] == "uniform side" and qm(Q, 4.62)["label"] == "undecided" and abs(qm(Q, 4.62)["q"] - 0.50) < 1e-9
    assert S.reading.iloc[0] == "h = 2.31: only the field with scattered signs went to the side of the random field; with only the sizes scattered it stayed on the side of the uniform field"
    assert S.reading.iloc[1] == "h = 4.62: undecided (label and interval only)"
    # set 3: AB3 fails (the interval of q' includes 0 at 4.62); the 4.62 sentence of the 'uniform side' in set 4
    Q, S, V, *_ = evaluate_exact(*_standin_exact({2.31: 0.30, 4.62: -0.01}, 0.5, False, lat, cur), cur, lat, OUT / "dry", "", with_csv=False)
    assert V.holds.tolist() == [True, True, False, True, True, True] and not qm(Q, 4.62)["zero_excluded"] and qm(Q, 4.62)["label"] == "random side", V.to_string()
    Q, S, V, *_ = evaluate_exact(*_standin_exact({2.31: 0.30, 4.62: 0.95}, 0.05, False, lat, cur), cur, lat, OUT / "dry", "", with_csv=False)
    assert S.reading.iloc[1] == "h = 4.62: with only one of the two scattered (sign or size) the first revival stayed on the side of the uniform field" and not bool(V.holds.iloc[0])
    # PEPS: set 1 holds, set 2 fails
    Qp, Sp, Vp = evaluate_peps(*_standin_peps({2.31: 0.2, 4.62: 0.2}, 1, lat), OUT / "dry", "stand-in numbers, PEPS set 1 (not results)")
    x = Qp[np.isclose(Qp.h, 4.62) & (Qp.quantity == "M")].iloc[0]; assert abs(x["q"] - 0.2) < 1e-9 and Vp.holds.tolist() == [True, True] and "three-indicator rule 1" in Vp.observed.iloc[1]
    Qp, Sp, Vp = evaluate_peps(*_standin_peps({2.31: 0.8, 4.62: 0.8}, 2, lat), OUT / "dry2", "stand-in numbers, PEPS set 2 (not results)")
    assert Vp.holds.tolist() == [False, False] and all(abs(v - 0.8) < 1e-9 for v in Qp[Qp.quantity == "Tbar"].q) and "h = 4.62: '" in Sp.reading.iloc[0]
    print("dry runs: labels, sentences and verdict lines take the values worked out by hand (exact: set 1 all hold, set 2 five fail, set 3 AB3 fails, set 4 sentence; PEPS: both sets)")


def part_exact():
    lat = Lattice(L); miss = [p for p in exact_files() if not p.exists()]; assert not miss, f"{len(miss)} exact runs missing, e.g. {miss[0]}"
    U = {h: bt.exact_uniform(h) for h in HS}; RD = {h: bt.exact_random(h) for h in HS}; SG = {h: bt.exact_group(h, "landscape", 0.5, RX, lat) for h in HS}
    B = {h: size_group(h, RX, lat) for h in HS}; cur = uniform_curve(with_new=True); assert len(cur) == 18
    # landscape 20 has no negative site: the size-random run must repeat the existing random-field run
    d20 = max(abs(float(B[h][B[h].r == R20][q_].iloc[0]) - float(RD[h][RD[h].r == R20][q_].iloc[0])) for h in HS for q_, _ in QX)
    print(f"check: landscape 20, size-random run against the existing random-field run, the seven exact quantities: largest difference {d20:.1e}"); assert d20 < 1e-9
    OUT.mkdir(parents=True, exist_ok=True); pd.DataFrame([{"check": "landscape 20: size-random run minus existing random-field run (largest of the seven quantities, both field sizes)", "value": d20}]).to_csv(OUT / "exact_checks.csv", index=False)
    pd.concat(RD.values(), ignore_index=True).to_csv(OUT / "exact_perrun_random.csv", index=False); pd.concat(SG.values(), ignore_index=True).to_csv(OUT / "exact_perrun_sign.csv", index=False)
    evaluate_exact(U, RD, SG, B, cur, lat, OUT, "Size-random longitudinal field, exact runs: results (scripts/absfield_test.py --part exact)")
    # the estimate with the curve of the plan (14 field values, clamped at 4.62), for comparison with section 2.5 of the plan
    cur0 = uniform_curve(with_new=False); rows = []
    for h in HS:
        G0, above, _ = estimate(h, cur0, lat); Fm = B[h].sort_values("r")["F1"].values
        rows.append({"h": h, "curve": "14 earlier field values (clamped at 4.62)", "G_mean": float(G0.mean()), "G_minus_size": float((G0 - Fm).mean()), "G_minus_size_se": se(G0 - Fm), "share_of_sites_above_curve_end": above})
    pd.DataFrame(rows).to_csv(OUT / "exact_estimate_plan_curve.csv", index=False)


def part_peps():
    lat = Lattice(L); miss = [peps_paths(*j)["csv"] for j in peps_jobs() if not peps_paths(*j)["csv"].exists()]; assert not miss, f"{len(miss)} PEPS comparisons missing, e.g. {miss[0]}"
    PU = {h: bt.peps_old_uniform(h) for h in HS}; PR = {h: bt.peps_old_random(h) for h in HS}; PS = {h: pd.DataFrame([bt.peps_record(h, "landscape", 0.5, r, lat) for r in RP]) for h in HS}
    PB = {h: pd.DataFrame([peps_record(h, r, lat) for r in RP]) for h in HS}
    OUT.mkdir(parents=True, exist_ok=True); pd.concat(PB.values(), ignore_index=True).to_csv(OUT / "peps_perrun.csv", index=False); pd.concat(PR.values(), ignore_index=True).to_csv(OUT / "peps_perrun_random.csv", index=False)
    pd.concat(PS.values(), ignore_index=True).to_csv(OUT / "peps_perrun_sign.csv", index=False)
    evaluate_peps(PU, PR, PS, PB, OUT, "Size-random longitudinal field, PEPS runs: results (scripts/absfield_test.py --part peps)")
    rows = []                                                                    # without a verdict: the pair trusted time at other tolerances
    for h in HS:
        for s in SCALES:
            t, c = bt.hz0.t_scale(bt.hs.csv_old_uniform(1.0, h), s); rows.append({"h": h, "group": "uniform field", "scale": s, "T": t, "n": 1, "never": int(c)})
            for name, csvs in ((f"random field eta = {ETA[h]:g}", [bt.hs.csv_old_random(ETA[h], r) for r in RP]), ("sign only random (p = 1/2)", [bt.peps_paths(h, "landscape", 0.5, r)["csv"] for r in RP]),
                               ("size only random", [peps_paths(h, r)["csv"] for r in RP])):
                tb = [bt.hz0.t_scale(x, s) for x in csvs]; rows.append({"h": h, "group": name, "scale": s, "T": float(np.mean([a for a, _ in tb])), "T_se": se([a for a, _ in tb]), "n": len(tb), "never": int(sum(c for _, c in tb))})
    pd.DataFrame(rows).to_csv(OUT / "peps_tolerance.csv", index=False)


def part_recheck():
    rows = [{"h": h, "r": r, **bt.js.trust_all(peps_paths(h, r)["csv"])} for h, r in peps_jobs()]
    Rc = pd.DataFrame(rows).sort_values(["h", "r"]).reset_index(drop=True); N = pd.read_csv(OUT / "peps_perrun.csv").sort_values(["h", "r"]).reset_index(drop=True); assert len(Rc) == len(N) == N_PEPS and Rc.r.tolist() == N.r.tolist()
    d = float(np.abs(Rc[["t_tot_loop_pair", "t_tot_loop_all"]].values - N[["t_tot_loop_pair", "t_tot_loop_all"]].values).max())
    pd.DataFrame([{"n_runs": len(Rc), "max_abs_difference": d}]).to_csv(OUT / "peps_recheck.csv", index=False)
    print(f"recheck: {len(Rc)} PEPS runs, two trusted times each, largest difference from the table {d:.2e}"); assert d < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=("selfcheck", "seen", "dry", "exact", "peps", "recheck")); a_ = ap.parse_args()
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "exact": part_exact, "peps": part_peps, "recheck": part_recheck}[a_.part]()

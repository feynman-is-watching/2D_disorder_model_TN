#!/usr/bin/env python
"""Longitudinal field of constant size with a random sign: the reading rules of report/D_binary_plan.md.

  --part selfcheck   existing values reproduced by the functions of this script; the planned files counted
  --part seen        the values known before the runs (uniform field, random field)
  --part dry         stand-in numbers: labels, sentences and verdict lines must take the values worked out by hand
  --part exact       the exact runs: positions q, direct comparison, tables without a verdict        (after step 2 of the driver)
  --part peps        the PEPS runs: positions q from the error curves, rules, tolerance table        (after step 4 of the driver)
  --part recheck     trusted times of the new PEPS runs through a separate implementation

Definitions (plan, sections 2 and 3)
  field   h_i = h s_i, s_i = -1 where u_i < 2p - 1 (u: the site landscape of realisation r); fixed patterns only_b, pair, staggered
  F1      peak of the locally optimised Bell fidelity over the output times with |t - pi/2| <= 0.1 (C1 for the concurrence; F2, F3 at pi and 3 pi/2)
  q       (mean of the sign-random group - mean of the random-field group) / (uniform-field value - mean of the random-field group), the two
          means over the same landscapes; 95% interval from resampling the landscapes (both groups together), 10,000 resamples;
          'uniform side' if the lower end > 0.5, 'random side' if the upper end < 0.5, otherwise 'undecided'
  D       uniform-field F1 - mean F1 of the sign-random group, 95% t interval from the standard error of the group;
          'lower when the signs are mixed' if the whole interval is above 0.02, 'within 0.02' if it lies in [-0.02, 0.02], otherwise 'undecided'
  main verdicts: q of F1 at p = 1/2, each field size (exact, landscapes r 0..99); second: q of -M (PEPS, r 0..9)
Per-run PEPS values come from the frozen scripts of the earlier controls (jscale_test.record, hzscan_test.curve, hzbd_test.episode).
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
import hz_test as hz0  # noqa: E402  (t_scale)
import hzbd_test as hb  # noqa: E402  (episode: how a run crosses the criterion)
import hzscan_test as hs  # noqa: E402  (curve, csv_old_uniform, csv_old_random, se)
import jscale_test as js  # noqa: E402  (record, trust_all, paired)
from tnent import Lattice, landscape, sign_field  # noqa: E402

L, D, MS = 4, 8, 20261106
XS = ROOT / "data/exact_binary"; PSD = ROOT / "data/peps_binary"; OUT = PSD / "analysis"; DESIGN = PSD / "design"
HS = (2.31, 4.62); ETA = {2.31: 4.0, 4.62: 8.0}                       # field size -> strength of the random field of the same rms
P_EXACT = (0.125, 0.25, 0.5); P_PEPS = (0.25, 0.5); P_MAIN = 0.5; FIXED = ("only_b", "pair", "staggered")
RX = tuple(range(100)); RP = tuple(range(10)); R20 = 20                # landscape 20 has no negative site on 4x4 (plan, section 2.2)
NBOOT = 10000; SEED = 2026112401; MARGIN = 0.02
QX = (("F1", 1.0), ("C1", 1.0), ("F2", 1.0), ("F3", 1.0), ("Cbar", 1.0), ("S5", -1.0), ("tail", -1.0))            # exact quantities, +1: larger is better
QP = (("M", -1.0), ("Tbar", 1.0), ("T", 1.0), ("T_all", 1.0), ("M_all", -1.0), ("M_evo", -1.0), ("M_con", -1.0), ("M_1_3", -1.0), ("M_3_5", -1.0), ("M_5_8", -1.0))
SCALES = (0.5, 0.75, 1.0, 1.5, 2.0)
SB1_MIN, SB2_LO, SB2_HI, SB3_MAX, SB7_MAX = 0.8, 0.2, 0.7, 5, 2
N_EXACT = len(HS) * (len(P_EXACT) * len(RX) + len(FIXED)) * 2; N_PEPS = len(HS) * (len(P_PEPS) * len(RP) + len(FIXED))
assert N_EXACT == 1212 and N_PEPS == 46 and all(abs(h - round(e / np.sqrt(3), 2)) < 1e-9 for h, e in ETA.items())


# ---------------------------------------------------------------- files
def tag(h, pat, p, bell="Phi+"):
    return f"L{L}_hx0.5_J1_{bell}_hs{h:g}" + (f"p{p:g}" if pat == "landscape" else pat)


def exact_path(h, pat, p, r, bell="Phi+"):
    return XS / tag(h, pat, p, bell) / f"eta0_r{r:04d}.npz"


def peps_paths(h, pat, p, r):
    pdir = f"{tag(h, pat, p)}_D{D}_dt0.025_g8"; name = f"eta0_r{r:04d}"
    return {"csv": PSD / "compare" / f"{pdir}_{name}.csv", "peps": PSD / pdir / f"{name}.npz", "exact": exact_path(h, pat, p, r)}


def exact_jobs():
    return [(h, "landscape", p, r, b) for h in HS for p in P_EXACT for r in RX for b in ("Phi+", "none")] + [(h, pat, 0.5, 0, b) for h in HS for pat in FIXED for b in ("Phi+", "none")]


def peps_jobs():
    return [(h, "landscape", p, r) for h in HS for p in P_PEPS for r in RP] + [(h, pat, 0.5, 0) for h in HS for pat in FIXED]


def old_exact_uniform(h):
    return ROOT / f"data/exact_hz/L4_hx0.5_J1_Phi+_hz{h:g}/eta0_r0000.npz"


def old_exact_random(h, r):
    return ROOT / f"data/exact/L4_hx0.5_J1_Phi+/eta{ETA[h]:g}_r{r:04d}.npz"


# ---------------------------------------------------------------- per-run values
def peak(t, x, n):
    w = np.abs(t - n * np.pi / 2) <= 0.1 + 1e-9
    return float(np.asarray(x, float)[w].max())


def xvals(z):
    """The exact quantities of one run with a Bell pair."""
    t = np.asarray(z["times"], float); F = np.asarray(z["fef_ab"], float); C = np.asarray(z["C_ab"], float); S = np.asarray(z["S_half"], float)
    sp = np.asarray(z["schmidt"], float); assert abs(sp[0].sum() - 1) < 1e-9                                         # Schmidt probabilities (the 32 largest)
    tl = np.clip(1.0 - sp[:, :16].sum(1), 1e-12, None); w26 = (t >= 2 - 1e-9) & (t <= 6 + 1e-9); k = lambda x: int(np.argmin(np.abs(t - x)))
    return {"F1": peak(t, F, 1), "C1": peak(t, C, 1), "F2": peak(t, F, 2), "F3": peak(t, F, 3), "F155": float(F[k(1.55)]), "C155": float(C[k(1.55)]),
            "Cbar": float(C[t >= 1 - 1e-9].mean()), "S5": float(S[k(5.0)]), "tail": float(np.log10(tl[w26]).mean())}


def bloch_product(z, tt=1.55):
    """|r_a| |r_b| of the two pair sites at time tt, from the three-site matrix over [a, b, site above a] (runs without a Bell pair)."""
    t = np.asarray(z["times"], float); r = np.asarray(z["rho_tri"])[int(np.argmin(np.abs(t - tt)))].reshape(2, 2, 2, 2, 2, 2)
    out = 1.0
    for r1 in (np.einsum("abcdbc->ad", r), np.einsum("abcaec->be", r)):
        out *= float(np.sqrt((2 * r1[0, 1].real) ** 2 + (2 * r1[0, 1].imag) ** 2 + ((r1[0, 0] - r1[1, 1]).real) ** 2))
    return out


def expected_field(h, pat, p, r, lat):
    return sign_field(landscape(lat, MS, r), h, p, pat, lat)


def check_file(z, h, pat, p, r, bell, lat, what):
    """The file holds the run of the plan: field, couplings, Bell state, transverse field."""
    m = json.loads(str(z["meta"])); f = expected_field(h, pat, p, r, lat)
    assert float(m["hx"]) == 0.5 and float(m["J"]) == 1.0 and float(m["eta"]) == 0.0 and float(m.get("hz", 0.0)) == 0.0 and m["bell"] == bell and int(m["r"]) == r, what
    assert abs(float(m["hs"]) - h) < 1e-12 and m["hs_pattern"] == pat and (pat != "landscape" or abs(float(m["hs_p"]) - p) < 1e-12), what
    assert np.array_equal(np.asarray(z["eta_field"], float), f) and np.allclose(np.abs(f), h) and np.allclose(np.asarray(z["J_bond"], float), 1.0), what
    return f


def exact_group(h, pat, p, rs, lat):
    """Per-landscape values of one cell: the run with the Bell pair and the run without it (same field)."""
    a, b = lat.pair(); rows = []
    for r in rs:
        z = np.load(exact_path(h, pat, p, r)); f = check_file(z, h, pat, p, r, "Phi+", lat, (h, pat, p, r))
        zc = np.load(exact_path(h, pat, p, r, "none")); check_file(zc, h, pat, p, r, "none", lat, (h, pat, p, r, "none"))
        rows.append({"h": h, "pattern": pat, "p": p if pat == "landscape" else np.nan, "r": r, **xvals(z), "P155": bloch_product(zc), "n_flipped": int((f < 0).sum()),
                     "pair_same_sign": bool(f[a] * f[b] > 0)})
    return pd.DataFrame(rows)


def exact_random(h, rs=RX):
    return pd.DataFrame([{"h": h, "eta": ETA[h], "r": r, **xvals(np.load(old_exact_random(h, r)))} for r in rs])


def exact_uniform(h):
    z = np.load(old_exact_uniform(h)); assert np.allclose(z["eta_field"], h)
    return xvals(z)


def peps_record(h, pat, p, r, lat):
    P = peps_paths(h, pat, p, r); z = np.load(P["peps"]); m = json.loads(str(z["meta"])); f = check_file(z, h, pat, p, r, "Phi+", lat, (h, pat, p, r, "peps"))
    assert int(m["D"]) == D and abs(float(m["dt"]) - 0.025) < 1e-12 and np.array_equal(np.asarray(np.load(P["exact"])["eta_field"], float), f), (h, pat, p, r)
    rec = js.record(P, 1.0, h, r, lat); c = hs.curve(P["csv"]); ep, _epi, fli = hb.episode(P["csv"])
    assert abs(c["T"] - rec["t_tot_loop_pair"]) < 1e-9 and abs(c["T_all"] - rec["t_tot_loop_all"]) < 1e-9, (h, pat, p, r)
    e0 = float(hb.cv.load(P["csv"])["e_pair"][0])
    rec.update(h=h, pattern=pat, p=p if pat == "landscape" else np.nan, **c, crossing=ep["label"], jump_after=ep["jump_after"], n_fail_intervals=ep["n_fail_intervals"], n_pass=ep["n_pass"],
               n_undef=ep["n_undef"], undef_t0=bool(not np.isfinite(e0)), fail_intervals="; ".join(f"{a_:.2f}-{b_:.2f}" for a_, b_, _ in fli), n_flipped=int((f < 0).sum()))
    return rec


def peps_old_uniform(h):
    return hs.curve(hs.csv_old_uniform(1.0, h))


def peps_old_random(h):
    return pd.DataFrame([{"h": h, "eta": ETA[h], "r": r, **hs.curve(hs.csv_old_random(ETA[h], r))} for r in RP])


# ---------------------------------------------------------------- the reading rules of the plan
def se(v):
    v = np.asarray(v, float); return float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")


def position(xb, xr, xu, rng, sign=1.0):
    """q of the plan. xb: sign-random group, xr: random-field group on the same landscapes, xu: the uniform-field value. sign = -1 turns a
    'smaller is better' quantity. Resamples with a non-positive denominator are left out and counted."""
    xb, xr = sign * np.asarray(xb, float), sign * np.asarray(xr, float); xu = sign * float(xu); n = len(xb); assert len(xr) == n and n > 1
    q0 = float((xb.mean() - xr.mean()) / (xu - xr.mean()))
    i = rng.integers(0, n, (NBOOT, n)); num = xb[i].mean(1) - xr[i].mean(1); den = xu - xr[i].mean(1); ok = den > 0
    lo, hi = float(np.quantile(num[ok] / den[ok], 0.025)), float(np.quantile(num[ok] / den[ok], 0.975))
    lab = "uniform side" if lo > 0.5 else ("random side" if hi < 0.5 else "undecided")
    return {"q": q0, "q_lo": lo, "q_hi": hi, "label": lab, "one_inside": bool(lo <= 1.0 <= hi), "n": n, "boot_left_out": int((~ok).sum()), "binary": float(sign * xb.mean()), "random": float(sign * xr.mean()),
            "uniform": float(sign * xu)}


def direct(xb, xu):
    """D of the plan (larger-is-better quantity): uniform value minus the mean of the sign-random group, with its 95% t interval."""
    xb = np.asarray(xb, float); n = len(xb); m = float(xu - xb.mean()); s = se(xb); hw = float(stats.t.ppf(0.975, n - 1) * s) if s > 0 else 0.0; lo, hi = m - hw, m + hw
    lab = "lower when the signs are mixed" if lo > MARGIN else ("within 0.02" if (lo >= -MARGIN and hi <= MARGIN) else "undecided")
    return {"D": m, "D_se": s, "D_lo": lo, "D_hi": hi, "label": lab, "n": n, "n_above_uniform": int((xb > xu + 1e-12).sum())}


def pdiff(a, b):
    m, s, lo, hi = js.paired(np.asarray(a, float) - np.asarray(b, float)); return {"mean": m, "se": s, "lo": lo, "hi": hi}


def sentence(labels, what):
    """labels: field size -> label of the main verdict. A joint sentence only if the two field sizes read the same."""
    v = [labels[h] for h in HS]
    if all(x == "uniform side" for x in v):
        return f"{what}: with the signs mixed at random, a field of the same size lies on the side of the uniform field (both field sizes)"
    if all(x == "random side" for x in v):
        return f"{what}: with the signs mixed at random, a field of the same size lies on the side of the random field (both field sizes)"
    return f"{what}: per field size - " + ", ".join(f"h = {h:g}: '{labels[h]}'" for h in HS)


def evaluate_exact(U, RD, B, FX, out, title, with_csv=True):
    """U: h -> exact values of the uniform field; RD: h -> frame of the random field (landscapes RX); B: (h, p) -> frame of the sign-random group; FX: (h, pattern) -> values."""
    rng = np.random.default_rng(SEED); Q, Dd, PD, ST, GR = [], [], [], [], []
    for h in HS:
        for p in P_EXACT:
            g = B[(h, p)].sort_values("r").reset_index(drop=True); rd = RD[h].sort_values("r").reset_index(drop=True); assert g.r.tolist() == rd.r.tolist() == list(RX)
            keep = (g.r != R20).values
            for q_, sg in QX:
                Q.append({"h": h, "p": p, "quantity": q_, "landscapes": "all", **position(g[q_], rd[q_], U[h][q_], rng, sg)})
                Q.append({"h": h, "p": p, "quantity": q_, "landscapes": "without 20", **position(g[q_][keep], rd[q_][keep], U[h][q_], rng, sg)})
            Dd.append({"h": h, "p": p, "landscapes": "all", **direct(g["F1"], U[h]["F1"])}); Dd.append({"h": h, "p": p, "landscapes": "without 20", **direct(g["F1"][keep], U[h]["F1"])})
            PD.append({"h": h, "contrast": f"sign-random p = {p:g} minus random field (same landscapes)", **pdiff(g["F1"], rd["F1"])})
            s_, o_ = g[g.pair_same_sign]["F1"], g[~g.pair_same_sign]["F1"]
            ST.append({"h": h, "p": p, "n_same": len(s_), "n_opposite": len(o_), "F1_same": float(s_.mean()) if len(s_) else np.nan, "F1_opposite": float(o_.mean()) if len(o_) else np.nan,
                       "diff": float(s_.mean() - o_.mean()) if len(s_) > 1 and len(o_) > 1 else np.nan, "diff_se": float(np.sqrt(se(s_) ** 2 + se(o_) ** 2)) if len(s_) > 1 and len(o_) > 1 else np.nan})
            GR.append({"h": h, "group": f"sign-random p = {p:g}", "n": len(g), **{q_: float(g[q_].mean()) for q_, _ in QX}, **{q_ + "_se": se(g[q_]) for q_, _ in QX}, "F1_sd": float(g["F1"].std(ddof=1)),
                       "F1_without_20": float(g["F1"][keep].mean()), "C155": float(g["C155"].mean()), "P155": float(g["P155"].mean()) if "P155" in g else np.nan,
                       "rho_P_C": float(stats.spearmanr(g["P155"], g["C155"]).statistic) if "P155" in g and np.ptp(g["C155"]) > 0 and np.ptp(g["P155"]) > 0 else np.nan,
                       "n_flipped_mean": float(g.n_flipped.mean()) if "n_flipped" in g else np.nan})
        rd = RD[h]; GR.append({"h": h, "group": f"random field eta = {ETA[h]:g}", "n": len(rd), **{q_: float(rd[q_].mean()) for q_, _ in QX}, **{q_ + "_se": se(rd[q_]) for q_, _ in QX}, "F1_sd": float(rd["F1"].std(ddof=1)),
                               "F1_without_20": float(rd["F1"][rd.r != R20].mean()), "C155": float(rd["C155"].mean())})
        GR.append({"h": h, "group": "uniform field", "n": 1, **{q_: float(U[h][q_]) for q_, _ in QX}, "C155": float(U[h]["C155"])})
        for pa, pb in ((0.125, 0.25), (0.25, 0.5)):
            PD.append({"h": h, "contrast": f"p = {pa:g} minus p = {pb:g} (same landscapes)", **pdiff(B[(h, pa)].sort_values("r")["F1"], B[(h, pb)].sort_values("r")["F1"])})
    Q, Dd, PD, ST, GR = (pd.DataFrame(x) for x in (Q, Dd, PD, ST, GR))
    FXT = pd.DataFrame([{"h": h, "pattern": pat, **{q_: float(v[q_]) for q_, _ in QX}, "F1_uniform": U[h]["F1"], "F1_sign_random_half": float(B[(h, P_MAIN)]["F1"].mean())} for (h, pat), v in sorted(FX.items())])
    qm = lambda h, p=P_MAIN, qn="F1": Q[np.isclose(Q.h, h) & np.isclose(Q.p, p) & (Q.quantity == qn) & (Q.landscapes == "all")].iloc[0]
    dm = lambda h: Dd[np.isclose(Dd.h, h) & np.isclose(Dd.p, P_MAIN) & (Dd.landscapes == "all")].iloc[0]; dx = lambda h: Dd[np.isclose(Dd.h, h) & np.isclose(Dd.p, P_MAIN) & (Dd.landscapes == "without 20")].iloc[0]
    S = pd.DataFrame([{"item": "main verdict (exact, F1, p = 1/2)", "reading": sentence({h: qm(h)["label"] for h in HS}, "first revival of the Bell pair")},
                      {"item": "direct comparison with the uniform field (exact, F1, p = 1/2)", "reading": ", ".join(f"h = {h:g}: '{dm(h)['label']}'" for h in HS)}])
    fq = lambda x: f"q = {x['q']:.2f} [{x['q_lo']:.2f}, {x['q_hi']:.2f}] ('{x['label']}')"
    gm = lambda h, p: float(B[(h, p)]["F1"].mean()); fx = lambda h, pat: float(FX[(h, pat)]["F1"])
    V = pd.DataFrame([
        {"id": "SB1", "expectation": f"h = 4.62, p = 1/2: q of F1 >= {SB1_MIN:g} (point estimate)", "observed": fq(qm(4.62)), "holds": bool(qm(4.62)["q"] >= SB1_MIN)},
        {"id": "SB2", "expectation": f"h = 2.31, p = 1/2: q of F1 between {SB2_LO:g} and {SB2_HI:g} (point estimate)", "observed": fq(qm(2.31)), "holds": bool(SB2_LO <= qm(2.31)["q"] <= SB2_HI)},
        {"id": "SB3", "expectation": f"both field sizes: uniform F1 >= mean F1 of the sign-random group (p = 1/2), and at most {SB3_MAX} landscapes (20 left out) above the uniform value",
         "observed": "; ".join(f"h = {h:g}: {U[h]['F1']:.3f} against {gm(h, P_MAIN):.3f}, {int(dx(h)['n_above_uniform'])} above" for h in HS),
         "holds": bool(all(U[h]["F1"] >= gm(h, P_MAIN) and int(dx(h)["n_above_uniform"]) <= SB3_MAX for h in HS))},
        {"id": "SB4", "expectation": "h = 2.31: mean F1 does not grow with p: F1(1/8) >= F1(1/4) >= F1(1/2)", "observed": " / ".join(f"{gm(2.31, p):.3f}" for p in P_EXACT),
         "holds": bool(gm(2.31, 0.125) >= gm(2.31, 0.25) >= gm(2.31, 0.5))},
        {"id": "SB5", "expectation": "both field sizes: the staggered pattern has a lower F1 than the mean of the sign-random group (p = 1/2)",
         "observed": "; ".join(f"h = {h:g}: {fx(h, 'staggered'):.3f} against {gm(h, P_MAIN):.3f}" for h in HS), "holds": bool(all(fx(h, "staggered") < gm(h, P_MAIN) for h in HS))}])
    if with_csv:
        out.mkdir(parents=True, exist_ok=True)
        for nm, x in (("exact_q", Q), ("exact_direct", Dd), ("exact_paired", PD), ("exact_strata", ST), ("exact_groups", GR), ("exact_fixed", FXT), ("exact_sentences", S), ("exact_verdicts", V)):
            x.to_csv(out / f"{nm}.csv", index=False)
        pd.set_option("display.width", 320); pd.set_option("display.max_columns", 80); pd.set_option("display.max_colwidth", 200)
        Qm = Q[(Q.quantity == "F1")][["h", "p", "landscapes", "q", "q_lo", "q_hi", "label", "one_inside", "binary", "random", "uniform", "boot_left_out"]]
        txt = [f"# {title}", "", "Main verdict: position q of the first-revival fidelity F1 between the random field (0) and the uniform field (1):", "", "```", Qm.round(3).to_string(index=False), "```", "",
               "Direct comparison with the uniform field (D = uniform F1 - mean of the sign-random group; margin 0.02):", "", "```", Dd.round(4).to_string(index=False), "```", "",
               "Sentences of the plan that apply:", "", "```", S.to_string(index=False), "```", "", "Expectations:", "", "```", V.to_string(index=False), "```", "",
               "Groups (means over the landscapes):", "", "```", GR[["h", "group", "n", "F1", "F1_se", "F1_sd", "F1_without_20", "C1", "F2", "F3", "Cbar", "S5", "tail", "C155", "P155", "rho_P_C"]].round(3).to_string(index=False), "```", "",
               "Same-landscape differences of F1:", "", "```", PD.round(4).to_string(index=False), "```", "", "Pair sites with the same sign against opposite signs (F1):", "", "```", ST.round(4).to_string(index=False), "```", "",
               "Fixed patterns (one run each):", "", "```", FXT.round(3).to_string(index=False), "```", "",
               "Position q in the other quantities (no verdict; all landscapes):", "", "```", Q[(Q.quantity != "F1") & (Q.landscapes == "all")][["h", "p", "quantity", "q", "q_lo", "q_hi", "binary", "random", "uniform"]].round(3).to_string(index=False), "```", ""]
        (out / "exact_summary.md").write_text("\n".join(txt)); print("\n".join(txt))
    return Q, Dd, S, V


def evaluate_peps(PU, PR, PB, PF, out, title, with_csv=True):
    """PU: h -> curve values of the uniform field; PR: h -> frame of the random field (RP); PB: (h, p) -> frame of the sign-random group; PF: frame of the fixed patterns."""
    rng = np.random.default_rng(SEED + 1); Q, GR, PD = [], [], []
    for h in HS:
        for p in P_PEPS:
            g = PB[(h, p)].sort_values("r").reset_index(drop=True); rd = PR[h].sort_values("r").reset_index(drop=True); assert g.r.tolist() == rd.r.tolist() == list(RP)
            for q_, sg in QP:
                if q_ in g and q_ in rd and np.all(np.isfinite(g[q_])) and np.all(np.isfinite(rd[q_])):
                    Q.append({"h": h, "p": p, "quantity": q_, **position(g[q_], rd[q_], PU[h][q_], rng, sg)})
            for q_ in ("M", "Tbar", "T", "T_all"):
                PD.append({"h": h, "p": p, "quantity": q_, "contrast": "sign-random minus random field (same landscapes)", **pdiff(g[q_], rd[q_])})
            GR.append({"h": h, "group": f"sign-random p = {p:g}", "n": len(g), "never_fail": int(g.never.astype(bool).sum()), **{q_: float(g[q_].mean()) for q_, _ in QP if q_ in g}, **{q_ + "_se": se(g[q_]) for q_, _ in QP if q_ in g}})
        rd = PR[h]; GR.append({"h": h, "group": f"random field eta = {ETA[h]:g}", "n": len(rd), "never_fail": int(rd.never.astype(bool).sum()), **{q_: float(rd[q_].mean()) for q_, _ in QP if q_ in rd}, **{q_ + "_se": se(rd[q_]) for q_, _ in QP if q_ in rd}})
        GR.append({"h": h, "group": "uniform field", "n": 1, "never_fail": int(bool(PU[h]["never"])), **{q_: float(PU[h][q_]) for q_, _ in QP if q_ in PU[h]}})
    Q, GR, PD = pd.DataFrame(Q), pd.DataFrame(GR), pd.DataFrame(PD)
    allnew = pd.concat([*PB.values(), PF], ignore_index=True); n_new = len(allnew)
    late = {"primary": int(allnew.late_primary.astype(bool).sum()), "R0": int(allnew.late_R0.astype(bool).sum())}
    qm = lambda h, p=P_MAIN, qn="M": Q[np.isclose(Q.h, h) & np.isclose(Q.p, p) & (Q.quantity == qn)].iloc[0]
    fq = lambda x: f"q = {x['q']:.2f} [{x['q_lo']:.2f}, {x['q_hi']:.2f}] ('{x['label']}')"
    S = pd.DataFrame([{"item": "second verdict (PEPS, -M, p = 1/2)", "reading": sentence({h: qm(h)["label"] for h in HS}, "PEPS error at equal times")}])
    V = pd.DataFrame([
        {"id": "SB6", "expectation": "h = 4.62, p = 1/2: q of -M > 0.5 (PEPS, point estimate)", "observed": fq(qm(4.62)), "holds": bool(qm(4.62)["q"] > 0.5)},
        {"id": "SB7", "expectation": f"the three-indicator rule is late in at most {SB7_MAX} of the {N_PEPS} new PEPS runs", "observed": f"three-indicator rule {late['primary']}, rule of Result 5 {late['R0']} (of {n_new})",
         "holds": bool(late["primary"] <= SB7_MAX)}])
    if with_csv:
        out.mkdir(parents=True, exist_ok=True)
        for nm, x in (("peps_q", Q), ("peps_groups", GR), ("peps_paired", PD), ("peps_sentences", S), ("peps_verdicts", V)):
            x.to_csv(out / f"{nm}.csv", index=False)
        pd.set_option("display.width", 320); pd.set_option("display.max_columns", 80); pd.set_option("display.max_colwidth", 200)
        cross = allnew.groupby(["h", "crossing"]).size().rename("runs").reset_index() if "crossing" in allnew else pd.DataFrame()
        txt = [f"# {title}", "", "Second verdict: position q between the random field (0) and the uniform field (1), from the PEPS error (M) and, without a verdict, the other quantities:", "", "```",
               Q[["h", "p", "quantity", "q", "q_lo", "q_hi", "label", "one_inside", "binary", "random", "uniform", "boot_left_out"]].round(3).to_string(index=False), "```", "",
               "Sentence of the plan that applies:", "", "```", S.to_string(index=False), "```", "", "Expectations:", "", "```", V.to_string(index=False), "```", "",
               "Groups:", "", "```", GR[[c_ for c_ in ("h", "group", "n", "never_fail", "T", "T_se", "Tbar", "Tbar_se", "M", "M_se", "T_all", "T_all_se", "M_all", "M_evo", "M_con") if c_ in GR]].round(3).to_string(index=False), "```", "",
               "Same-landscape differences:", "", "```", PD.round(3).to_string(index=False), "```", "",
               "Fixed patterns (one run each):", "", "```", PF[[c_ for c_ in ("h", "pattern", "T", "never", "Tbar", "M", "T_all", "M_all", "crossing", "late_primary", "late_R0") if c_ in PF]].round(3).to_string(index=False), "```", "",
               "How the runs cross the pair criterion (hzbd_test.classify: 'present' = abrupt):", "", "```", cross.to_string(index=False), "```", ""]
        (out / "peps_summary.md").write_text("\n".join(txt)); print("\n".join(txt))
    return Q, S, V


# ---------------------------------------------------------------- parts
def part_selfcheck():
    lat = Lattice(L)
    # (i) the first-revival peaks of the existing random-field runs against the stored per-realisation table
    per = pd.read_csv(ROOT / "data/exact/perreal/L4_Phi+.csv"); d1 = 0.0
    for h in HS:
        rd = exact_random(h); ref = per[np.isclose(per.eta, ETA[h])].sort_values("r")
        d1 = max(d1, float(np.abs(rd["F1"].values - ref.fef_peak1.values).max()), float(np.abs(rd["C1"].values - ref.C_peak1.values).max()), float(np.abs(rd["F2"].values - ref.fef_peak2.values).max()))
    print(f"selfcheck (i): F1, C1, F2 of 200 existing random-field runs against data/exact/perreal: largest difference {d1:.1e}"); assert d1 < 1e-12
    # (ii) the table of the plan
    K = pd.read_csv(DESIGN / "known.csv").set_index("h"); d2 = 0.0
    for h in HS:
        u = exact_uniform(h); rd = exact_random(h); pu = peps_old_uniform(h); pr = peps_old_random(h); k = K.loc[h]
        d2 = max(d2, abs(u["F1"] - k.F1_uniform), abs(rd["F1"].mean() - k.F1_random_100), abs(se(rd["F1"]) - k.F1_random_100_se), abs(pu["T"] - k.T_uniform), abs(pu["M"] - k.M_uniform), abs(pu["Tbar"] - k.Tbar_uniform),
                 abs(pr["T"].mean() - k.T_random), abs(pr["M"].mean() - k.M_random), abs(se(pr["M"]) - k.M_random_se))
        assert int(pr.never.sum()) == int(k.never_random) and len(pr) == int(k.n_peps_random)
    print(f"selfcheck (ii): the existing values of the plan (uniform field, random field; exact and PEPS) reproduced: largest difference {d2:.1e}"); assert d2 < 1e-9
    # (iii) the position: identical to the uniform value -> 1, identical to the random group -> 0
    rng = np.random.default_rng(1); xr = exact_random(2.31)["F1"].values; xu = exact_uniform(2.31)["F1"]
    a = position(np.full(len(xr), xu), xr, xu, rng); b = position(xr, xr, xu, rng); c = position(-(xr + 0.25 * (xu - xr.mean())), -xr, -xu, rng, sign=-1.0)
    assert abs(a["q"] - 1) < 1e-12 and a["label"] == "uniform side" and abs(a["q_lo"] - 1) < 1e-12 and abs(b["q"]) < 1e-12 and b["label"] == "random side" and abs(c["q"] - 0.25) < 1e-12 and c["label"] == "random side"
    print("selfcheck (iii): position q = 1 for the uniform value, 0 for the random group, sign convention of 'smaller is better' quantities")
    # (iv) the sign patterns of the plan from the landscapes
    Pt = pd.read_csv(DESIGN / "patterns.csv"); U_ = np.array([landscape(lat, MS, r) for r in RX])
    for p in P_EXACT:
        k = np.array([(sign_field(u, 1.0, p) < 0).sum() for u in U_]); x = Pt[np.isclose(Pt.p, p) & (Pt.landscapes == "r 0..99")].iloc[0]
        assert abs(k.mean() - x.flipped_mean) < 1e-12 and int((k == 0).sum()) == int(x.n_no_flip)
    assert int((sign_field(U_[R20], 1.0, 0.5) < 0).sum()) == 0
    print("selfcheck (iv): sign patterns of the plan reproduced from the landscapes; landscape 20 has no flipped site at p = 1/2")
    # (v) planned files
    fx = [exact_path(*j) for j in exact_jobs()]; fp = [peps_paths(*j)["peps"] for j in peps_jobs()]
    print(f"selfcheck (v): planned runs: {len(fx)} exact ({sum(x.exists() for x in fx)} present), {len(fp)} PEPS ({sum(x.exists() for x in fp)} present)")
    assert len(fx) == N_EXACT and len(set(fx)) == N_EXACT and len(fp) == N_PEPS and len(set(fp)) == N_PEPS


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True); rows = []
    for h in HS:
        u = exact_uniform(h); rd = exact_random(h); pu = peps_old_uniform(h); pr = peps_old_random(h)
        rows.append({"h": h, "what": "uniform field (one run)", **{q_: u[q_] for q_, _ in QX}, **{q_: pu[q_] for q_, _ in QP}})
        rows.append({"h": h, "what": f"random field eta = {ETA[h]:g}: exact mean over r 0..99, PEPS mean over r 0..9", **{q_: float(rd[q_].mean()) for q_, _ in QX}, **{q_: float(pr[q_].mean()) for q_, _ in QP}})
    S = pd.DataFrame(rows); S.to_csv(OUT / "seen.csv", index=False); pd.set_option("display.width", 300); print(S.round(3).to_string(index=False))


def _standin_exact(q_by_h, spread, order_231, stag_shift):
    """Real uniform and random-field values; sign-random groups with prescribed position q of F1 (dry runs only)."""
    U = {h: exact_uniform(h) for h in HS}; RD = {h: exact_random(h) for h in HS}; B, FX = {}, {}
    for h in HS:
        rd = RD[h]; z = (rd["F1"] - rd["F1"].mean()) / rd["F1"].std(ddof=1); gap = U[h]["F1"] - rd["F1"].mean()
        for p in P_EXACT:
            qv = q_by_h[h] if p == P_MAIN else (order_231[p] if h == 2.31 else q_by_h[h])
            g = rd[["h", "r"]].copy()
            for q_, _sg in QX:
                g[q_] = rd[q_].mean() + qv * (U[h][q_] - rd[q_].mean()) + (spread[h] * z.values if q_ == "F1" else 0.0)
            g["C155"] = rd["C155"].values; g["P155"] = rd["C155"].values * 0.99; g["n_flipped"] = 8; g["pair_same_sign"] = (g.r % 2 == 0)
            B[(h, p)] = g
        for pat in FIXED:
            FX[(h, pat)] = {q_: float(B[(h, P_MAIN)][q_].mean()) + (stag_shift[h] if pat == "staggered" else 0.0) for q_, _ in QX}
        assert abs(B[(h, P_MAIN)]["F1"].mean() - (rd["F1"].mean() + q_by_h[h] * gap)) < 1e-12
    return U, RD, B, FX


def _standin_peps(qM, n_late):
    PU = {h: peps_old_uniform(h) for h in HS}; PR = {h: peps_old_random(h) for h in HS}; PB = {}
    for h in HS:
        for p in P_PEPS:
            g = PR[h].copy()
            for q_, _sg in QP:
                g[q_] = PR[h][q_] + qM[h] * (PU[h][q_] - PR[h][q_].mean())
            g["never"] = False; g["late_primary"] = False; g["late_R0"] = False; g["crossing"] = "absent"; PB[(h, p)] = g
    PF = pd.DataFrame([{"h": h, "pattern": pat, "T": 5.0, "never": False, "Tbar": 5.0, "M": -0.3, "T_all": 2.0, "M_all": 0.0, "crossing": "absent", "late_primary": False, "late_R0": False} for h in HS for pat in FIXED])
    PF.loc[: n_late - 1, "late_primary"] = True
    return PU, PR, PB, PF


def part_dry():
    """Stand-in numbers; every label, sentence and verdict line must come out as worked out by hand."""
    # set 1: all five exact expectations hold; the two field sizes read differently
    Q, Dd, S, V = evaluate_exact(*_standin_exact({2.31: 0.30, 4.62: 0.90}, {2.31: 0.004, 4.62: 0.004}, {0.125: 0.8, 0.25: 0.55}, {2.31: -0.05, 4.62: -0.05}), OUT / "dry", "stand-in numbers, set 1 (not results)")
    qm = lambda h: Q[np.isclose(Q.h, h) & np.isclose(Q.p, 0.5) & (Q.quantity == "F1") & (Q.landscapes == "all")].iloc[0]
    assert abs(qm(2.31)["q"] - 0.30) < 1e-9 and qm(2.31)["label"] == "random side" and abs(qm(4.62)["q"] - 0.90) < 1e-9 and qm(4.62)["label"] == "uniform side", (qm(2.31)["label"], qm(4.62)["label"])
    assert V.holds.tolist() == [True] * 5 and S.reading.iloc[0].startswith("first revival of the Bell pair: per field size") and "'random side'" in S.reading.iloc[0] and "'uniform side'" in S.reading.iloc[0], (V.holds.tolist(), S.reading.tolist())
    d = Dd[np.isclose(Dd.h, 2.31) & np.isclose(Dd.p, 0.5) & (Dd.landscapes == "all")].iloc[0]; assert d["label"] == "lower when the signs are mixed" and abs(d["D"] - 0.7 * (exact_uniform(2.31)["F1"] - exact_random(2.31)["F1"].mean())) < 1e-9
    qs = Q[np.isclose(Q.h, 4.62) & np.isclose(Q.p, 0.5) & (Q.quantity == "S5") & (Q.landscapes == "all")].iloc[0]; assert abs(qs["q"] - 0.90) < 1e-9          # 'smaller is better' quantities are turned
    # set 2: all five fail
    Q, Dd, S, V = evaluate_exact(*_standin_exact({2.31: 0.90, 4.62: 0.50}, {2.31: 0.02, 4.62: 0.0}, {0.125: 0.5, 0.25: 0.8}, {2.31: 0.05, 4.62: -0.05}), OUT / "dry2", "stand-in numbers, set 2 (not results)")
    assert V.holds.tolist() == [False] * 5, V.to_string()
    assert qm(4.62)["label"] == "undecided" and abs(qm(4.62)["q"] - 0.50) < 1e-9 and abs(qm(2.31)["q"] - 0.90) < 1e-9, (qm(4.62)["label"], qm(4.62)["q"])
    # sets 3 and 4: the joint sentences
    _, Dd3, S3, _ = evaluate_exact(*_standin_exact({2.31: 0.95, 4.62: 0.95}, {2.31: 0.001, 4.62: 0.001}, {0.125: 0.99, 0.25: 0.97}, {2.31: -0.05, 4.62: -0.05}), OUT / "dry", "", with_csv=False)
    assert "side of the uniform field (both field sizes)" in S3.reading.iloc[0] and Dd3[np.isclose(Dd3.p, 0.5) & (Dd3.landscapes == "all")].label.tolist() == ["within 0.02", "within 0.02"], (S3.reading.tolist(), Dd3.label.tolist())
    _, _, S4, _ = evaluate_exact(*_standin_exact({2.31: 0.05, 4.62: 0.05}, {2.31: 0.001, 4.62: 0.001}, {0.125: 0.5, 0.25: 0.2}, {2.31: -0.05, 4.62: -0.05}), OUT / "dry", "", with_csv=False)
    assert "side of the random field (both field sizes)" in S4.reading.iloc[0]
    # labels at the borders
    rng = np.random.default_rng(3); xr = np.linspace(0.0, 1.0, 50); x = position(xr + 0.5 * (2.0 - xr.mean()), xr, 2.0, rng); assert abs(x["q"] - 0.5) < 1e-12 and x["label"] == "undecided"
    assert direct(np.full(10, 0.70), 0.75)["label"] == "lower when the signs are mixed" and direct(np.full(10, 0.74), 0.75)["label"] == "within 0.02" and direct(np.full(10, 0.73), 0.75)["label"] == "within 0.02"
    assert direct(np.r_[np.full(5, 0.70), np.full(5, 0.78)], 0.75)["label"] == "undecided" and direct(np.full(10, 0.80), 0.75)["label"] == "undecided" and direct(np.full(10, 0.80), 0.75)["n_above_uniform"] == 10
    # PEPS: set 1 holds, set 2 fails
    Qp, Sp, Vp = evaluate_peps(*_standin_peps({2.31: 0.9, 4.62: 0.9}, 2), OUT / "dry", "stand-in numbers, PEPS set 1 (not results)")
    x = Qp[np.isclose(Qp.h, 4.62) & np.isclose(Qp.p, 0.5) & (Qp.quantity == "M")].iloc[0]; assert abs(x["q"] - 0.9) < 1e-9 and Vp.holds.tolist() == [True, True] and "three-indicator rule 2" in Vp.observed.iloc[1]
    Qp, Sp, Vp = evaluate_peps(*_standin_peps({2.31: 0.2, 4.62: 0.2}, 3), OUT / "dry2", "stand-in numbers, PEPS set 2 (not results)")
    assert Vp.holds.tolist() == [False, False] and all(abs(v - 0.2) < 1e-9 for v in Qp[Qp.quantity == "Tbar"].q)
    print("dry runs: labels, sentences and verdict lines take the values worked out by hand (exact: set 1 all hold, set 2 all fail, joint sentences, borders; PEPS: both sets)")


def part_exact():
    lat = Lattice(L); miss = [exact_path(*j) for j in exact_jobs() if not exact_path(*j).exists()]; assert not miss, f"{len(miss)} exact runs missing, e.g. {miss[0]}"
    U = {h: exact_uniform(h) for h in HS}; RD = {h: exact_random(h) for h in HS}
    B = {(h, p): exact_group(h, "landscape", p, RX, lat) for h in HS for p in P_EXACT}
    FXf = {(h, pat): exact_group(h, pat, 0.5, (0,), lat) for h in HS for pat in FIXED}; FX = {k: v.iloc[0].to_dict() for k, v in FXf.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([*B.values(), *FXf.values()], ignore_index=True).to_csv(OUT / "exact_perrun.csv", index=False); pd.concat(RD.values(), ignore_index=True).to_csv(OUT / "exact_perrun_random.csv", index=False)
    evaluate_exact(U, RD, B, FX, OUT, "Sign-random longitudinal field, exact runs: results (scripts/binary_test.py --part exact)")


def part_peps():
    lat = Lattice(L); miss = [peps_paths(*j)["csv"] for j in peps_jobs() if not peps_paths(*j)["csv"].exists()]; assert not miss, f"{len(miss)} PEPS comparisons missing, e.g. {miss[0]}"
    PU = {h: peps_old_uniform(h) for h in HS}; PR = {h: peps_old_random(h) for h in HS}
    PB = {(h, p): pd.DataFrame([peps_record(h, "landscape", p, r, lat) for r in RP]) for h in HS for p in P_PEPS}
    PF = pd.DataFrame([peps_record(h, pat, 0.5, 0, lat) for h in HS for pat in FIXED])
    OUT.mkdir(parents=True, exist_ok=True); pd.concat([*PB.values(), PF], ignore_index=True).to_csv(OUT / "peps_perrun.csv", index=False); pd.concat(PR.values(), ignore_index=True).to_csv(OUT / "peps_perrun_random.csv", index=False)
    evaluate_peps(PU, PR, PB, PF, OUT, "Sign-random longitudinal field, PEPS runs: results (scripts/binary_test.py --part peps)")
    rows = []                                                                    # without a verdict: the pair trusted time at other tolerances
    for h in HS:
        for s in SCALES:
            t, c = hz0.t_scale(hs.csv_old_uniform(1.0, h), s); rows.append({"h": h, "group": "uniform field", "scale": s, "T": t, "n": 1, "never": int(c)})
            tr = [hz0.t_scale(hs.csv_old_random(ETA[h], r), s) for r in RP]; rows.append({"h": h, "group": f"random field eta = {ETA[h]:g}", "scale": s, "T": float(np.mean([a for a, _ in tr])), "T_se": se([a for a, _ in tr]), "n": len(tr), "never": int(sum(c for _, c in tr))})
            for p in P_PEPS:
                tb = [hz0.t_scale(peps_paths(h, "landscape", p, r)["csv"], s) for r in RP]
                rows.append({"h": h, "group": f"sign-random p = {p:g}", "scale": s, "T": float(np.mean([a for a, _ in tb])), "T_se": se([a for a, _ in tb]), "n": len(tb), "never": int(sum(c for _, c in tb))})
    pd.DataFrame(rows).to_csv(OUT / "peps_tolerance.csv", index=False)


def part_recheck():
    rows = [{"h": h, "pattern": pat, "p": p, "r": r, **js.trust_all(peps_paths(h, pat, p, r)["csv"])} for h, pat, p, r in peps_jobs()]
    Rc = pd.DataFrame(rows); N = pd.read_csv(OUT / "peps_perrun.csv"); assert len(Rc) == len(N) == N_PEPS
    key = lambda d: d.assign(pp=d.p.fillna(-1.0) if d.p.dtype != object else d.p).sort_values(["h", "pattern", "pp", "r"]).reset_index(drop=True)
    Rk = Rc.assign(p=[p if pat == "landscape" else np.nan for p, pat in zip(Rc.p, Rc.pattern)]); a, b = key(Rk), key(N)
    assert a.pattern.tolist() == b.pattern.tolist() and a.r.tolist() == b.r.tolist()
    d = float(np.abs(a[["t_tot_loop_pair", "t_tot_loop_all"]].values - b[["t_tot_loop_pair", "t_tot_loop_all"]].values).max())
    pd.DataFrame([{"n_runs": len(Rc), "max_abs_difference": d}]).to_csv(OUT / "peps_recheck.csv", index=False)
    print(f"recheck: {len(Rc)} PEPS runs, two trusted times each, largest difference from the table {d:.2e}"); assert d < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=("selfcheck", "seen", "dry", "exact", "peps", "recheck")); a_ = ap.parse_args()
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "exact": part_exact, "peps": part_peps, "recheck": part_recheck}[a_.part]()

#!/usr/bin/env python
"""The four cells (sign x size of the longitudinal field) against the field size: the reading rules of report/D_cellscan_plan.md.

  --part selfcheck   the two field sizes with all four cells and the design numbers re-read through the functions of this script; planned files counted
  --part dry         stand-in numbers: labels, sentences and verdict lines must take the values worked out by hand
  --part test        the runs with the Bell pair: positions, multiples of the loss, estimate, sentences, expectations   (after stage 1 of the driver)
  --part control     the Bell-less controls: Bloch-vector product against the pair concurrence, no verdict              (after stage 2)

Definitions (plan, section 2)
  cells   uni: h_i = h (one run) | sign: h sign(u_i) | size: eta |u_i| | rand: eta u_i (on-site disorder); eta = sqrt(3) h to two decimals;
          the three random cells use the landscapes r 0..99 and are compared landscape by landscape
  F1      first-revival value of the fully entangled fraction of the pair: largest value at the output times with |t - pi/2| <= 0.1
  loss    L = F0 - F1, F0 = (1 + cos^6(3.1)) / 2 = 0.99741: what a perfect (h_x = 0) revival reads on the 0.05 output grid
  m       multiples of the loss of the uniform field: m_sign = L(sign) / L(uni), m_size = L(size) / L(uni), m_both = L(rand) / L(uni),
          m_ss = L(rand) / L(size) (signs scattered on top of scattered sizes); read only where L(uni) >= 0.015
  q       position (cell - rand) / (uni - rand) with the interval and label of binary_test.position (10,000 resamples of the landscapes);
          'border' if the deciding end of the interval is within 0.03 of 0.5; given only where uni - rand >= 0.05
  G       'independent sites' estimate of the size cell: mean over the pair and its six neighbours of f(eta |u_i|), f = F1 of the uniform
          field against the field (all computed field values, linear in between, constant beyond the last)
Per-run values, the position and the paired differences come from the frozen script of the sign-random study (scripts/binary_test.py).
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
import binary_test as bt  # noqa: E402  (xvals, bloch_product, position, pdiff, se, QX)
from tnent import Lattice, landscape, sign_field  # noqa: E402

L, MS, NBOOT = bt.L, bt.MS, bt.NBOOT
XS = ROOT / "data/exact_cellscan"; OUT = XS / "analysis"; DESIGN = XS / "design"
GRID = ((1.15, 2.0), (1.5, 2.6), (2.0, 3.46), (2.31, 4.0), (3.0, 5.2), (3.46, 6.0), (4.0, 6.93), (4.62, 8.0), (5.0, 8.66), (9.24, 16.0))
HS = tuple(h for h, _ in GRID); ETA = dict(GRID); ANCH = (2.31, 4.62); RAND_OLD = (2.0, 4.0, 8.0, 16.0)
RX = tuple(range(100)); R20 = 20
F0 = float((1 + abs(np.cos(2 * 1.55)) ** 6) / 2)
MID = (2.31, 3.0, 3.46, 4.0, 4.62, 5.0); MID_SIZE = (2.0,) + MID; NEWMID = (3.0, 3.46, 4.0, 5.0)        # ranges of the multiple readings (plan 3.2, 3.4)
EST = tuple(h for h in HS if h >= 2.0); WEAK = (1.15, 1.5); FROM3 = tuple(h for h in HS if h >= 3.0); UPTO2 = tuple(h for h in HS if h <= 2.0)
GAP_MIN, LOSS_MIN, BORDER, RHO_MIN = 0.05, 0.015, 0.03, 0.7
BAND_SIGN, BAND_SS, BEND = (1.2, 1.7), (1.08, 1.25), (0.5, 0.75)
SEED = 2026112461
UNI_SRC = {0.0: "data/exact/L4_hx0.5_J1_Phi+/eta0_r0000.npz", **{h: f"data/exact_hz/L4_hx0.5_J1_Phi+_hz{h:g}/eta0_r0000.npz" for h in (0.5, 2.31, 4.62)},
           **{h: f"data/exact_hzscan/L4_hx0.5_J1_Phi+_hz{h:g}/eta0_r0000.npz" for h in (0.58, 1.0, 1.15, 1.5, 2.0, 2.5, 3.0, 3.46, 4.0, 4.5)},
           **{h: f"data/exact_absfield/L4_hx0.5_J1_Phi+_hz{h:g}/eta0_r0000.npz" for h in (5.0, 6.0, 7.0, 8.0)}, 9.24: "data/exact_cellscan/L4_hx0.5_J1_Phi+_hz9.24/eta0_r0000.npz"}
QOTHER = tuple(bt.QX[1:]) + (("F155", 1.0),)
N_BELL, N_CTRL = 2201, 2210
se, pdiff = bt.se, bt.pdiff
assert len(UNI_SRC) == 19 and all(abs(h - e / np.sqrt(3)) < 0.005 for h, e in GRID) and abs(F0 - 0.9974110540931) < 1e-12


# ---------------------------------------------------------------- files
def path(kind, h, r=0, bell="Phi+"):
    """kind: uni | sign | size | rand; h: field size of the grid (rms). Existing runs are read where they are; new runs are in data/exact_cellscan."""
    e = ETA[h]
    if kind == "uni":
        return ROOT / UNI_SRC[h] if bell == "Phi+" else XS / f"L{L}_hx0.5_J1_none_hz{h:g}" / "eta0_r0000.npz"
    if kind == "sign":
        return (ROOT / "data/exact_binary" if h in ANCH else XS) / f"L{L}_hx0.5_J1_{bell}_hs{h:g}p0.5" / f"eta0_r{r:04d}.npz"
    if kind == "size":
        return (ROOT / "data/exact_absfield" if h in ANCH else XS) / f"L{L}_hx0.5_J1_{bell}_etaabs" / f"eta{e:g}_r{r:04d}.npz"
    assert kind == "rand"
    return (ROOT / "data/exact" if e in RAND_OLD else XS) / f"L{L}_hx0.5_J1_{bell}" / f"eta{e:g}_r{r:04d}.npz"


def new_files(bell):
    out = []
    for h in HS:
        if h not in ANCH:
            out += [path("sign", h, r, bell) for r in RX] + [path("size", h, r, bell) for r in RX]
            if ETA[h] not in RAND_OLD:
                out += [path("rand", h, r, bell) for r in RX]
    return out + ([path("uni", 9.24)] if bell == "Phi+" else [path("uni", h, 0, "none") for h in HS])


def local_sites(lat):
    a, b = lat.pair(); nb = {i: [] for i in range(lat.N)}
    for i, j in lat.bonds():
        nb[i].append(j); nb[j].append(i)
    loc = sorted({a, b} | set(nb[a]) | set(nb[b])); assert len(loc) == 8
    return loc


def expected_field(kind, h, r, lat):
    u = landscape(lat, MS, r)
    return {"uni": lambda: h * np.ones(lat.N), "sign": lambda: sign_field(u, h, 0.5, "landscape", lat), "size": lambda: ETA[h] * np.abs(u), "rand": lambda: ETA[h] * u}[kind]()


def check_file(z, kind, h, r, bell, lat):
    """The file holds the run of the plan: field of the cell, uniform couplings 1, Bell state, transverse field 0.5."""
    f = expected_field(kind, h, r, lat); what = (kind, h, r, bell)
    assert np.allclose(np.asarray(z["eta_field"], float), f, rtol=0, atol=1e-12), what
    if "J_bond" in z.files:
        assert np.allclose(np.asarray(z["J_bond"], float), 1.0), what
    if "meta" in z.files:
        m = json.loads(str(z["meta"])); assert float(m["hx"]) == 0.5 and float(m["J"]) == 1.0 and m["bell"] == bell and (kind == "uni" or int(m["r"]) == r) and float(m.get("bond_W", 0.0)) == 0.0, what
        assert float(m.get("tmax", 10.0)) == 10.0 and abs(float(m.get("dt_out", 0.05)) - 0.05) < 1e-12, what
        if kind == "sign":
            assert abs(float(m["hs"]) - h) < 1e-12 and abs(float(m["hs_p"]) - 0.5) < 1e-12 and m["hs_pattern"] == "landscape" and float(m["eta"]) == 0.0 and float(m.get("hz", 0.0)) == 0.0, what
        elif kind == "size":
            assert m["eta_mode"] == "abs" and float(m["eta"]) == ETA[h] and float(m.get("hs", 0.0)) == 0.0 and float(m.get("hz", 0.0)) == 0.0, what
        elif kind == "rand":
            assert m.get("eta_mode", "signed") == "signed" and float(m["eta"]) == ETA[h] and float(m.get("hs", 0.0)) == 0.0 and float(m.get("hz", 0.0)) == 0.0, what
        else:
            assert abs(float(m.get("hz", 0.0)) - h) < 1e-12 and float(m["eta"]) == 0.0 and float(m.get("hs", 0.0)) == 0.0, what
    t = np.asarray(z["times"], float); assert len(t) == 201 and abs(t[1] - t[0] - 0.05) < 1e-12 and abs(t[-1] - 10.0) < 1e-9, what
    return f


def cell(kind, h, lat, rs=RX):
    """Per-landscape exact values of one random cell at field size h (runs with the Bell pair)."""
    rows = []
    for r in rs:
        z = np.load(path(kind, h, r)); check_file(z, kind, h, r, "Phi+", lat); rows.append({"h": h, "eta": ETA[h], "cell": kind, "r": r, **bt.xvals(z)})
    return pd.DataFrame(rows)


def uniform(h, lat):
    z = np.load(path("uni", h)); check_file(z, "uni", h, 0, "Phi+", lat)
    return bt.xvals(z)


def uniform_curve(with_new=True):
    """F1 of the uniform field against the field (lattice without disorder), all computed field values."""
    rows = []
    for h in sorted(UNI_SRC):
        if h == 9.24 and not with_new:
            continue
        z = np.load(ROOT / UNI_SRC[h]); assert np.allclose(np.asarray(z["eta_field"], float), h, rtol=0, atol=1e-12), h
        rows.append({"h": h, **bt.xvals(z)})
    return pd.DataFrame(rows).sort_values("h").reset_index(drop=True)


def estimate(h, cur, lat, rs=RX):
    """G of the plan for the landscapes rs (only |h_i| enters), and the share of the local sites above the last point of the curve."""
    loc = local_sites(lat); mag = ETA[h] * np.abs(np.array([landscape(lat, MS, r) for r in rs]))[:, loc]
    return np.interp(mag, cur.h.values, cur.F1.values).mean(1), float((mag > cur.h.max()).mean())


# ---------------------------------------------------------------- the reading rules of the plan
def pos(x, xr, xu, rng, sign=1.0):
    """Position with label and border flag; NaN if the uniform value is not on the 'better' side of the random-field mean."""
    x, xr = np.asarray(x, float), np.asarray(xr, float)
    if not sign * (float(xu) - xr.mean()) > 0:
        return {"q": np.nan, "q_lo": np.nan, "q_hi": np.nan, "label": "no position", "border": False, "boot_left_out": 0}
    p = bt.position(x, xr, xu, rng, sign); lab = p["label"]
    border = bool((lab == "random side" and p["q_hi"] >= 0.5 - BORDER) or (lab == "uniform side" and p["q_lo"] <= 0.5 + BORDER))
    return {"q": p["q"], "q_lo": p["q_lo"], "q_hi": p["q_hi"], "label": lab, "border": border, "boot_left_out": p["boot_left_out"]}


def two_se(d):
    """Sign of a paired mean difference by the 2 SE rule: +1, -1 or 0 (not resolved)."""
    m, s = d["mean"], d["se"]
    return 1 if (m > 0 and m >= 2 * s) else (-1 if (m < 0 and -m >= 2 * s) else 0)


def bracket(lab, low, high):
    """lab: field size -> label. Ordered if every size labelled `low` lies below every size labelled `high`."""
    A = [h for h in HS if lab.get(h) == low]; B = [h for h in HS if lab.get(h) == high]
    ordered = (max(A) < min(B)) if (A and B) else None
    return {"ordered": ordered, "last_low": max(A) if A else np.nan, "first_high": min(B) if B else np.nan, "n_low": len(A), "n_high": len(B)}


def bracket_sentence(what, b, low, high, lab):
    lst = ", ".join(f"{h:g}: {lab[h]}" for h in HS if h in lab)
    if b["ordered"] is True:
        return f"{what}: '{low}' up to h = {b['last_low']:g}, '{high}' from h = {b['first_high']:g}"
    if b["ordered"] is False:
        return f"{what}: the labels are not ordered with the field size ({lst})"
    if b["n_low"] and not b["n_high"]:
        return f"{what}: '{low}' wherever a label was decided, never '{high}' ({lst})"
    if b["n_high"] and not b["n_low"]:
        return f"{what}: '{high}' wherever a label was decided, never '{low}' ({lst})"
    return f"{what}: no label decided ({lst})"


def evaluate(U, C, cur, lat, out, title, with_csv=True):
    """U: h -> exact values of the uniform field (dict); C: cell kind -> h -> frame of per-landscape values (r, F1, ...); cur: uniform-field curve."""
    rng = np.random.default_rng(SEED); n = len(RX); sp = lambda a, b: float(stats.spearmanr(a, b).statistic) if np.ptp(a) > 0 and np.ptp(b) > 0 else float("nan")
    CL, Q, QO, M, PD, ES = [], [], [], [], [], []
    for h in HS:
        S, Z, R = (C[k][h].sort_values("r").reset_index(drop=True) for k in ("sign", "size", "rand")); assert S.r.tolist() == Z.r.tolist() == R.r.tolist() == list(RX), h
        Fu = float(U[h]["F1"]); s, z, r_ = S.F1.values.astype(float), Z.F1.values.astype(float), R.F1.values.astype(float); gap = Fu - r_.mean(); LU = F0 - Fu; readable = bool(LU >= LOSS_MIN)
        CL.append({"h": h, "eta": ETA[h], "F1_uniform": Fu, "F1_sign": s.mean(), "F1_size": z.mean(), "F1_random": r_.mean(), "se_sign": se(s), "se_size": se(z), "se_random": se(r_), "sd_sign": float(s.std(ddof=1)),
                   "sd_size": float(z.std(ddof=1)), "sd_random": float(r_.std(ddof=1)), "gap_uniform_minus_random": gap, "loss_uniform": LU, "new": h not in ANCH,
                   "spearman_size_random": sp(z, r_), "spearman_sign_random": sp(s, r_), "spearman_sign_size": sp(s, z), "n_size_above_random": int((z > r_ + 1e-12).sum()), "n_sign_above_random": int((s > r_ + 1e-12).sum())})
        for name, x in (("sign", S), ("size", Z)):                                               # positions
            if gap >= GAP_MIN:
                Q.append({"h": h, "cell": name, "quantity": "F1", **pos(x.F1, R.F1, Fu, rng), "gap": gap})
            else:
                Q.append({"h": h, "cell": name, "quantity": "F1", "q": float((x.F1.mean() - r_.mean()) / gap) if gap != 0 else np.nan, "q_lo": np.nan, "q_hi": np.nan, "label": "gap too small", "border": False, "boot_left_out": 0, "gap": gap})
            for q_, sn in QOTHER:                                                                 # no verdict
                if q_ in x and q_ in R and q_ in U[h]:
                    QO.append({"h": h, "cell": name, "quantity": q_, **pos(x[q_], R[q_], U[h][q_], rng, sn)})
        i = rng.integers(0, n, (NBOOT, n)); ci = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))          # multiples of the loss
        for name, val, bs, val1 in (("m_sign", (F0 - s.mean()) / LU, (F0 - s[i].mean(1)) / LU, (1 - s.mean()) / (1 - Fu)), ("m_size", (F0 - z.mean()) / LU, (F0 - z[i].mean(1)) / LU, (1 - z.mean()) / (1 - Fu)),
                                     ("m_both", (F0 - r_.mean()) / LU, (F0 - r_[i].mean(1)) / LU, (1 - r_.mean()) / (1 - Fu)),
                                     ("m_ss", (F0 - r_.mean()) / (F0 - z.mean()), (F0 - r_[i].mean(1)) / (F0 - z[i].mean(1)), (1 - r_.mean()) / (1 - z.mean()))):
            lo, hi = ci(bs); M.append({"h": h, "multiple": name, "value": float(val), "lo": lo, "hi": hi, "readable": readable, "loss_uniform": LU, "value_without_F0": float(val1)})
        for name, a_, b_ in (("size minus sign (same landscapes): positive = scattering the signs costs more", z, s), ("size minus random (same landscapes): the sign effect at random size", z, r_),
                             ("sign minus random (same landscapes): the size effect at random sign", s, r_), ("uniform minus sign: the sign effect at uniform size", Fu - s, np.zeros(n)),
                             ("uniform minus size: the size effect at one sign", Fu - z, np.zeros(n)), ("interaction (uniform - sign) - (size - random)", (Fu - s) - (z - r_), np.zeros(n))):
            d = pdiff(a_, b_); PD.append({"h": h, "contrast": name, **d, "two_se": two_se(d)})
        G, above = estimate(h, cur, lat); dG = pdiff(G, z)
        ES.append({"h": h, "eta": ETA[h], "curve_points": len(cur), "curve_end": float(cur.h.max()), "share_of_local_sites_above_curve_end": above, "G_mean": float(G.mean()), "G_minus_size": dG["mean"], "G_minus_size_se": dG["se"],
                   "G_minus_size_two_se": two_se(dG), "spearman_G_size": sp(G, z), "G_minus_random": float((G - r_).mean()), "spearman_G_random": sp(G, r_), "m_size_from_G": float((F0 - G.mean()) / LU), "readable": readable})
        C["size"][h] = Z.assign(G=G)
    CL, Q, QO, M, PD, ES = (pd.DataFrame(x) for x in (CL, Q, QO, M, PD, ES))
    qv = lambda h, c: Q[np.isclose(Q.h, h) & (Q.cell == c)].iloc[0]; mv = lambda h, name: M[np.isclose(M.h, h) & (M.multiple == name)].iloc[0]
    dv = lambda h, key: PD[np.isclose(PD.h, h) & PD.contrast.str.startswith(key)].iloc[0]; ev = lambda h: ES[np.isclose(ES.h, h)].iloc[0]
    full = lambda x: x["label"] + (" (border)" if x["border"] else "")
    lab_sign = {h: qv(h, "sign")["label"] for h in HS}; lab_size = {h: qv(h, "size")["label"] for h in HS}
    cost = {h: {1: "sign costs more", -1: "size costs more", 0: "not resolved"}[int(dv(h, "size minus sign")["two_se"])] for h in HS}
    b_sign = bracket(lab_sign, "random side", "uniform side"); b_size = bracket(lab_size, "uniform side", "random side"); b_cost = bracket(cost, "sign costs more", "size costs more")
    S = [{"reading": "3.1 position, sign-only field", "sentence": bracket_sentence("sign-only field", b_sign, "random side", "uniform side", {h: full(qv(h, "sign")) for h in HS}), **b_sign},
         {"reading": "3.1 position, size-only field", "sentence": bracket_sentence("size-only field", b_size, "uniform side", "random side", {h: full(qv(h, "size")) for h in HS}), **b_size},
         {"reading": "3.1 which costs more", "sentence": bracket_sentence("which scattering costs more", b_cost, "sign costs more", "size costs more", cost), **b_cost}]

    def band(name, rng_, text):
        vals = {h: mv(h, name) for h in MID}; lst = ", ".join(f"{h:g}: {v['value']:.2f}" for h, v in vals.items())
        if not all(bool(v["readable"]) for v in vals.values()):
            return False, f"{name}: not readable at every one of the six field sizes (loss of the uniform field below {LOSS_MIN:g} somewhere) ({lst})"
        ok = all(rng_[0] <= v["value"] <= rng_[1] for v in vals.values())
        return ok, (f"{text} {rng_[0]:g}-{rng_[1]:g} at all six field sizes from 2.31 to 5 ({lst})" if ok else f"{name}: not one multiple - outside {rng_[0]:g}-{rng_[1]:g} somewhere ({lst})")
    ok_sign, t_sign = band("m_sign", BAND_SIGN, "scattering the signs multiplied the loss of the first revival by")
    ok_ss, t_ss = band("m_ss", BAND_SS, "with the sizes already scattered, scattering the signs as well multiplied the loss by")
    S += [{"reading": "3.2 multiple of the sign scattering", "sentence": t_sign, "ordered": ok_sign}, {"reading": "3.2 multiple of the sign scattering at random sizes", "sentence": t_ss, "ordered": ok_ss}]
    m4, m5 = mv(4.0, "m_sign"), mv(5.0, "m_sign")                                                # 3.3
    if not (bool(m4["readable"]) and bool(m5["readable"])) or not m4["value"] > 1:
        bend, ratio = "not readable", np.nan
    else:
        ratio = float((m5["value"] - 1) / (m4["value"] - 1)); bend = "bends" if ratio < BEND[0] else ("does not bend" if ratio >= BEND[1] else "undecided")
    S.append({"reading": "3.3 does the sign multiple bend beyond the reach of single-flip resonance", "sentence": f"{bend}: (m_sign(5) - 1) / (m_sign(4) - 1) = {ratio:.2f}", "ordered": bend == "does not bend"})
    ms = {h: mv(h, "m_size") for h in MID_SIZE}; lst = ", ".join(f"{h:g}: {v['value']:.2f}" for h, v in ms.items())           # 3.4
    mono = bool(all(bool(v["readable"]) for v in ms.values()) and np.all(np.diff([v["value"] for v in ms.values()]) > 0))
    S.append({"reading": "3.4 multiple of the size scattering", "sentence": (f"the multiple of the loss from scattering the sizes grew with every step of the field from 2 to 5 ({lst})" if mono else f"m_size does not grow at every step from 2 to 5 ({lst})"), "ordered": mono})
    est_a = {h: int(ev(h)["G_minus_size_two_se"]) == 1 for h in EST}; est_b = {h: bool(ev(h)["spearman_G_size"] >= RHO_MIN) for h in EST}; est_ok = bool(all(est_a.values()) and all(est_b.values()))
    S.append({"reading": "3.4 estimate", "sentence": ("the 'independent sites' estimate put the loss too low and kept the order of the landscapes at every field size from 2" if est_ok else "the estimate does not do both at every field size from 2") +
              " (" + ", ".join(f"{h:g}: G - size {ev(h)['G_minus_size']:+.3f} +- {ev(h)['G_minus_size_se']:.3f}, rho {ev(h)['spearman_G_size']:+.2f}" for h in EST) + ")", "ordered": est_ok})
    n_pos = int(sum(int(dv(h, "size minus random")["two_se"]) == 1 for h in HS))                      # 3.5
    S.append({"reading": "3.5 sign effect at random sizes", "sentence": (f"size-only above on-site disorder (2 SE) at all {len(HS)} field sizes: a difference between two fields with the same single-flip resonance count" if n_pos == len(HS)
                                                                          else f"size-only above on-site disorder (2 SE) at {n_pos} of {len(HS)} field sizes") +
              " (" + ", ".join(f"{h:g}: {dv(h, 'size minus random')['mean']:+.4f} +- {dv(h, 'size minus random')['se']:.4f}" for h in HS) + ")", "ordered": n_pos == len(HS)})
    wk = {h: {1: "higher", -1: "lower", 0: "not resolved"}[int(dv(h, "sign minus random")["two_se"])] for h in WEAK}                # 3.6
    S.append({"reading": "3.6 weak-field end", "sentence": "; ".join(f"h = {h:g}: sign-only field {wk[h]} than on-site disorder ({dv(h, 'sign minus random')['mean']:+.4f} +- {dv(h, 'sign minus random')['se']:.4f}), size-only field: {full(qv(h, 'size'))}"
                                                                    for h in WEAK), "ordered": np.nan})
    S = pd.DataFrame(S)
    # expectations of the plan (3.8)
    qs = lambda h: qv(h, "sign"); has = lambda h: qs(h)["label"] != "gap too small"
    rd = lambda hs_, name: all(bool(mv(h, name)["readable"]) for h in hs_)
    V = pd.DataFrame([
        {"id": "CS1", "expectation": "position of the sign-only field (point): below 0.5 at 2, above 0.5 at 3.46, 4 and 5", "observed": ", ".join(f"{h:g}: {qs(h)['q']:.2f}" + ("" if has(h) else " (gap too small)") for h in (2.0, 3.46, 4.0, 5.0)),
         "holds": bool(all(has(h) for h in (2.0, 3.46, 4.0, 5.0)) and qs(2.0)["q"] < 0.5 and all(qs(h)["q"] > 0.5 for h in (3.46, 4.0, 5.0)))},
        {"id": "CS2", "expectation": "size-only field: 'random side' at every field size from 3", "observed": ", ".join(f"{h:g}: {full(qv(h, 'size'))}" for h in FROM3), "holds": bool(all(lab_size[h] == "random side" for h in FROM3))},
        {"id": "CS3", "expectation": "scattering the signs costs more up to 2 (sign of the mean difference), scattering the sizes costs more from 3 (2 SE)",
         "observed": ", ".join(f"{h:g}: {dv(h, 'size minus sign')['mean']:+.4f} +- {dv(h, 'size minus sign')['se']:.4f}" for h in UPTO2 + FROM3),
         "holds": bool(all(dv(h, "size minus sign")["mean"] > 0 for h in UPTO2) and all(cost[h] == "size costs more" for h in FROM3))},
        {"id": "CS4", "expectation": f"m_sign within {BAND_SIGN[0]:g}-{BAND_SIGN[1]:g} at the six field sizes 2.31-5", "observed": ", ".join(f"{h:g}: {mv(h, 'm_sign')['value']:.2f}" for h in MID), "holds": bool(ok_sign)},
        {"id": "CS5", "expectation": f"m_ss within {BAND_SS[0]:g}-{BAND_SS[1]:g} at the six field sizes 2.31-5", "observed": ", ".join(f"{h:g}: {mv(h, 'm_ss')['value']:.2f}" for h in MID), "holds": bool(ok_ss)},
        {"id": "CS6", "expectation": "reading of 3.3: 'does not bend'", "observed": f"{bend} (ratio {ratio:.2f})", "holds": bool(bend == "does not bend")},
        {"id": "CS7", "expectation": "m_size grows at every step from 2 to 5", "observed": lst, "holds": mono},
        {"id": "CS8", "expectation": "estimate: loss too low (2 SE) and Spearman >= 0.7 at every field size from 2", "observed": f"too low at {sum(est_a.values())} of {len(EST)}, order kept at {sum(est_b.values())} of {len(EST)}", "holds": est_ok},
        {"id": "CS9", "expectation": "size-only above on-site disorder (2 SE) at every field size", "observed": f"{n_pos} of {len(HS)}", "holds": bool(n_pos == len(HS))},
        {"id": "CS10", "expectation": "m_sign at 1.15 and 1.5 smaller than the smallest of m_sign at 3, 3.46, 4, 5", "observed": ", ".join(f"{h:g}: {mv(h, 'm_sign')['value']:.2f}" for h in WEAK + NEWMID),
         "holds": bool(rd(WEAK + NEWMID, "m_sign") and max(mv(h, "m_sign")["value"] for h in WEAK) < min(mv(h, "m_sign")["value"] for h in NEWMID))}])
    if with_csv:
        out.mkdir(parents=True, exist_ok=True)
        for nm, x in (("cells", CL), ("positions", Q), ("positions_other", QO), ("multiples", M), ("paired", PD), ("estimate", ES), ("sentences", S), ("verdicts", V), ("curve", cur)):
            x.to_csv(out / f"{nm}.csv", index=False)
        pd.concat([C[k][h] for k in ("sign", "size", "rand") for h in HS], ignore_index=True).to_csv(out / "perrun.csv", index=False)
        pd.set_option("display.width", 330); pd.set_option("display.max_columns", 80); pd.set_option("display.max_colwidth", 260)
        Mw = M.pivot(index="h", columns="multiple", values="value")[["m_sign", "m_size", "m_both", "m_ss"]].assign(readable=M[M.multiple == "m_sign"].set_index("h").readable)
        txt = [f"# {title}", "", f"F0 = {F0:.5f}. The four cells (F1, means over 100 landscapes):", "", "```", CL[["h", "eta", "F1_uniform", "F1_sign", "F1_size", "F1_random", "se_sign", "se_size", "se_random", "gap_uniform_minus_random", "loss_uniform", "new"]].round(4).to_string(index=False), "```", "",
               "Positions (0 = on-site disorder, 1 = uniform field):", "", "```", Q[["h", "cell", "q", "q_lo", "q_hi", "label", "border", "gap"]].round(3).to_string(index=False), "```", "",
               "Multiples of the loss of the uniform field:", "", "```", Mw.round(3).to_string(), "```", "", "Sentences of the plan:", "", "```", S[["reading", "sentence"]].to_string(index=False), "```", "",
               "Expectations:", "", "```", V.to_string(index=False), "```", "", "Paired differences of F1:", "", "```", PD.round(4).to_string(index=False), "```", "",
               "'Independent sites' estimate:", "", "```", ES.round(4).to_string(index=False), "```", ""]
        (out / "summary.md").write_text("\n".join(txt)); print("\n".join(txt))
    return {"cells": CL, "positions": Q, "multiples": M, "paired": PD, "estimate": ES, "sentences": S, "verdicts": V}


# ---------------------------------------------------------------- parts
def part_selfcheck():
    lat = Lattice(L)
    assert Path(bt.__file__).read_bytes() == (ROOT / "review/binary_test_asof_20261124_before_results.py").read_bytes(), "scripts/binary_test.py differs from its frozen copy"
    # (i) the two field sizes with all four cells: the parent tables re-read through the functions used here
    AC = pd.read_csv(ROOT / "data/peps_absfield/analysis/exact_cells.csv"); AQ = pd.read_csv(ROOT / "data/peps_absfield/analysis/exact_q.csv"); BQ = pd.read_csv(ROOT / "data/peps_binary/analysis/exact_q.csv"); d1 = 0.0
    DA = pd.read_csv(DESIGN / "anchors_L4.csv"); rng = np.random.default_rng(3)
    for h in ANCH:
        u = uniform(h, lat); S, Z, R = cell("sign", h, lat), cell("size", h, lat), cell("rand", h, lat); g = lambda name: AC[np.isclose(AC.h, h) & AC.cell.str.startswith(name)].iloc[0]
        qa = AQ[np.isclose(AQ.h, h) & (AQ.quantity == "F1") & (AQ.landscapes == "all")].iloc[0]; qb = BQ[np.isclose(BQ.h, h) & np.isclose(BQ.p, 0.5) & (BQ.quantity == "F1") & (BQ.landscapes == "all")].iloc[0]
        da = DA[np.isclose(DA.h, h) & DA.F1_uniform.notna()].iloc[0]; LU = F0 - u["F1"]
        d1 = max(d1, abs(u["F1"] - g("uniform").F1), abs(S.F1.mean() - g("sign only").F1), abs(Z.F1.mean() - g("size only").F1), abs(R.F1.mean() - g("sign and size").F1), abs(se(Z.F1) - g("size only").F1_se),
                 abs((Z.F1.mean() - R.F1.mean()) / (u["F1"] - R.F1.mean()) - qa.q), abs((S.F1.mean() - R.F1.mean()) / (u["F1"] - R.F1.mean()) - qb.q),
                 abs((F0 - S.F1.mean()) / LU - da.m_sign), abs((F0 - Z.F1.mean()) / LU - da.m_size), abs((F0 - R.F1.mean()) / LU - da.m_both), abs((F0 - R.F1.mean()) / (F0 - Z.F1.mean()) - da.m_sign_at_random_size))
        p = pos(Z.F1, R.F1, u["F1"], rng); assert p["label"] == qa.label == "random side" and abs(p["q"] - qa.q) < 1e-12, (h, p)
    print(f"selfcheck (i): the four cells, both positions and the four multiples at 2.31 and 4.62 re-read from the files: largest difference from the parent and design tables {d1:.1e}"); assert d1 < 1e-12
    # (ii) the design numbers of the plan: uniform values, on-site disorder at eta = 2 and 16, the estimate from the 18 earlier field values
    GR = pd.read_csv(DESIGN / "grid_L4.csv").set_index("h_rms"); E4 = pd.read_csv(DESIGN / "estimate_L4.csv").set_index("h_rms"); cur = uniform_curve(with_new=False); d2 = 0.0; assert len(cur) == 18
    for h in HS:
        if h != 9.24:
            d2 = max(d2, abs(uniform(h, lat)["F1"] - GR.loc[h].F1_uniform))
        G, above = estimate(h, cur, lat); d2 = max(d2, abs(G.mean() - E4.loc[h].G_mean), abs(above - E4.loc[h].share_of_local_sites_above_curve_end))
        if ETA[h] in RAND_OLD:
            R = cell("rand", h, lat); d2 = max(d2, abs(R.F1.mean() - GR.loc[h].F1_random), abs((G - R.F1.values).mean() - E4.loc[h].G_minus_random))
    print(f"selfcheck (ii): uniform values, on-site disorder at eta = 2, 4, 8, 16 and the estimate of the plan re-read from the files: largest difference from the design tables {d2:.1e}"); assert d2 < 1e-12
    # (iii) F0 against a stored h_x = 0 run; position, border flag and bracket on made-up numbers
    z0 = np.load(ROOT / "data/exact/L4_hx0_J1_Phi+/eta4_r0000.npz"); f0 = bt.peak(np.asarray(z0["times"], float), np.asarray(z0["fef_ab"], float), 1); assert abs(f0 - F0) < 1e-12
    xr = cell("rand", 2.31, lat).F1.values; xu = uniform(2.31, lat)["F1"]; rng = np.random.default_rng(1)
    a = pos(np.full(len(xr), xu), xr, xu, rng); b = pos(xr, xr, xu, rng); c = pos(xr + 0.25 * (xu - xr.mean()), xr, xu, rng); d = pos(xr, xr, xr.mean() - 0.1, rng)
    assert abs(a["q"] - 1) < 1e-12 and a["label"] == "uniform side" and not a["border"] and abs(b["q"]) < 1e-12 and b["label"] == "random side" and abs(c["q"] - 0.25) < 1e-12 and d["label"] == "no position"
    assert bracket({1.15: "A", 2.0: "A", 3.0: "x", 4.0: "B"}, "A", "B") == {"ordered": True, "last_low": 2.0, "first_high": 4.0, "n_low": 2, "n_high": 1} and bracket({1.15: "B", 2.0: "A"}, "A", "B")["ordered"] is False and bracket({2.0: "A"}, "A", "B")["ordered"] is None
    assert two_se({"mean": 0.02, "se": 0.01}) == 1 and two_se({"mean": 0.019, "se": 0.01}) == 0 and two_se({"mean": -0.02, "se": 0.01}) == -1 and two_se({"mean": 0.0, "se": 0.0}) == 0
    print(f"selfcheck (iii): F0 = {F0:.6f} equals the first-revival reading of a stored h_x = 0 run; position, border flag, bracket and the 2 SE rule behave as defined")
    # (iv) landscape 20 and the planned files
    U_ = np.array([landscape(lat, MS, r) for r in RX]); neg = (U_ < 0).sum(1); assert int(neg[R20]) == 0 and int((neg == 0).sum()) == 1
    fb, fc = new_files("Phi+"), new_files("none")
    print(f"selfcheck (iv): landscape 20 is the only one of r 0..99 without a negative site; planned new runs: {len(fb)} with the Bell pair ({sum(x.exists() for x in fb)} present), {len(fc)} controls ({sum(x.exists() for x in fc)} present)")
    assert len(fb) == N_BELL and len(set(fb)) == N_BELL and len(fc) == N_CTRL and len(set(fc)) == N_CTRL and not set(fb) & set(fc)


def _standin(lat, spec, u_over=None):
    """Stand-in cells with prescribed means (dry runs only). spec: h -> (m_sign, m_size, m_ss) or, for h = 9.24, (F1_sign, F1_size, F1_random).
    Landscape dependence: size and rand share 0.5 x (G - mean G), rand carries an extra 1e-3 e2, sign carries 1e-3 e1 (e1, e2: fixed zero-mean patterns)."""
    cur = uniform_curve(with_new=False); cur = pd.concat([cur, pd.DataFrame([{**cur.iloc[-1].to_dict(), "h": 9.24, "F1": 0.997}])], ignore_index=True)
    U = {h: {**cur[np.isclose(cur.h, h)].iloc[0].to_dict()} for h in HS}
    for h, v in (u_over or {}).items():
        U[h]["F1"] = v
    k = np.arange(len(RX)); e1 = np.cos(2 * np.pi * 3 * k / len(RX)); e2 = np.sin(2 * np.pi * 7 * k / len(RX)); assert abs(e1.mean()) < 1e-12 and abs(e2.mean()) < 1e-12
    C = {"sign": {}, "size": {}, "rand": {}}
    for h in HS:
        G, _ = estimate(h, cur, lat); g = G - G.mean(); LU = F0 - U[h]["F1"]
        if h == 9.24:
            Sm, Zm, Rm = spec[h]
        else:
            ms, mz, mss = spec[h]; Sm = F0 - ms * LU; Zm = F0 - mz * LU; Rm = F0 - mss * (F0 - Zm)
        for kind, v in (("sign", Sm + 1e-3 * e1), ("size", Zm + 0.5 * g), ("rand", Rm + 0.5 * g + 1e-3 * e2)):
            C[kind][h] = pd.DataFrame({"h": h, "eta": ETA[h], "cell": kind, "r": list(RX), "F1": v})
    return U, C, cur


SPEC1 = {1.15: (1.10, 1.02, 1.15), 1.5: (1.12, 1.03, 1.15), 2.0: (1.25, 1.10, 1.15), 2.31: (1.35, 1.25, 1.15), 3.0: (1.40, 1.60, 1.15), 3.46: (1.42, 2.2, 1.15), 4.0: (1.45, 3.2, 1.15), 4.62: (1.48, 6.3, 1.15), 5.0: (1.50, 11.0, 1.15),
         9.24: (0.9965, 0.90, F0 - 1.15 * (F0 - 0.90))}


def part_dry():
    """Stand-in numbers; every label, sentence and verdict line must come out as worked out by hand (the hand values are in the comments)."""
    lat = Lattice(L); cu = uniform_curve(with_new=False); LUr = {h: F0 - float(cu[np.isclose(cu.h, h)].F1.iloc[0]) for h in HS if h != 9.24}
    q = lambda X, h, c: X["positions"][np.isclose(X["positions"].h, h) & (X["positions"].cell == c)].iloc[0]; snt = lambda X, key: X["sentences"][X["sentences"].reading.str.startswith(key)].sentence.iloc[0]
    m = lambda X, h, name: X["multiples"][np.isclose(X["multiples"].h, h) & (X["multiples"].multiple == name)].iloc[0]
    # ---- set 1: all ten expectations hold
    X = evaluate(*_standin(lat, SPEC1), lat, OUT / "dry", "stand-in numbers, set 1 (not results)")
    assert X["verdicts"].holds.tolist() == [True] * 10, X["verdicts"].to_string()
    for h, (ms, mz, mss) in ((h, SPEC1[h]) for h in HS if h != 9.24):                              # q_sign = 1 - (m_sign - 1)/(m_both - 1), q_size = 1 - (m_size - 1)/(m_both - 1), m_both = m_ss m_size
        mb = mss * mz; assert abs(q(X, h, "sign")["q"] - (1 - (ms - 1) / (mb - 1))) < 1e-9 and abs(q(X, h, "size")["q"] - (1 - (mz - 1) / (mb - 1))) < 1e-9, h
        assert abs(m(X, h, "m_sign")["value"] - ms) < 1e-9 and abs(m(X, h, "m_size")["value"] - mz) < 1e-9 and abs(m(X, h, "m_ss")["value"] - mss) < 1e-9 and abs(m(X, h, "m_both")["value"] - mb) < 1e-9, h
        assert abs(q(X, h, "sign")["gap"] - (mb - 1) * LUr[h]) < 1e-9 and bool(m(X, h, "m_sign")["readable"])
    assert abs(q(X, 2.31, "sign")["q"] - 0.2) < 1e-9 and abs(q(X, 3.0, "sign")["q"] - (1 - 0.40 / 0.84)) < 1e-9 and abs(q(X, 9.24, "sign")["q"] - (0.9965 - SPEC1[9.24][2]) / (0.997 - SPEC1[9.24][2])) < 1e-9
    assert [q(X, h, "sign")["label"] for h in HS] == ["random side"] * 4 + ["uniform side"] * 6 and q(X, 3.0, "sign")["border"] and not q(X, 3.46, "sign")["border"]      # 3: 0.524, interval just above 0.5 -> border
    assert [q(X, h, "size")["label"] for h in HS] == ["uniform side"] * 3 + ["random side"] * 7 and not m(X, 9.24, "m_sign")["readable"]
    assert snt(X, "3.1 position, sign-only") == "sign-only field: 'random side' up to h = 2.31, 'uniform side' from h = 3"
    assert snt(X, "3.1 position, size-only") == "size-only field: 'uniform side' up to h = 2, 'random side' from h = 2.31"
    assert snt(X, "3.1 which costs more") == "which scattering costs more: 'sign costs more' up to h = 2.31, 'size costs more' from h = 3"
    assert snt(X, "3.2 multiple of the sign scattering").startswith("scattering the signs multiplied the loss of the first revival by 1.2-1.7 at all six field sizes from 2.31 to 5 (2.31: 1.35, 3: 1.40, 3.46: 1.42, 4: 1.45, 4.62: 1.48, 5: 1.50)")
    assert snt(X, "3.2 multiple of the sign scattering at random sizes").startswith("with the sizes already scattered, scattering the signs as well multiplied the loss by 1.08-1.25 at all six")
    assert snt(X, "3.3") == "does not bend: (m_sign(5) - 1) / (m_sign(4) - 1) = 1.11" and snt(X, "3.4 multiple").startswith("the multiple of the loss from scattering the sizes grew with every step")
    assert snt(X, "3.4 estimate").startswith("the 'independent sites' estimate put the loss too low and kept the order") and snt(X, "3.5").startswith("size-only above on-site disorder (2 SE) at all 10 field sizes")
    assert snt(X, "3.6").startswith("h = 1.15: sign-only field higher than on-site disorder") and "h = 1.5: sign-only field higher" in snt(X, "3.6") and "size-only field: uniform side" in snt(X, "3.6")
    # ---- set 2: all ten fail; a gap too small; labels not ordered; 'lower' at the weak end
    sp2 = dict(SPEC1); sp2.update({1.15: (1.05, 1.2, 1.0), 1.5: (1.6, 1.03, 1.15), 2.0: (1.05, 1.0, 1.15), 3.0: (1.9, 1.6, 1.15), 3.46: (1.42, 1.5, 1.15), 4.0: (1.45, 3.2, 1.30), 5.0: (1.22, 11.0, 1.15), 9.24: (0.9965, 0.95, 0.80)})
    X = evaluate(*_standin(lat, sp2), lat, OUT / "dry2", "stand-in numbers, set 2 (not results)")
    assert X["verdicts"].holds.tolist() == [False] * 10, X["verdicts"].to_string()
    assert q(X, 2.0, "sign")["label"] == "gap too small" and abs(q(X, 2.0, "sign")["gap"] - 0.15 * LUr[2.0]) < 1e-9 and q(X, 2.0, "sign")["gap"] < GAP_MIN                   # m_both = 1.15 at 2: gap 0.049
    assert [q(X, h, "sign")["label"] for h in HS] == ["uniform side", "random side", "gap too small", "random side", "random side", "random side"] + ["uniform side"] * 4       # 0.75, -2.25, -, 0.2, -0.07, 0.42, 0.86, 0.92, 0.98, 1.00
    assert abs(q(X, 3.46, "sign")["q"] - (1 - 0.42 / 0.725)) < 1e-9 and abs(q(X, 1.5, "sign")["q"] - (1 - 0.6 / 0.1845)) < 1e-9                                                  # m_both = 1.15 x 1.5 at 3.46
    assert [q(X, h, "size")["label"] for h in HS] == ["random side", "uniform side", "gap too small"] + ["random side"] * 6 + ["uniform side"]                                 # 0, 0.84, -, 0.43, 0.29, 0.31, 0.30, 0.15, 0.14, 0.76
    assert abs(q(X, 1.15, "size")["q"]) < 1e-9 and abs(q(X, 9.24, "size")["q"] - 0.15 / 0.197) < 1e-9 and abs(q(X, 4.0, "sign")["q"] - (1 - 0.45 / 3.16)) < 1e-9
    assert "not ordered" in snt(X, "3.1 position, sign-only") and "not ordered" in snt(X, "3.1 position, size-only") and "not ordered" in snt(X, "3.1 which costs more") and "1.15: size costs more, 1.5: sign costs more" in snt(X, "3.1 which costs more")
    assert snt(X, "3.2 multiple of the sign scattering").startswith("m_sign: not one multiple - outside 1.2-1.7 somewhere (2.31: 1.35, 3: 1.90,") and snt(X, "3.2 multiple of the sign scattering at random sizes").startswith("m_ss: not one multiple")
    assert snt(X, "3.3") == "bends: (m_sign(5) - 1) / (m_sign(4) - 1) = 0.49" and snt(X, "3.4 multiple").startswith("m_size does not grow at every step from 2 to 5 (2: 1.00, 2.31: 1.25, 3: 1.60, 3.46: 1.50")
    assert snt(X, "3.4 estimate").startswith("the estimate does not do both") and snt(X, "3.5").startswith("size-only above on-site disorder (2 SE) at 9 of 10 field sizes")
    assert snt(X, "3.6").startswith("h = 1.15: sign-only field higher than on-site disorder") and "h = 1.5: sign-only field lower than on-site disorder" in snt(X, "3.6") and "size-only field: random side" in snt(X, "3.6")
    v = X["verdicts"].set_index("id").observed; assert "(gap too small)" in v["CS1"] and v["CS9"] == "9 of 10" and v["CS6"] == "bends (ratio 0.49)"
    # ---- set 3: the uniform loss at 5 below the readable limit -> the multiple readings that need 5 cannot be made
    X = evaluate(*_standin(lat, SPEC1, {5.0: 0.99}), lat, OUT / "dry", "", with_csv=False)
    assert X["verdicts"].holds.tolist() == [True, True, True, False, False, False, False, False, True, False], X["verdicts"].to_string()             # CS8 fails too: the stand-in size value at 5 lies above the estimate
    assert not m(X, 5.0, "m_sign")["readable"] and snt(X, "3.3").startswith("not readable") and snt(X, "3.2 multiple of the sign scattering").startswith("m_sign: not readable")
    # ---- set 4: an undecided position (3: q = 0.5) and an unresolved weak-field difference (1.15: sign = rand); the ratio of 3.3 between the two limits
    sp4 = dict(SPEC1); sp4.update({1.15: (1.02 * 1.15, 1.02, 1.15), 3.0: (1.42, 1.60, 1.15), 5.0: (1.28, 11.0, 1.15)})
    X = evaluate(*_standin(lat, sp4), lat, OUT / "dry", "", with_csv=False)
    assert X["verdicts"].holds.tolist() == [True, True, True, True, True, False, True, True, True, True], X["verdicts"].to_string()
    assert q(X, 3.0, "sign")["label"] == "undecided" and abs(q(X, 3.0, "sign")["q"] - 0.5) < 1e-9 and abs(q(X, 1.15, "sign")["q"]) < 1e-9 and snt(X, "3.3") == "undecided: (m_sign(5) - 1) / (m_sign(4) - 1) = 0.62"
    assert snt(X, "3.1 position, sign-only") == "sign-only field: 'random side' up to h = 2.31, 'uniform side' from h = 3.46" and snt(X, "3.6").startswith("h = 1.15: sign-only field not resolved than on-site disorder")
    print("dry runs: labels, sentences and verdict lines take the values worked out by hand (set 1: all ten hold; set 2: all ten fail; set 3: loss below the readable limit; set 4: undecided cases)")


def part_test():
    lat = Lattice(L); miss = [p for p in new_files("Phi+") if not p.exists()]; assert not miss, f"{len(miss)} runs with the Bell pair missing, e.g. {miss[0]}"
    U = {h: uniform(h, lat) for h in HS}; C = {k: {h: cell(k, h, lat) for h in HS} for k in ("sign", "size", "rand")}; cur = uniform_curve(with_new=True); assert len(cur) == 19
    # checks built into the design: landscape 20 (sign = uniform, size = rand) at every new field size; on-site disorder eta = 6, r 0..9 against the earlier runs
    rows = []; keys = [k for k, _ in bt.QX] + ["F155", "C155"]
    for h in HS:
        s20 = C["sign"][h][C["sign"][h].r == R20].iloc[0]; z20 = C["size"][h][C["size"][h].r == R20].iloc[0]; r20 = C["rand"][h][C["rand"][h].r == R20].iloc[0]
        rows.append({"check": "landscape 20: sign-only run minus uniform-field run (largest of nine quantities)", "h": h, "value": float(max(abs(s20[k] - U[h][k]) for k in keys))})
        rows.append({"check": "landscape 20: size-only run minus on-site-disorder run (largest of nine quantities)", "h": h, "value": float(max(abs(z20[k] - r20[k]) for k in keys))})
    old6 = pd.DataFrame([{"r": r, **bt.xvals(np.load(ROOT / f"data/exact_hzscan/L4_hx0.5_J1_Phi+/eta6_r{r:04d}.npz"))} for r in range(10)]); new6 = C["rand"][3.46][C["rand"][3.46].r < 10].sort_values("r")
    rows.append({"check": "on-site disorder eta = 6, r 0..9: new runs minus the earlier runs (largest of nine quantities)", "h": 3.46, "value": float(np.abs(new6[keys].values - old6[keys].values).max())})
    CK = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); CK.to_csv(OUT / "checks.csv", index=False)
    print(f"checks: landscape 20 and the repeated eta = 6 runs: largest difference {CK.value.max():.1e}"); assert CK.value.max() < 1e-9, CK.sort_values("value").tail(3).to_string()
    evaluate(U, C, cur, lat, OUT, "Four cells against the field size, exact runs with the Bell pair: results (scripts/cellscan_test.py --part test)")


def part_control():
    """No verdict: |r_a||r_b| of the Bell-less run at t = 1.55 against the concurrence of the pair in the run with the Bell pair (same field)."""
    lat = Lattice(L); miss = [p for p in new_files("none") if not p.exists()]; assert not miss, f"{len(miss)} controls missing, e.g. {miss[0]}"
    sp = lambda a, b: float(stats.spearmanr(a, b).statistic) if np.ptp(a) > 0 and np.ptp(b) > 0 else float("nan"); rows, per = [], []
    for h in HS:
        zc = np.load(path("uni", h, 0, "none")); check_file(zc, "uni", h, 0, "none", lat); u = uniform(h, lat)
        rows.append({"h": h, "cell": "uni", "n": 1, "P155": bt.bloch_product(zc), "C155": u["C155"], "C1": u["C1"], "spearman_P_C": np.nan})
        for kind in ("sign", "size", "rand"):
            P = []
            for r in RX:
                zc = np.load(path(kind, h, r, "none")); check_file(zc, kind, h, r, "none", lat); P.append(bt.bloch_product(zc))
            g = cell(kind, h, lat); P = np.array(P); d = pdiff(P, g.C155.values)
            rows.append({"h": h, "cell": kind, "n": len(P), "P155": float(P.mean()), "P155_se": se(P), "C155": float(g.C155.mean()), "C155_se": se(g.C155), "C1": float(g.C1.mean()), "P_minus_C": d["mean"], "P_minus_C_se": d["se"], "spearman_P_C": sp(P, g.C155.values)})
            per.append(g[["h", "cell", "r", "C155", "C1", "F1"]].assign(P155=P))
    T = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); T.to_csv(OUT / "control_cells.csv", index=False); pd.concat(per, ignore_index=True).to_csv(OUT / "control_perrun.csv", index=False)
    pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=("selfcheck", "dry", "test", "control")); a_ = ap.parse_args()
    {"selfcheck": part_selfcheck, "dry": part_dry, "test": part_test, "control": part_control}[a_.part]()

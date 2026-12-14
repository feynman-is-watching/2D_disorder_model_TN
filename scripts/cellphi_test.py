#!/usr/bin/env python
"""Re-reading of the four cells (uniform / sign-only / size-only / both scattered) in the manuscript's quantity f_phi.

Plan: report/D_cellphi_plan.md.  No new time evolution: the stored exact 4x4 runs of the earlier calculations
(report/D_binary.md, D_absfield.md, D_cellscan.md) are read again.  The pair state is the partial trace of the stored
three-site matrix over [a, b, site above a]; f_phi = (rho_00,00 + rho_11,11)/2 + |rho_00,11| (per landscape: fixed landscape).

The reading rules and thresholds of the earlier calculation are used verbatim: its frozen function cellscan_test.evaluate
is called with F1 := first-revival value of f_phi (largest value at the output times with |t - pi/2| <= 0.1).
New in this script: the labels of plan 4.1 (same picture), 4.2 (dependence on the handling of the time), 4.5 (verdict K),
the tables of 4.6 (no verdict) and the expectations FP1-FP7.

    python scripts/cellphi_test.py --part selfcheck   # before the freeze: opens only cells seen before in f_phi, and mock values
    python scripts/cellphi_test.py --part test        # after the freeze: opens all cells
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import binary_test as bt  # noqa: E402  (frozen)
import cellscan_test as cs  # noqa: E402  (frozen: evaluate, path, check_file, bracket, HS, ETA, F0)
import noiseavg_test as na  # noqa: E402  (frozen: summary of the order of the average)
from tnent import Lattice  # noqa: E402

OUT = ROOT / "data/exact_cellphi/analysis"
FREEZE = ROOT / "data/exact_cellphi/logs/freeze.txt"
HS, ETA, RX, F0 = cs.HS, cs.ETA, cs.RX, cs.F0
CELLS = ("sign", "size", "rand")
T155 = 1.55
OLD = {"sign": (2.31, 3.0), "size": (2.0, 2.31), "cost": (2.31, 3.0)}      # crossing intervals of the earlier quantity (plan 4.1)
K_MEAN_BAND, K_SHARE_BAND = 0.02, (0.85, 0.95)                             # border of the verdict K (plan 4.5)
SEEN_RAND, SEEN_UNI = (1.15, 2.31, 4.62, 9.24), (1.15, 2.31, 3.46, 4.62)   # cells seen before in f_phi (plan 3)
NAME = {"uni": "uniform", "sign": "sign-only", "size": "size-only", "rand": "both scattered"}


# ---------------------------------------------------------------- the quantity
def pair_from_tri(tri):
    """(nt, 8, 8) over [a, b, site above a] -> (nt, 4, 4) over [a, b]."""
    r = np.asarray(tri).reshape(-1, 2, 2, 2, 2, 2, 2)
    return np.einsum("tabcdec->tabde", r).reshape(-1, 4, 4)


def fphi(rho):
    return ((rho[..., 0, 0] + rho[..., 3, 3]).real / 2 + np.abs(rho[..., 0, 3])).astype(float)


def peak(t, f, n=1):
    return float(f[np.abs(t - n * np.pi / 2) <= 0.1 + 1e-9].max())


def phivals(z):
    """The f_phi quantities of one run, in the layout cellscan_test.evaluate expects (F1 and the no-verdict quantities F2, F3, F155)."""
    t = np.asarray(z["times"], float); rho = pair_from_tri(z["rho_tri"]); f = fphi(rho); k = int(np.argmin(np.abs(t - T155))); assert abs(t[k] - T155) < 1e-9
    fe = np.asarray(z["fef_ab"], float); pop, c = na.parts(rho[k]); ev = np.linalg.eigvalsh(rho)
    return {"F1": peak(t, f, 1), "F2": peak(t, f, 2), "F3": peak(t, f, 3), "F155": float(f[k]), "fef_F1": peak(t, fe, 1), "fef_F155": float(fe[k]),
            "pop155": float(pop), "c155_re": float(c.real), "c155_im": float(c.imag),
            "trace_dev": float(np.abs(np.einsum("tii->t", rho) - 1).max()), "min_eig": float(ev.min()), "fef_minus_phi_min": float((fe - f).min())}


def cell(kind, h, lat, bell="Phi+", rs=RX):
    rows = []
    for r in rs:
        z = np.load(cs.path(kind, h, r, bell)); cs.check_file(z, kind, h, r, bell, lat); rows.append({"h": h, "eta": ETA[h], "cell": kind, "r": r, **phivals(z)})
    return pd.DataFrame(rows)


def uniform(h, lat, bell="Phi+"):
    z = np.load(cs.path("uni", h, 0, bell)); cs.check_file(z, "uni", h, 0, bell, lat)
    return phivals(z)


def uniform_curve():
    rows = []
    for h in sorted(cs.UNI_SRC):
        z = np.load(ROOT / cs.UNI_SRC[h]); assert np.allclose(np.asarray(z["eta_field"], float), h, rtol=0, atol=1e-12), h
        rows.append({"h": h, **phivals(z)})
    return pd.DataFrame(rows).sort_values("h").reset_index(drop=True)


def with_f1(U, C, cur, key):
    """Copies with F1 replaced by another per-run quantity (for the reading at t = 1.55)."""
    U2 = {h: {**U[h], "F1": U[h][key]} for h in U}
    C2 = {k: {h: C[k][h].assign(F1=C[k][h][key]) for h in C[k]} for k in C}
    return U2, C2, cur.assign(F1=cur[key])


def quiet_evaluate(U, C, cur, lat, out=None, title=""):
    """cellscan_test.evaluate on copies (it adds a column to C); prints nothing unless a folder is given."""
    U, C, cur = copy.deepcopy(U), copy.deepcopy(C), cur.copy()
    if out is None:
        with contextlib.redirect_stdout(io.StringIO()):
            return cs.evaluate(U, C, cur, lat, Path(tempfile.gettempdir()), title, with_csv=False)
    with contextlib.redirect_stdout(io.StringIO()):
        return cs.evaluate(U, C, cur, lat, out, title, with_csv=True)


# ---------------------------------------------------------------- the new labels
def overlap(a, b, c, d):
    """Open intervals (a, b) and (c, d) overlap."""
    return bool(a < d and c < b)


def picture(S):
    """Plan 4.1 from the first three sentences of cellscan_test.evaluate."""
    rows = []
    for key, i, low, high in (("sign", 0, "random side", "uniform side"), ("size", 1, "uniform side", "random side"), ("cost", 2, "sign costs more", "size costs more")):
        r = S.iloc[i]; ordered = r["ordered"] is True or (isinstance(r["ordered"], (bool, np.bool_)) and bool(r["ordered"]))
        both = bool(r["n_low"] >= 1 and r["n_high"] >= 1)
        place = bool(ordered and both and overlap(r["last_low"], r["first_high"], *OLD[key]))
        rows.append({"statement": key, "low_label": low, "high_label": high, "ordered": bool(ordered and both), "last_low": r["last_low"], "first_high": r["first_high"], "n_low": int(r["n_low"]), "n_high": int(r["n_high"]),
                     "old_last_low": OLD[key][0], "old_first_high": OLD[key][1], "same_place": place, "sentence": r["sentence"]})
    P = pd.DataFrame(rows)
    label = "같은 그림" if P.ordered.all() else "그림이 다르다"
    places = "자리도 같다" if (P.ordered.all() and P.same_place.all()) else ("자리가 다른 문장이 있다" if P.ordered.all() else "")
    return P, label, places


def timing(P1, P155):
    """Plan 4.2: the two position statements from the window maximum and from the value at t = 1.55."""
    rows = []
    for key in ("sign", "size"):
        a, b = P1[P1.statement == key].iloc[0], P155[P155.statement == key].iloc[0]
        ok = bool(a.ordered and b.ordered and overlap(a.last_low, a.first_high, b.last_low, b.first_high))
        rows.append({"statement": key, "window_ordered": bool(a.ordered), "window_last_low": a.last_low, "window_first_high": a.first_high, "t155_ordered": bool(b.ordered), "t155_last_low": b.last_low, "t155_first_high": b.first_high, "overlap": ok})
    T = pd.DataFrame(rows)
    return T, ("시각의 처리에 기대지 않는다" if T.overlap.all() else "시각의 처리에 기댄다")


def verdict_K(mean, share, ctrl_mean):
    return bool(mean > 0.5 and share >= 0.9 and ctrl_mean < 0.5)


def k_table(kb, kc):
    """Plan 4.5.  kb, kc: (cell, h) -> array of f_phi at t = 1.55 with the pair / of the control (one value for the uniform field)."""
    rows = []
    for c in ("uni",) + CELLS:
        for h in HS:
            b, k = np.atleast_1d(kb[(c, h)]).astype(float), np.atleast_1d(kc[(c, h)]).astype(float)
            m, sh, cm = float(b.mean()), float((b > 0.5).mean()), float(k.mean())
            border = bool(abs(m - 0.5) <= K_MEAN_BAND or (len(b) > 1 and K_SHARE_BAND[0] <= sh <= K_SHARE_BAND[1]))
            rows.append({"cell": c, "h": h, "n": len(b), "mean": m, "se": float(b.std(ddof=1) / np.sqrt(len(b))) if len(b) > 1 else np.nan, "share_above_half": sh, "min": float(b.min()),
                         "control_mean": cm, "control_max": float(k.max()), "n_control_above_half": int((k > 0.5).sum()), "K": verdict_K(m, sh, cm), "border": border})
    K = pd.DataFrame(rows); hk = []
    for c in ("uni",) + CELLS:
        q = K[K.cell == c].sort_values("h"); val = np.nan
        for h in q.h:
            if q[q.h >= h - 1e-9].K.all():
                val = float(h); break
        hk.append({"cell": c, "h_K": val, "n_K": int(q.K.sum()), "K_sizes": ", ".join(f"{h:g}" for h in q[q.K].h), "border_sizes": ", ".join(f"{h:g}" for h in q[q.border].h)})
    return K, pd.DataFrame(hk)


def noise_factor(c, h, t=T155):
    """|E e^{i phi}| of the pair phase 2 t (h_a + h_b) without the drive, for the field distribution of the cell (closed form)."""
    e = ETA[h]
    if c == "uni":
        return 1.0
    if c == "sign":
        return float(abs(0.5 + 0.5 * np.cos(4 * h * t)))
    if c == "size":
        return float((np.sin(e * t) / (e * t)) ** 2)
    return float((np.sin(2 * e * t) / (2 * e * t)) ** 2)


def noise_table(C, U):
    """Plan 4.6 (no verdict): the reading with the field drawn anew in every run, at t = 1.55."""
    rows = []
    for c in CELLS:
        for h in HS:
            x = C[c][h]; s = na.summary(x.pop155.values, x.c155_re.values + 1j * x.c155_im.values)
            hi = float(s["pop"] + na.Z * x.pop155.std(ddof=1) / np.sqrt(len(x)) + np.sqrt(max(s["u"], 0.0) + na.Z * s["se_u"]))
            rows.append({"cell": c, "h": h, "A_fixed": s["A"], "B_drawn_anew": s["B_u"], "B_lo": s["B_lo"], "B_hi_floor": hi, "A_fix_no_phase": s["A_fix"], "G_bound": s["G"], "kappa": s["kappa"],
                         "coherence_without_drive": 0.5 * abs(np.cos(2 * T155)) ** 6 * noise_factor(c, h), "phase_factor_without_drive": noise_factor(c, h), "B_lo_above_half": bool(s["B_lo"] > 0.5), "B_hi_floor_below_half": bool(hi < 0.5)})
    for h in HS:
        rows.append({"cell": "uni", "h": h, "A_fixed": U[h]["F155"], "B_drawn_anew": U[h]["F155"], "phase_factor_without_drive": 1.0, "coherence_without_drive": 0.5 * abs(np.cos(2 * T155)) ** 6})
    return pd.DataFrame(rows)


def two_quantities(C, U):
    sp = lambda a, b: float(pd.Series(a).corr(pd.Series(b), method="spearman"))
    rows = []
    for c in CELLS:
        for h in HS:
            x = C[c][h]; d = x.fef_F1 - x.F1
            rows.append({"cell": c, "h": h, "fef_F1": float(x.fef_F1.mean()), "phi_F1": float(x.F1.mean()), "diff_mean": float(d.mean()), "diff_max": float(d.max()), "spearman": sp(x.fef_F1.values, x.F1.values),
                         "n_fef_above_half_phi_below": int(((x.fef_F155 > 0.5) & (x.F155 <= 0.5)).sum())})
    for h in HS:
        rows.append({"cell": "uni", "h": h, "fef_F1": U[h]["fef_F1"], "phi_F1": U[h]["F1"], "diff_mean": U[h]["fef_F1"] - U[h]["F1"], "diff_max": U[h]["fef_F1"] - U[h]["F1"]})
    return pd.DataFrame(rows)


def readings(U, C, cur, lat, kb, kc, out=None, title=""):
    """All readings of the plan from per-run values.  Returns a dict of tables and labels."""
    E1 = quiet_evaluate(U, C, cur, lat, out, title)
    P1, lab, places = picture(E1["sentences"])
    E2 = quiet_evaluate(*with_f1(U, C, cur, "F155"), lat)
    P155, _, _ = picture(E2["sentences"]); T, tlab = timing(P1, P155)
    S = E1["sentences"]; M = E1["multiples"]; PD = E1["paired"]
    mult = pd.DataFrame([{"reading": "m_sign within 1.2-1.7 at the six sizes 2.31-5", "holds": bool(S.iloc[3]["ordered"]), "sentence": S.iloc[3]["sentence"]},
                         {"reading": "m_ss within 1.08-1.25 at the six sizes 2.31-5", "holds": bool(S.iloc[4]["ordered"]), "sentence": S.iloc[4]["sentence"]},
                         {"reading": "m_size grows at every step from 2 to 5", "holds": bool(S.iloc[6]["ordered"]), "sentence": S.iloc[6]["sentence"]}])
    sr = PD[PD.contrast.str.startswith("size minus random")]; n_pos = int((sr.two_se == 1).sum())
    cost = {float(r.h): int(r.two_se) for r in PD[PD.contrast.str.startswith("size minus sign")].itertuples()}
    K, HK = k_table(kb, kc)
    return {"E1": E1, "E155": E2, "picture": P1, "picture_t155": P155, "label": lab, "places": places, "timing": T, "timing_label": tlab, "multiples_reading": mult,
            "n_size_above_random": n_pos, "cost": cost, "K": K, "hK": HK}


def expectations(R):
    P, M, HK = R["picture"], R["E1"]["multiples"], R["hK"].set_index("cell")["h_K"]
    sg = P[P.statement == "sign"].iloc[0]
    mv = lambda h: M[np.isclose(M.h, h) & (M.multiple == "m_sign")].iloc[0]
    five = (3.0, 3.46, 4.0, 4.62, 5.0)
    hk_ok = bool(HK["uni"] == 1.15 and HK["sign"] == 3.0 and HK["size"] in (3.46, 4.0, 4.62) and HK["rand"] == 4.62)
    hkf = lambda c: "없음" if not np.isfinite(HK[c]) else f"{HK[c]:g}"
    return pd.DataFrame([
        {"id": "FP1", "expectation": "4.1절의 라벨은 '같은 그림'", "observed": R["label"], "holds": R["label"] == "같은 그림"},
        {"id": "FP2", "expectation": "부호만 흩은 장의 넘어가는 구간이 (2.31, 3)과 겹친다", "observed": f"({sg.last_low:g}, {sg.first_high:g}), 한 방향: {bool(sg.ordered)}", "holds": bool(sg.same_place)},
        {"id": "FP3", "expectation": "3 이상의 모든 크기에서 '크기를 흩은 쪽이 더 깎는다'", "observed": ", ".join(f"{h:g}: {R['cost'][h]:+d}" for h in cs.FROM3), "holds": bool(all(R["cost"][h] == -1 for h in cs.FROM3))},
        {"id": "FP4", "expectation": "m_부호는 3, 3.46, 4, 4.62, 5의 다섯 값에서 1.2-1.7 안", "observed": ", ".join(f"{h:g}: {mv(h)['value']:.2f}" + ("" if mv(h)["readable"] else " (읽지 않음)") for h in (2.31,) + five),
         "holds": bool(all(bool(mv(h)["readable"]) and 1.2 <= mv(h)["value"] <= 1.7 for h in five))},
        {"id": "FP5", "expectation": "4.4절: 열 값 가운데 아홉 이상", "observed": f"{R['n_size_above_random']} / {len(HS)}", "holds": bool(R["n_size_above_random"] >= 9)},
        {"id": "FP6", "expectation": "h_K: 균일 1.15, 부호만 3, 크기만 3.46-4.62, 둘 다 4.62", "observed": f"균일 {hkf('uni')}, 부호만 {hkf('sign')}, 크기만 {hkf('size')}, 둘 다 {hkf('rand')}", "holds": hk_ok},
        {"id": "FP7", "expectation": "4.2절: '시각의 처리에 기대지 않는다'", "observed": R["timing_label"], "holds": R["timing_label"] == "시각의 처리에 기대지 않는다"}])


# ---------------------------------------------------------------- parts
def _old_values(lat):
    U = {h: cs.uniform(h, lat) for h in HS}; C = {k: {h: cs.cell(k, h, lat) for h in HS} for k in CELLS}
    return U, C, cs.uniform_curve(with_new=True)


def part_selfcheck():
    """Before the freeze.  Opens f_phi only in cells seen before; the logic of the new labels is run on the earlier quantity and on mock values."""
    lat = Lattice(cs.L); ok = []
    # (a) the frozen evaluation called from here with the earlier quantity reproduces the earlier tables
    U, C, cur = _old_values(lat)
    with tempfile.TemporaryDirectory() as tmp:
        quiet_evaluate(U, C, cur, lat, Path(tmp), "selfcheck"); dmax = 0.0
        for f in sorted(Path(tmp).glob("*.csv")):
            a, b = pd.read_csv(f), pd.read_csv(cs.OUT / f.name); assert a.shape == b.shape and list(a.columns) == list(b.columns), f.name
            num = a.select_dtypes("number").columns
            if len(num):
                d = np.abs(a[num].values - b[num].values); dmax = max(dmax, float(np.nanmax(d)) if np.isfinite(d).any() else 0.0)
    print(f"(a) earlier tables reproduced with the earlier quantity: largest difference {dmax:.1e}"); ok.append(dmax == 0.0)
    # (b) f_phi of the seen cells against the pulse runs (other run script)
    def pulse(eta, r):
        root = "exact_noiseavg" if r >= 10 else ("exact_pulse" if eta in (4, 8) else "exact_etapulse")
        return np.load(ROOT / f"data/{root}/L4_hx0.5_J1_Phi+/eta{eta:g}_r{r:04d}.npz")
    d = 0.0
    for h in SEEN_RAND:
        for r in RX:
            z = np.load(cs.path("rand", h, r)); p = pulse(ETA[h], r); t, tp = np.asarray(z["times"], float), np.asarray(p["times"], float)
            i = [int(np.argmin(np.abs(tp - x))) for x in t]; d = max(d, float(np.abs(fphi(pair_from_tri(z["rho_tri"])) - np.asarray(p["f_phi"], float)[i]).max()))
    for h in SEEN_UNI:
        z = np.load(cs.path("uni", h)); p = np.load(ROOT / f"data/exact_pulse/L4_hx0.5_J1_Phi+_hz{h:g}/eta0_r0000.npz"); t, tp = np.asarray(z["times"], float), np.asarray(p["times"], float)
        i = [int(np.argmin(np.abs(tp - x))) for x in t]; d = max(d, float(np.abs(fphi(pair_from_tri(z["rho_tri"])) - np.asarray(p["f_phi"], float)[i]).max()))
    print(f"(b) f_phi of the seen cells (404 runs) against the pulse runs: largest difference {d:.1e}"); ok.append(d < 1e-9)
    # (c) logic of the new labels: the earlier quantity as a stand-in must give 'same picture, same places'; with the sign-only and size-only cells swapped it must not
    rng = np.random.default_rng(7)
    for k in CELLS:
        for h in HS:
            C[k][h] = C[k][h].assign(F2=C[k][h].F2, F3=C[k][h].F3)
    kb = {(c, h): (C[c][h].F155.values if c != "uni" else U[h]["F155"]) for c in ("uni",) + CELLS for h in HS}
    kc = {(c, h): (rng.uniform(0.30, 0.46, 100) if c != "uni" else 0.4) for c in ("uni",) + CELLS for h in HS}
    R = readings(U, C, cur, lat, kb, kc)
    print("(c) stand-in (earlier quantity):", R["label"], "/", R["places"], "/", R["timing_label"], "/ h_K:", dict(R["hK"].set_index("cell")["h_K"]))
    ok.append(R["label"] == "같은 그림" and R["places"] == "자리도 같다" and R["timing_label"] == "시각의 처리에 기대지 않는다")
    Cs = {"sign": C["size"], "size": C["sign"], "rand": C["rand"]}
    Cs = {k: {h: Cs[k][h].assign(cell=k) for h in HS} for k in CELLS}
    R2 = readings(U, Cs, cur, lat, kb, kc)
    print("    stand-in with the two cells swapped:", R2["label"], "/", list(R2["picture"].ordered)); ok.append(R2["label"] == "그림이 다르다")
    # verdict K and h_K on made-up numbers
    kb2 = {(c, h): np.full(100, 0.4 + 0.05 * i) for c in ("uni",) + CELLS for i, h in enumerate(HS)}; kc2 = {(c, h): np.full(100, 0.45) for c in ("uni",) + CELLS for h in HS}
    kb2[("sign", HS[5])] = np.r_[np.full(89, 0.6), np.full(11, 0.4)]; kc2[("size", HS[9])] = np.full(100, 0.51)
    K2, HK2 = k_table(kb2, kc2); hk = HK2.set_index("cell")["h_K"]
    print("    made-up numbers: h_K =", dict(hk)); ok.append(hk["uni"] == HS[3] and hk["rand"] == HS[3] and hk["sign"] == HS[6] and not np.isfinite(hk["size"]))
    ok.append(overlap(2.0, 2.31, 2.31, 3.0) is False and overlap(2.0, 3.0, 2.31, 3.0) is True and abs(noise_factor("sign", 2.0, np.pi / 2) - 1) < 1e-12 and abs(noise_factor("rand", 2.31, np.pi / 2)) < 1e-9)
    E = expectations(R); print(E[["id", "observed", "holds"]].to_string(index=False))
    print("selfcheck:", "all passed" if all(ok) else f"FAILED {ok}"); assert all(ok)


def part_test():
    md5 = hashlib.md5(Path(__file__).read_bytes()).hexdigest()
    assert FREEZE.exists() and md5 in FREEZE.read_text(), "the plan and this script must be frozen first (data/exact_cellphi/logs/freeze.txt)"
    lat = Lattice(cs.L)
    U = {h: uniform(h, lat) for h in HS}; C = {k: {h: cell(k, h, lat) for h in HS} for k in CELLS}; cur = uniform_curve(); assert len(cur) == 19
    Uc = {h: uniform(h, lat, "none") for h in HS}; Cc = {k: {h: cell(k, h, lat, "none") for h in HS} for k in CELLS}
    # checks
    keys = ["F1", "F2", "F3", "F155"]; rows = []
    for h in HS:
        s20, z20, r20 = (C[k][h][C[k][h].r == cs.R20].iloc[0] for k in CELLS)
        rows.append({"check": "landscape 20: sign-only run minus uniform-field run (largest of four f_phi quantities)", "h": h, "value": float(max(abs(s20[k] - U[h][k]) for k in keys)), "limit": 1e-9})
        rows.append({"check": "landscape 20: size-only run minus both-scattered run (largest of four f_phi quantities)", "h": h, "value": float(max(abs(z20[k] - r20[k]) for k in keys)), "limit": 1e-9})
    allb = pd.concat([C[k][h] for k in CELLS for h in HS] + [pd.DataFrame([U[h]]) for h in HS], ignore_index=True)
    allc = pd.concat([Cc[k][h] for k in CELLS for h in HS] + [pd.DataFrame([Uc[h]]) for h in HS], ignore_index=True)
    for nm, x in (("runs with the pair", allb), ("controls", allc)):
        rows.append({"check": f"pair state from the three-site matrix, {nm}: largest |trace - 1|", "h": np.nan, "value": float(x.trace_dev.max()), "limit": 1e-9})
        rows.append({"check": f"pair state from the three-site matrix, {nm}: most negative eigenvalue (as a positive number)", "h": np.nan, "value": float(max(0.0, -x.min_eig.min())), "limit": 1e-9})
    rows.append({"check": "earlier quantity minus f_phi at all times, runs with the pair: most negative value (as a positive number)", "h": np.nan, "value": float(max(0.0, -allb.fef_minus_phi_min.min())), "limit": 1e-9})
    rows.append({"check": "number of runs read (pair + control) minus 6020", "h": np.nan, "value": float(abs(len(allb) + len(allc) - 6020)), "limit": 0.5})
    old = pd.read_csv(cs.OUT / "cells.csv").set_index("h")
    rows.append({"check": "earlier quantity read here against the earlier table (F1 of the three random cells)", "h": np.nan,
                 "value": float(max(abs(C[k][h].fef_F1.mean() - old.loc[h, {"sign": "F1_sign", "size": "F1_size", "rand": "F1_random"}[k]]) for k in CELLS for h in HS)), "limit": 1e-12})
    CK = pd.DataFrame(rows); CK["passed"] = CK.value <= CK.limit
    OUT.mkdir(parents=True, exist_ok=True); CK.to_csv(OUT / "checks.csv", index=False)
    print(f"checks: {int(CK.passed.sum())} of {len(CK)} passed; largest landscape-20 difference {CK[CK.check.str.startswith('landscape')].value.max():.1e}")
    # readings
    kb = {(c, h): (C[c][h].F155.values if c != "uni" else U[h]["F155"]) for c in ("uni",) + CELLS for h in HS}
    kc = {(c, h): (Cc[c][h].F155.values if c != "uni" else Uc[h]["F155"]) for c in ("uni",) + CELLS for h in HS}
    R = readings(U, C, cur, lat, kb, kc, OUT, "Four cells in the manuscript's quantity f_phi (scripts/cellphi_test.py --part test; rules of cellscan_test.evaluate)")
    (OUT / "verdicts.csv").rename(OUT / "earlier_expectations_in_f_phi.csv")
    R["picture"].to_csv(OUT / "picture.csv", index=False); R["picture_t155"].to_csv(OUT / "picture_t155.csv", index=False); R["timing"].to_csv(OUT / "timing.csv", index=False)
    R["multiples_reading"].to_csv(OUT / "multiples_reading.csv", index=False); R["K"].to_csv(OUT / "K_cells.csv", index=False); R["hK"].to_csv(OUT / "K_hK.csv", index=False)
    for nm in ("positions", "multiples", "paired", "sentences"):
        R["E155"][nm].to_csv(OUT / f"t155_{nm}.csv", index=False)
    noise_table(C, U).to_csv(OUT / "noise_reading.csv", index=False); two_quantities(C, U).to_csv(OUT / "two_quantities.csv", index=False)
    pd.concat([Cc[k][h] for k in CELLS for h in HS], ignore_index=True).to_csv(OUT / "perrun_control.csv", index=False)
    pd.DataFrame([{"h": h, **U[h], "control_F155": Uc[h]["F155"]} for h in HS]).to_csv(OUT / "uniform.csv", index=False)
    E = expectations(R); E.to_csv(OUT / "expectations.csv", index=False)
    hk = R["hK"].set_index("cell")["h_K"]; hkf = lambda c: "없음" if not np.isfinite(hk[c]) else f"{hk[c]:g}"
    labels = pd.DataFrame([
        {"reading": "4.1 그림", "label": R["label"], "detail": R["places"]},
        {"reading": "4.2 시각의 처리", "label": R["timing_label"], "detail": ""},
        {"reading": "4.3 m_부호 (2.31-5)", "label": "원고의 양으로도 같은 범위" if R["multiples_reading"].holds[0] else "같은 범위가 아니다", "detail": R["multiples_reading"].sentence[0]},
        {"reading": "4.3 m_부호|크기 (2.31-5)", "label": "원고의 양으로도 같은 범위" if R["multiples_reading"].holds[1] else "같은 범위가 아니다", "detail": R["multiples_reading"].sentence[1]},
        {"reading": "4.3 m_크기 (2-5)", "label": "장이 커질 때마다 커진다" if R["multiples_reading"].holds[2] else "커지지 않는 곳이 있다", "detail": R["multiples_reading"].sentence[2]},
        {"reading": "4.4 크기만 흩음 - 둘 다 흩음", "label": "모든 장의 크기에서 차이가 있었다" if R["n_size_above_random"] == len(HS) else f"{R['n_size_above_random']} / {len(HS)} 값에서", "detail": ""},
        {"reading": "4.5 판정 K", "label": f"균일 {hkf('uni')}부터, 부호만 흩음 {hkf('sign')}부터, 크기만 흩음 {hkf('size')}부터, 둘 다 흩음 {hkf('rand')}부터", "detail": ""}])
    labels.to_csv(OUT / "labels.csv", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 200)
    txt = ["# Four cells in f_phi: readings of the plan (scripts/cellphi_test.py --part test)", "", "```", CK.to_string(index=False), "```", "", "```", labels.to_string(index=False), "```", "",
           "4.1 picture (window maximum):", "```", R["picture"].drop(columns="sentence").to_string(index=False), "```", "", "4.2 the same at t = 1.55:", "```", R["timing"].to_string(index=False), "```", "",
           "4.5 verdict K:", "```", R["K"].round(4).to_string(index=False), "```", "```", R["hK"].to_string(index=False), "```", "", "expectations:", "```", E.to_string(index=False), "```", ""]
    with open(OUT / "summary.md", "a") as f:
        f.write("\n".join(txt))
    print("\n".join(txt)); print(json.dumps({"checks_passed": int(CK.passed.sum()), "checks": len(CK), "expectations_met": int(E.holds.sum())}))
    assert CK.passed.all(), CK[~CK.passed].to_string()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "test"]); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "test": part_test}[a.part]()

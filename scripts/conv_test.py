#!/usr/bin/env python
"""Convergence check of the pair-only read-outs: analysis fixed before the runs (report/D_conv_plan.md, section 5).

  python scripts/conv_test.py --part selfcheck      stored tables reproduced from the stored base runs; logic on hand-made arrays
  python scripts/conv_test.py --part test           the five readings, the checks and the expectations -> data/peps_conv/analysis

Settings: A = base (bond dimension 8, step 0.025, loops <= 8), B = loops <= 6, bond6 / bond12 = bond dimension 6 / 12 (loops <= 6),
step = step 0.0125 (loops <= 6), ctrl = bond dimension 12 with loops <= 8.  Internal differences of a run, per read-out and output time:
d_D = B against bond12, d_h = B against step, d_loop = A against B, each as max(trace distance / 0.02, |difference of f_phi| / 0.01).
Environment variables (CV_*) exist for the rehearsal only.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_peps_exact import trace_distance  # noqa: E402  (the function of the earlier analyses)

REH = os.environ.get("CV_REHEARSAL", "0") == "1"
PROOT = Path(os.environ.get("CV_PROOT", ROOT / "data/peps_conv"))
XROOT = Path(os.environ.get("CV_XROOT", ROOT / "data/none"))
JU = os.environ.get("CV_J", "1")
ETAS = [float(x) for x in os.environ.get("CV_ETAS", "1 4 16").split()]
RS = [int(x) for x in os.environ.get("CV_RS", "0 1 2 3 4 5 6 7 8 9").split()]
LBIG = int(os.environ.get("CV_LBIG", "10")); SMALL = (4, 5); LATS = (4, 5, LBIG)
TSMALL = float(os.environ.get("CV_TSMALL", "10"))
TBIG = {float(k): float(v) for k, v in (kv.split(":") for kv in os.environ.get("CV_TBIG", "1:4 4:6 16:10").split())}
CTRL_ETA = float(os.environ.get("CV_CTRL_ETA", "1"))
AN = PROOT / "analysis"
TOL_TD, TOL_F, STEP, EPS = 0.02, 0.01, 0.2, 1e-9
PROT = "NRE"; PN = {"N": "펄스 없음", "R": "역진화", "E": "Hahn echo"}
CFG = {"A": (8, 0.025, 8), "B": (8, 0.025, 6), "bond6": (6, 0.025, 6), "bond12": (12, 0.025, 6), "step": (8, 0.0125, 6), "ctrl": (12, 0.025, 8)}
NEWCFG = ("B", "bond6", "bond12", "step")
STORED_A = {(4, None): "peps_etapulse", (5, None): "peps_etapulse", (10, 1.0): "peps_etapulse", (10, 16.0): "peps_longwin"}     # base runs that exist already
OK_A, BAD_A = "늦지 않다", "늦는 실행이 있다"
KEEP, SHORT = "큰 격자에서도 유지된다", "큰 격자에서 짧다"
OVER, NEAR, DIFF, NOEVAL = "겹친다", "0.02 안에서 같다", "다르다", "평가하지 않는다"
UP, FLAT, MIXED, ATEND = "bond 차원과 함께 는다", "늘지 않는다", "가려지지 않는다", "창의 끝"
INDEP, DEP = "기대지 않는다", "기댄다"
PHI = np.zeros((4, 4)); PHI[0, 0] = PHI[0, 3] = PHI[3, 0] = PHI[3, 3] = 0.5


# ----------------------------------------------------------------------------- loading
def tend(L, eta) -> float:
    return TBIG[eta] if L == LBIG else TSMALL


def run_dir(cfg, L, eta) -> Path:
    if cfg == "A" and not REH:
        src = STORED_A.get((L, None)) or STORED_A.get((L, eta))
        if src:
            return ROOT / "data" / src / f"L{L}_hx0.5_J1_Phi+_D8"
    return PROOT / cfg / f"L{L}_hx0.5_J{JU}_Phi+_D{CFG[cfg][0]}"


def load(cfg, L, eta, r) -> dict:
    p = run_dir(cfg, L, eta) / f"eta{eta:g}_r{r:04d}.npz"
    z = np.load(p, allow_pickle=True)
    out = {"t": np.asarray(z["times"], float), "rho": {P: np.asarray(z[f"rho_loop_{P}"]) for P in PROT}, "conv": {P: np.asarray(z[f"bp_conv_{P}"], bool) for P in PROT},
           "u": np.asarray(z["u_field"]), "t0": np.asarray(z["rho_bp_t0"]), "meta": json.loads(p.with_suffix(".json").read_text()), "path": p}
    if "rho_dense_N" in z.files:
        out["dense"] = {P: np.asarray(z[f"rho_dense_{P}"]) for P in PROT}
    return out


def exact(L, eta, r) -> dict:
    """P -> (times, pair states) of the exact calculation."""
    if REH:
        d = XROOT / f"L{L}_hx0.5_J{JU}_Phi+"
    elif L == 4:
        d = ROOT / ("data/exact_pulse" if eta == 4.0 else "data/exact_etapulse") / "L4_hx0.5_J1_Phi+"
    else:
        d = ROOT / "data/exact_etapulse/L5_hx0.5_J1_Phi+"
    z = np.load(d / f"eta{eta:g}_r{r:04d}.npz", allow_pickle=True)
    if "times_NR" in z.files:
        return {"N": (z["times_NR"], z["rho_N"]), "R": (z["times_NR"], z["rho_R"]), "E": (z["times_E"], z["rho_E"])}
    assert np.allclose(z["variants"][0], 0)
    return {"N": (z["times"], z["rho_N"]), "R": (z["times"], z["rho_R"][:, 0]), "E": (z["times_echo"], z["rho_E"])}


# ----------------------------------------------------------------------------- quantities
def fphi(rho) -> np.ndarray:
    rho = np.asarray(rho)
    return (rho[..., 0, 0].real + rho[..., 3, 3].real) / 2 + np.abs(rho[..., 0, 3])


def enorm(a, b) -> np.ndarray:
    """Normalised difference of two series of pair states; an undefined state counts as outside the tolerance (inf)."""
    td = np.array([trace_distance(a[k], b[k]) for k in range(len(a))]); df = np.abs(fphi(a) - fphi(b))
    e = np.maximum(td / TOL_TD, df / TOL_F); e[~np.isfinite(e)] = np.inf
    return e


def first_bad(e):
    k = np.flatnonzero(np.asarray(e) > 1.0)
    return int(k[0]) if k.size else None


def tlast(t, e):
    """(last output time before the first value above 1, True if none is above 1, index of the first value above 1 or None)"""
    i = first_bad(e)
    if i is None:
        return float(t[-1]), True, None
    return (float(t[i - 1]) if i > 0 else 0.0), False, i


def t90(v) -> float:
    return float(np.sort(np.asarray(v, float))[1])


def common(tp, tx):
    """indices of the output times of a PEPS run that have an exact value, and the matching indices of the exact times"""
    ip, ix = [], []
    for k, x in enumerate(tx):
        j = int(np.argmin(np.abs(tp - x)))
        if abs(tp[j] - x) < 1e-8:
            ip.append(j); ix.append(k)
    o = np.argsort(ip)
    return np.array(ip)[o], np.array(ix)[o]


def is_late(i_f, j_f, n) -> bool:
    """late: the exact error first leaves the tolerance at index i_f and the internal differences are still inside at the next output time"""
    return i_f is not None and i_f + 1 < n and (j_f is None or j_f > i_f + 1)


def is_early(i_f, j_f, n) -> bool:
    """the internal estimate ends more than two output steps before the trusted time"""
    return j_f is not None and (n if i_f is None else i_f) - j_f > 2


def intervals(t, bad) -> str:
    out, k, n = [], 0, len(t)
    while k < n:
        if bad[k]:
            j = k
            while j + 1 < n and bad[j + 1]:
                j += 1
            out.append(f"{t[k]:.4g}-{t[j]:.4g}"); k = j + 1
        else:
            k += 1
    return ";".join(out)


def label_M(M):
    lab = OVER if M <= 0.01 else (NEAR if M <= 0.02 else DIFF)
    edge = any(abs(M - x) <= 0.1 * x for x in (0.01, 0.02))
    return lab, edge


def label_bond(T6, T8, T12, wend):
    if T12 >= wend - EPS or T8 >= wend - EPS:
        return ATEND
    if T12 >= T8 + 0.4 - EPS and T6 <= T8 + EPS:
        return UP
    if abs(T12 - T8) <= 0.2 + EPS:
        return FLAT
    return MIXED


# ----------------------------------------------------------------------------- one run
def run_record(L, eta, r, keep=None):
    S = {c: load(c, L, eta, r) for c in ("A",) + NEWCFG}
    t = S["A"]["t"]
    for c in NEWCFG:
        assert S[c]["t"].shape == t.shape and np.abs(S[c]["t"] - t).max() < 1e-9, (c, L, eta, r)
    ex = exact(L, eta, r) if L in SMALL else None
    rows = []
    for P in PROT:
        a, b, d6, d12, st = (S[c]["rho"][P] for c in ("A", "B", "bond6", "bond12", "step"))
        dD, dh, dl, dS = enorm(b, d12), enorm(b, st), enorm(a, b), enorm(b, d6)
        dint = np.maximum.reduce([dD, dh, dl]); dsum = dD + dh + dl
        TD, Th, Tl = (tlast(t, x) for x in (dD, dh, dl)); Ti = tlast(t, dint)
        first = "+".join(n for n, T in (("bond", TD), ("step", Th), ("loop", Tl)) if abs(T[0] - Ti[0]) < EPS and not Ti[1])
        rec = dict(L=L, eta=eta, r=r, protocol=P, tmax=float(t[-1]), T_D=TD[0], T_h=Th[0], T_loop=Tl[0], T_int=Ti[0], int_to_end=Ti[1], first_knob=first or "none",
                   T_sum=tlast(t, dsum)[0], T_D6=tlast(t, dS)[0], n_inside=int((dint <= 1).sum()), n_times=len(t), outside=intervals(t, dint > 1),
                   dD_max=float(np.where(np.isfinite(dD), dD, np.nan).max()) if np.isfinite(dD).any() else np.inf, undefined=int(sum((~np.isfinite(S[c]["rho"][P]).all((1, 2))).sum() for c in ("A",) + NEWCFG)))
        if L != LBIG:                                                # the same times cut at the end time of the large lattice (reading B)
            m = t <= TBIG[eta] + EPS
            rec["T_int_cut"] = tlast(t[m], dint[m])[0]
        else:
            rec["T_int_cut"] = Ti[0]
        if ex is not None:
            ip, ix = common(t, ex[P][0]); tx = t[ip]; X = np.asarray(ex[P][1])[ix]; n = len(ip)
            e = enorm(a[ip], X); T = tlast(tx, e); j = first_bad(dint[ip]); j2 = first_bad(np.maximum(dD, dh)[ip])
            rec.update(n_exact=n, window=float(tx[-1]), T=T[0], T_to_end=T[1], T_int_same=tlast(tx, dint[ip])[0], late=is_late(T[2], j, n), early=is_early(T[2], j, n),
                       late_noloop=is_late(T[2], j2, n), Tx_D6=tlast(tx, enorm(d6[ip], X))[0], Tx_D8=tlast(tx, enorm(b[ip], X))[0], Tx_D12=tlast(tx, enorm(d12[ip], X))[0])
            if "dense" in S["A"]:
                dn = S["A"]["dense"][P]
                rec.update(T_evo=tlast(tx, enorm(dn[ip], X))[0], T_con=tlast(tx, enorm(a[ip], dn[ip]))[0])
        rows.append(rec)
        if keep is not None:
            keep[(L, eta, r, P)] = dict(t=t, dD=dD, dh=dh, dl=dl, d6=dS, f={c: fphi(S[c]["rho"][P]) for c in ("A",) + NEWCFG})
            if ex is not None:
                full = np.full(len(t), np.nan); full[ip] = e; keep[(L, eta, r, P)]["e"] = full
    return rows, S


# ----------------------------------------------------------------------------- parts
def selfcheck():
    # hand-made arrays
    t = np.round(np.arange(0.2, 2.01, 0.2), 10)
    e = np.array([0, 0, 0, 2, 0, 0, 0, 0, 0, 0.0])
    assert tlast(t, e) == (0.6, False, 3) and tlast(t, e * 0)[:2] == (2.0, True) and tlast(t, np.r_[2, e[1:]])[0] == 0.0
    assert is_late(3, None, 10) and is_late(3, 5, 10) and not is_late(3, 4, 10) and not is_late(3, 2, 10) and not is_late(None, None, 10) and not is_late(9, None, 10)
    assert is_early(6, 3, 10) and not is_early(5, 3, 10) and is_early(None, 7, 10) and not is_early(None, 8, 10) and not is_early(3, None, 10)
    assert intervals(t, e > 1) == "0.8-0.8" and intervals(t, np.r_[True, True, np.zeros(7, bool), True]) == "0.2-0.4;2-2"
    assert label_M(0.0095) == (OVER, True) and label_M(0.005) == (OVER, False) and label_M(0.0105) == (NEAR, True) and label_M(0.03) == (DIFF, False)
    assert label_bond(2.0, 3.0, 3.4, 10) == UP and label_bond(3.2, 3.0, 3.6, 10) == MIXED and label_bond(3.0, 3.0, 3.2, 10) == FLAT and label_bond(3, 3, 10, 10) == ATEND and label_bond(3, 3.0, 3.3, 10) == MIXED
    assert t90([5, 1, 3, 2, 9, 9, 9, 9, 9, 9]) == 2.0
    a = np.array([np.diag([0.5, 0, 0, 0.5]).astype(complex)] * 2); b = a.copy(); b[1] = np.nan
    assert enorm(a, a).max() == 0 and np.isinf(enorm(a, b)[1]) and abs(enorm(a, a + np.diag([0.01, -0.01, 0, 0]))[0] - 0.5) < 1e-12
    c = a.copy(); c[:, 0, 3] = c[:, 3, 0] = 0.25
    assert abs(fphi(c)[0] - 0.75) < 1e-15 and abs(fphi(PHI) - 1) < 1e-15
    ip, ix = common(np.array([0.2, 0.4, 0.6, 0.8]), np.array([0.4, 0.8, 1.0])); assert ip.tolist() == [1, 3] and ix.tolist() == [0, 1]
    print("logic on hand-made arrays: ok")
    if REH:
        print("rehearsal: no stored tables to reproduce"); return
    # stored trusted times of the base runs (strength sweep) reproduced by this script's own loading and definitions
    p4 = pd.read_csv(ROOT / "data/peps_etapulse/analysis/perrun4.csv"); p5 = pd.read_csv(ROOT / "data/peps_etapulse/analysis/perrun5.csv")
    worst = 0.0; n = 0
    for eta in ETAS:
        for r in RS:
            for L, tab, pre in ((4, p4, "T_"), (5, p5, "T5_")):
                A = load("A", L, eta, r); ex = exact(L, eta, r); row = tab[(tab.eta == eta) & (tab.r == r) & (tab.bell == "Phi+")]; assert len(row) == 1
                for P in PROT:
                    ip, ix = common(A["t"], ex[P][0]); X = np.asarray(ex[P][1])[ix]
                    T = tlast(A["t"][ip], enorm(A["rho"][P][ip], X))[0]; worst = max(worst, abs(T - float(row[pre + P].iloc[0]))); n += 1
                    if L == 4:
                        dn = A["dense"][P]
                        worst = max(worst, abs(tlast(A["t"][ip], enorm(dn[ip], X))[0] - float(row["T_evo_" + P].iloc[0])), abs(tlast(A["t"][ip], enorm(A["rho"][P][ip], dn[ip]))[0] - float(row["T_con_" + P].iloc[0])))
    print(f"stored trusted times reproduced: {n} run-read-outs (and the split into evolution and read-out on 4x4), largest difference {worst:.1e}")
    assert worst < 1e-9
    print("selfcheck passed")


def test():
    AN.mkdir(parents=True, exist_ok=True)
    keep, rows, chk_u, chk_t0, meta_bad, bp = {}, [], 0.0, 0.0, [], {c: [0, 0] for c in CFG}
    for L in LATS:
        for eta in ETAS:
            for r in RS:
                rr, S = run_record(L, eta, r, keep); rows += rr
                for c, s in S.items():
                    m = s["meta"]; D, dt, g = CFG[c]
                    if not (m["D"] == D and abs(m["dt"] - dt) < 1e-12 and m["gloops"] == g and abs(m["tmax"] - tend(L, eta)) < 1e-9 and m["bell"] == "Phi+" and abs(m["eta"] - eta) < 1e-12 and m["r"] == r):
                        meta_bad.append(str(s["path"]))
                    if c != "A":
                        chk_u = max(chk_u, float(np.abs(s["u"] - S["A"]["u"]).max()))
                    chk_t0 = max(chk_t0, float(np.abs(s["t0"] - PHI).max()))
                    for P in PROT:
                        bp[c][0] += int((~s["conv"][P]).sum()); bp[c][1] += len(s["t"])
    R = pd.DataFrame(rows); R.to_csv(AN / "perrun.csv", index=False)

    # ---- control block and reading E
    ctrl_rows = []
    for r in RS:
        A, C = load("A", LBIG, CTRL_ETA, r), load("ctrl", LBIG, CTRL_ETA, r); m = C["meta"]; D, dt, g = CFG["ctrl"]
        if not (m["D"] == D and abs(m["dt"] - dt) < 1e-12 and m["gloops"] == g and abs(m["tmax"] - tend(LBIG, CTRL_ETA)) < 1e-9):
            meta_bad.append(str(C["path"]))
        chk_u = max(chk_u, float(np.abs(C["u"] - A["u"]).max())); chk_t0 = max(chk_t0, float(np.abs(C["t0"] - PHI).max()))
        for P in PROT:
            bp["ctrl"][0] += int((~C["conv"][P]).sum()); bp["ctrl"][1] += len(C["t"])
            d8 = enorm(A["rho"][P], C["rho"][P]); k = keep[(LBIG, CTRL_ETA, r, P)]; n = len(k["t"])
            i8, i6 = first_bad(d8), first_bad(k["dD"]); i8n, i6n = (n if i8 is None else i8), (n if i6 is None else i6)
            ctrl_rows.append(dict(r=r, protocol=P, T_D_loop8=tlast(k["t"], d8)[0], T_D_loop6=tlast(k["t"], k["dD"])[0], steps_apart=abs(i8n - i6n), same=abs(i8n - i6n) <= 1,
                                  d8_max=float(d8[np.isfinite(d8)].max()), d6_max=float(k["dD"][np.isfinite(k["dD"])].max())))
    E = pd.DataFrame(ctrl_rows); need = math.ceil(0.9 * len(E) - 1e-9); labE = INDEP if int(E.same.sum()) >= need else DEP
    E.to_csv(AN / "readE.csv", index=False)

    # ---- checks
    chk = [("1 same disorder as the base run (largest difference of u)", chk_u, 0.0, chk_u == 0.0),
           ("2 pair state at t = 0 (largest deviation from the Bell state)", chk_t0, 1e-12, chk_t0 <= 1e-12),
           ("5 records of the files as planned (files that differ)", len(meta_bad), 0, not meta_bad)]
    for c, (bad, tot) in bp.items():
        chk.append((f"4 BP not converged, setting {c} (fraction of {tot} read-outs)", bad / max(tot, 1), 0.01, bad / max(tot, 1) <= 0.01))
    if not REH and 4.0 in ETAS:
        worst = 0.0
        for r in RS:
            A = load("A", LBIG, 4.0, r); z = np.load(ROOT / f"data/peps_etapulse/L{LBIG}_hx0.5_J1_Phi+_D8/eta4_r{r:04d}.npz"); ip, ix = common(A["t"], z["times"])
            for P in PROT:
                worst = max(worst, float(np.abs(fphi(A["rho"][P][ip]) - fphi(z[f"rho_loop_{P}"][ix])).max()))
        chk.append(("3 new base run (end time 6) against the stored run (end time 4), f_phi at common times", worst, 0.002, worst <= 0.002))
    C = pd.DataFrame(chk, columns=["check", "value", "threshold", "passed"]); C.to_csv(AN / "checks.csv", index=False)

    # ---- reading A: calibration on the small lattices
    ra = []
    for L in SMALL:
        for eta in ETAS:
            for P in PROT:
                g = R[(R.L == L) & (R.eta == eta) & (R.protocol == P)]; nl = int(g.late.sum())
                ra.append(dict(L=L, eta=eta, protocol=P, n=len(g), n_late=nl, label=OK_A if nl <= max(1, len(g) // 10) else BAD_A, n_early=int(g.early.sum()), n_late_noloop=int(g.late_noloop.sum()),
                               T90=t90(g["T"]), T90_int=t90(g.T_int_same), n_T_to_end=int(g.T_to_end.sum()), first_bond=int(g.first_knob.str.contains("bond").sum()), first_step=int(g.first_knob.str.contains("step").sum()),
                               first_loop=int(g.first_knob.str.contains("loop").sum()), median_int_minus_T=float((g.T_int_same - g["T"]).median())))
    RA = pd.DataFrame(ra); RA.to_csv(AN / "readA.csv", index=False)

    # ---- reading B: the large lattice against 5x5
    rb = []
    for eta in ETAS:
        for P in PROT:
            gb = R[(R.L == LBIG) & (R.eta == eta) & (R.protocol == P)].sort_values("r"); g5 = R[(R.L == 5) & (R.eta == eta) & (R.protocol == P)].sort_values("r")
            Tb, T5 = t90(gb.T_int), t90(g5.T_int_cut); d = gb.T_int.values - g5.T_int_cut.values
            rb.append(dict(eta=eta, protocol=P, end_time=TBIG[eta], T90_int_big=Tb, T90_int_5=T5, label=KEEP if Tb >= T5 - STEP - EPS else SHORT, n_big_to_end=int(gb.int_to_end.sum()),
                           paired_mean=float(d.mean()), paired_min=float(d.min()), paired_max=float(d.max()), T90_exact_5=min(t90(g5["T"]), TBIG[eta]), T90_int_4=t90(R[(R.L == 4) & (R.eta == eta) & (R.protocol == P)].T_int_cut)))
    RB = pd.DataFrame(rb); RB.to_csv(AN / "readB.csv", index=False)

    # ---- reading C: means on the large lattice
    tc = None if REH else pd.read_csv(ROOT / "data/peps_etapulse/analysis/tcmp.csv")
    rc, curves = [], []
    for eta in ETAS:
        for P in PROT:
            t = keep[(LBIG, eta, RS[0], P)]["t"]
            tuse = float(t[-1]) if (REH or eta == 16.0) else float(tc[(tc.eta == eta) & (tc.protocol == P)].t_cmp.iloc[0])
            F = {c: np.array([keep[(LBIG, eta, r, P)]["f"][c] for r in RS]) for c in ("A",) + NEWCFG}
            for name, ca, cb in (("bond 8 against 12", "B", "bond12"), ("step 0.025 against 0.0125", "B", "step"), ("loops 8 against 6", "A", "B"), ("bond 8 against 6 (no verdict)", "B", "bond6")):
                dlt = F[ca] - F[cb]; m = t <= tuse + EPS; nanfrac = float(np.isnan(dlt[:, m]).mean())
                mean = np.nanmean(dlt, axis=0); k = int(np.nanargmax(np.where(m, np.abs(mean), np.nan))); M = float(abs(mean[k])); col = dlt[:, k]; col = col[np.isfinite(col)]
                lab, edge = label_M(M) if nanfrac <= 0.05 else (NOEVAL, False)
                rc.append(dict(eta=eta, protocol=P, comparison=name, t_use=tuse, n_times=int(m.sum()), M=M, t_at_M=float(t[k]), mean_at_M=float(mean[k]), se_at_M=float(col.std(ddof=1) / math.sqrt(len(col))),
                               single_max=float(np.nanmax(np.abs(dlt[:, m]))), frac_undefined=nanfrac, label=lab if "no verdict" not in name else "", edge=bool(edge) and "no verdict" not in name))
    RC = pd.DataFrame(rc); RC.to_csv(AN / "readC.csv", index=False)

    # ---- reading D: trusted time against the bond dimension (small lattices; all read with loops <= 6)
    rdv = []
    for L in SMALL:
        for eta in ETAS:
            for P in PROT:
                g = R[(R.L == L) & (R.eta == eta) & (R.protocol == P)]; T6, T8, T12 = t90(g.Tx_D6), t90(g.Tx_D8), t90(g.Tx_D12); wend = float(g.window.iloc[0])
                rdv.append(dict(L=L, eta=eta, protocol=P, window=wend, T90_D6=T6, T90_D8=T8, T90_D12=T12, label=label_bond(T6, T8, T12, wend), T90_A=t90(g["T"]),
                                n_longer=int((g.Tx_D12 > g.Tx_D8 + EPS).sum()), n_shorter=int((g.Tx_D12 < g.Tx_D8 - EPS).sum()), median_gain=float((g.Tx_D12 - g.Tx_D8).median())))
    RD = pd.DataFrame(rdv); RD.to_csv(AN / "readD.csv", index=False)

    # ---- curves (no verdict): mean and largest internal differences against time
    for (L, eta, r, P), k in keep.items():
        if r != RS[0]:
            continue
        arr = {n: np.array([keep[(L, eta, q, P)][n] for q in RS]) for n in ("dD", "dh", "dl", "d6")}
        for j, tt_ in enumerate(k["t"]):
            row = dict(L=L, eta=eta, protocol=P, t=float(tt_))
            for n, a in arr.items():
                col = a[:, j]; fin = col[np.isfinite(col)]
                row[n + "_median"] = float(np.median(np.where(np.isfinite(col), col, 1e9))); row[n + "_max"] = float(fin.max()) if len(fin) == len(col) else np.inf; row[n + "_n_above"] = int((col > 1).sum())
            if "e" in k:                                             # error of the base run against the exact value (small lattices; NaN where no exact value exists)
                col = np.array([keep[(L, eta, q, P)]["e"][j] for q in RS])
                row["e_median"] = float(np.median(np.where(np.isfinite(col), col, 1e9))) if not np.isnan(col).any() else np.nan; row["e_n_above"] = int((col > 1).sum()) if not np.isnan(col).any() else -1
            for c in ("A",) + NEWCFG:
                row["f_" + c] = float(np.nanmean([keep[(L, eta, q, P)]["f"][c][j] for q in RS]))
            curves.append(row)
    pd.DataFrame(curves).to_csv(AN / "curves.csv", index=False)

    # ---- verdicts and expectations
    ver = [("가", "18칸 가운데 '늦지 않다'", int((RA.label == OK_A).sum()), len(RA)), ("나", "9칸 가운데 '큰 격자에서도 유지된다'", int((RB.label == KEEP).sum()), len(RB))]
    for name in ("bond 8 against 12", "step 0.025 against 0.0125", "loops 8 against 6"):
        g = RC[RC.comparison == name]; ver.append(("다", f"{name}: '겹친다' / '0.02 안' / '다르다' / 평가 안 함", f"{int((g.label == OVER).sum())} / {int((g.label == NEAR).sum())} / {int((g.label == DIFF).sum())} / {int((g.label == NOEVAL).sum())}", len(g)))
    ver.append(("라", "'bond 차원과 함께 는다' / '늘지 않는다' / '가려지지 않는다' / '창의 끝'", f"{int((RD.label == UP).sum())} / {int((RD.label == FLAT).sum())} / {int((RD.label == MIXED).sum())} / {int((RD.label == ATEND).sum())}", len(RD)))
    ver.append(("마", f"{labE}: 한 출력 칸 안에서 같은 경우", int(E.same.sum()), len(E)))
    V = pd.DataFrame(ver, columns=["reading", "what", "count", "of"]); V.to_csv(AN / "verdicts.csv", index=False)
    e1 = ETAS[0]; ebig = ETAS[-1]
    a1 = RA[RA.eta == e1]; gstep = RC[RC.comparison == "step 0.025 against 0.0125"]; d1 = RD[RD.eta == e1]
    n_end = [int(R[(R.L == LBIG) & (R.eta == ebig) & (R.protocol == P)].int_to_end.sum()) for P in PROT]
    exp = [("CV1", f"(가) η = {e1:g}의 여섯 칸 모두 '늦지 않다'", f"{int((a1.label == OK_A).sum())}/{len(a1)}", bool((a1.label == OK_A).all())),
           ("CV2", "(가) 18칸 가운데 15칸 이상 '늦지 않다'", f"{int((RA.label == OK_A).sum())}/{len(RA)}", int((RA.label == OK_A).sum()) >= math.ceil(15 / 18 * len(RA) - 1e-9)),
           ("CV3", f"(나) η = {e1:g}의 세 칸 '큰 격자에서도 유지된다'", f"{int((RB[RB.eta == e1].label == KEEP).sum())}/3", bool((RB[RB.eta == e1].label == KEEP).all())),
           ("CV4", "(다) 간격의 비교 아홉 칸 모두 '겹친다'", f"{int((gstep.label == OVER).sum())}/{len(gstep)}", bool((gstep.label == OVER).all())),
           ("CV5", f"(라) η = {e1:g}의 여섯 칸 가운데 넷 이상 'bond 차원과 함께 는다'", f"{int((d1.label == UP).sum())}/{len(d1)}", int((d1.label == UP).sum()) >= 4),
           ("CV6", f"η = {ebig:g}의 큰 격자에서 T_int가 끝 시각인 실행이 측정마다 열 가운데 일곱 이상", " / ".join(map(str, n_end)), all(x >= math.ceil(0.7 * len(RS)) for x in n_end)),
           ("CV7", "(마) '기대지 않는다'", f"{int(E.same.sum())}/{len(E)}", labE == INDEP)]
    X = pd.DataFrame(exp, columns=["id", "expectation", "observed", "held"]); X.to_csv(AN / "expectations.csv", index=False)

    L_ = ["# Convergence check: readings (fixed analysis)", "", f"runs: lattices {LATS}, strengths {ETAS}, realisations {RS}; rehearsal {REH}", "", "## checks", "", C.to_string(index=False), "",
          "## verdicts", "", V.to_string(index=False), "", "## reading A (small lattices)", "", RA.to_string(index=False), "", "## reading B", "", RB.to_string(index=False), "",
          "## reading C", "", RC.to_string(index=False), "", "## reading D", "", RD.to_string(index=False), "", "## reading E", "", f"label: {labE} ({int(E.same.sum())}/{len(E)}, needed {need})", "",
          "## expectations", "", X.to_string(index=False), "", f"undefined read-outs (all settings, all runs): {int(R.undefined.sum())}", f"files whose record differs from the plan: {meta_bad}"]
    (AN / "summary.md").write_text("\n".join(L_), encoding="utf-8")
    print("\n".join(L_[4:]))
    if not bool(C.passed.all()):
        print("\nA CHECK FAILED: stop and report before reading the results.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "test"]); a = ap.parse_args()
    {"selfcheck": selfcheck, "test": test}[a.part]()

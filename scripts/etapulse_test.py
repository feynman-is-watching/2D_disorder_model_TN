#!/usr/bin/env python
"""Analysis of the random-field strength sweep under the pair-only read-outs (report/D_etapulse_plan.md).

FROZEN before the planned runs exist (copy in review/); do not edit afterwards.  Readings and thresholds are those of plan section 5:
  (ga) 4x4: trusted time per strength and read-out; T90 = second smallest of the ten trusted times ("nine of ten within tolerance up to T90")
       label 1: T90 >= pi/2 for the runs with a Bell pair and for the controls -> "첫 되살아남 시각까지 재현한다"
       label 2: T90 (Bell pair) against the strength: never decreasing and T90(last) >= T90(first) + 2 -> "세기와 함께 는다"; T90(last) < T90(first) + 1 -> "늘지 않는다"
  (na) 5x5: T90 at the times with an exact value against the 4x4 T90 on the same times and window: not shorter by more than one grid step -> "5×5에서도 유지된다"
  (da) runs in which the rule time is later than the measured trusted time (count; no threshold)
  (ra) larger lattices inside t_cmp = min(4, T90 on 5x5): neighbouring sizes M <= 0.01 "겹친다", <= 0.02 "0.02 안에서 같다"; against exact 5x5 <= 0.02 / <= 0.05
  (ma) criterion K at 0.80 and pi/2: larger lattices against the exact 5x5 values (only at times inside t_cmp)
  (ba) tau = first output time at which the realisation mean of f_phi (Bell pair) falls below 1/2, reversal and echo:
       exact 4x4 against the strength (never decreasing and tau(last) >= tau(first) + 2 -> "세기와 함께 길어진다"; a tau outside the window counts as longer than 10);
       largest lattice against exact 5x5 (within 0.4 -> "큰 격자에서도 같은 시각"), only where tau on 5x5 lies inside t_cmp
Functions of the frozen analyses of 2026-11-25/26/27 are reused (peps_pulse_test, l5pulse_test, sizepulse_test); their condition table is extended
in memory by the strengths of this study (the files are not changed).

  python scripts/etapulse_test.py --part selfcheck      helpers; the stored eta = 8 runs reproduce the earlier analysis tables
  python scripts/etapulse_test.py --part test           -> data/peps_etapulse/analysis/
env (rehearsal only): EP_XROOT, EP_PROOT, EP_ETAS, EP_BIG, EP_RS5, EP_REHEARSAL=1, PPT_J, PPT_RS
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import l5pulse_test as B  # noqa: E402  (frozen 2026-11-26)
import peps_pulse_test as A  # noqa: E402  (frozen 2026-11-25)
import sizepulse_test as S  # noqa: E402  (frozen 2026-11-27)
from tnent.disorder import landscape  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

XNEW = Path(os.environ.get("EP_XROOT", ROOT / "data/exact_etapulse"))
PNEW = Path(os.environ.get("EP_PROOT", ROOT / "data/peps_etapulse"))
AN = PNEW / "analysis"
REHEARSAL = os.environ.get("EP_REHEARSAL", "0") == "1"
ETA_NEW = [float(x) for x in os.environ.get("EP_ETAS", "1 2 4 16").split()]
ETA_OLD = [] if REHEARSAL else [8.0]                      # the strength whose runs exist already
ETA_ALL = sorted(ETA_NEW + ETA_OLD)
BIG = [int(x) for x in os.environ.get("EP_BIG", "6 8 10 16").split()]
LINKS = list(zip(BIG[:-1], BIG[1:]))
LTAU = BIG[-1]
PROT, BELLS, RS, PI2, TSTAR = A.PROT, A.BELLS, A.RS, A.PI2, A.TSTAR
RS5 = [int(x) for x in os.environ.get("EP_RS5", " ".join(str(r) for r in RS)).split()]
X4OLD, P4OLD, X5OLD, P5OLD, PBOLD = ROOT / "data/exact_pulse", ROOT / "data/peps_pulse", ROOT / "data/exact_l5pulse", ROOT / "data/peps_l5pulse", ROOT / "data/peps_sizepulse"
STAGEC4, STAGEC5 = ROOT / "data/exact", ROOT / "data/exact_rt"
T_BIG, T_END = 4.0, 10.0
GROW, FLAT, TAU_OUT, TAU_STEP, MIN_TIMES = 2.0, 1.0, 11.0, 0.4, 4
LIM_U, LIM_T0, LIM_C, LIM_EXT, LIM_LANCZOS, LIM_TRACE, LIM_BP = 1e-12, 1e-8, 1e-8, 1e-9, 1e-9, 1e-8, 0.01
MASTER_SEED = 20261106
OK1, BAD1 = "첫 되살아남 시각까지 재현한다", "재현하지 못한다"
UP_T, FLAT_T, MIX = "세기와 함께 는다", "늘지 않는다", "단조롭지 않다"
UP_TAU, FLAT_TAU = "세기와 함께 길어진다", "길어지지 않는다"
KEEP5, SHORT5 = "5×5에서도 유지된다", "5×5에서 짧다"
SAME_TAU, DIFF_TAU, NO_TAU = "큰 격자에서도 같은 시각", "다르다", "평가하지 않는다"
NA = S.NA

key = lambda eta: f"rand{eta:g}"
for _e in ETA_ALL:                                        # the strengths of this study in the condition table of the frozen analyses (in memory)
    if key(_e) not in A.NAME:
        A.COND.append((key(_e), f"무작위 장 η = {_e:g}", 0.0, 0.0, float(_e), RS))
        A.NAME[key(_e)] = f"무작위 장 η = {_e:g}"


# ----------------------------------------------------------------------------- helpers
def t90(v) -> float:
    """The value up to which at least 90 % of the runs are within tolerance: with ten runs the second smallest trusted time."""
    v = np.sort(np.asarray(v, float))
    return float(v[len(v) - A.need(len(v))])


def trend_label(seq, names) -> str:
    seq = [float(x) for x in seq]
    if seq[-1] < seq[0] + FLAT:
        return names[1]
    if all(b >= a - 1e-9 for a, b in zip(seq[:-1], seq[1:])) and seq[-1] >= seq[0] + GROW - 1e-9:
        return names[0]
    return names[2]


def tau_of(t, mean) -> float:
    """First time at which the mean is below 1/2 (inf if never inside the window)."""
    k = np.flatnonzero(np.asarray(mean, float) < 0.5)
    return float(t[k[0]]) if k.size else np.inf


def grid_index(G, x) -> int:
    """Index of the time x in the grid G; -1 for 0 (violation at the first time)."""
    k = int(np.argmin(np.abs(np.asarray(G) - x)))
    if abs(G[k] - x) < 1e-9:
        return k
    assert x == 0.0, (x, G[:3])
    return -1


def index_in(t, sub) -> np.ndarray:
    idx = np.array([int(np.argmin(np.abs(t - x))) for x in sub])
    assert np.abs(np.asarray(t)[idx] - sub).max() < 1e-9, "a requested time is not on the grid"
    return idx


def _with(mod, attr, value, fn):
    old = getattr(mod, attr)
    setattr(mod, attr, value)
    try:
        return fn()
    finally:
        setattr(mod, attr, old)


def peps_root(L, eta) -> Path:
    return PNEW if eta in ETA_NEW else {4: P4OLD, 5: P5OLD}.get(L, PBOLD)


def load_peps(L, eta, bell, r, root=None) -> dict:
    return _with(A, "DATA", root or peps_root(L, eta), lambda: A.load_peps(L, key(eta), bell, r))


def has(root, L, eta, bell) -> bool:
    return (root / f"L{L}_hx0.5_J{A.JU:g}_{bell}" / f"eta{eta:g}_r{RS5[0]:04d}.npz").exists()


def load_exact4(eta, bell, r, t, root=None) -> dict:
    root = root or (XNEW if has(XNEW, 4, eta, bell) else X4OLD)
    return _with(A, "EXACT", root, lambda: A.load_exact(key(eta), bell, r, t))


def load_exact5(eta, bell, r, root=None) -> dict:
    root = root or (XNEW if has(XNEW, 5, eta, bell) else X5OLD)
    return _with(B, "XROOT", root, lambda: B.load_exact5(key(eta), bell, r))


def pair_from_tri(rho_tri) -> np.ndarray:
    """Pair state from the stored region {a, b, site above a} of the stage C runs."""
    return np.einsum("tabcdec->tabde", np.asarray(rho_tri).reshape(-1, 2, 2, 2, 2, 2, 2)).reshape(-1, 4, 4)


# ----------------------------------------------------------------------------- readings (functions of loaded runs, used by selfcheck and test)
def trusted4(P4, X4, etas, rs) -> dict:
    """E4[(eta, bell, r)] = errors of a 4x4 run against the exact values (frozen function)."""
    return {(e, b, r): A.errors(P4[(e, b, r)], X4[(e, b, r)]) for e in etas for b in BELLS for r in rs}


def trusted5(P5, X5, etas, rs) -> dict:
    return {(e, r): B.window_errors(P5[(e, r)], X5[(e, "Phi+", r)]) for e in etas for r in rs}


def tcmp_table(E5, etas, rs) -> dict:
    return {(e, P): min(T_BIG, t90([E5[(e, r)][P]["T5"] for r in rs])) for e in etas for P in PROT}


def reading_links(PB, eta, tc, rs) -> list:
    rows = []
    tw = PB[(BIG[0], eta, "Phi+", rs[0])]["t"]
    for P in PROT:
        sel = tw <= tc[(eta, P)] + 1e-9
        for La, Lb in LINKS:
            rec = {"eta": eta, "protocol": P, "link": f"{La}->{Lb}", "t_cmp": tc[(eta, P)], "n_times": int(sel.sum())}
            if sel.sum() < MIN_TIMES:
                rec.update({"M": np.nan, "t_at_M": np.nan, "mean_at_M": np.nan, "se_at_M": np.nan, "single_max": np.nan, "frac_nan": np.nan, "label": NA})
            else:
                a = np.array([PB[(La, eta, "Phi+", r)]["f"][P][sel] for r in rs])
                b = np.array([PB[(Lb, eta, "Phi+", r)]["f"][P][sel] for r in rs])
                s = S.diff_stats(b, a)
                rec.update({"M": s["M"], "t_at_M": float(tw[sel][s["k"]]) if s["k"] >= 0 else np.nan, "mean_at_M": s["mean_at"], "se_at_M": s["se_at"], "single_max": s["single_max"],
                            "frac_nan": s["frac_nan"], "label": S.label_ga(s["M"], s["frac_nan"])})
            rows.append(rec)
    return rows


def reading_exact5(PB, X5, eta, tc, rs5) -> list:
    rows = []
    for P in PROT:
        G = X5[(eta, "Phi+", rs5[0])]["t"][P]
        tx = G[G <= min(tc[(eta, P)], T_BIG) + 1e-9]
        for L in BIG:
            rec = {"eta": eta, "protocol": P, "L": L, "t_cmp": tc[(eta, P)], "n_times": len(tx)}
            if len(tx) < MIN_TIMES:
                rec.update({"M": np.nan, "t_at_M": np.nan, "mean_at_M": np.nan, "se_at_M": np.nan, "single_max": np.nan, "frac_nan": np.nan, "label": NA})
            else:
                a = np.array([S.vals(PB[(L, eta, "Phi+", r)], P, tx) for r in rs5])
                x = np.array([[B.xat(X5[(eta, "Phi+", r)], P, t) for t in tx] for r in rs5])
                s = S.diff_stats(a, x)
                rec.update({"M": s["M"], "t_at_M": float(tx[s["k"]]) if s["k"] >= 0 else np.nan, "mean_at_M": s["mean_at"], "se_at_M": s["se_at"], "single_max": s["single_max"],
                            "frac_nan": s["frac_nan"], "label": S.label_na(s["M"], s["frac_nan"])})
            rows.append(rec)
    return rows


# ----------------------------------------------------------------------------- parts
def selfcheck():
    assert t90([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == 2 and t90([5, 3]) == 3 and t90([4]) == 4 and t90([10] * 9 + [1]) == 10
    assert trend_label([2.8, 2.8, 4.0, 4.6, 10.0], (UP_T, FLAT_T, MIX)) == UP_T and trend_label([3.0, 3.2, 3.4, 3.6, 3.8], (UP_T, FLAT_T, MIX)) == FLAT_T
    assert trend_label([2.8, 2.6, 4.0, 4.6, 10.0], (UP_T, FLAT_T, MIX)) == MIX and trend_label([3.0, 3.0, 3.5, 4.0, 4.5], (UP_T, FLAT_T, MIX)) == MIX
    assert trend_label([1.6, 2.0, 2.4, TAU_OUT, TAU_OUT], (UP_TAU, FLAT_TAU, MIX)) == UP_TAU and trend_label([TAU_OUT, TAU_OUT], (UP_TAU, FLAT_TAU, MIX)) == FLAT_TAU
    t = np.array([0.2, 0.4, 0.6, 0.8])
    assert tau_of(t, [0.9, 0.6, 0.49, 0.7]) == 0.6 and tau_of(t, [0.9, 0.6, 0.5, 0.7]) == np.inf
    assert grid_index(t, 0.6) == 2 and grid_index(t, 0.0) == -1 and list(index_in(t, np.array([0.4, 0.8]))) == [1, 3]
    print("selfcheck: helper functions pass")
    if A.JU != 1.0:
        print("selfcheck: coupling differs from 1 - the comparison with the stored eta = 8 tables is skipped")
        return
    rs = list(range(10))
    # (1) 4x4, eta = 8: trusted times and rule times of the pulse study
    P4 = {(8.0, b, r): load_peps(4, 8.0, b, r, root=P4OLD) for b in BELLS for r in rs}
    t4 = P4[(8.0, "Phi+", 0)]["t"]
    X4 = {k: load_exact4(8.0, k[1], k[2], t4, root=X4OLD) for k in P4}
    E4 = trusted4(P4, X4, [8.0], rs)
    old = pd.read_csv(P4OLD / "analysis/perrun.csv")
    old = old[(old.L == 4) & (old.key == "rand8")].set_index(["bell", "r"])
    d1 = max(abs(E4[(8.0, b, r)][P]["T"] - old.loc[(b, r), f"T_{P}"]) for b in BELLS for r in rs for P in PROT)
    d2 = max(abs(P4[(8.0, b, r)]["rule"][P] - old.loc[(b, r), f"t_rule_{P}"]) for b in BELLS for r in rs for P in PROT)
    # (2) 5x5, eta = 8 (stored window 4): trusted times of the 5x5 study
    P5 = {(8.0, r): load_peps(5, 8.0, "Phi+", r, root=P5OLD) for r in rs}
    X5 = {(8.0, b, r): load_exact5(8.0, b, r, root=X5OLD) for b in BELLS for r in rs}
    E5 = trusted5(P5, X5, [8.0], rs)
    o5 = pd.read_csv(P5OLD / "analysis/perrun.csv")
    o5 = o5[(o5.key == "rand8") & (o5.bell == "Phi+")].set_index("r")
    col5 = [c for c in o5.columns if c.startswith("T5_") or c.startswith("T_")]
    name5 = lambda P: f"T5_{P}" if f"T5_{P}" in o5.columns else f"T_{P}"
    d3 = max(abs(E5[(8.0, r)][P]["T5"] - o5.loc[r, name5(P)]) for r in rs for P in PROT)
    # (3) larger lattices, eta = 8 (stored runs of tonight): links and exact 5x5 inside t_cmp = 4
    tc = tcmp_table(E5, [8.0], rs)
    assert all(abs(v - T_BIG) < 1e-12 for v in tc.values()), tc
    big = [L for L in (6, 8, 10, 16)]
    PB = {(L, 8.0, "Phi+", r): load_peps(L, 8.0, "Phi+", r, root=PBOLD) for L in big for r in rs}
    global BIG, LINKS
    keep = (BIG, LINKS)
    BIG, LINKS = big, list(zip(big[:-1], big[1:]))
    try:
        lk = pd.DataFrame(reading_links(PB, 8.0, tc, rs))
        x5 = pd.DataFrame(reading_exact5(PB, X5, 8.0, tc, rs))
    finally:
        BIG, LINKS = keep
    ga = pd.read_csv(PBOLD / "analysis/readA.csv")
    ga = ga[(ga.kind == "link") & (ga.bell == "Phi+") & (ga.key == "rand8")].set_index(["link", "protocol"])
    d4 = max(abs(r_.M - ga.loc[(r_.link, r_.protocol), "M"]) for r_ in lk.itertuples())
    assert all(r_.label == ga.loc[(r_.link, r_.protocol), "label"] for r_ in lk.itertuples())
    nb = pd.read_csv(PBOLD / "analysis/readB.csv")
    nb = nb[(nb.bell == "Phi+") & (nb.key == "rand8") & (nb.L.astype(str) != "6 stored")].copy()
    nb["L"] = nb.L.astype(int)
    nb = nb.set_index(["L", "protocol"])
    d5 = max(abs(r_.M - nb.loc[(r_.L, r_.protocol), "M"]) for r_ in x5.itertuples())
    assert all(r_.label == nb.loc[(r_.L, r_.protocol), "label"] for r_ in x5.itertuples())
    print(f"selfcheck: stored eta = 8 runs against the earlier tables - 4x4 trusted times {d1:.1e}, rule times {d2:.1e}; 5x5 trusted times {d3:.1e} (columns {col5[:3]}); "
          f"links M {d4:.1e}; against exact 5x5 M {d5:.1e}")
    assert max(d1, d2, d3) < 1e-9 and max(d4, d5) < 1e-12


def test():
    AN.mkdir(parents=True, exist_ok=True)
    # ---------------- load
    P4 = {(e, b, r): load_peps(4, e, b, r) for e in ETA_ALL for b in BELLS for r in RS}
    t4 = P4[(ETA_ALL[0], "Phi+", RS[0])]["t"]
    assert all(len(v["t"]) == len(t4) and np.abs(v["t"] - t4).max() < 1e-12 for v in P4.values()) and abs(t4[-1] - T_END) < 1e-9
    X4 = {k: load_exact4(k[0], k[1], k[2], t4) for k in P4}
    E4 = trusted4(P4, X4, ETA_ALL, RS)
    P5 = {(e, r): load_peps(5, e, "Phi+", r) for e in ETA_ALL for r in RS5}
    X5 = {(e, b, r): load_exact5(e, b, r) for e in ETA_ALL for b in BELLS for r in RS5}
    E5 = trusted5(P5, X5, ETA_ALL, RS5)
    PB = {(L, e, b, r): load_peps(L, e, b, r) for L in BIG for e in ETA_ALL for b in BELLS for r in RS}
    tw = PB[(BIG[0], ETA_ALL[0], "Phi+", RS[0])]["t"]
    assert all(len(v["t"]) == len(tw) and np.abs(v["t"] - tw).max() < 1e-12 for v in PB.values()) and abs(tw[-1] - T_BIG) < 1e-9
    for e in ETA_ALL:                                    # the exact 5x5 times are the same for the runs of a strength
        for b in BELLS:
            for P in PROT:
                g = X5[(e, b, RS5[0])]["t"][P]
                assert all(len(X5[(e, b, r)]["t"][P]) == len(g) and np.abs(X5[(e, b, r)]["t"][P] - g).max() < 1e-12 for r in RS5)
    new_peps = [v for k, v in P4.items() if k[0] in ETA_NEW] + [v for k, v in P5.items() if k[0] in ETA_NEW] + [v for k, v in PB.items() if k[1] in ETA_NEW]
    new_x5 = [v for k, v in X5.items() if has(XNEW, 5, k[0], k[1])]

    # ---------------- checks
    chk = []
    du = 0.0
    for v in new_peps:                                   # 1. landscape
        L, e, r = v["L"], float(v["meta"]["eta"]), v["r"]
        h, u = np.asarray(v["z"]["h_field"], float), np.asarray(v["z"]["u_field"], float)
        if REHEARSAL:
            ref = landscape(Lattice(L), MASTER_SEED, r)
        else:
            z8 = np.load(peps_root(L, 8.0) / f"L{L}_hx0.5_J{A.JU:g}_{v['bell']}_D{A.D}" / f"eta8_r{r:04d}.npz", allow_pickle=True)
            ref = np.asarray(z8["h_field"], float) / 8.0
        du = max(du, float(np.abs(u - ref).max()), float(np.abs(h - e * ref).max()))
    for L, XX in ((5, X5), (4, X4)):
        for (e, b, r), v in XX.items():
            if not has(XNEW, L, e, b):
                continue
            h = np.asarray(v["z"]["h_field"], float)
            if REHEARSAL:
                ref = landscape(Lattice(L), MASTER_SEED, r)
            else:
                z8 = np.load((X5OLD if L == 5 else X4OLD) / f"L{L}_hx0.5_J{A.JU:g}_{b}" / f"eta8_r{r:04d}.npz", allow_pickle=True)
                ref = np.asarray(z8["h_field"], float) / 8.0
            du = max(du, float(np.abs(h - e * ref).max()))
    chk.append({"check": "1 landscape", "value": du, "limit": LIM_U, "passed": du <= LIM_U})
    d0 = max(float(np.abs(np.asarray(v["z"]["rho_bp_t0"]) - S.target_t0(v["bell"])).max()) for v in new_peps)
    chk.append({"check": "2 pair state at t = 0 (PEPS)", "value": d0, "limit": LIM_T0, "passed": d0 <= LIM_T0})
    if REHEARSAL:
        chk.append({"check": "3 new exact runs against the stage C exact runs (skipped in the rehearsal)", "value": 0.0, "limit": LIM_C, "passed": True})
        chk.append({"check": "4 exact 5x5 at eta = 8, window 10 against the stored window 4 (skipped in the rehearsal)", "value": 0.0, "limit": LIM_EXT, "passed": True})
    else:
        d3, n3 = 0.0, 0
        for e in ETA_NEW:
            for r in RS:
                if has(XNEW, 4, e, "Phi+"):
                    zc = np.load(STAGEC4 / "L4_hx0.5_J1_Phi+" / f"eta{e:g}_r{r:04d}.npz", allow_pickle=True)
                    tc_, fc = np.asarray(zc["times"], float), A.fphi(pair_from_tri(zc["rho_tri"]))
                    zn = X4[(e, "Phi+", r)]["z"]
                    tn, fn = np.asarray(zn["times"], float), A.fphi(np.asarray(zn["rho_N"]))
                    com = [(i, int(np.argmin(np.abs(tc_ - x)))) for i, x in enumerate(tn) if np.abs(tc_ - x).min() < 1e-9]
                    assert len(com) >= 40
                    d3 = max(d3, max(abs(float(fn[i]) - float(fc[j])) for i, j in com))
                    n3 += 1
            for r in RS5:
                zc = np.load(STAGEC5 / "L5_hx0.5_J1_Phi+" / f"eta{e:g}_r{r:04d}.npz", allow_pickle=True)
                tc_, fc = np.asarray(zc["times"], float), A.fphi(pair_from_tri(zc["rho_tri"]))
                ex = X5[(e, "Phi+", r)]
                com = [(i, int(np.argmin(np.abs(tc_ - x)))) for i, x in enumerate(ex["t"]["N"]) if np.abs(tc_ - x).min() < 1e-9]
                assert len(com) >= 25
                d3 = max(d3, max(abs(float(ex["f"]["N"][i]) - float(fc[j])) for i, j in com))
                n3 += 1
        chk.append({"check": f"3 new exact runs against the stage C exact runs (no pulse; {n3} runs)", "value": d3, "limit": LIM_C, "passed": d3 <= LIM_C})
        d4 = 0.0
        for r in RS5:
            new, old = X5[(8.0, "Phi+", r)], load_exact5(8.0, "Phi+", r, root=X5OLD)
            assert new["meta"]["tmax"] > old["meta"]["tmax"]
            for P in PROT:
                idx = index_in(new["t"][P], old["t"][P])
                d4 = max(d4, float(np.abs(new["rho"][P][idx] - old["rho"][P]).max()))
        chk.append({"check": "4 exact 5x5 at eta = 8, window 10 against the stored window 4", "value": d4, "limit": LIM_EXT, "passed": d4 <= LIM_EXT})
    le = max(float(v["meta"]["krylov"]["max_err"]) for v in new_x5)
    ltr = max(float(v["meta"]["trace_dev_max"]) for v in new_x5)
    chk.append({"check": "5 Lanczos error estimate of the new exact 5x5 runs", "value": le, "limit": LIM_LANCZOS, "passed": le < LIM_LANCZOS})
    chk.append({"check": "5 trace deviation of the new exact 5x5 runs", "value": ltr, "limit": LIM_TRACE, "passed": ltr < LIM_TRACE})
    cells = {}
    for v in new_peps:
        for P in PROT:
            c = cells.setdefault((v["L"], float(v["meta"]["eta"]), v["bell"], P), [0, 0, 0])
            c[0] += len(v["t"]); c[1] += int((~v["conv"][P]).sum()); c[2] += int((~v["defined"][P]).sum())
    RO = pd.DataFrame([{"L": k[0], "eta": k[1], "bell": k[2], "protocol": k[3], "readouts": c[0], "bp_unconverged": c[1], "undefined": c[2]} for k, c in sorted(cells.items())])
    RO.to_csv(AN / "readouts.csv", index=False)
    sh = float((RO.bp_unconverged / RO.readouts).max())
    chk.append({"check": "6 BP not converged: largest share of the read-outs of a cell", "value": sh, "limit": LIM_BP, "passed": sh <= LIM_BP})
    chk.append({"check": "undefined loop-corrected states (count; no limit)", "value": float(RO.undefined.sum()), "limit": np.nan, "passed": True})
    CK = pd.DataFrame(chk)
    CK.to_csv(AN / "checks.csv", index=False)
    checks_ok = bool(CK.passed.all())

    # ---------------- per run
    rows = []
    for (e, b, r), v in P4.items():
        row = {"L": 4, "eta": e, "bell": b, "r": r, "new": e in ETA_NEW, "wall_min": v["meta"]["wall_seconds"] / 60, "max_bond": int(v["meta"]["max_bond"])}
        for P in PROT:
            er = E4[(e, b, r)][P]
            first_evo = A.last_before(t4, er["e_evo"], 1.0) if "e_evo" in er else np.nan
            first_con = A.last_before(t4, er["e_con"], 1.0) if "e_con" in er else np.nan
            row.update({f"T_{P}": er["T"], f"t_rule_{P}": v["rule"][P], f"late_{P}": bool(v["rule"][P] > er["T"] + 1e-9), f"margin_{P}": er["T"] - v["rule"][P], f"e_max_{P}": float(np.max(er["e"])),
                        f"T_evo_{P}": first_evo, f"T_con_{P}": first_con, f"n_undefined_{P}": int((~v["defined"][P]).sum()), f"cum_end_{P}": float(v["cum"][P][-1]),
                        f"f_{P}_080": A.at(t4, v["f"][P], 0.8), f"f_{P}_pi2": A.at(t4, v["f"][P], PI2), f"fx_{P}_080": A.at(t4, X4[(e, b, r)]["f"][P], 0.8), f"fx_{P}_pi2": A.at(t4, X4[(e, b, r)]["f"][P], PI2)})
        rows.append(row)
    PR4 = pd.DataFrame(rows)
    PR4.to_csv(AN / "perrun4.csv", index=False)
    rows = []
    for (e, r), v in P5.items():
        row = {"L": 5, "eta": e, "bell": "Phi+", "r": r, "new": e in ETA_NEW, "wall_min": v["meta"]["wall_seconds"] / 60, "window": float(X5[(e, "Phi+", r)]["t"]["N"][-1])}
        for P in PROT:
            er = E5[(e, r)][P]
            row.update({f"T5_{P}": er["T5"], f"to_window_end_{P}": bool(not er["viol"].any()), f"t_rule_{P}": v["rule"][P], f"late_{P}": B.is_late(er["t"], er["viol"], v["rule"][P]),
                        f"e_max_{P}": float(np.max(er["e"])), f"n_times_{P}": len(er["t"])})
        rows.append(row)
    PR5 = pd.DataFrame(rows)
    PR5.to_csv(AN / "perrun5.csv", index=False)
    rows = []
    for (L, e, b, r), v in PB.items():
        row = {"L": L, "eta": e, "bell": b, "r": r, "new": e in ETA_NEW, "wall_min": v["meta"]["wall_seconds"] / 60, "max_bond": int(v["meta"]["max_bond"])}
        for P in PROT:
            row.update({f"t_rule_{P}": v["rule"][P], f"cum_end_{P}": float(v["cum"][P][-1]), f"bl_max_{P}": float(np.nanmax(v["bl"][P])), f"n_undefined_{P}": int((~v["defined"][P]).sum()),
                        f"f_{P}_080": A.at(tw, v["f"][P], 0.8), f"f_{P}_pi2": A.at(tw, v["f"][P], PI2)})
        rows.append(row)
    PRB = pd.DataFrame(rows)
    PRB.to_csv(AN / "perrun_big.csv", index=False)

    # ---------------- (ga) 4x4 map
    rows = []
    T90 = {}
    for e in ETA_ALL:
        for b in BELLS:
            for P in PROT:
                v = np.array([E4[(e, b, r)][P]["T"] for r in RS])
                T90[(e, b, P)] = t90(v)
                rows.append({"eta": e, "bell": b, "protocol": P, "new": e in ETA_NEW, "n": len(v), "T_min": float(v.min()), "T90": T90[(e, b, P)], "T_median": float(np.median(v)), "T_max": float(v.max()),
                             "n_to_end": int((v >= T_END - 1e-9).sum())})
    GA = pd.DataFrame(rows)
    GA.to_csv(AN / "readA_map.csv", index=False)
    lab1 = [{"eta": e, "protocol": P, "T90_bell": T90[(e, "Phi+", P)], "T90_ctl": T90[(e, "none", P)],
             "label": OK1 if (T90[(e, "Phi+", P)] >= PI2 - 1e-9 and T90[(e, "none", P)] >= PI2 - 1e-9) else BAD1} for e in ETA_NEW for P in PROT]
    LAB1 = pd.DataFrame(lab1)
    lab2 = [{"protocol": P, "T90_by_eta": " / ".join(f"{T90[(e, 'Phi+', P)]:g}" for e in ETA_ALL), "label": trend_label([T90[(e, "Phi+", P)] for e in ETA_ALL], (UP_T, FLAT_T, MIX))} for P in PROT]
    LAB2 = pd.DataFrame(lab2)
    LAB1.to_csv(AN / "readA_label1.csv", index=False)
    LAB2.to_csv(AN / "readA_label2.csv", index=False)

    # ---------------- (na) 5x5
    rows = []
    T905 = {}
    for e in ETA_ALL:
        for P in PROT:
            G = X5[(e, "Phi+", RS5[0])]["t"][P]
            T5 = np.array([E5[(e, r)][P]["T5"] for r in RS5])
            idx = index_in(t4, G)
            T4G = np.array([A.first_violation_time(G, E4[(e, "Phi+", r)][P]["e"][idx] > 1.0) for r in RS5])
            a, b = t90(T5), t90(T4G)
            T905[(e, P)] = a
            rows.append({"eta": e, "protocol": P, "window": float(G[-1]), "n_times": len(G), "T90_5": a, "T5_min": float(T5.min()), "T5_median": float(np.median(T5)), "n_to_window_end": int((T5 >= G[-1] - 1e-9).sum()),
                         "T90_4_same_times": b, "steps_5_minus_4": grid_index(G, a) - grid_index(G, b), "label": KEEP5 if grid_index(G, a) >= grid_index(G, b) - 1 else SHORT5})
    NB = pd.DataFrame(rows)
    NB.to_csv(AN / "readB.csv", index=False)

    # ---------------- (da) the rule
    late4 = PR4[PR4.new]
    late5 = PR5[PR5.new]
    DA = pd.DataFrame([{"lattice": "4x4", "protocol": P, "runs": len(late4), "late": int(late4[f"late_{P}"].sum()),
                        "where": "; ".join(f"eta {x.eta:g} {x.bell} r{x.r} (rule {getattr(x, f't_rule_{P}'):g}, measured {getattr(x, f'T_{P}'):g})" for x in late4[late4[f"late_{P}"]].itertuples())} for P in PROT]
                      + [{"lattice": "5x5", "protocol": P, "runs": len(late5), "late": int(late5[f"late_{P}"].sum()),
                          "where": "; ".join(f"eta {x.eta:g} r{x.r} (rule {getattr(x, f't_rule_{P}'):g}, within tolerance up to {getattr(x, f'T5_{P}'):g})" for x in late5[late5[f"late_{P}"]].itertuples())} for P in PROT])
    DA.to_csv(AN / "readC.csv", index=False)

    # ---------------- t_cmp and (ra) larger lattices
    tc = tcmp_table(E5, ETA_ALL, RS5)
    pd.DataFrame([{"eta": e, "protocol": P, "T90_5": T905[(e, P)], "t_cmp": tc[(e, P)]} for e in ETA_ALL for P in PROT]).to_csv(AN / "tcmp.csv", index=False)
    LK = pd.DataFrame([dict(x, new=e in ETA_NEW) for e in ETA_ALL for x in reading_links(PB, e, tc, RS)])
    LK.to_csv(AN / "readD_links.csv", index=False)
    X5T = pd.DataFrame([dict(x, new=e in ETA_NEW) for e in ETA_ALL for x in reading_exact5(PB, X5, e, tc, RS5)])
    X5T.to_csv(AN / "readD_exact5.csv", index=False)
    rows = []                                            # outside t_cmp (no verdict): the same link statistic on the remaining output times
    for e in ETA_ALL:
        for P in PROT:
            sel = tw > tc[(e, P)] + 1e-9
            for La, Lb in LINKS:
                if sel.sum() == 0:
                    rows.append({"eta": e, "protocol": P, "link": f"{La}->{Lb}", "n_times": 0, "M": np.nan, "single_max": np.nan})
                    continue
                a = np.array([PB[(La, e, "Phi+", r)]["f"][P][sel] for r in RS])
                b = np.array([PB[(Lb, e, "Phi+", r)]["f"][P][sel] for r in RS])
                s = S.diff_stats(b, a)
                rows.append({"eta": e, "protocol": P, "link": f"{La}->{Lb}", "n_times": int(sel.sum()), "M": s["M"], "single_max": s["single_max"]})
    pd.DataFrame(rows).to_csv(AN / "links_outside.csv", index=False)

    # ---------------- (ma) criterion K
    rows = []
    for e in ETA_ALL:
        for P in PROT:
            for tn, ts in TSTAR.items():
                k5 = A.criterion([B.xat(X5[(e, "Phi+", r)], P, ts) for r in RS5], [B.xat(X5[(e, "none", r)], P, ts) for r in RS5], len(RS5))
                k4 = A.criterion([A.at(t4, X4[(e, "Phi+", r)]["f"][P], ts) for r in RS], [A.at(t4, X4[(e, "none", r)]["f"][P], ts) for r in RS], len(RS))
                rec = {"eta": e, "protocol": P, "time": tn, "new": e in ETA_NEW, "t_cmp": tc[(e, P)], "evaluable": bool(ts <= tc[(e, P)] + 1e-9), "x5_bell": k5["bell_mean"], "x5_above": k5["n_above"], "x5_ctl": k5["ctl_mean"],
                       "x5_K": k5["met"], "x4_bell": k4["bell_mean"], "x4_above": k4["n_above"], "x4_ctl": k4["ctl_mean"], "x4_K": k4["met"]}
                for L in BIG:
                    kl = S.k_cell([S.vals(PB[(L, e, "Phi+", r)], P, np.array([ts]))[0] for r in RS], [S.vals(PB[(L, e, "none", r)], P, np.array([ts]))[0] for r in RS], len(RS))
                    rec.update({f"L{L}_bell": kl["bell_mean"], f"L{L}_above": kl["n_above"], f"L{L}_ctl": kl["ctl_mean"], f"L{L}_K": kl["met"], f"L{L}_same": bool(kl["met"] == k5["met"])})
                rows.append(rec)
    MA = pd.DataFrame(rows)
    MA.to_csv(AN / "readE_K.csv", index=False)

    # ---------------- (ba) tau
    rows = []
    TAU4 = {}
    for e in ETA_ALL:
        for P in "RE":
            m4 = np.mean([X4[(e, "Phi+", r)]["f"][P] for r in RS], axis=0)
            TAU4[(e, P)] = tau_of(t4, m4)
            G = X5[(e, "Phi+", RS5[0])]["t"][P]
            m5 = np.mean([X5[(e, "Phi+", r)]["f"][P] for r in RS5], axis=0)
            t5 = tau_of(G, m5)
            rec = {"eta": e, "protocol": P, "new": e in ETA_NEW, "tau_4": TAU4[(e, P)], "tau_5": t5, "window_5": float(G[-1]), "t_cmp": tc[(e, P)]}
            for L in BIG:
                tx = G[G <= T_BIG + 1e-9]
                mL = np.nanmean(np.array([S.vals(PB[(L, e, "Phi+", r)], P, tx) for r in RS]), axis=0)
                rec[f"tau_L{L}"] = tau_of(tx, mL)
            if np.isfinite(t5) and t5 <= tc[(e, P)] + 1e-9:
                rec["label_big"] = SAME_TAU if abs(rec[f"tau_L{LTAU}"] - t5) <= TAU_STEP + 1e-9 else DIFF_TAU
            else:
                rec["label_big"] = NO_TAU
            rows.append(rec)
    BA = pd.DataFrame(rows)
    BA.to_csv(AN / "readF_tau.csv", index=False)
    cens = lambda x: TAU_OUT if not np.isfinite(x) else x
    BAL = pd.DataFrame([{"protocol": P, "tau_by_eta": " / ".join(("창 밖" if not np.isfinite(TAU4[(e, P)]) else f"{TAU4[(e, P)]:g}") for e in ETA_ALL),
                         "label": trend_label([cens(TAU4[(e, P)]) for e in ETA_ALL], (UP_TAU, FLAT_TAU, MIX))} for P in "RE"])
    BAL.to_csv(AN / "readF_label.csv", index=False)

    # ---------------- curves (means over the realisations)
    rows = []
    def add(src, L, e, b, P, t, arr):
        arr = np.asarray(arr, float)
        n = np.isfinite(arr).sum(0)
        m = np.nanmean(arr, axis=0)
        se = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1)) if arr.shape[0] > 1 else np.full(arr.shape[1], np.nan)
        for j, x in enumerate(t):
            rows.append({"source": src, "L": L, "eta": e, "bell": b, "protocol": P, "t": float(x), "mean": float(m[j]), "se": float(se[j]), "n": int(n[j])})
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for e in ETA_ALL:
            for P in PROT:
                for b in BELLS:
                    add("exact", 4, e, b, P, t4, [X4[(e, b, r)]["f"][P] for r in RS])
                    add("peps", 4, e, b, P, t4, [P4[(e, b, r)]["f"][P] for r in RS])
                    add("exact", 5, e, b, P, X5[(e, b, RS5[0])]["t"][P], [X5[(e, b, r)]["f"][P] for r in RS5])
                    for L in BIG:
                        add("peps", L, e, b, P, tw, [PB[(L, e, b, r)]["f"][P] for r in RS])
                add("peps", 5, e, "Phi+", P, P5[(e, RS5[0])]["t"], [P5[(e, r)]["f"][P] for r in RS5])
    pd.DataFrame(rows).to_csv(AN / "curves.csv", index=False)

    # ---------------- verdicts and expectations
    lk_new, x5_new, ma_new = LK[LK.new], X5T[X5T.new], MA[MA.new & MA.evaluable]
    nb_new = NB
    same_cnt = {L: (int(ma_new[f"L{L}_same"].sum()), len(ma_new)) for L in BIG}
    ver = [{"reading": "(가) 라벨 1", "labels": json.dumps(LAB1.label.value_counts().to_dict(), ensure_ascii=False)},
           {"reading": "(가) 라벨 2", "labels": json.dumps({r_.protocol: r_.label for r_ in LAB2.itertuples()}, ensure_ascii=False)},
           {"reading": "(나)", "labels": json.dumps(nb_new.label.value_counts().to_dict(), ensure_ascii=False)},
           {"reading": "(다) 4×4", "labels": json.dumps({r_.protocol: int(r_.late) for r_ in DA[DA.lattice == "4x4"].itertuples()}, ensure_ascii=False)},
           {"reading": "(다) 5×5", "labels": json.dumps({r_.protocol: int(r_.late) for r_ in DA[DA.lattice == "5x5"].itertuples()}, ensure_ascii=False)},
           {"reading": "(라) 고리", "labels": json.dumps(lk_new.label.value_counts().to_dict(), ensure_ascii=False)},
           {"reading": "(라) 정확한 5×5와", "labels": json.dumps(x5_new.label.value_counts().to_dict(), ensure_ascii=False)},
           {"reading": "(마)", "labels": json.dumps({str(L): f"{a}/{b}" for L, (a, b) in same_cnt.items()}, ensure_ascii=False)},
           {"reading": "(바) 정확한 4×4", "labels": json.dumps({r_.protocol: r_.label for r_ in BAL.itertuples()}, ensure_ascii=False)},
           {"reading": "(바) 큰 격자", "labels": json.dumps(BA[BA.new].label_big.value_counts().to_dict(), ensure_ascii=False)}]
    VER = pd.DataFrame(ver)
    VER.to_csv(AN / "verdicts.csv", index=False)

    exp = []
    if not REHEARSAL:
        oldn = pd.read_csv(ROOT / "data/peps_etapulse/design/existing_oldN.csv").set_index("eta")
        d = {e: abs(T90[(e, "Phi+", "N")] - float(oldn.loc[int(e), "T_second"])) for e in ETA_NEW}
        exp.append({"id": "ES1", "expectation": "(가) 펄스 없는 읽기의 4×4 T90이 설계 표의 값에서 0.2 안", "observed": json.dumps({f"{e:g}": round(T90[(e, "Phi+", "N")], 4) for e in ETA_NEW}),
                    "verdict": "맞음" if max(d.values()) <= 0.2 + 1e-9 else "어긋남"})
    exp.append({"id": "ES2", "expectation": "(가) 라벨 1이 모든 칸에서 '첫 되살아남 시각까지 재현한다'", "observed": f"{int((LAB1.label == OK1).sum())}/{len(LAB1)}", "verdict": "맞음" if (LAB1.label == OK1).all() else "어긋남"})
    exp.append({"id": "ES3", "expectation": "(가) 라벨 2가 세 측정 모두 '세기와 함께 는다'", "observed": json.dumps({r_.protocol: r_.label for r_ in LAB2.itertuples()}, ensure_ascii=False),
                "verdict": "맞음" if (LAB2.label == UP_T).all() else "어긋남"})
    n_keep = int((NB.label == KEEP5).sum())
    exp.append({"id": "ES4", "expectation": "(나) 15칸 가운데 13칸 이상이 '5×5에서도 유지된다'", "observed": f"{n_keep}/{len(NB)}", "verdict": "맞음" if n_keep >= len(NB) - 2 else "어긋남"})
    l4, l5 = DA[DA.lattice == "4x4"].late.max(), DA[DA.lattice == "5x5"].late.max()
    exp.append({"id": "ES5", "expectation": "(다) 늦은 실행이 4×4에서 측정마다 2건 이하, 5×5에서 1건 이하", "observed": f"4×4 최대 {int(l4)}, 5×5 최대 {int(l5)}", "verdict": "맞음" if (l4 <= 2 and l5 <= 1) else "어긋남"})
    n_ov, n_df = int((lk_new.label == "겹친다").sum()), int((lk_new.label == "다르다").sum())
    exp.append({"id": "ES6", "expectation": "(라) 고리의 36칸 가운데 32칸 이상이 '겹친다'이고 '다르다'는 없다", "observed": f"겹친다 {n_ov}/{len(lk_new)}, 다르다 {n_df}",
                "verdict": "맞음" if (n_ov >= len(lk_new) - 4 and n_df == 0) else "어긋남"})
    exp.append({"id": "ES7", "expectation": "(마) 평가할 수 있는 칸은 모두 정확한 5×5와 같은 판정", "observed": json.dumps({str(L): f"{a}/{b}" for L, (a, b) in same_cnt.items()}),
                "verdict": "맞음" if all(a == b for a, b in same_cnt.values()) else "어긋남"})
    if not REHEARSAL:
        tE, tR = BAL.set_index("protocol").loc["E", "label"], BAL.set_index("protocol").loc["R", "label"]
        ok8 = (tE == UP_TAU and tR == UP_TAU and all(TAU4[(e, "E")] < TAU4[(4.0, "E")] for e in (1.0, 2.0)) and not np.isfinite(TAU4[(16.0, "E")]))
        exp.append({"id": "ES8", "expectation": "(바) echo와 역진화의 τ가 '세기와 함께 길어진다'; echo의 τ는 η = 1, 2에서 η = 4의 값보다 짧고 η = 16에서 창 밖",
                    "observed": json.dumps({"E": BAL.set_index("protocol").loc["E", "tau_by_eta"], "R": BAL.set_index("protocol").loc["R", "tau_by_eta"]}, ensure_ascii=False), "verdict": "맞음" if ok8 else "어긋남"})
    EX = pd.DataFrame(exp)
    EX.to_csv(AN / "expectations.csv", index=False)

    # ---------------- summary
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    md = [f"# 무작위 장의 세기 훑기 — 분석 요약 (scripts/etapulse_test.py)\n", f"세기 {ETA_ALL} (새로 계산: {ETA_NEW}), 큰 격자 {BIG}, 실현 {RS} (5×5: {RS5}), 결합 {A.JU:g}\n",
          "## 점검\n", CK.to_string(index=False), "\n## (가) 4×4의 신뢰 시각\n", GA.round(4).to_string(index=False), "\n", LAB1.to_string(index=False), "\n", LAB2.to_string(index=False),
          "\n## (나) 5×5\n", NB.round(4).to_string(index=False), "\n## (다) 규칙\n", DA.to_string(index=False), "\n## (라) 큰 격자: 고리\n", LK.round(6).to_string(index=False),
          "\n## (라) 큰 격자: 정확한 5×5와\n", X5T.round(6).to_string(index=False), "\n## (마) 판정 K\n", MA.round(4).to_string(index=False), "\n## (바) τ\n", BA.round(4).to_string(index=False), "\n", BAL.to_string(index=False),
          "\n## 판정\n", VER.to_string(index=False), "\n## 사전 예상\n", EX.to_string(index=False), "\n"]
    (AN / "summary.md").write_text("\n".join(md))
    print(CK.to_string(index=False))
    print(VER.to_string(index=False))
    print(EX.to_string(index=False))
    if not checks_ok:
        print("A CHECK DID NOT PASS - stop and report before the readings are used")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["selfcheck", "test"])
    a = ap.parse_args()
    {"selfcheck": selfcheck, "test": test}[a.part]()

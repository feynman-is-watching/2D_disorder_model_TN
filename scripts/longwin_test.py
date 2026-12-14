#!/usr/bin/env python
"""Analysis of the long-window study: the pair-only read-outs on larger lattices up to Jt = 10 at a strong random field (report/D_longwin_plan.md).

FROZEN before the planned runs exist (copy in review/); do not edit afterwards.  Readings and thresholds are those of plan section 5; the echo is
computed at every output time (option C of the plan, chosen by the user), so (ga) and (ra) read the echo at all output times and (na), (da) at the
18 times with an exact 5x5 value.
  range   t_long(read-out) = min(10, T90 on 5x5) from the stored 5x5 runs (T90 = second smallest of the ten trusted times); 10 for N, R, E at eta = 16
  (ga)    neighbouring lattice sizes 6->8, 8->10, 10->16, runs with the Bell pair: M = largest |mean over the realisations of the paired difference|
          over the output times Jt <= t_long;  M <= 0.01 "겹친다", <= 0.02 "0.02 안에서 같다", else "다르다"                       (3 x 3 cells)
  (na)    each lattice against the exact 5x5 values at the times with an exact value, Jt <= t_long:
          M <= 0.02 "0.02 안에서 같다", <= 0.05 "0.05 안", else "다르다"                                                          (4 x 3 cells)
  (da)    realisations in the resonant range: |h| < 4.5 at the neighbour of the pair that is an edge site on 5x5 (the site right of b).
          D_r = max_t |f(PEPS; r, t) - f(exact 5x5; r, t)| (Jt <= t_long).  "공명 범위의 실현이 낸다" if every D_r of the resonant realisations is
          larger than every D_r of the others and M of the others alone is <= 0.02; else "아니다"                                 (4 x 3 cells)
  (ra)    largest lattice, echo and reversal: mean with the Bell pair > 1/2 at every output time Jt <= t_long and mean of the controls < 1/2 at
          every output time from pi/2 on -> "Jt = 10까지 ½ 위에 둔다", else "아니다" with the first time at which it fails;
          value at Jt = t_long against the exact 5x5 mean: |difference| <= 0.02 "같다", <= 0.05 "0.05 안", else "다르다"
  checks  1 landscape of the new runs = that of the stored runs of the same lattice (end time 4)          (1e-12)
          2 pair state at t = 0                                                                         (1e-8)
          3 new runs against the stored runs of end time 4 at the common output times: |difference of f_phi|  (0.002)
          4 BP not converged: share of the read-outs of a cell (lattice, kind of run, read-out)          (0.01)
Undefined loop-corrected states are dropped pairwise; a cell in which more than 5 % are dropped is "평가할 수 없다".
The frozen analysis of the strength sweep (etapulse_test, with the modules it reuses) supplies the loaders, the errors on 5x5 and the paired statistic.

  python scripts/longwin_test.py --part selfcheck     helpers; stored runs reproduce the eta = 16 tables of the strength sweep (Jt <= 4) and the
                                                      design table of the stored 6x6 runs at eta = 8 against exact 5x5 (Jt <= 10)
  python scripts/longwin_test.py --part test          -> data/peps_longwin/analysis/
env (rehearsal and pipeline tests only): LW_PROOT, LW_BIG, LW_REHEARSAL=1, and those of the reused modules (EP_*, PPT_*)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import etapulse_test as T  # noqa: E402  (frozen 2026-11-27; imports peps_pulse_test, l5pulse_test, sizepulse_test)

A, B, S = T.A, T.B, T.S
LROOT = Path(os.environ.get("LW_PROOT", ROOT / "data/peps_longwin"))
AN = LROOT / "analysis"
REHEARSAL = os.environ.get("LW_REHEARSAL", "0") == "1"
ETA = 16.0
BIG = [int(x) for x in os.environ.get("LW_BIG", "6 8 10 16").split()]
LINKS = list(zip(BIG[:-1], BIG[1:]))
LTOP = BIG[-1]
PROT, BELLS, RS, RS5, PI2 = A.PROT, A.BELLS, A.RS, T.RS5, A.PI2
T_END, T_OLD = 10.0, 4.0
RES_H, REST_MAX, END_LEVELS = 4.5, 0.02, (0.02, 0.05)
LIM_U, LIM_T0, LIM_OLD, LIM_BP = 1e-12, 1e-8, 2e-3, 0.01
LW5_MAX = 5e-4
NA = S.NA
RES_YES, RES_NO = "공명 범위의 실현이 낸다", "아니다"
NOKEEP = "아니다"
END_SAME, END_05, END_DIFF = "같다", "0.05 안", "다르다"


def keep_name(tl: float) -> str:
    return f"Jt = {tl:g}까지 ½ 위에 둔다"


# ----------------------------------------------------------------------------- helpers
def ranges(t, tl) -> dict:
    """Selections of times: the whole range Jt <= t_long, the part known before (Jt <= 4) and the new part (4 < Jt <= t_long)."""
    t = np.asarray(t, float)
    return {"all": t <= tl + 1e-9, "old": t <= min(T_OLD, tl) + 1e-9, "new": (t > T_OLD + 1e-9) & (t <= tl + 1e-9)}


def stat(a, b, t, sel) -> dict:
    """Paired statistic of a - b (arrays realisation x time) on the selected times; the frozen function of 2026-11-27 does the arithmetic."""
    sel = np.asarray(sel, bool)
    if int(sel.sum()) == 0:
        return {"n": 0, "M": np.nan, "t_at": np.nan, "mean_at": np.nan, "se_at": np.nan, "single_max": np.nan, "frac_nan": np.nan}
    s = S.diff_stats(np.asarray(a, float)[:, sel], np.asarray(b, float)[:, sel])
    return {"n": int(sel.sum()), "M": s["M"], "t_at": float(np.asarray(t, float)[sel][s["k"]]) if s["k"] >= 0 else np.nan, "mean_at": s["mean_at"], "se_at": s["se_at"],
            "single_max": s["single_max"], "frac_nan": s["frac_nan"]}


def end_label(d: float) -> str:
    if not np.isfinite(d):
        return NA
    return END_SAME if abs(d) <= END_LEVELS[0] else (END_05 if abs(d) <= END_LEVELS[1] else END_DIFF)


def resonant_label(D, res_mask, M_rest, frac_nan_rest) -> str:
    """(da): the resonant realisations have the largest D_r (every one of them above every other realisation) and the others alone give M <= 0.02."""
    D, res_mask = np.asarray(D, float), np.asarray(res_mask, bool)
    if (not np.isfinite(D).all()) or (not res_mask.any()) or res_mask.all() or (not np.isfinite(M_rest)) or frac_nan_rest > S.NAN_MAX:
        return NA
    return RES_YES if (D[res_mask].min() > D[~res_mask].max() and M_rest <= REST_MAX) else RES_NO


def keep_label(t, mean_bell, mean_ctl, frac_nan, tl) -> tuple:
    """(ra): label and the first time at which the condition fails (nan if it never fails)."""
    t, mb, mc = np.asarray(t, float), np.asarray(mean_bell, float), np.asarray(mean_ctl, float)
    bad = ~(mb > 0.5) | ((t >= PI2 - 1e-9) & ~(mc < 0.5))
    first = float(t[np.flatnonzero(bad)[0]]) if bad.any() else np.nan
    if frac_nan > S.NAN_MAX:
        return NA, first
    return (keep_name(tl) if not bad.any() else NOKEEP), first


def nmean(x, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(np.asarray(x, float), axis=axis)


def tlong_table(E5, eta, rs5) -> dict:
    """t_long per read-out and the trusted times on 5x5 it comes from."""
    out = {}
    for P in PROT:
        v = np.array([E5[(eta, r)][P]["T5"] for r in rs5])
        out[P] = {"T90_5": T.t90(v), "t_long": min(T_END, T.t90(v)), "T5": v}
    return out


def resonant_set(X5, rs5) -> tuple:
    """Realisations whose neighbour of the pair that is an edge site on 5x5 has |h| < RES_H, and the field at that site."""
    s = S.edge_site5()
    h = {r: float(np.asarray(X5[("Phi+", r)]["z"]["h_field"], float)[s]) for r in rs5}
    return [r for r in rs5 if abs(h[r]) < RES_H], h


# ----------------------------------------------------------------------------- readings (functions of loaded runs; PB[(L, bell, r)], X5[(bell, r)])
def reading_links(PB, links, tl, rs, bell="Phi+") -> list:
    t = PB[(links[0][0], bell, rs[0])]["t"]
    rows = []
    for P in PROT:
        rg = ranges(t, tl[P])
        for La, Lb in links:
            a = np.array([PB[(La, bell, r)]["f"][P] for r in rs])
            b = np.array([PB[(Lb, bell, r)]["f"][P] for r in rs])
            st = {k: stat(b, a, t, sel) for k, sel in rg.items()}
            m = st["all"]
            rows.append({"bell": bell, "protocol": P, "link": f"{La}->{Lb}", "t_long": tl[P], "n_times": m["n"], "M": m["M"], "t_at_M": m["t_at"], "mean_at_M": m["mean_at"], "se_at_M": m["se_at"],
                         "single_max": m["single_max"], "frac_nan": m["frac_nan"], "label": S.label_ga(m["M"], m["frac_nan"]) if m["n"] else NA,
                         "n_times_old": st["old"]["n"], "M_old": st["old"]["M"], "n_times_new": st["new"]["n"], "M_new": st["new"]["M"], "t_at_M_new": st["new"]["t_at"],
                         "single_max_new": st["new"]["single_max"]})
    return rows


def reading_exact5(PB, X5, big, tl, rs5) -> list:
    rows = []
    for P in PROT:
        G = X5[("Phi+", rs5[0])]["t"][P]
        G = G[G <= tl[P] + 1e-9]
        rg = ranges(G, tl[P])
        x = np.array([[B.xat(X5[("Phi+", r)], P, ts) for ts in G] for r in rs5])
        for L in big:
            a = np.array([S.vals(PB[(L, "Phi+", r)], P, G) for r in rs5])
            st = {k: stat(a, x, G, sel) for k, sel in rg.items()}
            m = st["all"]
            rows.append({"L": L, "protocol": P, "t_long": tl[P], "n_times": m["n"], "M": m["M"], "t_at_M": m["t_at"], "mean_at_M": m["mean_at"], "se_at_M": m["se_at"], "single_max": m["single_max"],
                         "frac_nan": m["frac_nan"], "label": S.label_na(m["M"], m["frac_nan"]) if m["n"] else NA,
                         "n_times_old": st["old"]["n"], "M_old": st["old"]["M"], "n_times_new": st["new"]["n"], "M_new": st["new"]["M"], "t_at_M_new": st["new"]["t_at"],
                         "single_max_new": st["new"]["single_max"]})
    return rows


def reading_resonant(PB, X5, big, tl, rs5) -> tuple:
    res, h = resonant_set(X5, rs5)
    mask = np.array([r in res for r in rs5])
    rows, per = [], []
    for P in PROT:
        G = X5[("Phi+", rs5[0])]["t"][P]
        G = G[G <= tl[P] + 1e-9]
        x = np.array([[B.xat(X5[("Phi+", r)], P, ts) for ts in G] for r in rs5])
        for L in big:
            a = np.array([S.vals(PB[(L, "Phi+", r)], P, G) for r in rs5])
            d = a - x
            D, tD, sD = [], [], []
            for i, r in enumerate(rs5):
                if np.isfinite(d[i]).any():
                    k = int(np.nanargmax(np.abs(d[i])))
                    D.append(float(abs(d[i, k]))); tD.append(float(G[k])); sD.append(float(d[i, k]))
                else:
                    D.append(np.nan); tD.append(np.nan); sD.append(np.nan)
                per.append({"L": L, "protocol": P, "r": r, "h_edge": h[r], "resonant": bool(mask[i]), "D": D[-1], "t_at_D": tD[-1], "diff_at_D": sD[-1], "n_undefined": int((~np.isfinite(d[i])).sum())})
            D = np.array(D)
            whole = stat(a, x, G, np.ones(len(G), bool))
            rest = stat(a[~mask], x[~mask], G, np.ones(len(G), bool)) if (~mask).any() else {"M": np.nan, "t_at": np.nan, "frac_nan": np.nan, "single_max": np.nan}
            only = stat(a[mask], x[mask], G, np.ones(len(G), bool)) if mask.any() else {"M": np.nan, "t_at": np.nan, "frac_nan": np.nan, "single_max": np.nan}
            order = [int(rs5[i]) for i in np.argsort(-np.where(np.isfinite(D), D, -1.0), kind="stable")]
            rows.append({"L": L, "protocol": P, "t_long": tl[P], "n_times": len(G), "resonant": " ".join(str(r) for r in res), "n_resonant": len(res), "largest_D": " ".join(str(r) for r in order[:max(len(res), 1)]),
                         "D_min_resonant": float(np.nanmin(D[mask])) if mask.any() else np.nan, "D_max_others": float(np.nanmax(D[~mask])) if (~mask).any() else np.nan,
                         "M_all": whole["M"], "M_others": rest["M"], "t_at_M_others": rest["t_at"], "M_resonant_only": only["M"], "frac_nan_others": rest["frac_nan"],
                         "label": resonant_label(D, mask, rest["M"], rest["frac_nan"] if np.isfinite(rest["frac_nan"]) else 1.0)})
    return rows, per


def reading_keep(PB, X5, big, tl, rs, rs5, X4=None, t4=None) -> list:
    rows = []
    for L in big:
        t = PB[(L, "Phi+", rs[0])]["t"]
        for P in "RE":
            sel = t <= tl[P] + 1e-9
            tt = t[sel]
            fb = np.array([PB[(L, "Phi+", r)]["f"][P] for r in rs])[:, sel]
            fc = np.array([PB[(L, "none", r)]["f"][P] for r in rs])[:, sel]
            frac = max(float((~np.isfinite(fb)).mean()), float((~np.isfinite(fc)).mean()))
            mb, mc = nmean(fb), nmean(fc)
            label, first = keep_label(tt, mb, mc, frac, tl[P])
            late = tt >= PI2 - 1e-9
            kb = int(np.nanargmin(mb))
            G = X5[("Phi+", rs5[0])]["t"][P]
            te = float(G[G <= tl[P] + 1e-9].max())
            a = np.array([S.vals(PB[(L, "Phi+", r)], P, np.array([te])) for r in rs5])
            x = np.array([[B.xat(X5[("Phi+", r)], P, te)] for r in rs5])
            e = stat(a, x, np.array([te]), np.array([True]))
            rec = {"L": L, "top": bool(L == big[-1]), "protocol": P, "t_long": tl[P], "n_times": int(sel.sum()), "bell_mean_min": float(mb[kb]), "t_at_bell_min": float(tt[kb]),
                   "ctl_mean_max_from_pi2": float(np.nanmax(mc[late])), "t_at_ctl_max": float(tt[late][int(np.nanargmax(mc[late]))]), "ctl_mean_max_before_pi2": float(np.nanmax(mc[~late])) if (~late).any() else np.nan,
                   "first_fail_t": first, "frac_nan": frac, "label": label, "t_end": te, "bell_mean_end": float(nmean(a)[0]), "n_above_end": int((a[:, 0] > 0.5).sum()), "n_end": len(rs5),
                   "exact5_mean_end": float(x.mean()), "diff_end": e["mean_at"], "se_diff_end": e["se_at"], "end_label": end_label(e["mean_at"])}
            if X4 is not None:
                s4 = t4 <= tl[P] + 1e-9
                l4 = t4[s4] >= PI2 - 1e-9
                m4b = np.mean([X4[("Phi+", r)]["f"][P] for r in rs], axis=0)[s4]
                m4c = np.mean([X4[("none", r)]["f"][P] for r in rs], axis=0)[s4]
                rec.update({"exact4_bell_mean_min": float(m4b.min()), "exact4_ctl_mean_max_from_pi2": float(m4c[l4].max()), "exact4_bell_mean_end": float(m4b[-1])})
            rows.append(rec)
    return rows


# ----------------------------------------------------------------------------- parts
def selfcheck():
    t = np.array([0.4, 1.6, 4.0, 4.2, 9.8, 10.0])
    rg = ranges(t, 10.0)
    assert list(rg["all"]) == [True] * 6 and list(rg["old"]) == [True, True, True, False, False, False] and list(rg["new"]) == [False, False, False, True, True, True]
    assert list(ranges(t, 4.0)["new"]) == [False] * 6 and list(ranges(t, 3.0)["all"]) == [True, True, False, False, False, False]
    a, b = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, np.nan]]), np.array([[0.5, 2.0, 1.0], [0.5, 2.0, 5.0]])
    s = stat(a, b, np.array([1.0, 2.0, 3.0]), np.array([True, True, True]))
    assert abs(s["M"] - 2.0) < 1e-12 and s["t_at"] == 3.0 and abs(s["frac_nan"] - 1 / 6) < 1e-12 and stat(a, b, t[:3], np.zeros(3, bool))["n"] == 0
    assert end_label(0.02) == END_SAME and end_label(-0.0201) == END_05 and end_label(0.05) == END_05 and end_label(-0.051) == END_DIFF and end_label(np.nan) == NA
    m = np.array([True, False, True, False, False])
    assert resonant_label([0.2, 0.05, 0.1, 0.01, 0.09], m, 0.015, 0.0) == RES_YES
    assert resonant_label([0.2, 0.05, 0.1, 0.01, 0.11], m, 0.015, 0.0) == RES_NO          # another realisation has a larger D than a resonant one
    assert resonant_label([0.2, 0.05, 0.1, 0.01, 0.09], m, 0.0201, 0.0) == RES_NO         # the others alone exceed 0.02
    assert resonant_label([0.2, 0.05, 0.1, 0.01, 0.1], m, 0.015, 0.0) == RES_NO           # a tie is not "larger"
    assert resonant_label([0.2, np.nan, 0.1, 0.01, 0.09], m, 0.015, 0.0) == NA and resonant_label([0.2, 0.05], [True, True], np.nan, 0.0) == NA
    assert resonant_label([0.2, 0.05, 0.1, 0.01, 0.09], m, 0.015, 0.06) == NA
    tt = np.array([0.8, PI2, 2.0, 10.0])
    lab, first = keep_label(tt, [0.9, 0.8, 0.7, 0.6], [0.6, 0.45, 0.4, 0.3], 0.0, 10.0)
    assert lab == "Jt = 10까지 ½ 위에 둔다" and np.isnan(first)                             # a control above 1/2 before pi/2 does not count
    assert keep_label(tt, [0.9, 0.8, 0.5, 0.6], [0.6, 0.45, 0.4, 0.3], 0.0, 10.0) == (NOKEEP, 2.0)       # exactly 1/2 is not above
    assert keep_label(tt, [0.9, 0.8, 0.7, 0.6], [0.6, 0.5, 0.4, 0.3], 0.0, 10.0) == (NOKEEP, PI2)
    assert keep_label(tt, [0.9, 0.8, 0.7, 0.6], [0.6, 0.45, 0.4, 0.3], 0.06, 10.0)[0] == NA
    print("selfcheck: helper functions pass")
    if A.JU != 1.0 or REHEARSAL:
        print("selfcheck: rehearsal settings - the comparisons with the stored tables are skipped")
        return
    rs, big = list(range(10)), [6, 8, 10, 16]
    links = list(zip(big[:-1], big[1:]))
    # (1) the stored runs of end time 4 at eta = 16 reproduce the tables of the strength sweep (links and exact 5x5 inside Jt <= 4)
    PO = {(L, b, r): T.load_peps(L, ETA, b, r) for L in big for b in ("Phi+",) for r in rs}
    X5 = {(b, r): T.load_exact5(ETA, b, r) for b in BELLS for r in rs}
    tl4 = {P: T_OLD for P in PROT}
    lk = pd.DataFrame(reading_links(PO, links, tl4, rs))
    ref = pd.read_csv(ROOT / "data/peps_etapulse/analysis/readD_links.csv")
    ref = ref[ref.eta == ETA].set_index(["link", "protocol"])
    assert (ref.t_cmp == T_OLD).all()
    d1 = max(abs(x.M - ref.loc[(x.link, x.protocol), "M"]) for x in lk.itertuples())
    assert all(x.label == ref.loc[(x.link, x.protocol), "label"] for x in lk.itertuples()) and (lk.n_times_new == 0).all()
    x5 = pd.DataFrame(reading_exact5(PO, X5, big, tl4, rs))
    ref = pd.read_csv(ROOT / "data/peps_etapulse/analysis/readD_exact5.csv")
    ref = ref[ref.eta == ETA].set_index(["L", "protocol"])
    d2 = max(abs(x.M - ref.loc[(x.L, x.protocol), "M"]) for x in x5.itertuples())
    assert all(x.label == ref.loc[(x.L, x.protocol), "label"] for x in x5.itertuples())
    # (2) the stored 6x6 runs of end time 10 at eta = 8 against the exact 5x5 values of the long window reproduce the design table
    P6 = {(6, "Phi+", r): T.load_peps(6, 8.0, "Phi+", r, root=T.P4OLD) for r in rs}
    X58 = {("Phi+", r): T.load_exact5(8.0, "Phi+", r) for r in rs}
    assert abs(P6[(6, "Phi+", 0)]["t"][-1] - T_END) < 1e-9 and abs(X58[("Phi+", 0)]["t"]["N"][-1] - T_END) < 1e-9
    s8 = pd.DataFrame(reading_exact5(P6, X58, [6], {P: T_END for P in PROT}, rs)).set_index("protocol")
    ref = pd.read_csv(ROOT / "data/peps_longwin/design/existing_six8.csv")
    ref = ref[ref.range == "Jt <= 10"].set_index("protocol")
    d3 = max(max(abs(s8.loc[P, "M"] - ref.loc[P, "M"]), abs(s8.loc[P, "single_max"] - ref.loc[P, "single_max"])) for P in PROT)
    # (3) the resonant set and t_long at eta = 16
    res, h = resonant_set(X5, rs)
    P5 = {(ETA, r): T.load_peps(5, ETA, "Phi+", r) for r in rs}
    E5 = T.trusted5(P5, {(ETA, b, r): X5[(b, r)] for b in ("Phi+",) for r in rs}, [ETA], rs)
    tl = tlong_table(E5, ETA, rs)
    print(f"selfcheck: stored runs against the earlier tables - links (eta = 16, Jt <= 4) {d1:.1e}; against exact 5x5 (eta = 16, Jt <= 4) {d2:.1e}; "
          f"stored 6x6 at eta = 8 against exact 5x5 (Jt <= 10) {d3:.1e}; resonant realisations {res}; t_long " + " / ".join(f"{tl[P]['t_long']:g}" for P in PROT))
    assert max(d1, d2, d3) < 1e-12 and res == [0, 5, 8] and all(tl[P]["t_long"] == T_END for P in PROT)


def test():
    AN.mkdir(parents=True, exist_ok=True)
    # ---------------- load
    PB = {(L, b, r): T.load_peps(L, ETA, b, r, root=LROOT) for L in BIG for b in BELLS for r in RS}                  # the new runs (end time 10)
    tw = PB[(BIG[0], "Phi+", RS[0])]["t"]
    assert all(len(v["t"]) == len(tw) and np.abs(v["t"] - tw).max() < 1e-12 for v in PB.values()) and abs(tw[-1] - T_END) < 1e-9
    assert all(abs(float(v["meta"]["tmax"]) - T_END) < 1e-9 and abs(float(v["meta"]["eta"]) - ETA) < 1e-12 for v in PB.values())
    assert all(v["rho"][P].shape[0] == len(tw) for v in PB.values() for P in PROT)                                    # the echo at every output time
    PO = {(L, b, r): T.load_peps(L, ETA, b, r) for L in BIG for b in BELLS for r in RS}                               # the stored runs (end time 4)
    to = PO[(BIG[0], "Phi+", RS[0])]["t"]
    assert all(len(v["t"]) == len(to) and np.abs(v["t"] - to).max() < 1e-12 for v in PO.values()) and abs(to[-1] - T_OLD) < 1e-9
    io = T.index_in(tw, to)
    P4 = {(b, r): T.load_peps(4, ETA, b, r) for b in BELLS for r in RS}
    t4 = P4[("Phi+", RS[0])]["t"]
    assert len(t4) == len(tw) and np.abs(t4 - tw).max() < 1e-12
    X4 = {k: T.load_exact4(ETA, k[0], k[1], t4) for k in P4}
    P5 = {(ETA, r): T.load_peps(5, ETA, "Phi+", r) for r in RS5}
    X5 = {(b, r): T.load_exact5(ETA, b, r) for b in BELLS for r in RS5}
    for b in BELLS:
        for P in PROT:
            g = X5[(b, RS5[0])]["t"][P]
            assert all(len(X5[(b, r)]["t"][P]) == len(g) and np.abs(X5[(b, r)]["t"][P] - g).max() < 1e-12 for r in RS5)
    E5 = T.trusted5(P5, {(ETA, "Phi+", r): X5[("Phi+", r)] for r in RS5}, [ETA], RS5)
    TLX = tlong_table(E5, ETA, RS5)
    tl = {P: TLX[P]["t_long"] for P in PROT}
    TL = pd.DataFrame([{"protocol": P, "T90_5": TLX[P]["T90_5"], "t_long": tl[P], "n_runs_5": len(RS5), "n_to_window_end": int((TLX[P]["T5"] >= X5[("Phi+", RS5[0])]["t"][P][-1] - 1e-9).sum()),
                        "T5_by_run": " ".join(f"{x:g}" for x in TLX[P]["T5"]), "n_output_times": int((tw <= tl[P] + 1e-9).sum()), "n_exact_times": int((X5[("Phi+", RS5[0])]["t"][P] <= tl[P] + 1e-9).sum())} for P in PROT])
    TL.to_csv(AN / "tlong.csv", index=False)

    # ---------------- checks
    chk = []
    du = 0.0
    for k, v in PB.items():                                                                                           # 1 landscape
        o = PO[k]
        for name in ("h_field", "u_field", "J_bond"):
            du = max(du, float(np.abs(np.asarray(v["z"][name], float) - np.asarray(o["z"][name], float)).max()))
    chk.append({"check": "1 landscape of the new runs against the stored runs of the same lattice", "value": du, "limit": LIM_U, "passed": du <= LIM_U})
    d0 = max(float(np.abs(np.asarray(v["z"]["rho_bp_t0"]) - S.target_t0(v["bell"])).max()) for v in PB.values())
    chk.append({"check": "2 pair state at t = 0", "value": d0, "limit": LIM_T0, "passed": d0 <= LIM_T0})
    rows = []
    for (L, b, r), v in PB.items():                                                                                   # 3 against the stored runs
        o = PO[(L, b, r)]
        for P in PROT:
            d = np.abs(v["f"][P][io] - o["f"][P])
            ok = np.isfinite(d)
            j = int(np.nanargmax(d)) if ok.any() else -1
            early = to <= 2.0 + 1e-9
            rows.append({"L": L, "bell": b, "r": r, "protocol": P, "n_common": len(to), "n_skipped": int((~ok).sum()), "max_abs_df": float(d[j]) if j >= 0 else np.nan, "t_at_max": float(to[j]) if j >= 0 else np.nan,
                         "max_abs_df_to_2": float(np.nanmax(d[early])) if ok[early].any() else np.nan, "max_abs_df_after_2": float(np.nanmax(d[~early])) if ok[~early].any() else np.nan})
    C3 = pd.DataFrame(rows)
    C3.to_csv(AN / "check3.csv", index=False)
    d3 = float(C3.max_abs_df.max())
    chk.append({"check": f"3 new runs against the stored runs of end time {T_OLD:g} at the {len(to)} common output times: largest |difference of f_phi|", "value": d3, "limit": LIM_OLD, "passed": d3 <= LIM_OLD})
    cells = {}
    for (L, b, r), v in PB.items():
        for P in PROT:
            c = cells.setdefault((L, b, P), [0, 0, 0])
            c[0] += len(v["t"]); c[1] += int((~v["conv"][P]).sum()); c[2] += int((~v["defined"][P]).sum())
    RO = pd.DataFrame([{"L": k[0], "bell": k[1], "protocol": k[2], "readouts": c[0], "bp_unconverged": c[1], "undefined": c[2]} for k, c in sorted(cells.items())])
    RO.to_csv(AN / "readouts.csv", index=False)
    sh = float((RO.bp_unconverged / RO.readouts).max())
    chk.append({"check": "4 BP not converged: largest share of the read-outs of a cell", "value": sh, "limit": LIM_BP, "passed": sh <= LIM_BP})
    chk.append({"check": "undefined loop-corrected states (count; no limit)", "value": float(RO.undefined.sum()), "limit": np.nan, "passed": True})
    chk.append({"check": "read-outs of f_phi compared with the stored runs that were skipped as undefined (count; no limit)", "value": float(C3.n_skipped.sum()), "limit": np.nan, "passed": True})
    CK = pd.DataFrame(chk)
    CK.to_csv(AN / "checks.csv", index=False)
    checks_ok = bool(CK.passed.all())

    # ---------------- per run
    s_edge = S.edge_site5()
    h5 = {r: float(np.asarray(X5[("Phi+", r)]["z"]["h_field"], float)[s_edge]) for r in RS5}
    rows = []
    for (L, b, r), v in PB.items():
        m = v["meta"]
        row = {"L": L, "bell": b, "r": r, "h_edge_5x5": h5.get(r, np.nan), "wall_min": m["wall_seconds"] / 60, "sec_forward": m["seconds_forward"], "sec_N": m["seconds_N"], "sec_R": m["seconds_R"], "sec_E": m["seconds_E"],
               "steps_forward": m["steps_forward"], "steps_echo": m["steps_echo_branches"], "max_bond": int(m["max_bond"]), "t_rule_N_R1": v["rule"]["N_R1"], "t_rule_N_R2": v["rule"]["N_R2"]}
        for P in PROT:
            row.update({f"t_rule_{P}": v["rule"][P], f"cum_end_{P}": float(v["cum"][P][-1]), f"bl_max_{P}": float(np.nanmax(v["bl"][P])), f"n_undefined_{P}": int((~v["defined"][P]).sum()),
                        f"n_bp_unconverged_{P}": int((~v["conv"][P]).sum()), f"f_{P}_080": A.at(tw, v["f"][P], 0.8), f"f_{P}_pi2": A.at(tw, v["f"][P], PI2), f"f_{P}_4": A.at(tw, v["f"][P], T_OLD),
                        f"f_{P}_10": A.at(tw, v["f"][P], T_END)})
        rows.append(row)
    PR = pd.DataFrame(rows)
    PR.to_csv(AN / "perrun.csv", index=False)

    # ---------------- (ga) neighbouring sizes
    LK = pd.DataFrame(reading_links(PB, LINKS, tl, RS))
    LK.to_csv(AN / "readA_links.csv", index=False)
    LKC = pd.DataFrame(reading_links(PB, LINKS, tl, RS, bell="none")).drop(columns=["label"])                         # the controls: no verdict
    LKC.to_csv(AN / "readA_links_control.csv", index=False)

    # ---------------- (na) against exact 5x5
    X5T = pd.DataFrame(reading_exact5(PB, X5, BIG, tl, RS5))
    X5T.to_csv(AN / "readB_exact5.csv", index=False)

    # ---------------- (da) the realisations in the resonant range
    rc, per = reading_resonant(PB, X5, BIG, tl, RS5)
    RC = pd.DataFrame(rc)
    RC.to_csv(AN / "readC_resonant.csv", index=False)
    pd.DataFrame(per).to_csv(AN / "readC_perreal.csv", index=False)

    # ---------------- (ra) above 1/2 up to the end
    X4k = {(b, r): X4[(b, r)] for b in BELLS for r in RS}
    KP = pd.DataFrame(reading_keep(PB, X5, BIG, tl, RS, RS5, X4=X4k, t4=t4))
    KP.to_csv(AN / "readD_keep.csv", index=False)
    top = KP[KP.top].set_index("protocol")

    # ---------------- context (no verdict): the stored 5x5 PEPS and the exact 4x4 values against the exact 5x5 values on the same ranges
    rows = []
    for P in PROT:
        G = X5[("Phi+", RS5[0])]["t"][P]
        G = G[G <= tl[P] + 1e-9]
        rg = ranges(G, tl[P])
        x = np.array([[B.xat(X5[("Phi+", r)], P, ts) for ts in G] for r in RS5])
        for name, arr in (("PEPS 5x5 (stored)", np.array([S.vals(P5[(ETA, r)], P, G) for r in RS5])), ("PEPS 4x4 (stored)", np.array([S.vals(P4[("Phi+", r)], P, G) for r in RS5])),
                          ("exact 4x4", np.array([[A.at(t4, X4[("Phi+", r)]["f"][P], ts) for ts in G] for r in RS5]))):
            st = {k: stat(arr, x, G, sel) for k, sel in rg.items()}
            rows.append({"source": name, "protocol": P, "n_times": st["all"]["n"], "M": st["all"]["M"], "t_at_M": st["all"]["t_at"], "single_max": st["all"]["single_max"], "M_old": st["old"]["M"], "M_new": st["new"]["M"],
                         "single_max_new": st["new"]["single_max"]})
    CX = pd.DataFrame(rows)
    CX.to_csv(AN / "context_exact5.csv", index=False)

    # ---------------- curves (means over the realisations)
    rows = []

    def add(src, L, b, P, t, arr):
        arr = np.asarray(arr, float)
        n = np.isfinite(arr).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = np.nanmean(arr, axis=0)
            se = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1)) if arr.shape[0] > 1 else np.full(arr.shape[1], np.nan)
            above = (arr > 0.5).sum(0)
        for j, x in enumerate(t):
            rows.append({"source": src, "L": L, "bell": b, "protocol": P, "t": float(x), "mean": float(m[j]), "se": float(se[j]), "n": int(n[j]), "n_above_half": int(above[j])})

    for P in PROT:
        for b in BELLS:
            add("exact", 4, b, P, t4, [X4[(b, r)]["f"][P] for r in RS])
            add("peps", 4, b, P, t4, [P4[(b, r)]["f"][P] for r in RS])
            add("exact", 5, b, P, X5[(b, RS5[0])]["t"][P], [X5[(b, r)]["f"][P] for r in RS5])
            for L in BIG:
                add("peps", L, b, P, tw, [PB[(L, b, r)]["f"][P] for r in RS])
                add("peps_stored_tmax4", L, b, P, to, [PO[(L, b, r)]["f"][P] for r in RS])
        add("peps", 5, "Phi+", P, P5[(ETA, RS5[0])]["t"], [P5[(ETA, r)]["f"][P] for r in RS5])
    pd.DataFrame(rows).to_csv(AN / "curves.csv", index=False)

    # ---------------- verdicts and expectations
    ver = [{"reading": "(가) 이웃한 크기끼리", "labels": json.dumps(LK.label.value_counts().to_dict(), ensure_ascii=False)},
           {"reading": "(나) 정확한 5×5 값과", "labels": json.dumps(X5T.label.value_counts().to_dict(), ensure_ascii=False)},
           {"reading": "(다) 공명 범위의 실현", "labels": json.dumps(RC.label.value_counts().to_dict(), ensure_ascii=False)},
           {"reading": f"(라) {LTOP}×{LTOP}: ½ 위에 두는가", "labels": json.dumps({P: top.loc[P, "label"] for P in "RE"}, ensure_ascii=False)},
           {"reading": f"(라) {LTOP}×{LTOP}: 끝 시각의 값", "labels": json.dumps({P: top.loc[P, "end_label"] for P in "RE"}, ensure_ascii=False)}]
    VER = pd.DataFrame(ver)
    VER.to_csv(AN / "verdicts.csv", index=False)

    n_ov = int((LK.label == "겹친다").sum())
    n_df = int((X5T.label == "다르다").sum())
    nr = X5T[X5T.protocol.isin(["N", "R"])]
    n_nr = int((nr.label == "0.02 안에서 같다").sum())
    n_res = int((RC.label == RES_YES).sum())
    need3 = 8 if len(RC) == 12 else int(math.ceil(len(RC) * 2 / 3 - 1e-9))
    okv = lambda c: "맞음" if c else "어긋남"
    exp = [{"id": "LW1", "expectation": f"(가) {len(LK)}칸 모두 '겹친다'", "observed": f"{n_ov}/{len(LK)}", "verdict": okv(n_ov == len(LK))},
           {"id": "LW2a", "expectation": "(나) '다르다'는 없다", "observed": f"다르다 {n_df}/{len(X5T)}", "verdict": okv(n_df == 0)},
           {"id": "LW2b", "expectation": f"(나) 펄스 없음과 역진화의 {len(nr)}칸은 '0.02 안에서 같다'", "observed": f"{n_nr}/{len(nr)}", "verdict": okv(n_nr == len(nr))},
           {"id": "LW3", "expectation": f"(다) {len(RC)}칸 가운데 {need3}칸 이상이 '{RES_YES}'", "observed": f"{n_res}/{len(RC)}", "verdict": okv(n_res >= need3)},
           {"id": "LW4a", "expectation": f"(라) echo는 '{keep_name(tl['E'])}'", "observed": str(top.loc["E", "label"]), "verdict": okv(top.loc["E", "label"] == keep_name(tl["E"]))},
           {"id": "LW4b", "expectation": "(라) echo의 끝 시각의 값은 정확한 5×5와 0.05 안", "observed": f"{top.loc['E', 'diff_end']:+.4f} ({top.loc['E', 'end_label']})", "verdict": okv(top.loc["E", "end_label"] in (END_SAME, END_05))},
           {"id": "LW4c", "expectation": f"(라) 역진화도 '{keep_name(tl['R'])}'", "observed": str(top.loc["R", "label"]), "verdict": okv(top.loc["R", "label"] == keep_name(tl["R"]))},
           {"id": "LW5", "expectation": f"점검 3의 값은 {LW5_MAX:g} 이하", "observed": f"{d3:.2e}", "verdict": okv(d3 <= LW5_MAX)}]
    EX = pd.DataFrame(exp)
    EX.to_csv(AN / "expectations.csv", index=False)

    # ---------------- summary
    def md(df, fmt="{:.4g}"):
        df = df.copy()
        head = "| " + " | ".join(str(c) for c in df.columns) + " |\n|" + "---|" * len(df.columns)
        body = "\n".join("| " + " | ".join((fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)).replace("|", "/") for v in row) + " |" for row in df.itertuples(index=False))
        return head + "\n" + body

    lines = ["# 큰 격자의 긴 창: 미리 정한 읽기", "",
             f"runs: {len(PB)} new (lattices {' '.join(str(L) for L in BIG)}; realisations {len(RS)}; with exact 5x5 values {len(RS5)}); coupling {A.JU:g}; eta = {ETA:g}; folder {LROOT.name}"
             + ("; REHEARSAL (not a result)" if REHEARSAL else ""), "",
             "## 점검", "", md(CK, fmt="{:.2e}"), "", f"모든 점검 통과: {'예' if checks_ok else '아니오 — 읽기를 결과로 쓰기 전에 알린다'}", "",
             "## 값을 견주는 범위", "", md(TL.drop(columns=["T5_by_run"])), "",
             "## (가) 이웃한 크기끼리", "", md(LK[["protocol", "link", "n_times", "M", "t_at_M", "single_max", "M_old", "M_new", "frac_nan", "label"]]), "",
             "## (나) 정확한 5×5 값과", "", md(X5T[["L", "protocol", "n_times", "M", "t_at_M", "single_max", "M_old", "M_new", "frac_nan", "label"]]), "",
             "## (다) 공명 범위의 실현", "", md(RC[["L", "protocol", "resonant", "largest_D", "D_min_resonant", "D_max_others", "M_all", "M_others", "label"]]), "",
             "## (라) ½ 위에 두는가", "", md(KP[["L", "top", "protocol", "bell_mean_min", "t_at_bell_min", "ctl_mean_max_from_pi2", "first_fail_t", "label", "bell_mean_end", "exact5_mean_end", "diff_end", "end_label"]]), "",
             "## 판정", "", md(VER), "", "## 사전 예상", "", md(EX), ""]
    (AN / "summary.md").write_text("\n".join(lines))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    print(CK.to_string(index=False))
    print("\nt_long:", {P: tl[P] for P in PROT})
    print("\n(ga)\n", LK[["protocol", "link", "n_times", "M", "t_at_M", "M_new", "label"]].round(6).to_string(index=False))
    print("\n(na)\n", X5T[["L", "protocol", "n_times", "M", "t_at_M", "single_max", "M_new", "label"]].round(5).to_string(index=False))
    print("\n(da)\n", RC[["L", "protocol", "resonant", "largest_D", "D_min_resonant", "D_max_others", "M_others", "label"]].round(5).to_string(index=False))
    print("\n(ra)\n", KP[["L", "protocol", "bell_mean_min", "ctl_mean_max_from_pi2", "first_fail_t", "label", "bell_mean_end", "exact5_mean_end", "diff_end", "end_label"]].round(5).to_string(index=False))
    print("\n", EX.to_string(index=False))
    print("\nchecks passed:", checks_ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["selfcheck", "test"], required=True)
    a = ap.parse_args()
    {"selfcheck": selfcheck, "test": test}[a.part]()

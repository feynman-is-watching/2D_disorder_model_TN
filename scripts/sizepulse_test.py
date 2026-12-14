#!/usr/bin/env python
"""Pre-set readings of the pair-only read-outs on larger lattices (report/D_sizepulse_plan.md, section 5).  FROZEN before the planned runs existed.

  python scripts/sizepulse_test.py --part selfcheck      # helper functions on synthetic input; the readings on the stored 6x6 runs against the design tables
  python scripts/sizepulse_test.py --part test           # checks, readings, expectations -> data/peps_sizepulse/analysis/

Data
  new PEPS runs   scripts/run_peps_pulse.py --tmax 4   data/peps_sizepulse   lattices 6 (rerun), 8, 10, 16, 20; bond dimension 8; 22 output times
  stored          6x6 PEPS with end time 10 (data/peps_pulse), exact 5x5 (data/exact_l5pulse; N, R at 22 times, E at 12 times, Jt <= 4)
  conditions      rand8 = (d) random field eta = 8;  bondhz2 = (e) coupling disorder W = 2 + uniform field 4.62;  realisations r 0..9;
                  runs with a planted Bell pair (Phi+) and controls (none)
  The loaders and the criterion K of the frozen analyses of 2026-11-25/26 (scripts/peps_pulse_test.py, scripts/l5pulse_test.py) are used as they are.

Readings (f = f_phi of the loop-corrected pair state; means over the realisations, paired; all output times Jt <= 4, not cut at the rule time)
  (ga) chain 6 -> 8 -> 10 -> 16 -> 20, per link and cell (condition x sequence, Bell-pair runs):
       M = max_t |mean_r [f_L - f_L']|;  M <= 0.01 "겹친다", <= 0.02 "0.02 안에서 같다", else "다르다"
  (na) per lattice and cell: M = max over the times with an exact 5x5 value of |mean_r [f_L - x5]|;  <= 0.02 / <= 0.05 / "다르다";
       for rand8 also M' without the realisations whose 5x5 edge neighbour of the pair is near resonance (| |h| - J | <= 0.5)
  (da) rand8, N, Jt = pi: delta_r = f_L(r) - x5(r);  "같은 두 실현이 낸다" if delta_r > 0.05 for every edge-resonant r and |delta_r| <= 0.03 for the others
  (ra) 12 cells (2 conditions x 3 sequences x Jt = 0.80, pi/2): criterion K on the lattice against K on the exact 5x5 values
Checks (limits fixed in the plan, section 5.5): (i) landscape equals that of the stored 6x6 run; (ii) pair state at t = 0; (iii) rerun 6x6 against
  stored 6x6: |df| <= 1e-6 for Jt <= 2.2 and <= 2e-3 after; (iv) BP not converged in at most 1 % of the read-outs of a cell.
Undefined loop-corrected states are dropped pairwise from the means; a cell with more than 5 % dropped entries is "평가할 수 없다".
Environment variables SZ_ROOT, SZ_OLD6, SZ_CHAIN, SZ_TC, SZ_REHEARSAL (and L5T_XROOT, PPT_J, PPT_RS of the earlier analyses) are for the rehearsal only."""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import l5pulse_test as B  # noqa: E402  (frozen analysis of 2026-11-26)
import peps_pulse_test as A  # noqa: E402  (frozen analysis of 2026-11-25)
from tnent.lattice import Lattice  # noqa: E402

SROOT = Path(os.environ.get("SZ_ROOT", ROOT / "data/peps_sizepulse"))
OLD6 = Path(os.environ.get("SZ_OLD6", ROOT / "data/peps_pulse"))
AN = SROOT / "analysis"
CHAIN = [int(x) for x in os.environ.get("SZ_CHAIN", "6 8 10 16 20").split()]
T_C = float(os.environ.get("SZ_TC", np.round(np.pi, 10)))
REHEARSAL = os.environ.get("SZ_REHEARSAL", "0") == "1"
KEYS = ("rand8", "bondhz2")
PROT, BELLS, RS, NAME = A.PROT, A.BELLS, A.RS, A.NAME
GA_LEVELS, NA_LEVELS = (0.01, 0.02), (0.02, 0.05)
LIM_III_EARLY, LIM_III_LATE, T_III = 1e-6, 2e-3, 2.2
EDGE_HIT, EDGE_REST, HX = 0.05, 0.03, 0.5
NAN_MAX, BP_MAX = 0.05, 0.01
NA = "평가할 수 없다"


# ----------------------------------------------------------------------------- helpers
def label_ga(M: float, frac_nan: float = 0.0) -> str:
    if not np.isfinite(M) or frac_nan > NAN_MAX:
        return NA
    return "겹친다" if M <= GA_LEVELS[0] else ("0.02 안에서 같다" if M <= GA_LEVELS[1] else "다르다")


def label_na(M: float, frac_nan: float = 0.0) -> str:
    if not np.isfinite(M) or frac_nan > NAN_MAX:
        return NA
    return "0.02 안에서 같다" if M <= NA_LEVELS[0] else ("0.05 안" if M <= NA_LEVELS[1] else "다르다")


def diff_stats(a, b) -> dict:
    """Paired differences a - b of two arrays (realisation, time); NaN entries (undefined states) are dropped pairwise."""
    d = np.asarray(a, float) - np.asarray(b, float)
    ok = np.isfinite(d)
    n = ok.sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean = np.where(n > 0, np.nansum(d, 0) / np.maximum(n, 1), np.nan)
        sd = np.where(n > 1, np.sqrt(np.nansum((d - mean) ** 2, 0) / np.maximum(n - 1, 1)), np.nan)
    se = sd / np.sqrt(np.maximum(n, 1))
    if not np.isfinite(mean).any():
        return {"M": np.nan, "k": -1, "mean_at": np.nan, "se_at": np.nan, "single_max": np.nan, "frac01": np.nan, "frac02": np.nan, "n_nan": int((~ok).sum()), "frac_nan": 1.0, "mean": mean}
    k = int(np.nanargmax(np.abs(mean)))
    ad = np.abs(d[ok])
    return {"M": float(np.abs(mean[k])), "k": k, "mean_at": float(mean[k]), "se_at": float(se[k]), "single_max": float(ad.max()), "frac01": float((ad <= 0.01).mean()),
            "frac02": float((ad <= 0.02).mean()), "n_nan": int((~ok).sum()), "frac_nan": float((~ok).mean()), "mean": mean}


def vals(run, P, t) -> np.ndarray:
    """f of a PEPS run at the times t (every t must be one of its output times)."""
    idx = np.array([int(np.argmin(np.abs(run["t"] - x))) for x in t])
    assert np.abs(run["t"][idx] - t).max() < 1e-9, "a requested time is not an output time of the run"
    return run["f"][P][idx]


def load_new(L, key, bell, r) -> dict:
    old = A.DATA
    A.DATA = SROOT
    try:
        return A.load_peps(L, key, bell, r)
    finally:
        A.DATA = old


def load_old6(key, bell, r) -> dict:
    old = A.DATA
    A.DATA = OLD6
    try:
        return A.load_peps(6, key, bell, r)
    finally:
        A.DATA = old


def edge_site5() -> int:
    """The neighbour of the pair that is an edge site on 5x5: the site right of b."""
    lat = Lattice(5)
    _, b = lat.pair()
    rb, cb = lat.coords(b)
    s = lat.index(rb, cb + 1)
    assert lat.degree(s) == 3
    return s


def edge_resonant(X) -> tuple[list, dict]:
    """Realisations of rand8 whose 5x5 edge neighbour has | |h| - J | <= h_x (leading single-flip resonance of a three-neighbour site)."""
    s = edge_site5()
    h = {r: float(X[("rand8", "Phi+", r)]["z"]["h_field"][s]) for r in RS}
    return [r for r in RS if abs(abs(h[r]) - A.JU) <= HX], h


def block_map(L):
    """Sites and bonds of the 6x6 lattice as indices into the L x L lattice (same position relative to the pair)."""
    l6, lL = Lattice(6), Lattice(L)
    (r6, c6), (rL, cL) = l6.coords(l6.pair()[0]), lL.coords(lL.pair()[0])
    smap = np.array([lL.index(l6.coords(s)[0] - r6 + rL, l6.coords(s)[1] - c6 + cL) for s in range(l6.N)])
    bL = {bd: k for k, bd in enumerate(lL.bonds())}
    bmap = np.array([bL[tuple(sorted((int(smap[i]), int(smap[j]))))] for i, j in l6.bonds()])
    return smap, bmap


def target_t0(bell) -> np.ndarray:
    if bell == "Phi+":
        v = np.array([1, 0, 0, 1]) / np.sqrt(2)
    else:
        v = np.ones(4) / 2
    return np.outer(v, v.conj())


def k_cell(bell_f, ctl_f, n_total=None) -> dict:
    """Criterion K from the values of all realisations (undefined values are left out of the means and do not count as above 1/2;
    'at least 90 %' is counted against all realisations)."""
    b, c = np.asarray(bell_f, float), np.asarray(ctl_f, float)
    return A.criterion(b[np.isfinite(b)], c[np.isfinite(c)], len(RS) if n_total is None else n_total)


# ----------------------------------------------------------------------------- readings on a set of loaded runs
def reading_na(runs, X, edge, L_name) -> list:
    """runs[(key, bell)] = list of PEPS runs over RS;  X[(key, bell, r)] = exact 5x5."""
    rows = []
    for key in KEYS:
        for bell in BELLS:
            for P in PROT:
                tx = X[(key, bell, RS[0])]["t"][P]
                tmax = min(run["t"][-1] for run in runs[(key, bell)])
                tx = tx[tx <= tmax + 1e-9]
                a = np.array([vals(run, P, tx) for run in runs[(key, bell)]])
                x = np.array([[B.xat(X[(key, bell, r)], P, t) for t in tx] for r in RS])
                s = diff_stats(a, x)
                rec = {"L": L_name, "key": key, "bell": bell, "protocol": P, "n_times": len(tx), "M": s["M"], "t_at_M": float(tx[s["k"]]) if s["k"] >= 0 else np.nan, "mean_at_M": s["mean_at"],
                       "se_at_M": s["se_at"], "single_max": s["single_max"], "frac01": s["frac01"], "frac02": s["frac02"], "n_nan": s["n_nan"], "label": label_na(s["M"], s["frac_nan"]),
                       "M_without": np.nan, "label_without": "", "n_kept": len(RS)}
                if key == "rand8":
                    keep = [i for i, r in enumerate(RS) if r not in edge]
                    if keep:
                        s2 = diff_stats(a[keep], x[keep])
                        rec.update(M_without=s2["M"], label_without=label_na(s2["M"], s2["frac_nan"]), n_kept=len(keep))
                rows.append(rec)
    return rows


def reading_da(runs, X, edge, L_name) -> tuple[list, dict]:
    per = []
    try:
        d = {r: float(vals(runs[("rand8", "Phi+")][i], "N", np.array([T_C]))[0]) - B.xat(X[("rand8", "Phi+", r)], "N", T_C) for i, r in enumerate(RS)}
    except AssertionError:
        return per, {"L": L_name, "cond_i": False, "cond_ii": False, "label": NA, "min_edge": np.nan, "max_rest": np.nan}
    for r in RS:
        per.append({"L": L_name, "r": r, "edge_resonant": r in edge, "delta": d[r]})
    e = [d[r] for r in RS if r in edge]
    o = [abs(d[r]) for r in RS if r not in edge]
    if not e or not o or not np.isfinite(e + o).all():
        return per, {"L": L_name, "cond_i": False, "cond_ii": False, "label": NA, "min_edge": np.nan, "max_rest": np.nan}
    ci, cii = bool(min(e) > EDGE_HIT), bool(max(o) <= EDGE_REST)
    return per, {"L": L_name, "cond_i": ci, "cond_ii": cii, "label": "같은 두 실현이 낸다" if (ci and cii) else "아니다", "min_edge": float(min(e)), "max_rest": float(max(o))}


def reading_ra(runs, X, L_name) -> list:
    rows = []
    for key in KEYS:
        for P in PROT:
            for tn, tv in A.TSTAR.items():
                t = np.array([tv])
                kx = k_cell([B.xat(X[(key, "Phi+", r)], P, tv) for r in RS], [B.xat(X[(key, "none", r)], P, tv) for r in RS])
                kl = k_cell([vals(run, P, t)[0] for run in runs[(key, "Phi+")]], [vals(run, P, t)[0] for run in runs[(key, "none")]])
                rows.append({"L": L_name, "key": key, "protocol": P, "time": tn, "bell_mean": kl["bell_mean"], "n_above": kl["n_above"], "ctl_mean": kl["ctl_mean"], "K": kl["met"],
                             "x5_bell_mean": kx["bell_mean"], "x5_n_above": kx["n_above"], "x5_ctl_mean": kx["ctl_mean"], "x5_K": kx["met"], "same": kl["met"] == kx["met"]})
    return rows


def reading_ga(runs_a, runs_b, name_a, name_b, tw) -> list:
    """Link name_a -> name_b: differences f_b - f_a at the times tw."""
    rows = []
    for key in KEYS:
        for bell in BELLS:
            for P in PROT:
                a = np.array([vals(run, P, tw) for run in runs_a[(key, bell)]])
                b = np.array([vals(run, P, tw) for run in runs_b[(key, bell)]])
                s = diff_stats(b, a)
                rows.append({"link": f"{name_a}->{name_b}", "L_from": name_a, "L_to": name_b, "key": key, "bell": bell, "protocol": P, "n_times": len(tw), "M": s["M"],
                             "t_at_M": float(tw[s["k"]]) if s["k"] >= 0 else np.nan, "mean_at_M": s["mean_at"], "se_at_M": s["se_at"], "single_max": s["single_max"], "frac01": s["frac01"],
                             "frac02": s["frac02"], "n_nan": s["n_nan"], "label": label_ga(s["M"], s["frac_nan"])})
    return rows


def load_exact_all() -> dict:
    return {(key, bell, r): B.load_exact5(key, bell, r) for key in KEYS for bell in BELLS for r in RS}


# ----------------------------------------------------------------------------- parts
def selfcheck():
    assert label_ga(0.01) == "겹친다" and label_ga(0.0100001) == "0.02 안에서 같다" and label_ga(0.02) == "0.02 안에서 같다" and label_ga(0.021) == "다르다"
    assert label_na(0.02) == "0.02 안에서 같다" and label_na(0.03) == "0.05 안" and label_na(0.05) == "0.05 안" and label_na(0.051) == "다르다"
    assert label_ga(0.001, 0.06) == NA and label_na(np.nan) == NA
    a = np.array([[0.5, 0.6, 0.7], [0.5, 0.6, np.nan]])
    b = np.array([[0.5, 0.5, 0.6], [0.4, 0.6, 0.1]])
    s = diff_stats(a, b)
    assert abs(s["M"] - 0.1) < 1e-12 and s["k"] == 2 and s["n_nan"] == 1 and abs(s["frac_nan"] - 1 / 6) < 1e-12 and abs(s["single_max"] - 0.1) < 1e-12
    assert abs(s["mean"][0] - 0.05) < 1e-12 and abs(s["mean"][1] - 0.05) < 1e-12 and abs(s["frac01"] - 2 / 5) < 1e-12
    assert np.isnan(diff_stats(np.full((2, 2), np.nan), np.zeros((2, 2)))["M"])
    for L in (6, 8, 10, 16, 20):
        smap, bmap = block_map(L)
        assert len(set(smap)) == 36 and len(set(bmap)) == 60
        lat = Lattice(L)
        assert smap[Lattice(6).pair()[0]] == lat.pair()[0] and smap[Lattice(6).pair()[1]] == lat.pair()[1]
    assert np.array_equal(block_map(6)[0], np.arange(36)) and np.array_equal(block_map(6)[1], np.arange(60))
    assert abs(np.trace(target_t0("Phi+")) - 1) < 1e-12 and abs(target_t0("none")[0, 3] - 0.25) < 1e-12 and abs(target_t0("Phi+")[0, 3] - 0.5) < 1e-12
    assert edge_site5() == 14
    k = k_cell([0.6] * 9 + [0.4], [0.4] * 10, 10)
    assert k["met"] and k["n_above"] == 9
    assert not k_cell([0.6] * 8 + [0.4, np.nan], [0.4] * 10, 10)["met"] and not k_cell([0.6] * 10, [0.51] * 10, 10)["met"]
    print("selfcheck: helper functions pass")
    if REHEARSAL:
        return
    # the readings applied to the stored 6x6 runs must give the design tables (computed by a separate script from the same files)
    X = load_exact_all()
    edge, _ = edge_resonant(X)
    assert edge == [0, 5], edge
    runs = {(key, bell): [load_old6(key, bell, r) for r in RS] for key in KEYS for bell in BELLS}
    for run in [x for v in runs.values() for x in v]:           # cut to the window, as a run with end time 4
        keep = run["t"] <= 4.0 + 1e-9
        run["t"] = run["t"][keep]
        run["f"] = {P: run["f"][P][keep] for P in PROT}
    DS = SROOT / "design"
    an = pd.read_csv(DS / "existing_anchor.csv").set_index(["key", "bell", "protocol"])
    na = pd.DataFrame(reading_na(runs, X, edge, "6 stored")).set_index(["key", "bell", "protocol"])
    d1 = float((na.M - an.M5).abs().max())
    d2 = float((na.loc["rand8"].M_without - an.loc["rand8"].M5_without_edge_resonant).abs().max())
    per, lab = reading_da(runs, X, edge, "6 stored")
    pr = pd.read_csv(DS / "existing_perreal.csv").set_index("r")
    d3 = max(abs(p["delta"] - pr.loc[p["r"], "delta_6_minus_exact5"]) for p in per)
    ra = pd.DataFrame(reading_ra(runs, X, "6 stored"))
    ve = pd.read_csv(DS / "existing_verdicts.csv")
    m = ra.merge(ve, on=["key", "protocol", "time"])
    d4 = float(max((m.bell_mean - m.peps6_bell).abs().max(), (m.ctl_mean - m.peps6_ctrl).abs().max(), (m.x5_bell_mean - m.exact5_bell).abs().max(), (m.x5_ctl_mean - m.exact5_ctrl).abs().max()))
    assert len(m) == 12 and (m.K == m.peps6_K).all() and (m.x5_K == m.exact5_K).all() and int(m.same.sum()) == 12
    assert max(d1, d2, d3, d4) < 1e-12, (d1, d2, d3, d4)
    assert lab["label"] == "같은 두 실현이 낸다", lab
    print(f"selfcheck: readings on the stored 6x6 runs equal the design tables (largest difference {max(d1, d2, d3, d4):.1e}); (da) label on the stored 6x6: {lab['label']}")


def test():
    AN.mkdir(parents=True, exist_ok=True)
    new_L = [L for L in CHAIN if L != 6]
    if not REHEARSAL:
        assert CHAIN == [6, 8, 10, 16, 20] and RS == list(range(10)) and abs(A.JU - 1.0) < 1e-12 and abs(T_C - np.round(np.pi, 10)) < 1e-9
    X = load_exact_all()
    edge, h_edge = edge_resonant(X)
    if not REHEARSAL:
        assert edge == [0, 5], edge
    R = {L: {(key, bell): [load_new(L, key, bell, r) for r in RS] for key in KEYS for bell in BELLS} for L in CHAIN}
    old6 = {(key, bell): [load_old6(key, bell, r) for r in RS] for key in KEYS for bell in BELLS}
    tw = R[CHAIN[0]][(KEYS[0], "Phi+")][0]["t"]
    for L in CHAIN:
        for v in R[L].values():
            for run in v:
                assert len(run["t"]) == len(tw) and np.abs(run["t"] - tw).max() < 1e-12, "the output grids of the new runs differ"

    # ---- checks
    chk = []
    worst = 0.0
    for L in CHAIN:
        smap, bmap = block_map(L)
        for (key, bell), v in R[L].items():
            for i, run in enumerate(v):
                o = old6[(key, bell)][i]["z"]
                worst = max(worst, float(np.abs(np.asarray(run["z"]["h_field"])[smap] - np.asarray(o["h_field"])).max()), float(np.abs(np.asarray(run["z"]["J_bond"])[bmap] - np.asarray(o["J_bond"])).max()))
    chk.append({"check": "(i) landscape against the stored 6x6 run (fields and couplings, largest difference)", "value": worst, "limit": 1e-12, "passed": worst <= 1e-12})
    worst = max(float(np.abs(np.asarray(run["z"]["rho_bp_t0"]) - target_t0(bell)).max()) for L in CHAIN for (key, bell), v in R[L].items() for run in v)
    chk.append({"check": "(ii) pair state at t = 0 against the initial state (largest element difference)", "value": worst, "limit": 1e-8, "passed": worst <= 1e-8})
    early, late, where = 0.0, 0.0, ""
    rows_iii = []
    if 6 in CHAIN:
        for (key, bell), v in R[6].items():
            for i, run in enumerate(v):
                for P in PROT:
                    d = np.abs(run["f"][P] - vals(old6[(key, bell)][i], P, tw))
                    e, lt = float(np.nanmax(d[tw <= T_III + 1e-9])), float(np.nanmax(d[tw > T_III + 1e-9])) if (tw > T_III + 1e-9).any() else 0.0
                    rows_iii.append({"key": key, "bell": bell, "r": RS[i], "protocol": P, "max_early": e, "max_late": lt, "t_at_late": float(tw[int(np.nanargmax(np.where(tw > T_III + 1e-9, d, -1)))])})
                    if lt > late:
                        where = f"{key} {bell} r{RS[i]} {P}"
                    early, late = max(early, e), max(late, lt)
        chk.append({"check": f"(iii) rerun 6x6 against stored 6x6, Jt <= {T_III}: largest |df|", "value": early, "limit": LIM_III_EARLY, "passed": early <= LIM_III_EARLY})
        chk.append({"check": f"(iii) rerun 6x6 against stored 6x6, Jt > {T_III}: largest |df| ({where})", "value": late, "limit": LIM_III_LATE, "passed": late <= LIM_III_LATE})
    pd.DataFrame(rows_iii).to_csv(AN / "check_iii.csv", index=False)
    bp_rows, worst_bp, n_undef = [], 0.0, 0
    for L in CHAIN:
        for (key, bell), v in R[L].items():
            for P in PROT:
                conv = np.array([run["conv"][P] for run in v])
                dfn = np.array([run["defined"][P] for run in v])
                fr = float((~conv).mean())
                worst_bp = max(worst_bp, fr)
                n_undef += int((~dfn).sum())
                bp_rows.append({"L": L, "key": key, "bell": bell, "protocol": P, "readouts": conv.size, "bp_unconverged": int((~conv).sum()), "undefined": int((~dfn).sum())})
    pd.DataFrame(bp_rows).to_csv(AN / "readouts.csv", index=False)
    chk.append({"check": "(iv) BP not converged: largest share of the read-outs of a cell", "value": worst_bp, "limit": BP_MAX, "passed": worst_bp <= BP_MAX})
    chk.append({"check": "undefined loop-corrected states (count; no limit)", "value": float(n_undef), "limit": np.nan, "passed": True})
    C = pd.DataFrame(chk)
    C.to_csv(AN / "checks.csv", index=False)

    # ---- per run
    per = []
    for L in CHAIN:
        for (key, bell), v in R[L].items():
            for i, run in enumerate(v):
                rec = {"L": L, "key": key, "bell": bell, "r": RS[i], "wall_min": run["meta"]["wall_seconds"] / 60, "max_bond": run["meta"]["max_bond"], "steps_forward": run["meta"]["steps_forward"],
                       "steps_echo": run["meta"]["steps_echo_branches"], "seconds_forward": run["meta"]["seconds_forward"], "seconds_N": run["meta"]["seconds_N"], "seconds_R": run["meta"]["seconds_R"],
                       "seconds_E": run["meta"]["seconds_E"], "t_rule_N": run["rule"]["N"], "t_rule_R": run["rule"]["R"], "t_rule_E": run["rule"]["E"]}
                for P in PROT:
                    rec[f"cum_end_{P}"] = float(run["cum"][P][-1])
                    rec[f"bl_max_{P}"] = float(np.nanmax(run["bl"][P]))
                    rec[f"f_{P}_080"] = float(vals(run, P, np.array([0.8]))[0])
                    rec[f"f_{P}_pi2"] = float(vals(run, P, np.array([A.PI2]))[0])
                per.append(rec)
    pd.DataFrame(per).to_csv(AN / "perrun.csv", index=False)

    # ---- (ga)
    ga = []
    for La, Lb in zip(CHAIN[:-1], CHAIN[1:]):
        ga += reading_ga(R[La], R[Lb], La, Lb, tw)
    GA = pd.DataFrame(ga)
    GA["kind"] = "link"
    if len(CHAIN) > 2:
        E = pd.DataFrame(reading_ga(R[CHAIN[0]], R[CHAIN[-1]], CHAIN[0], CHAIN[-1], tw))
        E["kind"] = "ends (no verdict)"
        GA = pd.concat([GA, E], ignore_index=True)
    GA.to_csv(AN / "readA.csv", index=False)

    # ---- (na), (da), (ra)
    na, da_per, da, ra = [], [], [], []
    for L in CHAIN:
        na += reading_na(R[L], X, edge, L)
        p, lab = reading_da(R[L], X, edge, L)
        da_per += p
        da.append(lab)
        ra += reading_ra(R[L], X, L)
    cut6 = {}
    for kb, v in old6.items():
        cut6[kb] = []
        for run in v:
            keep = run["t"] <= tw[-1] + 1e-9
            cut6[kb].append({"t": run["t"][keep], "f": {P: run["f"][P][keep] for P in PROT}})
    na += reading_na(cut6, X, edge, "6 stored")
    p, lab = reading_da(cut6, X, edge, "6 stored")
    da_per += p
    da.append(lab)
    NAF, DA, DAP, RA = pd.DataFrame(na), pd.DataFrame(da), pd.DataFrame(da_per), pd.DataFrame(ra)
    DAP["h_edge"] = DAP.r.map(h_edge)
    NAF.to_csv(AN / "readB.csv", index=False)
    DA.to_csv(AN / "readC.csv", index=False)
    DAP.to_csv(AN / "readC_perreal.csv", index=False)
    RA.to_csv(AN / "readD.csv", index=False)

    # ---- curves (means; for figures)
    cur = []
    for key in KEYS:
        for bell in BELLS:
            for P in PROT:
                tx = X[(key, bell, RS[0])]["t"][P]
                xm = {round(float(t), 10): float(np.mean([B.xat(X[(key, bell, r)], P, t) for r in RS])) for t in tx}
                for j, t in enumerate(tw):
                    rec = {"key": key, "bell": bell, "protocol": P, "t": float(t), "exact5": xm.get(round(float(t), 10), np.nan), "peps6_stored": float(np.nanmean([vals(run, P, np.array([t]))[0] for run in old6[(key, bell)]]))}
                    for L in CHAIN:
                        a = np.array([run["f"][P][j] for run in R[L][(key, bell)]])
                        rec[f"peps{L}"] = float(np.nanmean(a)) if np.isfinite(a).any() else np.nan
                        rec[f"se{L}"] = float(np.nanstd(a, ddof=1) / np.sqrt(np.isfinite(a).sum())) if np.isfinite(a).sum() > 1 else np.nan
                    cur.append(rec)
    pd.DataFrame(cur).to_csv(AN / "curves.csv", index=False)

    # ---- sentences and expectations
    gb = GA[(GA.kind == "link") & (GA.bell == "Phi+")]
    nb = NAF[(NAF.bell == "Phi+") & NAF.L.isin(new_L)]
    sent = []
    if (gb.label == "겹친다").all():
        s_ga = f"{CHAIN[0]}×{CHAIN[0]}부터 {CHAIN[-1]}×{CHAIN[-1]}까지 이웃한 크기 사이의 평균 차이가 창 전체에서 0.01 이하였다."
    elif gb.label.isin(["겹친다", "0.02 안에서 같다"]).all():
        s_ga = f"{CHAIN[0]}×{CHAIN[0]}부터 {CHAIN[-1]}×{CHAIN[-1]}까지 이웃한 크기 사이의 평균 차이가 창 전체에서 0.02 이하였다."
    else:
        s_ga = "(묶는 문장 없음 — 칸별로 적는다)"
    sent.append({"reading": "(가)", "labels": json.dumps(gb.label.value_counts().to_dict(), ensure_ascii=False), "sentence": s_ga})
    if len(nb) and (nb.label == "0.02 안에서 같다").all():
        s_na = f"{new_L[0]}×{new_L[0]}부터 {new_L[-1]}×{new_L[-1]}까지의 PEPS 값은 창 전체에서 정확한 5×5 값과 평균으로 0.02 안에서 같았다."
    elif len(nb) and nb.label.isin(["0.02 안에서 같다", "0.05 안"]).all():
        s_na = f"{new_L[0]}×{new_L[0]}부터 {new_L[-1]}×{new_L[-1]}까지의 PEPS 값은 창 전체에서 정확한 5×5 값과 평균으로 0.05 안에서 같았다."
    else:
        s_na = "(묶는 문장 없음 — 칸별로 적는다)"
    sent.append({"reading": "(나)", "labels": json.dumps(nb.label.value_counts().to_dict(), ensure_ascii=False), "sentence": s_na})
    nd = nb[nb.key == "rand8"]
    sent.append({"reading": "(나) 두 실현을 빼고", "labels": json.dumps(nd.label_without.value_counts().to_dict(), ensure_ascii=False),
                 "sentence": "그 두 실현을 빼면 0.02 안에서 같았다." if len(nd) and (nd.M_without <= NA_LEVELS[0]).all() else "(문장 없음)"})
    dn = DA[DA.L.isin(new_L)]
    sent.append({"reading": "(다)", "labels": json.dumps(dn.label.value_counts().to_dict(), ensure_ascii=False),
                 "sentence": "큰 격자의 값이 정확한 5×5 값과 달라지는 곳은, 5×5에서 가장자리에 놓이는 이웃의 장이 공명 근처인 두 실현이었다." if len(dn) and (dn.label == "같은 두 실현이 낸다").all() else "(문장 없음)"})
    rn = RA[RA.L.isin(new_L)]
    sent.append({"reading": "(라)", "labels": f"{int(rn.same.sum())}/{len(rn)} 같은 판정",
                 "sentence": f"쌍이 얽혀 있다는 판정은 {CHAIN[-1]}×{CHAIN[-1]}까지 정확한 5×5와 같았다." if len(rn) and rn.same.all() else "(다른 칸을 적는다)"})
    S = pd.DataFrame(sent)
    S.to_csv(AN / "verdicts.csv", index=False)

    def link(a, b):
        return gb[(gb.L_from == a) & (gb.L_to == b)]

    exp = []

    def add(i, text, ok, obs):
        exp.append({"id": i, "expectation": text, "observed": obs, "verdict": "해당 없음" if ok is None else ("맞음" if ok else "어긋남")})

    if len(CHAIN) >= 2:
        l68 = link(CHAIN[0], CHAIN[1])
        add("SZ1", f"(가) 고리 {CHAIN[0]} → {CHAIN[1]}의 여섯 칸이 모두 0.02 이하", bool((l68.M <= 0.02).all()), f"M {l68.M.min():.4f}–{l68.M.max():.4f}")
    rest = gb[gb.L_from != CHAIN[0]]
    add("SZ2", "(가) 나머지 고리의 칸이 모두 0.01 이하", bool((rest.M <= 0.01).all()) if len(rest) else None, f"M 최대 {rest.M.max():.4f} ({len(rest)}칸)" if len(rest) else "")
    if len(CHAIN) >= 3:
        l1, l2 = link(CHAIN[0], CHAIN[1]).set_index(["key", "protocol"]).M, link(CHAIN[1], CHAIN[2]).set_index(["key", "protocol"]).M
        n = int((l2 <= l1).sum())
        add("SZ3", f"(가) M({CHAIN[1]} → {CHAIN[2]}) ≤ M({CHAIN[0]} → {CHAIN[1]})인 칸이 넷 이상", n >= 4, f"{n}/6")
    else:
        add("SZ3", "(가) 크기를 키울수록 차이가 준다", None, "")
    want = {"rand8": "0.05 안", "bondhz2": "0.02 안에서 같다"}
    ok4 = bool(len(nb) and all(nb.label[i] == want[nb.key[i]] for i in nb.index))
    add("SZ4", "(나) 새 격자의 라벨이 저장된 6×6과 같다: (d) \"0.05 안\", (e) \"0.02 안에서 같다\"", ok4 if len(nb) else None, json.dumps(nb.groupby("key").label.agg(lambda x: x.value_counts().to_dict()).to_dict(), ensure_ascii=False) if len(nb) else "")
    add("SZ5", "(나) 두 실현을 뺀 M이 새 격자의 (d) 세 칸에서 모두 0.02 이하", bool((nd.M_without <= 0.02).all()) if len(nd) else None, f"M′ 최대 {nd.M_without.max():.4f}" if len(nd) else "")
    add("SZ6", "(다) 새 격자 모두 \"같은 두 실현이 낸다\"", bool((dn.label == "같은 두 실현이 낸다").all()) if len(dn) else None, json.dumps(dict(zip(dn.L.astype(str), dn.label)), ensure_ascii=False))
    add("SZ7", "(라) 새 격자의 판정이 모두 정확한 5×5와 같다", bool(rn.same.all()) if len(rn) else None, f"{int(rn.same.sum())}/{len(rn)}")
    EXP = pd.DataFrame(exp)
    EXP.to_csv(AN / "expectations.csv", index=False)

    # ---- summary
    def md(df, cols):
        d = df[cols].copy()
        for c in d.columns:
            if d[c].dtype == float:
                d[c] = d[c].map(lambda x: "" if not np.isfinite(x) else (f"{x:.1e}" if (abs(x) < 1e-3 and x != 0) else f"{x:.4f}"))
        return "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n" + "\n".join("| " + " | ".join(str(x) for x in row) + " |" for row in d.itertuples(index=False))

    out = ["# 쌍만 읽는 측정을 더 큰 격자로 — 분석 요약 (scripts/sizepulse_test.py)", "", f"격자 {CHAIN}, 실현 {RS}, 결합 {A.JU:g}, (다)의 시각 {T_C:.4f}, 가장자리 이웃이 공명 근처인 실현 {edge}" + (" — 예행" if REHEARSAL else ""), "",
           "## 점검", md(C, ["check", "value", "limit", "passed"]), "", "## (가) 이웃한 격자끼리 (Bell 쌍 실행)", md(GA[GA.bell == "Phi+"], ["link", "kind", "key", "protocol", "M", "t_at_M", "mean_at_M", "se_at_M", "single_max", "frac01", "frac02", "label"]), "",
           "## (가) 대조군 (판정 없이)", md(GA[GA.bell == "none"], ["link", "kind", "key", "protocol", "M", "t_at_M", "single_max", "label"]), "",
           "## (나) 정확한 5×5와 (Bell 쌍 실행)", md(NAF[NAF.bell == "Phi+"], ["L", "key", "protocol", "n_times", "M", "t_at_M", "mean_at_M", "se_at_M", "single_max", "label", "M_without", "label_without"]), "",
           "## (나) 대조군 (판정 없이)", md(NAF[NAF.bell == "none"], ["L", "key", "protocol", "M", "t_at_M", "single_max", "label"]), "",
           "## (다)", md(DA, ["L", "min_edge", "max_rest", "cond_i", "cond_ii", "label"]), "", md(DAP, ["L", "r", "h_edge", "edge_resonant", "delta"]), "",
           "## (라)", md(RA, ["L", "key", "protocol", "time", "bell_mean", "n_above", "ctl_mean", "K", "x5_K", "same"]), "",
           "## 문장", md(S, ["reading", "labels", "sentence"]), "", "## 사전 예상", md(EXP, ["id", "expectation", "observed", "verdict"]), ""]
    (AN / "summary.md").write_text("\n".join(out))
    print(C.to_string(index=False))
    print(S.to_string(index=False))
    print(EXP.to_string(index=False))
    if not C.passed.all():
        print("A CHECK DID NOT PASS - stop and report (plan section 5.5)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["selfcheck", "test"], required=True)
    a = ap.parse_args()
    {"selfcheck": selfcheck, "test": test}[a.part]()

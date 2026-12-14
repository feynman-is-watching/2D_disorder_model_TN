#!/usr/bin/env python
"""Pre-set readings of the 5x5 benchmark of the pair-only read-outs (report/D_l5pulse_plan.md, section 5).  FROZEN before the planned runs existed.

  python scripts/l5pulse_test.py --part selfcheck      # the helper functions on synthetic input
  python scripts/l5pulse_test.py --part test           # checks, readings, expectations -> data/peps_l5pulse/analysis/

Data
  5x5 exact   scripts/run_pulse_xp.py     data/exact_l5pulse   (N, R at the output times inside a window; E on a coarse grid)
  5x5 PEPS    scripts/run_peps_pulse.py   data/peps_l5pulse    (bond dimension 8, 56 output times)
  from the study of 2026-11-25 (report/D_pepspulse.md): 6x6 PEPS (data/peps_pulse), exact 4x4 (data/exact_pulse), and the tables
  data/peps_pulse/analysis/reported.csv (reported set of every 6x6 run) and readC.csv (the 30 cells, which of them are evaluable, the verdict
  of the 6x6 PEPS).  The functions of the frozen analysis of that study (scripts/peps_pulse_test.py) are used as they are.

Definitions (plan sections 2.4, 2.5)
  S_P        the times at which the exact 5x5 value of protocol P exists (P = N, R: times_NR; P = E: times_E)
  e_P(t)     max(trace distance(PEPS, exact) / 0.02, |f - f_exact| / 0.01) for t in S_P; "violation": e_P > 1 or the PEPS state undefined
  T5_P       last time of S_P before the first violation (the last time of S_P if there is none): measured inside the window
  t_rule(P)  rule time of the 5x5 PEPS run from its internal indicators (peps_pulse_test.rule_times)
Readings
  (ga) per condition and protocol: at least 90 % of the Bell-pair runs and of the control runs have no violation at any t in S_P, t <= pi/2
  (na) per protocol: number of runs that are late - a violation at some t in S_P with t <= t_rule(P)
  (da) the cells of 2026-11-25 that were evaluable: criterion K on the exact 5x5 values against the verdict of the 6x6 PEPS
  (ra) those cells: d = f(6x6 PEPS) - f(5x5 exact), same realisation, Bell-pair runs inside the reported set of the 6x6 run
  (ma) per condition and protocol: M = max over the times t in S_P at which every 6x6 Bell-pair run of the condition is inside its reported
       set of |mean over realisations of f(6x6 PEPS) - f(5x5 exact)|;  M <= 0.02 / M <= 0.05 / larger
Environment variables L5T_XROOT, L5T_PROOT (and PPT_ROOT, PPT_EXACT, PPT_J, PPT_RS of the earlier analysis) are for the rehearsal only."""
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
import peps_pulse_test as A  # noqa: E402  (frozen analysis of 2026-11-25)
from compare_peps_exact import trace_distance  # noqa: E402
from tnent import localize  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

XROOT = Path(os.environ.get("L5T_XROOT", ROOT / "data/exact_l5pulse")); PROOT = Path(os.environ.get("L5T_PROOT", ROOT / "data/peps_l5pulse")); AN = PROOT / "analysis"
OLD = ROOT / "data/exact_hzrob"          # exact 5x5 runs of an earlier study (no pulses; uniform field 2.31 and 4.62), for check (iv)
LMID = 5; M_LEVELS = (0.02, 0.05); PHI = np.array([1, 0, 0, 1]) / np.sqrt(2)
COND, NAME, PROT, BELLS, PI2, TSTAR = A.COND, A.NAME, A.PROT, A.BELLS, A.PI2, A.TSTAR


def is_late(tx, viol, t_rule: float) -> bool:
    """A violation at a time the rule allows."""
    return bool(np.any(np.asarray(viol, bool) & (np.asarray(tx) <= t_rule + 1e-9)))


def no_violation_until(tx, viol, tmax: float) -> bool:
    return not bool(np.any(np.asarray(viol, bool) & (np.asarray(tx) <= tmax + 1e-9)))


def range_label(M: float) -> str:
    return "범위 전체에서 0.02 안" if M <= M_LEVELS[0] else ("0.05 안" if M <= M_LEVELS[1] else "다르다")


def ffix(rho) -> float:
    return float(np.real(PHI.conj() @ rho @ PHI))


# ----------------------------------------------------------------------------- loading
def xdir(key, bell, hx="0.5"):
    _, _, W, hz, _, _ = next(c for c in COND if c[0] == key)
    return XROOT / (f"L{LMID}_hx{hx}_J{A.JU:g}_{bell}" + (f"_W{W:g}" if W else "") + (f"_hz{hz:g}" if hz else ""))


def load_exact5(key, bell, r) -> dict:
    eta = next(c for c in COND if c[0] == key)[4]
    z = np.load(xdir(key, bell) / f"eta{eta:g}_r{r:04d}.npz", allow_pickle=True); meta = json.loads(str(z["meta"]))
    assert meta["L"] == LMID and abs(meta["J"] - A.JU) < 1e-12 and meta["bell"] == bell and meta["r"] == r and abs(meta["hx"] - 0.5) < 1e-12
    rho = {"N": np.asarray(z["rho_N"]), "R": np.asarray(z["rho_R"]), "E": np.asarray(z["rho_E"])}
    tx = {"N": np.asarray(z["times_NR"], float), "R": np.asarray(z["times_NR"], float), "E": np.asarray(z["times_E"], float)}
    return {"t": tx, "rho": rho, "f": {P: A.fphi(rho[P]) for P in PROT}, "meta": meta, "z": z}


def load_peps5(key, bell, r) -> dict:
    old = A.DATA; A.DATA = PROOT                      # the loader of the frozen analysis, pointed at the folder of the 5x5 runs
    try:
        return A.load_peps(LMID, key, bell, r)
    finally:
        A.DATA = old


def window_errors(run, ex) -> dict:
    """Normalised error of a 5x5 PEPS run at the times with an exact value, per protocol."""
    t = run["t"]; out = {}
    for P in PROT:
        tx = ex["t"][P]; idx = np.array([int(np.argmin(np.abs(t - x))) for x in tx]); assert np.abs(t[idx] - tx).max() < 1e-9, "an exact time is not an output time of the PEPS run"
        td = np.array([trace_distance(run["rho"][P][i], ex["rho"][P][k]) for k, i in enumerate(idx)]); df = run["f"][P][idx] - ex["f"][P]
        e = np.maximum(td / A.TOL_TD, np.abs(df) / A.TOL_F); e[~np.isfinite(e)] = np.inf
        out[P] = {"t": tx, "idx": idx, "e": e, "td": td, "df": df, "viol": e > 1.0, "T5": A.first_violation_time(tx, e > 1.0)}
    return out


def xat(ex, P, ts) -> float:
    k = int(np.argmin(np.abs(ex["t"][P] - ts))); assert abs(ex["t"][P][k] - ts) < 1e-9
    return float(ex["f"][P][k])


# ----------------------------------------------------------------------------- parts
def selfcheck():
    tx = np.array([0.4, 0.8, 1.2, 1.6, 2.0]); v = np.array([False, False, True, False, True])
    assert is_late(tx, v, 1.2) and is_late(tx, v, 5.0) and not is_late(tx, v, 1.0) and not is_late(tx, np.zeros(5, bool), 9.0) and not is_late(tx, v, 0.0)
    assert no_violation_until(tx, v, 0.8) and not no_violation_until(tx, v, 1.2) and no_violation_until(tx, v, 0.1)
    assert A.first_violation_time(tx, v) == 0.8 and A.first_violation_time(tx, np.zeros(5, bool)) == 2.0 and A.first_violation_time(tx, np.array([True] + [False] * 4)) == 0.0
    assert range_label(0.02) == "범위 전체에서 0.02 안" and range_label(0.0201) == "0.05 안" and range_label(0.05) == "0.05 안" and range_label(0.051) == "다르다"
    assert abs(ffix(np.outer(PHI, PHI)) - 1) < 1e-14 and abs(ffix(np.eye(4) / 4) - 0.25) < 1e-14
    assert A.need(10) == 9 and A.need(1) == 1 and A.need(3) == 3
    print("selfcheck passed: late runs, violations up to a time, measured time inside the window, range label")


def test():
    AN.mkdir(parents=True, exist_ok=True)
    keys = [(key, bell, r) for key, _, _, _, _, rs in COND for bell in BELLS for r in rs]
    p5 = {k: load_peps5(*k) for k in keys}; x5 = {k: load_exact5(*k) for k in keys}; p6 = {k: A.load_peps(A.LBIG, *k) for k in keys}
    t = p5[keys[0]]["t"]; assert all(np.abs(v["t"] - t).max() < 1e-12 for v in p5.values()) and all(np.abs(v["t"] - t).max() < 1e-12 for v in p6.values())
    x4 = {k: A.load_exact(k[0], k[1], k[2], t) for k in keys}
    err = {k: window_errors(p5[k], x5[k]) for k in keys}
    REP = pd.read_csv(A.AN / "reported.csv"); lim = {(x.key, x.bell, int(x.r), x.protocol): float(x.reported_until) for x in REP.itertuples()}
    RC = pd.read_csv(A.AN / "readC.csv"); assert len(RC) == 30
    for key, _, _, _, _, rs in COND:                 # the exact times are the same for all runs of a condition
        for P in PROT:
            assert all(len(x5[(key, b, r)]["t"][P]) == len(x5[(key, "Phi+", rs[0])]["t"][P]) and np.abs(x5[(key, b, r)]["t"][P] - x5[(key, "Phi+", rs[0])]["t"][P]).max() < 1e-12 for b in BELLS for r in rs)

    # ---- checks
    chk = []
    l5, l6 = Lattice(LMID), Lattice(A.LBIG); (ra, ca), (rA, cA) = l5.coords(l5.pair()[0]), l6.coords(l6.pair()[0])
    smap = np.array([l6.index(*(np.array(l5.coords(s)) + (rA - ra, cA - ca))) for s in range(l5.N)]); b6 = {tuple(sorted(bd)): i for i, bd in enumerate(l6.bonds())}
    bmap = np.array([b6[tuple(sorted((smap[i], smap[j])))] for i, j in l5.bonds()]); assert tuple(l6.pair()) == (int(smap[l5.pair()[0]]), int(smap[l5.pair()[1]]))
    sites, owner = localize.outer_neighbours(l5); d2 = []
    for bell in BELLS:                               # (ii) runs without the drive: closed forms
        z = np.load(xdir("bondhz2", bell, hx="0") / "eta0_r0000.npz", allow_pickle=True); m = json.loads(str(z["meta"])); assert m["hx"] == 0.0 and m["bell"] == bell and m["L"] == LMID
        Jk = localize.neighbour_couplings(l5, np.asarray(z["J_bond"], float), sites, owner); prod = np.prod(np.abs(np.cos(2 * np.outer(np.asarray(z["times_NR"], float), Jk))), axis=1)
        fN, fR, fE = A.fphi(np.asarray(z["rho_N"])), A.fphi(np.asarray(z["rho_R"])), A.fphi(np.asarray(z["rho_E"]))
        if bell == "Phi+":
            d2 += [float(np.abs(fN - (0.5 + 0.5 * prod)).max()), max(1 - ffix(x) for x in np.asarray(z["rho_R"])), max(1 - ffix(x) for x in np.asarray(z["rho_E"]))]
        else:
            d2 += [float(np.abs(fN - (0.25 + 0.25 * prod)).max()), float(np.abs(fR - 0.5).max()), float(np.abs(fE - 0.5).max())]
    chk.append({"check": "(ii) exact 5x5 runs without the drive against the closed forms (N, R, E; Bell pair and control)", "value": max(d2), "tol": 1e-10, "ok": max(d2) < 1e-10})
    dxp = max(max(float(np.abs(np.asarray(x5[k]["z"]["h_field"]) - np.asarray(p5[k]["z"]["h_field"])).max()), float(np.abs(np.asarray(x5[k]["z"]["J_bond"]) - np.asarray(p5[k]["z"]["J_bond"])).max())) for k in keys)
    d56 = max(max(float(np.abs(np.asarray(p6[k]["z"]["u_field"])[smap] - np.asarray(x5[k]["z"]["u_field"])).max()), float(np.abs(np.asarray(p6[k]["z"]["h_field"])[smap] - np.asarray(x5[k]["z"]["h_field"])).max()),
                  float(np.abs(np.asarray(p6[k]["z"]["J_bond"])[bmap] - np.asarray(x5[k]["z"]["J_bond"])).max())) for k in keys)
    chk.append({"check": "(iii) field and couplings of the exact 5x5 runs equal those of the 5x5 PEPS runs", "value": dxp, "tol": 1e-12, "ok": dxp < 1e-12})
    chk.append({"check": "(iii) landscape, field and couplings of the 5x5 runs equal those of the 6x6 runs on the common block", "value": d56, "tol": 1e-12, "ok": d56 < 1e-12})
    if A.JU == 1.0:                                  # (iv) the no-pulse value against the exact 5x5 runs of an earlier study (other code path)
        d4 = []
        for key, hz in (("uni2.31", 2.31), ("uni4.62", 4.62)):
            zo = np.load(OLD / f"L5_hx0.5_J1_Phi+_hz{hz:g}/eta0_r0000.npz", allow_pickle=True); to = np.asarray(zo["times"], float)
            pair = np.einsum("tabcdec->tabde", np.asarray(zo["rho_tri"]).reshape(-1, 2, 2, 2, 2, 2, 2)).reshape(-1, 4, 4); fo = A.fphi(pair)   # region tri = [a, b, site above a]
            ex = x5[(key, "Phi+", 0)]; common = [(k, int(np.argmin(np.abs(to - x)))) for k, x in enumerate(ex["t"]["N"]) if np.abs(to - x).min() < 1e-9]; assert len(common) >= 15
            d4.append(max(abs(float(ex["f"]["N"][k]) - float(fo[j])) for k, j in common))
        chk.append({"check": "(iv) no-pulse value of the new exact 5x5 runs against the exact 5x5 runs of an earlier study (uniform field 2.31, 4.62)", "value": max(d4), "tol": 1e-6, "ok": max(d4) < 1e-6})
    psi = {"Phi+": np.outer(PHI, PHI), "none": np.full((4, 4), 0.25)}
    d0 = max(float(np.abs(np.asarray(p5[k]["z"]["rho_bp_t0"]) - psi[k[1]]).max()) for k in keys); e1 = max(float(err[k][P]["e"][0]) for k in keys for P in PROT)
    chk.append({"check": "(v) pair state of the 5x5 PEPS at t = 0 read by BP against the initial state (all runs)", "value": d0, "tol": 1e-8, "ok": d0 < 1e-8})
    chk.append({"check": "(v) normalised error of the 5x5 PEPS at the first time with an exact value (all runs and protocols)", "value": e1, "tol": 0.25, "ok": e1 < 0.25})
    kry = max(float(x5[k]["meta"]["krylov"]["max_err"]) for k in keys); trd = max(float(x5[k]["meta"]["trace_dev_max"]) for k in keys)
    chk.append({"check": "exact 5x5 runs: largest Lanczos error estimate of a step", "value": kry, "tol": 1e-9, "ok": kry < 1e-9})
    chk.append({"check": "exact 5x5 runs: largest deviation of the trace of a pair state from 1", "value": trd, "tol": 1e-8, "ok": trd < 1e-8})
    CK = pd.DataFrame(chk); CK.to_csv(AN / "checks.csv", index=False); ok = bool(CK.ok.all())

    # ---- per run (5x5)
    rows = []
    for k in keys:
        key, bell, r = k; v = p5[k]; row = {"key": key, "condition": NAME[key], "bell": bell, "r": r, "t_rule_N": v["rule"]["N"], "t_rule_R": v["rule"]["R"], "t_rule_E": v["rule"]["E"], "max_bond": int(v["meta"]["max_bond"]),
                                             "wall_min_peps": v["meta"]["wall_seconds"] / 60, "wall_min_exact": x5[k]["meta"]["wall_seconds"] / 60, "window": float(x5[k]["t"]["N"][-1])}
        for P in PROT:
            e = err[k][P]; allowed = e["t"] <= v["rule"][P] + 1e-9; fin = np.isfinite(e["e"])
            row.update({f"T5_{P}": e["T5"], f"ok_pi2_{P}": no_violation_until(e["t"], e["viol"], PI2), f"late_{P}": is_late(e["t"], e["viol"], v["rule"][P]), f"n_tested_{P}": int(allowed.sum()),
                        f"e_max_allowed_{P}": float(np.max(e["e"][allowed])) if allowed.any() else np.nan, f"e_max_pi2_{P}": float(np.max(e["e"][e["t"] <= PI2 + 1e-9])), f"e_max_window_{P}": float(np.max(e["e"][fin])) if fin.any() else np.nan,
                        f"n_violations_{P}": int(e["viol"].sum()), f"n_undefined_{P}": int((~v["defined"][P]).sum()), f"n_unconverged_{P}": int((~v["conv"][P]).sum()),
                        f"f5p_{P}_080": A.at(t, v["f"][P], 0.8), f"f5p_{P}_pi2": A.at(t, v["f"][P], PI2), f"f5x_{P}_080": xat(x5[k], P, 0.8), f"f5x_{P}_pi2": xat(x5[k], P, PI2)})
        rows.append(row)
    PR = pd.DataFrame(rows); PR.to_csv(AN / "perrun.csv", index=False)

    # ---- (ga) does the PEPS reproduce the three read-outs on 5x5 up to the first revival time
    ga = []
    for key, name, *_ in COND:
        for P in PROT:
            rec = {"key": key, "condition": name, "protocol": P}
            for bell, tag in (("Phi+", "bell"), ("none", "ctl")):
                d = PR[(PR.key == key) & (PR.bell == bell)]
                rec.update({f"n_{tag}": len(d), f"n_ok_{tag}": int(d[f"ok_pi2_{P}"].sum()), f"e_max_pi2_{tag}": float(d[f"e_max_pi2_{P}"].max()), f"T5_min_{tag}": float(d[f"T5_{P}"].min()), f"T5_mean_{tag}": float(d[f"T5_{P}"].mean()),
                            f"n_to_end_{tag}": int((d[f"T5_{P}"] >= d["window"] - 1e-9).sum())})
            rec["met"] = bool(rec["n_ok_bell"] >= A.need(rec["n_bell"]) and rec["n_ok_ctl"] >= A.need(rec["n_ctl"]))
            rec["label"] = "첫 되살아남 시각까지 재현한다" if rec["met"] else "재현하지 못한다"
            ga.append(rec)
    GA = pd.DataFrame(ga); GA.to_csv(AN / "readA.csv", index=False)

    # ---- (na) is the rule late on 5x5
    na = []
    for P in PROT:
        late = PR[PR[f"late_{P}"]]; n = int(len(late))
        na.append({"protocol": P, "n_runs": len(PR), "n_late": n, "n_tested_points": int(PR[f"n_tested_{P}"].sum()), "e_max_allowed": float(PR[f"e_max_allowed_{P}"].max()), "n_rule_beyond_window": int((PR[f"t_rule_{P}"] > PR.window + 1e-9).sum()),
                   "label": "늦은 실행이 없었다" if n == 0 else f"늦은 실행 {n}건", "late_runs": "; ".join(f"{x.key} {x.bell} r{x.r}" for x in late.itertuples())})
    NA = pd.DataFrame(na); NA.to_csv(AN / "readB.csv", index=False)

    # ---- (da), (ra): the cells of 2026-11-25
    da, ra = [], []
    for c in RC.itertuples():
        key, tg, P = c.key, c.time, c.protocol; ts = TSTAR[tg]; rs = next(x for x in COND if x[0] == key)[5]; n = len(rs)
        K5 = A.criterion([xat(x5[(key, "Phi+", r)], P, ts) for r in rs], [xat(x5[(key, "none", r)], P, ts) for r in rs], n); ev = bool(c.evaluable)
        m6 = (str(c.peps6_met) == "True") if ev else None
        da.append({"key": key, "condition": NAME[key], "time": tg, "protocol": P, "n": n, "evaluable": ev, "exact5_bell": K5["bell_mean"], "exact5_n_above": K5["n_above"], "exact5_ctl": K5["ctl_mean"], "exact5_met": K5["met"],
                   "exact4_bell": float(c.exact4_bell), "exact4_ctl": float(c.exact4_ctl), "exact4_met": bool(c.exact4_met), "peps6_bell": float(c.peps6_bell) if ev else np.nan, "peps6_ctl": float(c.peps6_ctl) if ev else np.nan, "peps6_met": m6,
                   "same": bool(K5["met"] == m6) if ev else None, "same_exact4": bool(K5["met"] == bool(c.exact4_met))})
        if ev:
            inb = [r for r in rs if ts <= lim[(key, "Phi+", r, P)] + 1e-9]; inc = [r for r in rs if ts <= lim[(key, "none", r, P)] + 1e-9]
            d = np.array([A.at(t, p6[(key, "Phi+", r)]["f"][P], ts) - xat(x5[(key, "Phi+", r)], P, ts) for r in inb]); dc = np.array([A.at(t, p6[(key, "none", r)]["f"][P], ts) - xat(x5[(key, "none", r)], P, ts) for r in inc])
            d54 = np.array([xat(x5[(key, "Phi+", r)], P, ts) - A.at(t, x4[(key, "Phi+", r)]["f"][P], ts) for r in rs])
            ra.append({"key": key, "condition": NAME[key], "time": tg, "protocol": P, "n": len(d), "d_mean": float(d.mean()), "d_se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan, "d_min": float(d.min()), "d_max": float(d.max()),
                       "label": A.size_label(d), "d_ctl_mean": float(dc.mean()), "label_ctl": A.size_label(dc), "d54_mean": float(d54.mean()), "d54_se": float(d54.std(ddof=1) / np.sqrt(len(d54))) if len(d54) > 1 else np.nan, "label_d54": A.size_label(d54)})
    DA = pd.DataFrame(da); DA.to_csv(AN / "readC.csv", index=False); RA = pd.DataFrame(ra); RA.to_csv(AN / "readD.csv", index=False)
    ev = DA[DA.evaluable]; n_eval = int(len(ev)); n_same = int(ev.same.astype(bool).sum()) if n_eval else 0
    da_label = "5×5의 정확한 값과도 같은 판정" if (n_eval and n_same == n_eval) else (f"다른 칸 {n_eval - n_same}개" if n_eval else "평가할 수 있는 칸 없음")

    # ---- (ma): the whole reported range of the 6x6 runs
    ma, cv = [], []
    for key, name, _, _, _, rs in COND:
        for P in PROT:
            tx = x5[(key, "Phi+", rs[0])]["t"][P]; idx = err[(key, "Phi+", rs[0])][P]["idx"]
            inall = np.array([all(x <= lim[(key, "Phi+", r, P)] + 1e-9 for r in rs) for x in tx])
            f6 = np.array([p6[(key, "Phi+", r)]["f"][P][idx] for r in rs]); f5 = np.array([x5[(key, "Phi+", r)]["f"][P] for r in rs]); f4 = np.array([x4[(key, "Phi+", r)]["f"][P][idx] for r in rs])
            d65, d54, d64 = (f6 - f5).mean(0), (f5 - f4).mean(0), (f6 - f4).mean(0)
            if inall.any():
                kk = int(np.argmax(np.abs(d65[inall]))); M = float(np.abs(d65[inall]).max())
                ma.append({"key": key, "condition": name, "protocol": P, "n_times": int(inall.sum()), "t_last": float(tx[inall].max()), "M65": M, "t_at_M65": float(tx[inall][kk]), "d65_at_M": float(d65[inall][kk]), "d65_mean": float(d65[inall].mean()),
                           "M54": float(np.abs(d54[inall]).max()), "M64": float(np.abs(d64[inall]).max()), "label": range_label(M)})
            else:
                ma.append({"key": key, "condition": name, "protocol": P, "n_times": 0, "t_last": np.nan, "M65": np.nan, "t_at_M65": np.nan, "d65_at_M": np.nan, "d65_mean": np.nan, "M54": np.nan, "M64": np.nan, "label": "해당 없음"})
    MA = pd.DataFrame(ma); MA.to_csv(AN / "readE.csv", index=False)

    # ---- curves (means over the realisations) and the errors of the 5x5 PEPS
    for key, name, _, _, _, rs in COND:
        for bell in BELLS:
            for P in PROT:
                tx = x5[(key, bell, rs[0])]["t"][P]; f5x = np.array([x5[(key, bell, r)]["f"][P] for r in rs]).mean(0); m5 = {round(float(x), 10): float(v) for x, v in zip(tx, f5x)}
                f4x = np.array([x4[(key, bell, r)]["f"][P] for r in rs]).mean(0); f5p = np.array([p5[(key, bell, r)]["f"][P] for r in rs]); f6p = np.array([p6[(key, bell, r)]["f"][P] for r in rs])
                inn = np.array([t <= lim[(key, bell, r, P)] + 1e-9 for r in rs]); in5 = np.array([t <= p5[(key, bell, r)]["rule"][P] + 1e-9 for r in rs]) & np.isfinite(f5p)
                for k in range(len(t)):
                    cv.append({"key": key, "bell": bell, "protocol": P, "t": t[k], "exact4": float(f4x[k]), "exact5": m5.get(round(float(t[k]), 10), np.nan), "peps5": float(np.nanmean(f5p[:, k])) if np.isfinite(f5p[:, k]).any() else np.nan,
                               "peps5_in": float(np.mean(f5p[in5[:, k], k])) if in5[:, k].any() else np.nan, "n5_in": int(in5[:, k].sum()),
                               "peps6_in": float(np.mean(f6p[inn[:, k], k])) if inn[:, k].any() else np.nan, "n_in": int(inn[:, k].sum()), "n": len(rs)})
    pd.DataFrame(cv).to_csv(AN / "curves.csv", index=False)
    er = [{"key": k[0], "bell": k[1], "r": k[2], "protocol": P, "t": float(e[P]["t"][i]), "e": float(e[P]["e"][i]), "td": float(e[P]["td"][i]), "df": float(e[P]["df"][i]), "allowed": bool(e[P]["t"][i] <= p5[k]["rule"][P] + 1e-9)}
          for k, e in err.items() for P in PROT for i in range(len(e[P]["t"]))]
    pd.DataFrame(er).to_csv(AN / "errors_L5.csv", index=False)

    # ---- verdicts and expectations
    V = [{"reading": "ga", "key": f"{x.key}|{x.protocol}", "value": float(max(x.e_max_pi2_bell, x.e_max_pi2_ctl)), "label": x.label} for x in GA.itertuples()]
    V += [{"reading": "na", "key": x.protocol, "value": float(x.n_late), "label": x.label} for x in NA.itertuples()]
    V += [{"reading": "da", "key": "all", "value": float(n_same), "label": da_label}]
    V += [{"reading": "ra", "key": f"{x.key}|{x.time}|{x.protocol}", "value": float(x.d_mean), "label": x.label} for x in RA.itertuples()]
    V += [{"reading": "ma", "key": f"{x.key}|{x.protocol}", "value": float(x.M65), "label": x.label} for x in MA.itertuples()]
    pd.DataFrame(V).to_csv(AN / "verdicts.csv", index=False)
    nb = lambda P: int(NA[NA.protocol == P].n_late.iloc[0]); mav = MA[MA.n_times > 0]; mdis = mav[mav.key.isin(["rand8", "bondhz2"])]
    EX = pd.DataFrame([
        {"id": "LP1", "expectation": "(가) 15개 라벨이 모두 '첫 되살아남 시각까지 재현한다'", "observed": f"{int(GA.met.sum())}/15", "applicable": True, "hit": bool(GA.met.all())},
        {"id": "LP2a", "expectation": "(나) N에서 늦은 실행 0건", "observed": str(nb("N")), "applicable": True, "hit": nb("N") == 0},
        {"id": "LP2b", "expectation": "(나) R에서 늦은 실행 0건", "observed": str(nb("R")), "applicable": True, "hit": nb("R") == 0},
        {"id": "LP2c", "expectation": "(나) E에서 늦은 실행 0건", "observed": str(nb("E")), "applicable": True, "hit": nb("E") == 0},
        {"id": "LP3", "expectation": "(다) 평가할 수 있는 칸 모두 같은 판정", "observed": f"{n_same}/{n_eval}", "applicable": bool(n_eval), "hit": bool(n_eval and n_same == n_eval)},
        {"id": "LP4", "expectation": "(라) 평가할 수 있는 칸 모두 '0.02 안에서 같다'", "observed": f"{int((RA.label == '0.02 안에서 같다').sum())}/{len(RA)}", "applicable": bool(len(RA)), "hit": bool(len(RA) and (RA.label == "0.02 안에서 같다").all())},
        {"id": "LP5a", "expectation": "(마) 15칸 모두 M ≤ 0.05", "observed": f"{int((mav.M65 <= M_LEVELS[1]).sum())}/{len(mav)} (해당 없음 {len(MA) - len(mav)})", "applicable": bool(len(mav)), "hit": bool(len(mav) and (mav.M65 <= M_LEVELS[1]).all())},
        {"id": "LP5b", "expectation": "(마) 무질서 조건의 여섯 칸은 M ≤ 0.02", "observed": f"{int((mdis.M65 <= M_LEVELS[0]).sum())}/{len(mdis)}", "applicable": bool(len(mdis)), "hit": bool(len(mdis) and (mdis.M65 <= M_LEVELS[0]).all())}])
    EX.to_csv(AN / "expectations.csv", index=False)

    # ---- summary
    def md(df, cols=None, fmt="{:.3f}"):
        df = df if cols is None else df[cols]
        lines = ["| " + " | ".join(str(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
        for row in df.itertuples(index=False, name=None):
            lines.append("| " + " | ".join(("" if (x is None or (isinstance(x, float) and np.isnan(x))) else (fmt.format(x) if isinstance(x, float) else str(x))) for x in row) + " |")
        return "\n".join(lines)
    S = ["# 5×5의 정확 계산과의 대조: 미리 정한 읽기", "", f"runs: 5×5 exact {len(keys)}, 5×5 PEPS {len(keys)}; coupling {A.JU:g}", "", "## 점검", "", md(CK, fmt="{:.1e}"), "",
         "점검 통과." if ok else "**점검 실패 — 읽기를 쓰지 않는다.**", "", "## (가) 5×5에서 PEPS가 세 측정을 재현하는가", "", md(GA), "", "## (나) 규칙이 늦는가 (5×5)", "", md(NA), "",
         "## (다) 6×6 PEPS의 판정 대 5×5 정확 계산의 판정", "", md(DA), "", f"평가할 수 있는 칸 {n_eval}개 가운데 같은 판정 {n_same}개 → **{da_label}**; 5×5 정확과 4×4 정확의 판정이 같은 칸 {int(DA.same_exact4.sum())}/30", "",
         "## (라) 두 시각의 값 (평가할 수 있는 칸; d = 6×6 PEPS − 5×5 정확)", "", md(RA), "", "## (마) 보고 범위 전체의 값", "", md(MA), "",
         "## 사전 예상", "", md(EX), "", f"해당하는 {int(EX.applicable.sum())}개 가운데 {int(EX.hit.sum())}개가 맞았다.", "", "## 판정 없이 보고하는 표", "",
         "실행별 값 `perrun.csv`; 곡선 `curves.csv`; 5×5 PEPS의 오차 `errors_L5.csv`."]
    (AN / "summary.md").write_text("\n".join(S) + "\n")
    print("\n".join(S[4:9])); print(GA[["key", "protocol", "n_ok_bell", "n_bell", "n_ok_ctl", "n_ctl", "e_max_pi2_bell", "e_max_pi2_ctl", "T5_min_bell", "label"]].round(3).to_string(index=False)); print(NA.to_string(index=False))
    print(f"(da) evaluable {n_eval}, same {n_same} -> {da_label}"); print(RA.label.value_counts().to_dict() if len(RA) else {}); print(MA[["key", "protocol", "n_times", "t_last", "M65", "t_at_M65", "M54", "M64", "label"]].round(3).to_string(index=False))
    print(EX.to_string(index=False))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "test"]); a = ap.parse_args()
    {"selfcheck": selfcheck, "test": test}[a.part]()

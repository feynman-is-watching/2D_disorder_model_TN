#!/usr/bin/env python
"""Pre-set readings of the PEPS pulse-protocol study (report/D_pepspulse_plan.md, section 5).  FROZEN before the planned runs existed.

  python scripts/peps_pulse_test.py --part selfcheck      # the rule and criterion functions on synthetic input
  python scripts/peps_pulse_test.py --part test           # checks, readings, expectations -> data/peps_pulse/analysis/

Runs: scripts/run_peps_pulse.py, lattices 4x4 (benchmark; exact reference data/exact_pulse) and 6x6, bond dimension 8.
Protocols P in N (no pulse), R (reversal), E (ordinary echo); pair value f = f_phi of the loop-corrected pair state.

Definitions (plan sections 2.4-2.6)
  e_P(t)     = max(trace distance(PEPS, exact) / 0.02, |f - f_exact| / 0.01)          (4x4 only)
  T_P        = last output time before e_P first exceeds 1 (10 if never; an undefined PEPS state counts as exceeding)
  t_rule(N)  = the three-indicator rule of scripts/analyze_pilot_bond.py ('primary') evaluated on the output grid
  t_rule(R), t_rule(E) = last output time before the first violation of: t <= t_rule(N), cum_P <= 6.3e-5, BP-loop distance of the
               read-out state <= 0.056, BP converged, loop state defined
  reported set of a 6x6 run and protocol: t <= t_rule(P) of the run and t <= W_P, W_P = smallest T_P of the 4x4 runs of the same
               condition and kind (Bell pair / control)
Readings
  (ga) 4x4: per condition and protocol, at least 90 % of the Bell-pair runs and of the control runs have T_P >= pi/2
  (na) 4x4: number of (run, protocol) with t_rule(P) > T_P, per protocol
  (da) 30 cells (condition, protocol, time 0.80 or pi/2): criterion K (mean of the Bell-pair runs > 0.5, at least 90 % of the
       realisations > 0.5, mean of the controls < 0.5) on 6x6 PEPS against K on the exact 4x4 values; a cell is evaluable when the time
       is in the reported set of at least 90 % of the Bell-pair runs and of the control runs
  (ra) evaluable cells: d = f(6x6 PEPS) - f(4x4 exact), same realisation
Environment variables PPT_ROOT, PPT_EXACT, PPT_J, PPT_RS are for the rehearsal only (other folder, off-convention coupling)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from analyze_pilot_bond import RULES, XFILL, XFILL_BL, last_before  # noqa: E402
from compare_peps_exact import trace_distance  # noqa: E402
from mechanism_D import bond_entropy_baseline  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

DATA = Path(os.environ.get("PPT_ROOT", ROOT / "data/peps_pulse")); EXACT = Path(os.environ.get("PPT_EXACT", ROOT / "data/exact_pulse")); AN = DATA / "analysis"
JU = float(os.environ.get("PPT_J", 1.0)); RS = [int(x) for x in os.environ.get("PPT_RS", "0 1 2 3 4 5 6 7 8 9").split()]
D = 8; TOL_TD, TOL_F = 0.02, 0.01; PROT = "NRE"; BELLS = ("Phi+", "none"); LBIG = 6
CUM_MAX, BL_MAX = RULES["R1"]                      # 6.3e-5 and 0.056: the thresholds applied along the path of R and E
PI2 = float(np.round(np.pi / 2, 10)); TSTAR = {"080": 0.8, "pi2": PI2}
COND = [("uni0", "무질서 없음, 장 없음", 0.0, 0.0, 0.0, [0]), ("uni2.31", "무질서 없음, 균일한 장 2.31", 0.0, 2.31, 0.0, [0]), ("uni4.62", "무질서 없음, 균일한 장 4.62", 0.0, 4.62, 0.0, [0]),
        ("rand8", "무작위 장 η = 8", 0.0, 0.0, 8.0, RS), ("bondhz2", "결합 무질서 W = 2 + 균일한 장 4.62", 2.0, 4.62, 0.0, RS)]
NAME = {c[0]: c[1] for c in COND}; STRONG = ("uni4.62", "rand8", "bondhz2")


def fphi(rho):
    rho = np.asarray(rho)
    return (rho[..., 0, 0].real + rho[..., 3, 3].real) / 2 + np.abs(rho[..., 0, 3])


def need(n: int) -> int:
    """'At least 90 % of n': 9 of 10, 1 of 1."""
    return int(math.ceil(0.9 * n - 1e-9))


def first_violation_time(t, bad) -> float:
    """Last output time before the first True of bad (t[-1] if none, 0 if the first output time is bad)."""
    k = np.flatnonzero(np.asarray(bad, bool))
    return float(t[-1]) if k.size == 0 else (float(t[k[0] - 1]) if k[0] > 0 else 0.0)


def rule_times(t, cum, bl, conv, defined, xfill) -> dict:
    """t_rule of the three protocols from the internal indicators (dicts keyed by protocol; xfill of the forward run)."""
    bpbad = lambda P: np.where(np.asarray(conv[P], bool) & np.asarray(defined[P], bool), 0.0, np.inf)
    tbp = last_before(t, bpbad("N"), 0.5)
    r1 = min(last_before(t, cum["N"], RULES["R1"][0]), last_before(t, bl["N"], RULES["R1"][1]), tbp)
    r2 = min(last_before(t, xfill, XFILL), last_before(t, bl["N"], XFILL_BL), tbp)
    out = {"N": min(r1, r2), "N_R1": r1, "N_R2": r2}
    for P in "RE":
        with np.errstate(invalid="ignore"):
            bad = (t > out["N"] + 1e-9) | ~np.isfinite(cum[P]) | (cum[P] > CUM_MAX) | ~np.isfinite(bl[P]) | (bl[P] > BL_MAX) | ~np.asarray(conv[P], bool) | ~np.asarray(defined[P], bool)
        out[P] = first_violation_time(t, bad)
    return out


def criterion(bell_vals, ctl_vals, n_total: int) -> dict:
    """Criterion K from the values of the runs that count (the others are outside their reported set)."""
    b, c = np.asarray(bell_vals, float), np.asarray(ctl_vals, float)
    return {"bell_mean": float(b.mean()) if b.size else np.nan, "n_above": int((b > 0.5).sum()), "ctl_mean": float(c.mean()) if c.size else np.nan,
            "met": bool(b.size and c.size and b.mean() > 0.5 and (b > 0.5).sum() >= need(n_total) and c.mean() < 0.5)}


def size_label(d) -> str:
    d = np.asarray(d, float)
    m = float(d.mean())
    if abs(m) <= 0.02:
        return "0.02 안에서 같다"
    if d.size == 1:
        return "다르다"
    se = float(d.std(ddof=1) / np.sqrt(d.size))
    return "다르다" if (se == 0 or abs(m) >= 2 * se) else "가려지지 않는다"


# ----------------------------------------------------------------------------- loading
def peps_dir(L, key, bell):
    _, _, W, hz, _, _ = next(c for c in COND if c[0] == key)
    return DATA / (f"L{L}_hx0.5_J{JU:g}_{bell}" + (f"_W{W:g}" if W else "") + (f"_hz{hz:g}" if hz else "") + f"_D{D}")


def exact_dir(key, bell):
    _, _, W, hz, _, _ = next(c for c in COND if c[0] == key)
    return EXACT / (f"L4_hx0.5_J{JU:g}_{bell}" + (f"_W{W:g}" if W else "") + (f"_hz{hz:g}" if hz else ""))


def baseline(lat, Jb, t, bell) -> np.ndarray:
    """Bond entropies of the h_x = 0 evolution (times x bonds).  With a Bell pair the pair bond stays at ln 2 (the definition used so
    far); without one (control) the pair bond is an ordinary bond with spectrum (cos^2, sin^2)(J_ab t)."""
    S0 = bond_entropy_baseline(lat, Jb, t)
    if bell == "none":
        k = lat.bonds().index(tuple(lat.pair())); c2 = np.cos(Jb[k] * t) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            S0[:, k] = -(np.where(c2 > 0, c2 * np.log(c2), 0.0) + np.where(c2 < 1, (1 - c2) * np.log(1 - c2), 0.0))
    return S0


def load_peps(L, key, bell, r) -> dict:
    eta = next(c for c in COND if c[0] == key)[4]
    z = np.load(peps_dir(L, key, bell) / f"eta{eta:g}_r{r:04d}.npz", allow_pickle=True); meta = json.loads(str(z["meta"]))
    assert meta["L"] == L and meta["D"] == D and abs(meta["J"] - JU) < 1e-12 and meta["bell"] == bell and meta["r"] == r and abs(meta["dt"] - 0.025) < 1e-12
    t = np.asarray(z["times"], float); lat = Lattice(L); run = {"L": L, "key": key, "bell": bell, "r": r, "t": t, "meta": meta, "z": z}
    run["rho"] = {P: np.asarray(z[f"rho_loop_{P}"]) for P in PROT}; run["rho_bp"] = {P: np.asarray(z[f"rho_bp_{P}"]) for P in PROT}
    run["defined"] = {P: np.isfinite(run["rho"][P]).all(axis=(1, 2)) for P in PROT}
    run["f"] = {P: np.where(run["defined"][P], fphi(np.nan_to_num(run["rho"][P])), np.nan) for P in PROT}
    run["bl"] = {P: np.array([trace_distance(run["rho_bp"][P][k], run["rho"][P][k]) for k in range(len(t))]) for P in PROT}
    run["conv"] = {P: np.asarray(z[f"bp_conv_{P}"]).astype(bool) for P in PROT}; run["cum"] = {P: np.asarray(z[f"cum_{P}"], float) for P in PROT}
    spec = np.asarray(z["bond_spec"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        Sb = -np.sum(np.where(spec > 0, spec * np.log(spec), 0.0), axis=2)
    Sb[~np.isfinite(spec).all(axis=2)] = np.nan
    run["xfill"] = np.maximum.accumulate(((Sb - baseline(lat, np.asarray(z["J_bond"], float), t, bell)) / np.log(D)).max(1))
    run["rule"] = rule_times(t, run["cum"], run["bl"], run["conv"], run["defined"], run["xfill"])
    return run


def load_exact(key, bell, r, t) -> dict:
    eta = next(c for c in COND if c[0] == key)[4]
    z = np.load(exact_dir(key, bell) / f"eta{eta:g}_r{r:04d}.npz", allow_pickle=True)
    te = np.asarray(z["times_echo"], float); assert len(te) == len(t) and np.abs(te - t).max() < 1e-12, "the output grid differs from the echo grid of the exact run"
    tt = np.asarray(z["times"], float); idx = np.array([int(np.argmin(np.abs(tt - x))) for x in t]); assert np.abs(tt[idx] - t).max() < 1e-12
    rho = {"N": np.asarray(z["rho_N"])[idx], "R": np.asarray(z["rho_R"])[idx, 0], "E": np.asarray(z["rho_E"])}
    return {"rho": rho, "f": {P: fphi(rho[P]) for P in PROT}, "z": z}


def errors(run, ex) -> dict:
    """Normalised errors of a 4x4 run against the exact reference: total (loop-corrected PEPS) and, from the dense-state pair
    states, the evolution part (dense vs exact) and the contraction part (loop vs dense)."""
    t = run["t"]; out = {}
    for P in PROT:
        td = np.array([trace_distance(run["rho"][P][k], ex["rho"][P][k]) for k in range(len(t))]); df = np.abs(run["f"][P] - ex["f"][P])
        e = np.maximum(td / TOL_TD, df / TOL_F); e[~np.isfinite(e)] = np.inf
        out[P] = {"e": e, "td": td, "df": run["f"][P] - ex["f"][P], "T": last_before(t, e, 1.0)}
        if f"rho_dense_{P}" in run["z"].files:
            dn = np.asarray(run["z"][f"rho_dense_{P}"]); fd = fphi(dn)
            out[P]["e_evo"] = np.maximum(np.array([trace_distance(dn[k], ex["rho"][P][k]) for k in range(len(t))]) / TOL_TD, np.abs(fd - ex["f"][P]) / TOL_F)
            out[P]["e_con"] = np.maximum(np.array([trace_distance(run["rho"][P][k], dn[k]) for k in range(len(t))]) / TOL_TD, np.abs(run["f"][P] - fd) / TOL_F)
    return out


def at(t, y, x) -> float:
    k = int(np.argmin(np.abs(t - x))); assert abs(t[k] - x) < 1e-9
    return float(y[k])


# ----------------------------------------------------------------------------- parts
def selfcheck():
    t = np.round(np.arange(0.2, 2.01, 0.2), 10); n = len(t); ones = np.ones(n, bool)
    cum = {P: np.linspace(1e-6, 1e-4, n) for P in PROT}; bl = {P: np.full(n, 0.01) for P in PROT}; conv = {P: ones.copy() for P in PROT}; dfn = {P: ones.copy() for P in PROT}; x = np.full(n, 0.1)
    r = rule_times(t, cum, bl, conv, dfn, x); k = int(np.flatnonzero(cum["N"] > 6.3e-5)[0]); assert r["N"] == t[k - 1] == r["R"] == r["E"], r
    cum2 = dict(cum); cum2["R"] = cum["N"] + 5e-5; r = rule_times(t, cum2, bl, conv, dfn, x); assert r["R"] < r["N"] and r["E"] == r["N"]
    bl2 = dict(bl); bl2["E"] = np.where(t > 0.5, 0.06, 0.01); r = rule_times(t, cum, bl2, conv, dfn, x); assert r["E"] == 0.4 and r["R"] == r["N"]
    x2 = np.where(t > 0.9, 0.4, 0.1); r = rule_times(t, cum, bl, conv, dfn, x2); assert r["N"] == 0.8 and r["R"] == 0.8 and r["E"] == 0.8
    dfn2 = {P: ones.copy() for P in PROT}; dfn2["N"][0] = False; r = rule_times(t, cum, bl, conv, dfn2, x); assert r["N"] == 0.0 and r["R"] == 0.0
    cv2 = {P: ones.copy() for P in PROT}; cv2["R"][2] = False; r = rule_times(t, cum, bl, cv2, dfn, x); assert r["R"] == 0.4
    blnan = dict(bl); blnan["R"] = np.where(t > 0.9, np.nan, 0.01); r = rule_times(t, cum, blnan, conv, dfn, x); assert r["R"] == 0.8
    assert first_violation_time(t, np.zeros(n, bool)) == t[-1] and first_violation_time(t, np.array([True] + [False] * (n - 1))) == 0.0
    assert need(10) == 9 and need(1) == 1 and need(3) == 3 and need(20) == 18
    K = criterion([0.6] * 9 + [0.4], [0.4] * 10, 10); assert K["met"] and K["n_above"] == 9
    assert not criterion([0.6] * 8 + [0.4] * 2, [0.4] * 10, 10)["met"] and not criterion([0.6] * 10, [0.51] * 10, 10)["met"] and not criterion([0.9] * 8, [0.1] * 10, 10)["met"]
    assert criterion([0.7], [0.3], 1)["met"] and not criterion([0.5], [0.3], 1)["met"] and not criterion([], [0.3], 1)["met"]
    assert size_label([0.01] * 5) == "0.02 안에서 같다" and size_label([0.05]) == "다르다" and size_label([0.05, 0.06, 0.04, 0.05]) == "다르다" and size_label([0.3, -0.2, 0.1, -0.1]) == "가려지지 않는다"
    assert abs(fphi(np.diag([0.5, 0, 0, 0.5]) + 0.5 * (np.eye(4)[[3, 2, 1, 0]] * np.array([1, 0, 0, 1])[:, None])) - 1.0) < 1e-12
    print("selfcheck passed: rule times, criterion K, size label, 90 % counts")


def test():
    AN.mkdir(parents=True, exist_ok=True)
    runs = {(L, key, bell, r): load_peps(L, key, bell, r) for L in (4, LBIG) for key, _, _, _, _, rs in COND for bell in BELLS for r in rs}
    t = runs[(4, "uni0", "Phi+", 0)]["t"]; assert all(np.abs(v["t"] - t).max() < 1e-12 for v in runs.values()) and abs(at(t, t, PI2) - PI2) < 1e-12 and abs(at(t, t, 0.8) - 0.8) < 1e-12
    exact = {(key, bell, r): load_exact(key, bell, r, t) for key, _, _, _, _, rs in COND for bell in BELLS for r in rs}
    err = {k: errors(runs[(4,) + k], exact[k]) for k in exact}

    # ---- checks
    chk = []
    psi = {"Phi+": np.array([1, 0, 0, 1]) / np.sqrt(2), "none": np.ones(4) / 2}
    d0 = max(float(np.abs(np.asarray(v["z"]["rho_bp_t0"]) - np.outer(psi[k[2]], psi[k[2]].conj())).max()) for k, v in runs.items())
    chk.append({"check": "(iii) pair state at t = 0 read by BP against the initial state (all runs)", "value": d0, "tol": 1e-8, "ok": d0 < 1e-8})
    l4, l6 = Lattice(4), Lattice(LBIG); off = (LBIG - 4) // 2; smap = np.array([l6.index(*(np.array(l4.coords(s)) + off)) for s in range(l4.N)])
    b6 = {tuple(sorted(bd)): k for k, bd in enumerate(l6.bonds())}; bmap = np.array([b6[tuple(sorted((smap[i], smap[j])))] for i, j in l4.bonds()])
    du = max(float(np.abs(np.asarray(runs[(LBIG,) + k]["z"]["u_field"])[smap] - np.asarray(runs[(4,) + k]["z"]["u_field"])).max()) for k in exact)
    dh = max(float(np.abs(np.asarray(runs[(LBIG,) + k]["z"]["h_field"])[smap] - np.asarray(runs[(4,) + k]["z"]["h_field"])).max()) for k in exact)
    dj = max(float(np.abs(np.asarray(runs[(LBIG,) + k]["z"]["J_bond"])[bmap] - np.asarray(runs[(4,) + k]["z"]["J_bond"])).max()) for k in exact)
    dx = max(max(float(np.abs(np.asarray(runs[(4,) + k]["z"]["h_field"]) - np.asarray(exact[k]["z"]["h_field"])).max()), float(np.abs(np.asarray(runs[(4,) + k]["z"]["J_bond"]) - np.asarray(exact[k]["z"]["J_bond"])).max())) for k in exact)
    chk.append({"check": "(ii) landscape, field and couplings of the 6x6 runs equal those of the 4x4 runs on the centre block", "value": max(du, dh, dj), "tol": 1e-12, "ok": max(du, dh, dj) < 1e-12})
    chk.append({"check": "(ii) field and couplings of the 4x4 PEPS runs equal those of the exact runs", "value": dx, "tol": 1e-12, "ok": dx < 1e-12})
    assert tuple(l6.pair()) == (int(smap[l4.pair()[0]]), int(smap[l4.pair()[1]]))
    e02 = max(float(err[k][P]["e"][0]) for k in err for P in PROT)
    chk.append({"check": "(iv) normalised error of the 4x4 PEPS at the first output time (all runs and protocols)", "value": e02, "tol": 0.25, "ok": e02 < 0.25})
    CK = pd.DataFrame(chk); CK.to_csv(AN / "checks.csv", index=False); ok = bool(CK.ok.all())

    # ---- per run
    rows = []
    for (L, key, bell, r), v in runs.items():
        row = {"L": L, "key": key, "condition": NAME[key], "bell": bell, "r": r, "t_rule_N": v["rule"]["N"], "t_rule_N_R1": v["rule"]["N_R1"], "t_rule_N_R2": v["rule"]["N_R2"], "t_rule_R": v["rule"]["R"], "t_rule_E": v["rule"]["E"],
               "max_bond": int(v["meta"]["max_bond"]), "wall_min": v["meta"]["wall_seconds"] / 60, "xfill_end": float(v["xfill"][-1])}
        for P in PROT:
            row.update({f"n_undefined_{P}": int((~v["defined"][P]).sum()), f"n_unconverged_{P}": int((~v["conv"][P]).sum()), f"cum_end_{P}": float(v["cum"][P][-1]), f"bl_max_{P}": float(np.nanmax(v["bl"][P])),
                        f"f_{P}_080": at(t, v["f"][P], 0.8), f"f_{P}_pi2": at(t, v["f"][P], PI2)})
            if L == 4:
                e = err[(key, bell, r)][P]
                row.update({f"T_{P}": e["T"], f"late_{P}": bool(v["rule"][P] > e["T"] + 1e-9), f"margin_{P}": e["T"] - v["rule"][P], f"e_max_{P}": float(np.max(e["e"])),
                            f"fx_{P}_080": at(t, exact[(key, bell, r)]["f"][P], 0.8), f"fx_{P}_pi2": at(t, exact[(key, bell, r)]["f"][P], PI2)})
        rows.append(row)
    PR = pd.DataFrame(rows); PR.to_csv(AN / "perrun.csv", index=False); p4 = PR[PR.L == 4]; p6 = PR[PR.L == LBIG]

    # ---- (ga) 4x4: does the PEPS reproduce the three read-outs up to the first revival time
    ga = []
    for key, name, *_ in COND:
        for P in PROT:
            rec = {"key": key, "condition": name, "protocol": P}
            for bell, tag in (("Phi+", "bell"), ("none", "ctl")):
                T = p4[(p4.key == key) & (p4.bell == bell)][f"T_{P}"].to_numpy()
                rec.update({f"n_{tag}": len(T), f"n_ok_{tag}": int((T >= PI2 - 1e-9).sum()), f"T_mean_{tag}": float(T.mean()), f"T_min_{tag}": float(T.min()), f"n_never_{tag}": int((T >= t[-1] - 1e-9).sum())})
            rec["met"] = bool(rec["n_ok_bell"] >= need(rec["n_bell"]) and rec["n_ok_ctl"] >= need(rec["n_ctl"]))
            rec["label"] = "첫 되살아남 시각까지 재현한다" if rec["met"] else "재현하지 못한다"
            ga.append(rec)
    GA = pd.DataFrame(ga); GA.to_csv(AN / "readA.csv", index=False)

    # ---- (na) 4x4: is the rule late
    na = []
    for P in PROT:
        late = p4[p4[f"late_{P}"]]; n = int(len(late))
        na.append({"protocol": P, "n_runs": len(p4), "n_late": n, "max_late_by": float((-late[f"margin_{P}"]).max()) if n else 0.0, "margin_min": float(p4[f"margin_{P}"].min()), "margin_median": float(p4[f"margin_{P}"].median()),
                   "label": "늦은 실행이 없었다" if n == 0 else f"늦은 실행 {n}건", "late_runs": "; ".join(f"{x.key} {x.bell} r{x.r}" for x in late.itertuples())})
    NA = pd.DataFrame(na); NA.to_csv(AN / "readB.csv", index=False)

    # ---- reported sets of the 6x6 runs
    W = {(key, bell, P): float(p4[(p4.key == key) & (p4.bell == bell)][f"T_{P}"].min()) for key, *_ in COND for bell in BELLS for P in PROT}
    lim = {(key, bell, r, P): min(float(runs[(LBIG, key, bell, r)]["rule"][P]), W[(key, bell, P)]) for key, _, _, _, _, rs in COND for bell in BELLS for r in rs for P in PROT}
    pd.DataFrame([{"key": k[0], "condition": NAME[k[0]], "bell": k[1], "r": k[2], "protocol": k[3], "t_rule": float(runs[(LBIG, k[0], k[1], k[2])]["rule"][k[3]]), "W_from_L4": W[(k[0], k[1], k[3])], "reported_until": v}
                  for k, v in lim.items()]).to_csv(AN / "reported.csv", index=False)

    # ---- (da) and (ra): the 30 cells
    da, ra = [], []
    for key, name, _, _, _, rs in COND:
        n = len(rs)
        for tg, ts in TSTAR.items():
            for P in PROT:
                inb = [r for r in rs if ts <= lim[(key, "Phi+", r, P)] + 1e-9]; inc = [r for r in rs if ts <= lim[(key, "none", r, P)] + 1e-9]
                evaluable = len(inb) >= need(n) and len(inc) >= need(n)
                Kx = criterion([at(t, exact[(key, "Phi+", r)]["f"][P], ts) for r in rs], [at(t, exact[(key, "none", r)]["f"][P], ts) for r in rs], n)
                K6 = criterion([at(t, runs[(LBIG, key, "Phi+", r)]["f"][P], ts) for r in inb], [at(t, runs[(LBIG, key, "none", r)]["f"][P], ts) for r in inc], n)
                da.append({"key": key, "condition": name, "time": tg, "protocol": P, "n": n, "n_in_bell": len(inb), "n_in_ctl": len(inc), "evaluable": bool(evaluable), "exact4_bell": Kx["bell_mean"], "exact4_n_above": Kx["n_above"],
                           "exact4_ctl": Kx["ctl_mean"], "exact4_met": Kx["met"], "peps6_bell": K6["bell_mean"], "peps6_n_above": K6["n_above"], "peps6_ctl": K6["ctl_mean"], "peps6_met": K6["met"] if evaluable else None,
                           "same": bool(K6["met"] == Kx["met"]) if evaluable else None})
                if evaluable:
                    d = np.array([at(t, runs[(LBIG, key, "Phi+", r)]["f"][P], ts) - at(t, exact[(key, "Phi+", r)]["f"][P], ts) for r in inb])
                    dc = np.array([at(t, runs[(LBIG, key, "none", r)]["f"][P], ts) - at(t, exact[(key, "none", r)]["f"][P], ts) for r in inc])
                    ra.append({"key": key, "condition": name, "time": tg, "protocol": P, "n": len(d), "d_mean": float(d.mean()), "d_se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan, "d_min": float(d.min()),
                               "d_max": float(d.max()), "label": size_label(d), "d_ctl_mean": float(dc.mean()), "label_ctl": size_label(dc)})
    DA = pd.DataFrame(da); DA.to_csv(AN / "readC.csv", index=False); RA = pd.DataFrame(ra); RA.to_csv(AN / "readD.csv", index=False)
    ev = DA[DA.evaluable]; n_eval = int(len(ev)); n_same = int(ev.same.astype(bool).sum()) if n_eval else 0
    da_label = "이 범위로는 말할 수 없다" if n_eval < 20 else ("6×6에서 같은 판정" if n_same == n_eval else f"다른 칸 {n_eval - n_same}개")

    # ---- curves (mean over the runs inside their reported set; 4x4: all runs)
    cv = []
    for key, name, _, _, _, rs in COND:
        for bell in BELLS:
            for P in PROT:
                f4 = np.array([runs[(4, key, bell, r)]["f"][P] for r in rs]); fx = np.array([exact[(key, bell, r)]["f"][P] for r in rs]); f6 = np.array([runs[(LBIG, key, bell, r)]["f"][P] for r in rs])
                inn = np.array([t <= lim[(key, bell, r, P)] + 1e-9 for r in rs])
                with np.errstate(invalid="ignore"):
                    m6 = np.array([np.nanmean(np.where(inn[:, k], f6[:, k], np.nan)) if inn[:, k].any() else np.nan for k in range(len(t))])
                for k in range(len(t)):
                    cv.append({"key": key, "bell": bell, "protocol": P, "t": t[k], "exact4": float(fx[:, k].mean()), "peps4": float(np.nanmean(f4[:, k])) if np.isfinite(f4[:, k]).any() else np.nan, "peps6_in": float(m6[k]), "n_in": int(inn[:, k].sum()), "n": len(rs)})
    pd.DataFrame(cv).to_csv(AN / "curves.csv", index=False)
    er = []
    for (key, bell, r), e in err.items():
        for P in PROT:
            for k in range(len(t)):
                er.append({"key": key, "bell": bell, "r": r, "protocol": P, "t": t[k], "e": float(e[P]["e"][k]), "td": float(e[P]["td"][k]), "df": float(e[P]["df"][k]),
                           "e_evo": float(e[P]["e_evo"][k]) if "e_evo" in e[P] else np.nan, "e_con": float(e[P]["e_con"][k]) if "e_con" in e[P] else np.nan})
    pd.DataFrame(er).to_csv(AN / "errors_L4.csv", index=False)

    # ---- verdicts and expectations
    V = [{"reading": "ga", "key": f"{x.key}|{x.protocol}", "value": float(min(x.T_min_bell, x.T_min_ctl)), "label": x.label} for x in GA.itertuples()]
    V += [{"reading": "na", "key": x.protocol, "value": float(x.n_late), "label": x.label} for x in NA.itertuples()]
    V += [{"reading": "da", "key": "all", "value": float(n_same), "label": da_label}]
    V += [{"reading": "ra", "key": f"{x.key}|{x.time}|{x.protocol}", "value": float(x.d_mean), "label": x.label} for x in RA.itertuples()]
    VD = pd.DataFrame(V); VD.to_csv(AN / "verdicts.csv", index=False)
    strong_cells = RA[RA.key.isin(STRONG)]; a_cell = RA[(RA.key == "uni0") & (RA.time == "pi2") & (RA.protocol == "N")]
    e6 = p6[(p6.key == "bondhz2") & (p6.bell == "Phi+")]; in_e = [r for r in RS if PI2 <= lim[("bondhz2", "Phi+", r, "E")] + 1e-9]; in_n = [r for r in RS if PI2 <= lim[("bondhz2", "Phi+", r, "N")] + 1e-9]
    fE = float(e6[e6.r.isin(in_e)]["f_E_pi2"].mean()) if in_e else np.nan; fN = float(e6[e6.r.isin(in_n)]["f_N_pi2"].mean()) if in_n else np.nan
    ev5 = bool(DA[(DA.key == "bondhz2") & (DA.time == "pi2") & DA.protocol.isin(["E", "N"])].evaluable.all())
    nb = lambda P: int(NA[NA.protocol == P].n_late.iloc[0])
    EX = pd.DataFrame([
        {"id": "PP1", "expectation": "(가) 15개 라벨이 모두 '첫 되살아남 시각까지 재현한다'", "observed": f"{int(GA.met.sum())}/15", "applicable": True, "hit": bool(GA.met.all())},
        {"id": "PP2a", "expectation": "(나) N에서 늦은 실행 0건", "observed": str(nb("N")), "applicable": True, "hit": nb("N") == 0},
        {"id": "PP2b", "expectation": "(나) R에서 늦은 실행 0건", "observed": str(nb("R")), "applicable": True, "hit": nb("R") == 0},
        {"id": "PP2c", "expectation": "(나) E에서 늦은 실행 0건", "observed": str(nb("E")), "applicable": True, "hit": nb("E") == 0},
        {"id": "PP3", "expectation": "(다) 평가할 수 있는 칸이 26개 이상이고 모두 4×4 정확 계산과 같은 판정", "observed": f"{n_same}/{n_eval}", "applicable": True, "hit": bool(n_eval >= 26 and n_same == n_eval)},
        {"id": "PP4a", "expectation": "(라) 센 장이 있는 세 조건의 평가할 수 있는 칸이 모두 '0.02 안에서 같다'", "observed": f"{int((strong_cells.label == '0.02 안에서 같다').sum())}/{len(strong_cells)}",
         "applicable": bool(len(strong_cells)), "hit": bool(len(strong_cells) and (strong_cells.label == "0.02 안에서 같다").all())},
        {"id": "PP4b", "expectation": "(라) 장이 없는 조건의 N·π/2 칸은 '다르다'이고 6×6이 높다", "observed": (f"{a_cell.label.iloc[0]} ({a_cell.d_mean.iloc[0]:+.3f})" if len(a_cell) else "평가할 수 없는 칸"),
         "applicable": bool(len(a_cell)), "hit": bool(len(a_cell) and a_cell.label.iloc[0] == "다르다" and a_cell.d_mean.iloc[0] > 0)},
        {"id": "PP5", "expectation": "결합 무질서 + 장의 π/2에서 6×6의 f_E 평균 > 0.8이고 f_N 평균 < 0.6", "observed": f"f_E {fE:.3f} (n {len(in_e)}), f_N {fN:.3f} (n {len(in_n)})" + ("" if ev5 else "; 평가할 수 없는 칸"),
         "applicable": ev5, "hit": bool(ev5 and np.isfinite(fE) and np.isfinite(fN) and fE > 0.8 and fN < 0.6)}])
    EX.to_csv(AN / "expectations.csv", index=False)

    # ---- summary
    def md(df, cols=None, fmt="{:.3f}"):
        df = df if cols is None else df[cols]
        lines = ["| " + " | ".join(str(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
        for row in df.itertuples(index=False, name=None):
            lines.append("| " + " | ".join(("" if (isinstance(x, float) and np.isnan(x)) else (fmt.format(x) if isinstance(x, float) else str(x))) for x in row) + " |")
        return "\n".join(lines)
    S = ["# PEPS로 읽은 세 측정: 미리 정한 읽기", "", f"runs: 4×4 {len(p4)}, 6×6 {len(p6)}; coupling {JU:g}; exact reference {EXACT.relative_to(ROOT) if EXACT.is_relative_to(ROOT) else EXACT}", "", "## 점검", "", md(CK, fmt="{:.1e}"), "",
         "점검 통과." if ok else "**점검 실패 — 읽기를 쓰지 않는다.**", "", "## (가) 4×4에서 PEPS가 세 측정을 재현하는가", "", md(GA), "", "## (나) 규칙이 늦는가 (4×4)", "", md(NA), "",
         "## (다) 6×6의 판정 대 4×4 정확 계산의 판정", "", md(DA), "", f"평가할 수 있는 칸 {n_eval}개 가운데 같은 판정 {n_same}개 → **{da_label}**", "", "## (라) 격자 크기에 따른 차이 (평가할 수 있는 칸)", "", md(RA), "",
         "## 사전 예상", "", md(EX), "", f"해당하는 {int(EX.applicable.sum())}개 가운데 {int(EX.hit.sum())}개가 맞았다(평가할 수 없는 칸에 대한 예상은 '해당 없음'으로 센다).", "", "## 판정 없이 보고하는 표", "",
         "실행별 값 `perrun.csv`; 6×6의 보고 범위 `reported.csv`; 곡선 `curves.csv`; 4×4의 오차(총오차, 시간진화 쪽, 수축 쪽) `errors_L4.csv`."]
    (AN / "summary.md").write_text("\n".join(S) + "\n")
    print("\n".join(S[4:9])); print(GA[["key", "protocol", "n_ok_bell", "n_bell", "n_ok_ctl", "n_ctl", "T_min_bell", "T_min_ctl", "label"]].to_string(index=False)); print(NA.to_string(index=False))
    print(f"(da) evaluable {n_eval}, same {n_same} -> {da_label}"); print(EX.to_string(index=False))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "test"]); a = ap.parse_args()
    {"selfcheck": selfcheck, "test": test}[a.part]()

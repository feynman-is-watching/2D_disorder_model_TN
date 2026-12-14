#!/usr/bin/env python
"""Order of the disorder average in the pair read-out: fixed landscape against shot-to-shot noise (report/D_noiseavg_plan.md).

FROZEN before the runs (copy in review/); do not edit afterwards.

Exact 4x4 runs of scripts/run_pulse.py: runs with the planted pair for the realisations r 0..99, controls r 0..29, random longitudinal
field eta = 1, 2, 4, 8, 16.  r 0..9 are the stored runs (data/exact_etapulse: eta 1, 2, 16; data/exact_pulse: eta 4, 8), r >= 10 the
new ones (data/exact_noiseavg).  Sequences: N (pair as read), R (reversal), E (echo).

For one realisation: pop_r = (rho_00,00 + rho_11,11)/2, c_r = rho_00,11, f_phi = pop_r + |c_r|, F_fix = pop_r + Re c_r.
    A     = mean_r f_phi(rho_r)            fixed, known landscape (the values reported so far)
    B     = E pop + |E c|                  the landscape is drawn anew in every shot; the experiment averages the state
    A_fix = mean_r F_fix                   the same in both readings;  A_fix <= B <= A
    G     = A - A_fix >= A - B             upper bound on the dependence on the order (a plain mean)
    u     = (|sum c|^2 - sum |c|^2) / (n (n - 1))   unbiased estimate of |E c|^2;  B = mean pop + sqrt(max(u, 0))
    kappa = sqrt(max(u, 0)) / mean|c|      share of the coherence that survives the average
    Delta = A - B                          interval from the jackknife standard error of Delta itself
Intervals: 95 % (z = 1.96), delete-one jackknife; the interval of B puts both parts at their ends.

Readings (4x4, 100 realisations; section 5 of the plan):
  (ga)  pair as read, Jt = pi/2, pi, 3pi/2:  kappa_hi < 0.3 "평균하면 사라진다" | kappa_lo > 0.7 "남는다" | else "가려지지 않는다"
  (na)  R, E at the same times:  G_hi < 0.03 "기대지 않는다" | Delta_lo > 0.03 "기댄다" | else "가려지지 않는다"
  (da)  30 cells (eta x sequence x Jt 0.80, pi/2):  K_noise = B_lo > 1/2 and control mean + 1.96 se < 1/2;
        K_fixed = A > 1/2 and >= 90 % of the realisations > 1/2 and control mean < 1/2;  "below" = B_hi < 1/2
  (ra)  R, E: first output time of the 0.2 grid at which the mean is below 1/2, tau_A against tau_B:
        both never or |difference| <= 0.2 "같다" | tau_B earlier by more than 0.2 "잡음에서 더 이르다"

  ~/miniconda3/envs/tn-ent/bin/python scripts/noiseavg_test.py --part selfcheck | test
env (rehearsal and mock only): NA_NEW, NA_OLD=0, NA_J, NA_NP, NA_NC, NA_ETAS, NA_OUT, NA_MOCK=1, NA_STAGEC=0, NA_BIG=0, NA_TMAX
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
from tnent import Lattice, circuit, landscape  # noqa: E402

NEW = Path(os.environ.get("NA_NEW", ROOT / "data/exact_noiseavg"))
USE_OLD = os.environ.get("NA_OLD", "1") == "1"
JS = os.environ.get("NA_J", "1")
NP_, NC_ = int(os.environ.get("NA_NP", "100")), int(os.environ.get("NA_NC", "30"))
ETAS = [int(x) for x in os.environ.get("NA_ETAS", "1 2 4 8 16").split()]
AN = Path(os.environ.get("NA_OUT", NEW / "analysis"))
MOCK = os.environ.get("NA_MOCK", "0") == "1"
STAGEC = os.environ.get("NA_STAGEC", "1") == "1" and not MOCK
BIG = os.environ.get("NA_BIG", "1") == "1"
TMAX = float(os.environ.get("NA_TMAX", "10"))
OLD = {1: "exact_etapulse", 2: "exact_etapulse", 16: "exact_etapulse", 4: "exact_pulse", 8: "exact_pulse"}
SEED = 20261106
PROT = ("N", "R", "E")
Z = 1.96
REV = (("pi/2", np.pi / 2), ("pi", np.pi), ("3pi/2", 1.5 * np.pi))
CELLT = (("0.80", 0.8), ("pi/2", np.pi / 2))
K_LO, K_HI, G_MAX, D_MIN, TAU_TOL = 0.7, 0.3, 0.03, 0.03, 0.2


# ----------------------------------------------------------------------------- estimators
def ustat(c):
    n = len(c)
    return (abs(c.sum()) ** 2 - (abs(c) ** 2).sum()) / (n * (n - 1))


def jack_se(vals):
    n = len(vals)
    return float(np.sqrt((n - 1) / n * ((vals - vals.mean()) ** 2).sum()))


def summary(pop, c) -> dict:
    pop = np.asarray(pop, float); c = np.asarray(c, complex); n = len(c)
    f = pop + np.abs(c); ffix = pop + c.real
    u = ustat(c); S, Q = c.sum(), (np.abs(c) ** 2).sum()
    u_del = (np.abs(S - c) ** 2 - (Q - np.abs(c) ** 2)) / ((n - 1) * (n - 2))
    se_u = jack_se(u_del); se_pop = float(pop.std(ddof=1) / np.sqrt(n)); u_lo, u_hi = u - Z * se_u, u + Z * se_u
    r = lambda x: float(np.sqrt(max(x, 0.0)))
    mc = float(np.abs(c).mean()); se_mc = float(np.abs(c).std(ddof=1) / np.sqrt(n))
    d_del = (np.abs(c).sum() - np.abs(c)) / (n - 1) - np.sqrt(np.clip(u_del, 0, None)); se_d = jack_se(d_del)
    g = np.abs(c) - c.real; G, se_G = float(g.mean()), float(g.std(ddof=1) / np.sqrt(n))
    return {"n": n, "A": float(f.mean()), "se_A": float(f.std(ddof=1) / np.sqrt(n)), "A_fix": float(ffix.mean()), "se_A_fix": float(ffix.std(ddof=1) / np.sqrt(n)),
            "pop": float(pop.mean()), "mean_abs_c": mc, "B_plain": float(pop.mean() + abs(c.mean())), "u": float(u), "se_u": se_u,
            "B_u": float(pop.mean() + r(u)), "B_lo": float(pop.mean() - Z * se_pop + r(u_lo)), "B_hi": float(pop.mean() + Z * se_pop + r(u_hi)),
            "kappa": r(u) / mc if mc > 0 else np.nan, "kappa_lo": r(u_lo) / (mc + Z * se_mc), "kappa_hi": min(r(u_hi) / max(mc - Z * se_mc, 1e-12), 9.99),
            "Delta": mc - r(u), "se_Delta": se_d, "Delta_lo": mc - r(u) - Z * se_d, "Delta_hi": mc - r(u) + Z * se_d,
            "G": G, "se_G": se_G, "G_lo": G - Z * se_G, "G_hi": G + Z * se_G, "g_max": float(g.max()), "frac_above": float((f > 0.5).mean())}


def parts(rho):
    return 0.5 * (rho[..., 0, 0] + rho[..., 3, 3]).real, rho[..., 0, 3]


# ----------------------------------------------------------------------------- labels
def label_a(k_lo, k_hi) -> str:
    return "평균하면 사라진다" if k_hi < K_HI else "남는다" if k_lo > K_LO else "가려지지 않는다"


def label_b(G_hi, D_lo) -> str:
    return "기대지 않는다" if G_hi < G_MAX else "기댄다" if D_lo > D_MIN else "가려지지 않는다"


def k_fixed(A, frac, A_ctrl) -> bool:
    return bool(A > 0.5 and frac >= 0.9 - 1e-12 and A_ctrl < 0.5)


def k_noise(B_lo, A_ctrl_hi) -> bool:
    return bool(B_lo > 0.5 and A_ctrl_hi < 0.5)


def first_below(t, y) -> float:
    i = np.flatnonzero(np.asarray(y) < 0.5)
    return float(t[i[0]]) if len(i) else np.inf


def label_d(tA, tB) -> str:
    if np.isinf(tA) and np.isinf(tB):
        return "같다"
    if np.isinf(tA) or tB < tA - TAU_TOL - 1e-9:
        return "잡음에서 더 이르다"
    return "같다" if abs(tA - tB) <= TAU_TOL + 1e-9 else "잡음에서 더 늦다"


# ----------------------------------------------------------------------------- loading
def run_path(eta, bell, r, root=None) -> Path:
    rr = r % 10 if (MOCK and r >= 10) else r
    if root is None:
        root = ROOT / "data" / OLD[eta] if (USE_OLD and rr < 10) else NEW
    return Path(root) / f"L4_hx0.5_J{JS}_{bell}" / f"eta{eta}_r{rr:04d}.npz"


def load_set(eta, bell, rs, root=None) -> dict:
    """Pair states of the three sequences for the realisations rs: {"tN", "tE", "pop": {P: (n, T)}, "c": {P: (n, T)}, "files"}."""
    Zs = [np.load(run_path(eta, bell, r, root)) for r in rs]
    tN, tE = np.asarray(Zs[0]["times"], float), np.asarray(Zs[0]["times_echo"], float)
    assert all(np.array_equal(z["times"], Zs[0]["times"]) and np.array_equal(z["times_echo"], Zs[0]["times_echo"]) for z in Zs)
    rho = {"N": np.array([z["rho_N"] for z in Zs]), "R": np.array([z["rho_R"][:, 0] for z in Zs]), "E": np.array([z["rho_E"] for z in Zs])}
    out = {"tN": tN, "tE": tE, "t": {"N": tN, "R": tN, "E": tE}, "pop": {}, "c": {}, "rho": rho, "Z": Zs, "rs": list(rs)}
    for P in PROT:
        out["pop"][P], out["c"][P] = parts(rho[P])
    return out


def idx(t, t0) -> int:
    i = int(np.argmin(np.abs(t - t0)))
    return i if abs(t[i] - t0) < 1e-6 else -1


# ----------------------------------------------------------------------------- readings (functions of loaded sets; used by selfcheck and test)
def cells_at(S, eta, bell, times) -> list:
    rows = []
    for P in PROT:
        t = S["t"][P]
        for name, t0 in times:
            i = idx(t, t0)
            if i < 0:
                continue
            rows.append({"eta": eta, "bell": bell, "protocol": P, "time": name, **summary(S["pop"][P][:, i], S["c"][P][:, i])})
    return rows


def tau_rows(S, eta) -> list:
    rows = []
    tE = S["tE"]
    for P in ("R", "E"):
        t = S["t"][P]; sel = np.flatnonzero(np.isin(np.round(t, 6), np.round(tE, 6)) & (t >= 0.2 - 1e-9))
        A = (S["pop"][P] + np.abs(S["c"][P])).mean(0)[sel]
        Bu = np.array([summary(S["pop"][P][:, i], S["c"][P][:, i])["B_u"] for i in sel])
        tA, tB = first_below(t[sel], A), first_below(t[sel], Bu)
        rows.append({"eta": eta, "protocol": P, "tau_A": tA, "tau_B": tB, "window": float(t[sel][-1]), "label": label_d(tA, tB)})
    return rows


def curve_rows(S, eta, bell) -> list:
    rows = []
    for P in PROT:
        t = S["t"][P]
        for i, tt in enumerate(t):
            s = summary(S["pop"][P][:, i], S["c"][P][:, i])
            rows.append({"eta": eta, "bell": bell, "protocol": P, "t": float(tt), **{k: s[k] for k in ("n", "A", "se_A", "A_fix", "B_plain", "B_u", "B_lo", "B_hi", "kappa", "kappa_lo", "kappa_hi", "Delta", "G", "pop", "mean_abs_c", "frac_above")}})
    return rows


# ----------------------------------------------------------------------------- self-check
def selfcheck():
    rng = np.random.default_rng(1)
    # estimators on hand-made inputs
    c = np.full(20, 0.3 * np.exp(0.4j)); s = summary(np.full(20, 0.45), c)
    assert abs(s["u"] - 0.09) < 1e-12 and abs(s["kappa"] - 1) < 1e-12 and abs(s["Delta"]) < 1e-12 and abs(s["B_u"] - 0.75) < 1e-12 and abs(s["A"] - 0.75) < 1e-12
    assert abs(s["G"] - 0.3 * (1 - np.cos(0.4))) < 1e-12 and abs(s["A_fix"] - (0.45 + 0.3 * np.cos(0.4))) < 1e-12 and s["se_u"] < 1e-12
    c = 0.3 * np.exp(1j * np.arange(8) * 2 * np.pi / 8); s = summary(np.full(8, 0.4), c)                  # phases around the circle: mean c = 0
    assert abs(c.mean()) < 1e-12 and abs(s["u"] + 0.09 / 7) < 1e-12 and s["B_u"] == 0.4 and s["kappa"] == 0 and abs(s["Delta"] - 0.3) < 1e-12
    c = 0.2 * np.exp(1j * rng.uniform(-3, 3, 50)) * rng.uniform(0.5, 1.5, 50); pop = rng.uniform(0.3, 0.5, 50); s = summary(pop, c)
    u_pairs = sum((c[i] * np.conj(c[j])).real for i in range(50) for j in range(50) if i != j) / (50 * 49)   # the unbiased estimate as a sum over pairs
    assert abs(s["u"] - u_pairs) < 1e-12 and s["A_fix"] <= s["B_plain"] + 1e-12 <= s["A"] + 2e-12 and s["B_lo"] <= s["B_u"] <= s["B_hi"]
    u_del = np.array([ustat(np.delete(c, i)) for i in range(50)]); assert abs(s["se_u"] - jack_se(u_del)) < 1e-12     # delete-one values by brute force
    d_del = np.array([np.abs(np.delete(c, i)).mean() - np.sqrt(max(ustat(np.delete(c, i)), 0)) for i in range(50)]); assert abs(s["se_Delta"] - jack_se(d_del)) < 1e-12
    # labels
    assert label_a(0.0, 0.29) == "평균하면 사라진다" and label_a(0.71, 0.9) == "남는다" and label_a(0.2, 0.5) == "가려지지 않는다" and label_a(0.0, 0.3) == "가려지지 않는다"
    assert label_b(0.029, -1) == "기대지 않는다" and label_b(0.05, 0.031) == "기댄다" and label_b(0.05, 0.02) == "가려지지 않는다" and label_b(0.03, 0.0) == "가려지지 않는다"
    assert k_fixed(0.6, 0.9, 0.49) and not k_fixed(0.6, 0.89, 0.49) and not k_fixed(0.6, 1.0, 0.5) and not k_fixed(0.5, 1.0, 0.4)
    assert k_noise(0.51, 0.49) and not k_noise(0.5, 0.4) and not k_noise(0.6, 0.5)
    assert label_d(np.inf, np.inf) == "같다" and label_d(2.4, 2.2) == "같다" and label_d(8.8, 5.8) == "잡음에서 더 이르다" and label_d(np.inf, 6.0) == "잡음에서 더 이르다"
    t = np.array([0.2, 0.4, 0.6]); assert first_below(t, [0.6, 0.49, 0.7]) == 0.4 and np.isinf(first_below(t, [0.6, 0.5, 0.7]))
    print("estimators and labels: ok")
    if JS != "1" or not USE_OLD:
        print("selfcheck: stored runs skipped (rehearsal settings)"); return
    # the stored ten realisations reproduce the design tables
    DS = ROOT / "data/exact_noiseavg/design"
    K10 = pd.read_csv(DS / "known10.csv"); CE = pd.read_csv(DS / "known_cells10.csv"); TA = pd.read_csv(DS / "known_tau10.csv")
    num = [c for c in ("A", "se_A", "A_fix", "B_plain", "B_u", "B_lo", "B_hi", "kappa", "kappa_lo", "kappa_hi", "Delta", "Delta_lo", "Delta_hi", "G", "G_hi", "frac_above")]
    worst = 0.0; ncell = 0
    for eta in [1, 2, 4, 8, 16]:
        Sp, Sc = load_set(eta, "Phi+", range(10)), load_set(eta, "none", range(10))
        for bell, S in (("Phi+", Sp), ("none", Sc)):
            for row in cells_at(S, eta, bell, (("0.80", 0.8),) + REV):
                ref = K10[(K10.L == 4) & (K10.bell == bell) & (K10.eta == eta) & (K10.protocol == row["protocol"]) & (K10.time == row["time"])]; assert len(ref) == 1
                worst = max(worst, max(abs(row[k] - float(ref[k].iloc[0])) for k in num)); ncell += 1
        cp = {(r["protocol"], r["time"]): r for r in cells_at(Sp, eta, "Phi+", CELLT)}; cc = {(r["protocol"], r["time"]): r for r in cells_at(Sc, eta, "none", CELLT)}
        for (P, tm), r in cp.items():
            ref = CE[(CE.eta == eta) & (CE.protocol == P) & (CE.time == tm)].iloc[0]
            assert k_fixed(r["A"], r["frac_above"], cc[(P, tm)]["A"]) == bool(ref.K_fixed_10) and abs(cc[(P, tm)]["A"] + Z * cc[(P, tm)]["se_A"] - ref.A_ctrl_hi) < 1e-12
        for r in tau_rows(Sp, eta):
            ref = TA[(TA.eta == eta) & (TA.protocol == r["protocol"])].iloc[0]
            assert (r["tau_A"] == ref.tau_A or (np.isinf(r["tau_A"]) and np.isinf(ref.tau_A))) and (r["tau_B"] == ref.tau_B or (np.isinf(r["tau_B"]) and np.isinf(ref.tau_B)))
    assert worst < 1e-12 and ncell == 5 * 2 * 3 * 4, (worst, ncell)
    print(f"stored ten realisations: {ncell} cells reproduce the design table (largest difference {worst:.1e}); verdict cells and tau reproduce")


# ----------------------------------------------------------------------------- stored runs on other lattices (ten realisations, no verdict)
def big_table() -> pd.DataFrame:
    rows = []
    def add(L, kind, eta, tag, t, rho):
        for P in ("R", "E"):
            for name, t0 in REV:
                i = idx(t[P], t0)
                if i < 0:
                    continue
                r = rho[P][:, i]
                if not np.isfinite(r).all():
                    rows.append({"L": L, "kind": kind, "source": tag, "eta": eta, "protocol": P, "time": name, "n": int(np.isfinite(r).all(axis=(1, 2)).sum()), "undefined": True}); continue
                s = summary(*parts(r))
                rows.append({"L": L, "kind": kind, "source": tag, "eta": eta, "protocol": P, "time": name, "n": s["n"], "undefined": False, "A": s["A"], "A_fix": s["A_fix"], "B_plain": s["B_plain"],
                             "G": s["G"], "se_G": s["se_G"], "g_max": s["g_max"]})
    for eta in ETAS:                                                                     # exact 5x5
        Zs = [np.load(ROOT / "data/exact_etapulse" / "L5_hx0.5_J1_Phi+" / f"eta{eta}_r{r:04d}.npz") for r in range(10)]
        t = {"R": np.asarray(Zs[0]["times_NR"], float), "E": np.asarray(Zs[0]["times_E"], float)}
        add(5, "exact", eta, "exact_etapulse", t, {"R": np.array([z["rho_R"] for z in Zs]), "E": np.array([z["rho_E"] for z in Zs])})
    for tag, etas, Ls in (("peps_etapulse", [1, 2, 4, 16], [6, 8, 10, 16]), ("peps_sizepulse", [8], [6, 8, 10, 16, 20]), ("peps_longwin", [16], [6, 8, 10, 16])):
        for eta in etas:
            if eta not in ETAS:
                continue
            for L in Ls:
                Zs = [np.load(ROOT / "data" / tag / f"L{L}_hx0.5_J1_Phi+_D8" / f"eta{eta}_r{r:04d}.npz", allow_pickle=True) for r in range(10)]
                t = np.asarray(Zs[0]["times"], float)
                add(L, "PEPS", eta, tag, {"R": t, "E": t}, {"R": np.array([z["rho_loop_R"] for z in Zs]), "E": np.array([z["rho_loop_E"] for z in Zs])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- test
def test():
    AN.mkdir(parents=True, exist_ok=True)
    rsP, rsC = list(range(NP_)), list(range(NC_))
    SP = {eta: load_set(eta, "Phi+", rsP) for eta in ETAS}; SC = {eta: load_set(eta, "none", rsC) for eta in ETAS}
    lat = Lattice(4)
    checks = []
    def chk(name, value, limit, ok=None, note=""):
        checks.append({"check": name, "value": value, "limit": limit, "ok": bool(value <= limit) if ok is None else bool(ok), "note": note})

    # ---- checks
    if not MOCK:                                                                         # 1 regression of r = 0
        d = 0.0
        for eta in ETAS:
            a, b = np.load(run_path(eta, "Phi+", 0)), np.load(run_path(eta, "Phi+", 0, NEW / "regress"))
            d = max(d, np.abs(a["rho_N"] - b["rho_N"]).max(), np.abs(a["rho_R"] - b["rho_R"]).max(), np.abs(a["rho_E"] - b["rho_E"]).max())
        chk("1 regression: r = 0 rerun against the stored runs (largest difference of a pair state)", float(d), 1e-9)
    if not MOCK:                                                                         # 2 landscapes
        d = 0.0; same = True
        for eta in ETAS:
            for S, bell in ((SP[eta], "Phi+"), (SC[eta], "none")):
                for r, z in zip(S["rs"], S["Z"]):
                    u = landscape(lat, SEED, r); d = max(d, np.abs(z["u_field"] - u).max(), np.abs(z["h_field"] - eta * u).max())
                    m = json.loads(Path(str(run_path(eta, bell, r)).replace(".npz", ".json")).read_text())
                    same &= (m["r"] == r and m["bell"] == bell and abs(m["eta"] - eta) < 1e-12 and abs(m["J"] - float(JS)) < 1e-12 and abs(m["hx"] - 0.5) < 1e-12 and abs(m["tmax"] - TMAX) < 1e-12
                             and m["L"] == 4 and m["hz"] == 0 and m["bond_W"] == 0)
        chk("2 landscapes: fields against the common-random-number landscape (largest difference)", float(d), 0.0)
        chk("2 landscapes: the records of all files (L, J, hx, eta, r, tmax, no uniform field, no coupling disorder)", 0.0, 0.0, ok=same)
    if STAGEC:                                                                           # 3 the pair as read against the stage-C runs
        d = 0.0; nfile = 0
        for eta in [e for e in ETAS if e in (2, 4, 8, 16)]:
            S = SP[eta]
            for k, r in enumerate(S["rs"]):
                if r < 10:
                    continue
                z = np.load(ROOT / "data/exact/L4_hx0.5_J1_Phi+" / f"eta{eta}_r{r:04d}.npz")
                rho = np.einsum("tabcdec->tabde", np.asarray(z["rho_tri"]).reshape(-1, 2, 2, 2, 2, 2, 2)).reshape(-1, 4, 4); tc = np.asarray(z["times"], float)
                ii = np.array([int(np.argmin(np.abs(S["tN"] - x))) for x in tc]); assert np.abs(S["tN"][ii] - tc).max() < 1e-9
                d = max(d, np.abs(S["rho"]["N"][k][ii] - rho).max()); nfile += 1
        chk(f"3 another code: pair as read against the stage-C runs ({nfile} runs; largest difference of a pair state)", float(d), 1e-8)
    viol = 0.0; dev = 0.0; t0 = 0.0; floc = 0.0                                          # 4 inequality, 5 numerics, 6 reversal = neighbours read out
    for eta in ETAS:
        for S, bell in ((SP[eta], "Phi+"), (SC[eta], "none")):
            for P in PROT:
                pop, c = S["pop"][P], S["c"][P]
                A = (pop + np.abs(c)).mean(0); Bp = pop.mean(0) + np.abs(c.mean(0)); Af = (pop + c.real).mean(0)
                viol = max(viol, float((Af - Bp).max()), float((Bp - A).max()))
            for r, z in zip(S["rs"], S["Z"]):
                m = json.loads(Path(str(run_path(eta, bell, r)).replace(".npz", ".json")).read_text()); dev = max(dev, float(m["norm_dev_max"]))
                fR = 0.5 * (z["rho_R"][:, 0, 0, 0] + z["rho_R"][:, 0, 3, 3]).real + np.abs(z["rho_R"][:, 0, 0, 3]); floc = max(floc, float(np.abs(fR - z["f_loc"]).max()))
        i0 = idx(SP[eta]["tN"], 0.0); t0 = max(t0, float(np.abs(SP[eta]["pop"]["N"][:, i0] + np.abs(SP[eta]["c"]["N"][:, i0]) - 1).max()))
    chk("4 inequality: A_fix <= B <= A in the samples (largest violation)", viol, 1e-12)
    chk("5 numerics: largest deviation of the norm", dev, 1e-10)
    chk("5 numerics: f_phi of the pair at t = 0 (largest deviation from 1)", t0, 1e-10)
    chk("6 reversal = neighbours read out (largest difference of f)", floc, 1e-10)
    C = pd.DataFrame(checks); C.to_csv(AN / "checks.csv", index=False)

    # ---- cells
    cell = {}
    for eta in ETAS:
        for r in cells_at(SP[eta], eta, "Phi+", CELLT + REV[1:]):
            cell[(eta, r["protocol"], r["time"])] = r
    ctrl = {}
    for eta in ETAS:
        for r in cells_at(SC[eta], eta, "none", CELLT + REV[1:]):
            ctrl[(eta, r["protocol"], r["time"])] = r

    # (ga) the pair as read
    ra = []
    for eta in ETAS:
        for name, _ in REV:
            if (eta, "N", name) not in cell:
                continue
            s = cell[(eta, "N", name)]
            ra.append({"eta": eta, "time": name, "n": s["n"], "A": s["A"], "se_A": s["se_A"], "B": s["B_u"], "B_lo": s["B_lo"], "B_hi": s["B_hi"], "pop": s["pop"], "mean_abs_c": s["mean_abs_c"],
                       "kappa": s["kappa"], "kappa_lo": s["kappa_lo"], "kappa_hi": s["kappa_hi"], "frac_above": s["frac_above"], "label": label_a(s["kappa_lo"], s["kappa_hi"])})
    RA = pd.DataFrame(ra); RA.to_csv(AN / "readA.csv", index=False)
    # (na) the pulsed sequences
    rb = []
    for eta in ETAS:
        for P in ("R", "E"):
            for name, _ in REV:
                if (eta, P, name) not in cell:
                    continue
                s = cell[(eta, P, name)]
                rb.append({"eta": eta, "protocol": P, "time": name, "n": s["n"], "A": s["A"], "se_A": s["se_A"], "A_fix": s["A_fix"], "B": s["B_u"], "B_lo": s["B_lo"], "B_hi": s["B_hi"],
                           "G": s["G"], "se_G": s["se_G"], "G_hi": s["G_hi"], "Delta": s["Delta"], "Delta_lo": s["Delta_lo"], "Delta_hi": s["Delta_hi"], "kappa": s["kappa"],
                           "label": label_b(s["G_hi"], s["Delta_lo"])})
    RB = pd.DataFrame(rb); RB.to_csv(AN / "readB.csv", index=False)
    # (da) verdicts
    rc = []
    for eta in ETAS:
        for P in PROT:
            for name, _ in CELLT:
                s, sc = cell[(eta, P, name)], ctrl[(eta, P, name)]; chi = sc["A"] + Z * sc["se_A"]
                kf, kn = k_fixed(s["A"], s["frac_above"], sc["A"]), k_noise(s["B_lo"], chi)
                e0 = circuit.settings(SP[eta]["rho"][P][:, idx(SP[eta]["t"][P], dict(CELLT)[name])].mean(0), 0.0)
                e1 = circuit.settings(SP[eta]["rho"][P][:, idx(SP[eta]["t"][P], dict(CELLT)[name])].mean(0), 0.01)
                rc.append({"eta": eta, "protocol": P, "time": name, "n": s["n"], "A": s["A"], "se_A": s["se_A"], "frac_above": s["frac_above"], "B": s["B_u"], "B_lo": s["B_lo"], "B_hi": s["B_hi"],
                           "A_fix": s["A_fix"], "n_ctrl": sc["n"], "A_ctrl": sc["A"], "A_ctrl_hi": chi, "B_ctrl_plain": sc["B_plain"], "K_fixed": kf, "K_noise": kn, "below": bool(s["B_hi"] < 0.5),
                           "agree": kf == kn, "f_mean_state": circuit.f_settings(e0), "shots_eps0": circuit.shots(circuit.f_settings(e0), circuit.sigma1(e0)),
                           "f_mean_state_eps": circuit.f_settings(e1), "shots_eps001": circuit.shots(circuit.f_settings(e1), circuit.sigma1(e1))})
    RC = pd.DataFrame(rc); RC.to_csv(AN / "readC.csv", index=False)
    # (ra) tau
    RD = pd.DataFrame([r for eta in ETAS for r in tau_rows(SP[eta], eta)]); RD.to_csv(AN / "readD.csv", index=False)

    # ---- without a verdict
    CU = pd.DataFrame([r for eta in ETAS for r in curve_rows(SP[eta], eta, "Phi+")] + [r for eta in ETAS for r in curve_rows(SC[eta], eta, "none")]); CU.to_csv(AN / "curves.csv", index=False)
    per = []
    for eta in ETAS:
        for S, bell in ((SP[eta], "Phi+"), (SC[eta], "none")):
            for P in PROT:
                for name, t0 in CELLT + REV[1:]:
                    i = idx(S["t"][P], t0)
                    if i < 0:
                        continue
                    for k, r in enumerate(S["rs"]):
                        per.append({"eta": eta, "bell": bell, "protocol": P, "time": name, "r": r, "pop": float(S["pop"][P][k, i]), "c_re": float(S["c"][P][k, i].real), "c_im": float(S["c"][P][k, i].imag)})
    pd.DataFrame(per).to_csv(AN / "perrun.csv", index=False)
    t10 = []
    if NP_ > 10:
        for eta in ETAS:
            S = SP[eta]; S10 = {"t": S["t"], "pop": {P: S["pop"][P][:10] for P in PROT}, "c": {P: S["c"][P][:10] for P in PROT}}
            for r in cells_at(S10, eta, "Phi+", CELLT):
                full = cell[(eta, r["protocol"], r["time"])]
                t10.append({"eta": eta, "protocol": r["protocol"], "time": r["time"], "A_10": r["A"], "se_A_10": r["se_A"], "A_all": full["A"], "se_A_all": full["se_A"], "B_10": r["B_u"], "B_all": full["B_u"]})
    pd.DataFrame(t10).to_csv(AN / "ten_vs_all.csv", index=False)
    if BIG and not MOCK and JS == "1":
        big_table().to_csv(AN / "other_lattices.csv", index=False)

    # ---- verdict lines, expectations, sentences
    V = []
    V.append({"reading": "(가)", "what": "pair as read: label per cell", "value": json.dumps({f"{int(x.eta)}|{x.time}": x.label for x in RA.itertuples()}, ensure_ascii=False)})
    V.append({"reading": "(나)", "what": "pulsed sequences: label per cell", "value": json.dumps({f"{int(x.eta)}|{x.protocol}|{x.time}": x.label for x in RB.itertuples()}, ensure_ascii=False)})
    for P in PROT:
        s = RC[RC.protocol == P]
        V.append({"reading": "(다)", "what": f"{P}: cells with K_noise / K_fixed / agreeing (of {len(s)})", "value": f"{int(s.K_noise.sum())} / {int(s.K_fixed.sum())} / {int(s.agree.sum())}"})
    V.append({"reading": "(다)", "what": "cells where the two verdicts differ", "value": json.dumps([f"{int(x.eta)}|{x.protocol}|{x.time}" for x in RC[~RC.agree].itertuples()])})
    V.append({"reading": "(라)", "what": "label per cell", "value": json.dumps({f"{int(x.eta)}|{x.protocol}": x.label for x in RD.itertuples()}, ensure_ascii=False)})
    pd.DataFrame(V).to_csv(AN / "verdicts.csv", index=False)

    la = {(int(x.eta), x.time): x.label for x in RA.itertuples()}; lb = {(int(x.eta), x.protocol, x.time): x.label for x in RB.itertuples()}
    ld = {(int(x.eta), x.protocol): x.label for x in RD.itertuples()}; kc = {(int(x.eta), x.protocol, x.time): x for x in RC.itertuples()}
    ex = []
    def exp(name, text, ok, obs, applies=True):
        ex.append({"expectation": name, "text": text, "holds": bool(ok) if applies else None, "status": ("맞음" if ok else "어긋남") if applies else "해당 없음", "observed": obs})
    full = set(ETAS) == {1, 2, 4, 8, 16} and all((e, "3pi/2") in la for e in ETAS)
    g = lambda d, keys: [d.get(k) for k in keys]
    v = g(la, [(e, "pi/2") for e in ETAS]); exp("NA1", "(가) Jt = π/2에서 다섯 세기 모두 '평균하면 사라진다'", all(x == "평균하면 사라진다" for x in v), str(v), full)
    v = g(la, [(e, tm) for e in (8, 16) for tm in ("pi", "3pi/2")]); exp("NA2", "(가) Jt = π, 3π/2에서 η = 8·16의 네 칸이 '평균하면 사라진다'", all(x == "평균하면 사라진다" for x in v), str(v), full)
    v = g(lb, [(e, P, "pi/2") for e in ETAS for P in ("R", "E")]); exp("NA3", "(나) Jt = π/2에서 R·E의 열 칸 모두 '기대지 않는다'", all(x == "기대지 않는다" for x in v), f"{sum(x == '기대지 않는다' for x in v)}/10", full)
    v = g(lb, [(e, "E", tm) for e in ETAS for tm in ("pi", "3pi/2")]); n = sum(x == "기대지 않는다" for x in v)
    exp("NA4a", "(나) Jt = π, 3π/2에서 echo의 열 칸 가운데 여덟 이상이 '기대지 않는다'", n >= 8, f"{n}/10", full)
    exp("NA4b", "(나) 역진화의 η = 8, Jt = 3π/2는 '기대지 않는다'가 아니다", lb.get((8, "R", "3pi/2")) != "기대지 않는다", str(lb.get((8, "R", "3pi/2"))), full)
    n = sum(bool(kc[(e, "N", tm)].K_noise) for e in ETAS for tm in ("0.80", "pi/2")); exp("NA5a", "(다) K_잡음은 그대로 읽은 열 칸 어디에서도 서지 않는다", n == 0, f"{n}/10", full)
    exp("NA5b", "(다) K_고정은 그대로 읽은 π/2의 η = 8·16에서 선다", full and bool(kc[(8, "N", "pi/2")].K_fixed) and bool(kc[(16, "N", "pi/2")].K_fixed), "" if not full else f"{bool(kc[(8, 'N', 'pi/2')].K_fixed)}, {bool(kc[(16, 'N', 'pi/2')].K_fixed)}", full)
    n = sum(bool(kc[(e, P, tm)].agree) for e in ETAS for P in ("R", "E") for tm in ("0.80", "pi/2")); exp("NA5c", "(다) R·E의 스무 칸에서 두 판정이 열여덟 칸 이상에서 같다", n >= 18, f"{n}/20", full)
    v = g(ld, [(e, "E") for e in ETAS]); exp("NA6a", "(라) echo의 다섯 칸이 '같다'", all(x == "같다" for x in v), str(v), full)
    v = g(ld, [(e, "R") for e in (1, 2, 4, 16)]); exp("NA6b", "(라) 역진화의 η = 1, 2, 4, 16이 '같다'", all(x == "같다" for x in v), str(v), full)
    exp("NA6c", "(라) 역진화의 η = 8은 '잡음에서 더 이르다'", ld.get((8, "R")) == "잡음에서 더 이르다", str(ld.get((8, "R"))), full)
    EX = pd.DataFrame(ex); EX.to_csv(AN / "expectations.csv", index=False)

    sent = []
    if full:
        if all(la[(e, "pi/2")] == "평균하면 사라진다" for e in ETAS):
            sent.append("(가) 장이 실행마다 새로 뽑히면, 첫 되살아남 시각에 그대로 읽은 쌍의 결맞음은 평균에서 남는 몫이 0.3보다 작았다(다섯 세기 모두).")
        else:
            sent.append("(가) 칸마다 라벨이 갈린다 — 묶는 문장 없이 칸별 읽기만 적는다.")
        if all(lb[(e, P, "pi/2")] == "기대지 않는다" for e in ETAS for P in ("R", "E")):
            sent.append("(나) 쌍에 π 펄스를 준 두 순서에서는, 첫 되살아남 시각의 값이 평균의 순서에 따라 0.03보다 적게 달랐다(다섯 세기 모두).")
        else:
            sent.append("(나) 칸마다 라벨이 갈린다 — 묶는 문장 없이 칸별 읽기만 적는다.")
        sN = RC[RC.protocol == "N"]; sRE = RC[RC.protocol != "N"]
        sent.append(f"(다) 잡음으로 읽으면 그대로 읽은 쌍은 열 칸 가운데 {int(sN.K_noise.sum())}칸에서 인증됐고(고정된 지형으로는 {int(sN.K_fixed.sum())}칸), 역진화와 echo에서는 스무 칸 가운데 {int(sRE.agree.sum())}칸에서 두 판정이 같았다.")
        for P, nm in (("E", "echo"), ("R", "역진화")):
            n = int((RD[RD.protocol == P].label == "같다").sum())
            sent.append(f"(라) {nm} 뒤의 평균이 ½ 아래로 내려가는 시각은 다섯 세기 가운데 {n}개에서 두 읽기가 같았다.")
    pd.DataFrame({"sentence": sent}).to_csv(AN / "sentences.csv", index=False)

    with open(AN / "summary.md", "w", encoding="utf-8") as f:
        f.write(f"# noiseavg: summary (pair n = {NP_}, control n = {NC_}, eta = {ETAS}, J = {JS}{', MOCK' if MOCK else ''})\n\n## checks\n")
        for x in C.itertuples():
            f.write(f"- {'ok' if x.ok else 'FAIL'}: {x.check}: {x.value:.3g} (limit {x.limit:g})\n")
        f.write("\n## verdict lines\n"); [f.write(f"- {x.reading} {x.what}: {x.value}\n") for x in pd.DataFrame(V).itertuples()]
        f.write("\n## expectations\n"); [f.write(f"- {x.expectation} [{x.status}] {x.text} — {x.observed}\n") for x in EX.itertuples()]
        f.write("\n## sentences\n"); [f.write(f"- {s}\n") for s in sent]
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print(C.to_string(index=False)); print()
    print(RA.round(3).to_string(index=False)); print(); print(RB.round(3).to_string(index=False)); print()
    print(RC[["eta", "protocol", "time", "A", "frac_above", "B", "B_lo", "B_hi", "A_ctrl", "A_ctrl_hi", "K_fixed", "K_noise", "below"]].round(3).to_string(index=False)); print(); print(RD.to_string(index=False)); print()
    print(EX[["expectation", "status", "observed"]].to_string(index=False)); print("\n".join(sent))
    if not C.ok.all():
        print("STOP: a check failed"); sys.exit(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "test"]); a = ap.parse_args()
    selfcheck() if a.part == "selfcheck" else test()

#!/usr/bin/env python
"""Pre-set readings of the gate-circuit study (report/D_circuit_plan.md, section 5).  FROZEN before the planned runs existed.

  python scripts/circuit_test.py --part selfcheck     # the rule functions on synthetic input
  python scripts/circuit_test.py --part test          # checks, readings, expectations, the tables of section 7 -> data/circuit/analysis/

Runs: scripts/run_circuit.py (4x4; scan files and noise files under data/circuit), exact continuous-time values data/exact_pulse.
Conditions, realisations, the criterion K and 'at least 90 %' are those of the frozen scripts/peps_pulse_test.py (imported as A).

Definitions
  noisy value  f(p2) = f of the four settings of the noise-averaged pair state at the two-qubit error rate p2, p1 = p2/10, with the
               read-out error eps = 0.01:  f = 1/4 + (1 - 2 eps)^2 (f_phi(rho(p2)) - 1/4)
  fine / coarse circuit: the depths n_1 / n_2 of the condition and time
Checks
  (ii)  error-free circuit at n = 24 against the exact value: |difference of f_phi| <= 0.005 for 46 runs x 2 times x 3 protocols
  (iii) without drive the error-free circuit is exact at every depth (closed forms)
  (iv)  weight sum of the samples = probability of two or more errors within 5 % (every data set, p2 = 0.001, 0.003, 0.01)
  (v)   the fields and couplings of the circuit runs equal those of the stored exact runs
  (vi)  the depths recomputed here equal those the noise runs used
Readings
  (ga)  n_1 (n_2) = smallest n of 2, 4, 6, 8, 12, 16, 24 at which, for all three protocols, at least 90 % of the realisations of the
        Bell-pair runs and of the controls have |f_phi(error-free circuit) - f_phi(exact)| <= 0.01 (0.02); label on n_1 at pi/2
  (na)  the cells where K holds on the exact 4x4 values: K again with the noisy values at p2 = 0.001, 0.003, 0.01, fine circuit;
        largest p2 of the grid 0, 0.0005, .., 0.01 up to which K holds;  (na') the same with the coarse circuit
  (da)  p2 = 0.003, fine circuit, cells that remain: shots per setting M for three standard deviations, per realisation
        max((3 s_bell / (f_bell - 1/2))^2, (3 s_ctl / (1/2 - f_ctl))^2); median and maximum; labels at 1,000 and 10,000
  (ra)  harm of one error h = f_phi(no error) - f_phi(state averaged over the 15 Paulis on that gate); classes of the step gates by bond:
        A touches a pair spin, B touches a neighbour of the pair but not the pair, C neither; cells at pi/2 where K holds on the exact
        values, fine circuit, Bell-pair runs: per realisation mean harms; label from h_C <= h_B / 2 in at least 90 % of the realisations
Environment variable CT_ROOT (and PPT_EXACT, PPT_J, PPT_RS of the imported module) are for the rehearsal only."""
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
import peps_pulse_test as A  # noqa: E402   (frozen: conditions, criterion K, need)
from tnent import circuit as C  # noqa: E402
from tnent import localize  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

DATA = Path(os.environ.get("CT_ROOT", ROOT / "data/circuit")); AN = DATA / "analysis"
TIMES = (0.8, A.PI2); TLAB = ("080", "pi2"); PROT = "NRE"; BELLS = ("Phi+", "none")
NLIST = (2, 4, 6, 8, 12, 16, 24); TOLS = (0.01, 0.02); KINDS = ("fine", "coarse")
PREAD = (0.001, 0.003, 0.01); PGRID = np.round(np.arange(21) * 0.0005, 6); EPS = 0.01; EPS_LIST = (0.0, 0.01, 0.03); NSIG = 3.0
TOL_FREE = 0.005; TOL_W = 0.05; HMIN = 0.01
COUNT4 = (7, 12, 5); COUNT6 = (7, 16, 37); SITES4_OTHER, SITES6_OTHER = 8, 28
CELLS = [(key, P, tl) for key, *_ in A.COND for tl in TLAB for P in PROT]
_LAT4 = Lattice(4); PAIR4 = [int(x) for x in _LAT4.pair()]; NB4 = [int(x) for x in localize.outer_neighbours(_LAT4)[0]]
CONVENTION = abs(A.JU - 1.0) < 1e-12 and len(A.RS) == 10


def rs_of(key):
    return next(c[5] for c in A.COND if c[0] == key)


def cdir(key, bell, hx=0.5):
    _, _, W, hz, _, _ = next(c for c in A.COND if c[0] == key)
    return DATA / (f"L4_hx{hx:g}_J{A.JU:g}_{bell}" + (f"_W{W:g}" if W else "") + (f"_hz{hz:g}" if hz else ""))


def eta_of(key):
    return next(c[4] for c in A.COND if c[0] == key)


def with_eps(fraw, eps=EPS):
    """Value of the four settings with a bit-flip probability eps on each read qubit."""
    return 0.25 + (1 - 2 * eps) ** 2 * (np.asarray(fraw) - 0.25)


def depth_rule(dev, tol):
    """dev[bell, protocol, realisation, depth]: smallest depth index at which every protocol has at least 90 % of the realisations of both
    kinds of run within tol; None if no depth of the list does."""
    n = dev.shape[2]
    ok = np.ones(dev.shape[3], bool)
    for ib in range(dev.shape[0]):
        for ip in range(dev.shape[1]):
            ok &= (dev[ib, ip] <= tol).sum(axis=0) >= A.need(n)
    k = np.flatnonzero(ok)
    return None if k.size == 0 else int(k[0])


def largest_p(met):
    """met[i] = K holds at PGRID[i].  (label, value): the largest grid rate up to which K holds without interruption from p2 = 0."""
    met = np.asarray(met, bool)
    if not met[0]:
        return "0에서도 성립하지 않는다", np.nan
    k = int(np.argmin(met)) if not met.all() else len(met)
    if k == len(met):
        return "0.01 넘게", float(PGRID[-1])
    return f"{PGRID[k - 1]:.4f}", float(PGRID[k - 1])


def shots_label(mmax):
    if not np.isfinite(mmax):
        return "해당 없음"
    return "천 번 안" if mmax <= 1000 else ("만 번 안" if mmax <= 10000 else "만 번 넘게")


def harm_label(hB, hC):
    """Per-realisation mean harms of the classes B and C -> (label, n counted, n excluded, n with h_C <= h_B / 2)."""
    hB, hC = np.asarray(hB, float), np.asarray(hC, float)
    keep = hB >= HMIN
    n = int(keep.sum())
    if n == 0:
        return "해당 없음", 0, int((~keep).sum()), 0
    less = int((hC[keep] <= 0.5 * hB[keep]).sum())
    lab = "먼 게이트의 오류는 덜 해롭다" if less >= A.need(n) else ("먼 게이트도 해롭다" if (n - less) >= A.need(n) else "가려지지 않는다")
    return lab, n, int((~keep).sum()), less


# ---------------------------------------------------------------------- loading
def exact_f(key, bell, r):
    """f_phi of the exact continuous-time run: array (time, protocol); also the fields and couplings."""
    z = np.load(A.exact_dir(key, bell) / f"eta{eta_of(key):g}_r{r:04d}.npz", allow_pickle=True)
    tt, te = np.asarray(z["times"], float), np.asarray(z["times_echo"], float)
    out = np.zeros((2, 3))
    for it, t in enumerate(TIMES):
        i, j = int(np.argmin(np.abs(tt - t))), int(np.argmin(np.abs(te - t)))
        assert abs(tt[i] - t) < 1e-9 and abs(te[j] - t) < 1e-9
        out[it] = [A.fphi(z["rho_N"][i]), A.fphi(z["rho_R"][i, 0]), A.fphi(z["rho_E"][j])]
    return out, np.asarray(z["h_field"], float), np.asarray(z["J_bond"], float)


def load_scan(key, bell, r, hx=0.5):
    z = np.load(cdir(key, bell, hx) / f"eta{eta_of(key):g}_r{r:04d}_scan.npz", allow_pickle=True)
    m = json.loads(str(z["meta"]))
    assert m["L"] == 4 and abs(m["J"] - A.JU) < 1e-12 and m["bell"] == bell and m["r"] == r and abs(m["hx"] - hx) < 1e-12
    assert tuple(int(x) for x in z["nlist"]) == NLIST and np.abs(np.asarray(z["times"]) - np.array(TIMES)).max() < 1e-12
    return z, m


def load_noise(key, bell, r, tl, P):
    z = np.load(cdir(key, bell) / f"eta{eta_of(key):g}_r{r:04d}_noise_{tl}_{P}.npz", allow_pickle=True)
    m = json.loads(str(z["meta"]))
    assert m["key"] == key and m["bell"] == bell and m["r"] == r and m["tlab"] == tl and m["protocol"] == P and abs(m["J"] - A.JU) < 1e-12
    assert list(m["p2_ref"]) == list(C.P2_REF) and abs(m["p1_ratio"] - C.P1_RATIO) < 1e-15
    out = {"meta": m, "depths": [int(x) for x in z["depths"]], "bond_class": np.asarray(z["bond_class"], int)}
    for n in out["depths"]:
        out[n] = {k: np.asarray(z[f"n{n}_{k}"]) for k in ("rho0", "r2", "r1", "loc2", "loc1", "rs", "k2", "k1", "ref")}
    return out


def evaluate(d):
    """One data set (one circuit at one depth): raw f_phi on the p2 grid, and at the reading rates the one-shot standard deviation of the
    estimate (eps = 0.01), the weight-sum ratio, the effective sample size and the sampling error of f_phi."""
    out = {"fraw": np.zeros(len(PGRID)), "s1": {}, "wratio": {}, "ess": {}, "se": {}, "P2plus": {}}
    for i, p in enumerate(PGRID):
        rho, info = C.noisy_pair_state(d, float(p))
        out["fraw"][i] = C.f_phi(rho)
        hit = [q for q in PREAD if abs(p - q) < 1e-12]
        if hit:
            q = hit[0]                                       # the key is the reading rate itself
            out["s1"][q] = C.sigma1(C.settings(rho, EPS))
            out["wratio"][q] = info["weight_sum"] / info["P2plus"]; out["ess"][q] = info["ess"]; out["P2plus"][q] = info["P2plus"]
            w = C.mis_weights(d["k2"], d["k1"], d["ref"], len(d["r2"]), len(d["r1"]), q)
            ph = rho[0, 3] / abs(rho[0, 3]) if abs(rho[0, 3]) > 1e-14 else 1.0
            rs = np.asarray(d["rs"], complex)
            lin = (rs[:, 0, 0].real + rs[:, 3, 3].real) / 2 + np.real(np.conj(ph) * rs[:, 0, 3])          # linearised f_phi of each sample
            mean = float((w * lin).sum() / w.sum())
            out["se"][q] = float(info["P2plus"] * np.sqrt((w ** 2 * (lin - mean) ** 2).sum()) / w.sum())
    f0 = C.f_phi(d["rho0"])
    out["h2"] = f0 - A.fphi(d["r2"]); out["h1"] = f0 - A.fphi(d["r1"]); out["f0"] = f0
    return out


# ---------------------------------------------------------------------- selfcheck
def selfcheck():
    dev = np.full((2, 3, 10, 7), 0.5)
    dev[..., 3:] = 0.015; dev[..., 5:] = 0.004
    assert depth_rule(dev, 0.01) == 5 and depth_rule(dev, 0.02) == 3
    dev[0, 1, 0, 5] = 0.3                                    # one realisation of ten outside: still at least 90 %
    assert depth_rule(dev, 0.01) == 5
    dev[0, 1, 1, 5] = 0.3                                    # two outside: the depth fails, the next one holds
    assert depth_rule(dev, 0.01) == 6
    dev[1, 2, :, :] = 0.3
    assert depth_rule(dev, 0.01) is None
    one = np.full((2, 3, 1, 7), 0.5); one[..., 2:] = 0.01
    assert depth_rule(one, 0.01) == 2 and depth_rule(one, 0.0099) is None
    met = np.ones(21, bool)
    assert largest_p(met) == ("0.01 넘게", 0.01)
    met[7:] = False
    assert largest_p(met) == ("0.0030", 0.003)
    met[12] = True                                           # holding again later does not count
    assert largest_p(met) == ("0.0030", 0.003)
    met[0] = False
    assert largest_p(met)[0] == "0에서도 성립하지 않는다"
    assert shots_label(1000) == "천 번 안" and shots_label(1000.5) == "만 번 안" and shots_label(10001) == "만 번 넘게" and shots_label(np.inf) == "해당 없음"
    hB = np.full(10, 0.2); hC = np.full(10, 0.05)
    assert harm_label(hB, hC) == ("먼 게이트의 오류는 덜 해롭다", 10, 0, 10)
    hC[:2] = 0.15
    assert harm_label(hB, hC)[0] == "가려지지 않는다"
    hC[:] = 0.15
    assert harm_label(hB, hC)[0] == "먼 게이트도 해롭다"
    hB[:9] = 0.001
    assert harm_label(hB, hC) == ("먼 게이트도 해롭다", 1, 9, 0)
    hB[:] = 0.001
    assert harm_label(hB, hC) == ("해당 없음", 0, 10, 0)
    assert abs(with_eps(1.0) - (0.25 + 0.9604 * 0.75)) < 1e-15 and abs(with_eps(0.25, 0.03) - 0.25) < 1e-15
    # the value of the four settings with a read-out error equals the shortcut
    rng = np.random.default_rng(0)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)); rho = M @ M.conj().T; rho /= np.trace(rho)
    assert abs(C.f_settings(C.settings(rho, 0.03)) - with_eps(C.f_phi(rho), 0.03)) < 1e-13
    k = A.criterion([0.6] * 9 + [0.4], [0.45] * 10, 10); assert k["met"]
    k = A.criterion([0.6] * 8 + [0.4] * 2, [0.45] * 10, 10); assert not k["met"]
    assert len(CELLS) == 30 and len(PGRID) == 21 and abs(PGRID[2] - 0.001) < 1e-12 and abs(PGRID[6] - 0.003) < 1e-12 and abs(PGRID[20] - 0.01) < 1e-12
    print("selfcheck passed")


# ---------------------------------------------------------------------- test
def md(df, cols=None, fmt="{:.3f}"):
    cols = list(df.columns) if cols is None else cols
    f = lambda v: ("" if (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)) if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(v) for v in row) + " |" for row in df[cols].itertuples(index=False)])


def test():
    AN.mkdir(parents=True, exist_ok=True)
    checks = []

    # ---- scan files: Trotter error, depths (ga), checks (ii), (v), (vi)
    dev = {}; fex = {}; ffree = {}; land = 0.0
    for key, name, W, hz, eta, rs in A.COND:
        dv = np.zeros((2, 2, 3, len(rs), len(NLIST)))
        for ib, bell in enumerate(BELLS):
            for ir, r in enumerate(rs):
                z, _ = load_scan(key, bell, r)
                fe, hE, JE = exact_f(key, bell, r)
                land = max(land, float(np.abs(np.asarray(z["h_field"]) - hE).max()), float(np.abs(np.asarray(z["J_bond"]) - JE).max()))
                fc = A.fphi(z["rho_free"])                                       # (time, protocol, depth)
                dv[:, ib, :, ir, :] = np.abs(fc - fe[:, :, None])
                fex[(key, bell, r)] = fe; ffree[(key, bell, r)] = fc
        dev[key] = dv
    rowsA = []; depth = {}
    used = pd.read_csv(DATA / "depths.csv", dtype={"tlab": str})
    same_depths = True
    for key, name, *_ in A.COND:
        for it, tl in enumerate(TLAB):
            k1, k2 = depth_rule(dev[key][it], TOLS[0]), depth_rule(dev[key][it], TOLS[1])
            n1, n2 = (NLIST[k1] if k1 is not None else NLIST[-1]), (NLIST[k2] if k2 is not None else NLIST[-1])
            depth[(key, tl)] = (n1, n2)
            u = used[(used.key == key) & (used.tlab == tl)].iloc[0]
            same_depths &= (int(u.n1) == n1 and int(u.n2) == n2)
            row = {"key": key, "condition": name, "time": tl, "n_real": dev[key].shape[3], "n1": n1, "n2": n2, "found1": k1 is not None, "found2": k2 is not None}
            row.update({f"maxdev_{n}": float(dev[key][it][..., i].max()) for i, n in enumerate(NLIST)})
            rowsA.append(row)
    readA = pd.DataFrame(rowsA); readA.to_csv(AN / "readA.csv", index=False)
    at_pi2 = readA[readA.time == "pi2"]
    over = [r.condition for r in at_pi2.itertuples() if (r.n1 > 12 or not r.found1)]
    labelA = "열두 스텝 안" if not over else "열두 스텝을 넘는 조건: " + "; ".join(over)
    worst24 = max(float(dev[key][..., -1].max()) for key in dev)
    checks.append({"check": "(ii) 오류 없는 회로(n = 24) 대 정확한 값", "value": worst24, "limit": TOL_FREE, "pass": worst24 <= TOL_FREE})
    checks.append({"check": "(v) 장과 결합이 저장된 정확 계산과 같다", "value": land, "limit": 1e-12, "pass": land < 1e-12})
    checks.append({"check": "(vi) 다시 계산한 스텝 수 = 잡음 계산이 쓴 스텝 수", "value": float(same_depths), "limit": 1.0, "pass": bool(same_depths)})

    # ---- check (iii): no drive, closed forms
    worst0 = 0.0
    phi = np.zeros(4); phi[0] = phi[3] = 1 / np.sqrt(2)
    for bell in BELLS:
        z, _ = load_scan("bondhz2", bell, 0, hx=0.0)
        Jk = np.asarray(z["J_bond"], float)[np.asarray(z["rev"], int)]
        for it, t in enumerate(TIMES):
            prod = float(np.prod(np.abs(np.cos(2 * Jk * t))))
            for i in range(len(NLIST)):
                fN = A.fphi(z["rho_free"][it, 0, i])
                worst0 = max(worst0, abs(fN - ((0.5 + 0.5 * prod) if bell == "Phi+" else (0.25 + 0.25 * prod))))
                for ip in (1, 2):
                    rho = z["rho_free"][it, ip, i]
                    worst0 = max(worst0, abs(np.real(phi @ rho @ phi) - 1) if bell == "Phi+" else abs(A.fphi(rho) - 0.5))
    checks.append({"check": "(iii) 구동이 없으면 모든 스텝 수에서 정확하다(닫힌 식)", "value": worst0, "limit": 1e-10, "pass": worst0 < 1e-10})

    # ---- noise files
    ev = {}; rowsR = []; worstw = 0.0; minw = np.inf; missing = 0
    for key, name, W, hz, eta, rs in A.COND:
        for bell in BELLS:
            for r in rs:
                for it, tl in enumerate(TLAB):
                    for ip, P in enumerate(PROT):
                        nz = load_noise(key, bell, r, tl, P)
                        n1, n2 = depth[(key, tl)]
                        if sorted({n1, n2}) != nz["depths"]:
                            raise SystemExit(f"the noise file of {key} {bell} r{r} {tl} {P} holds the depths {nz['depths']}, the rule gives {sorted({n1, n2})}")
                        for kind, n in zip(KINDS, (n1, n2)):
                            e = evaluate(nz[n]); e["n"] = n; e["N2"] = len(nz[n]["r2"]); e["N1"] = len(nz[n]["r1"]); e["loc2"] = nz[n]["loc2"]; e["loc1"] = nz[n]["loc1"]
                            e["bond_class"] = nz["bond_class"]
                            ev[(key, bell, r, tl, P, kind)] = e
                            i24 = NLIST.index(n)
                            assert abs(e["f0"] - ffree[(key, bell, r)][it, ip, i24]) < 1e-12, "the error-free state of the noise run differs from the scan"
                            row = {"key": key, "bell": bell, "r": r, "time": tl, "protocol": P, "kind": kind, "n": n, "N2": e["N2"], "N1": e["N1"],
                                   "f_exact": fex[(key, bell, r)][it, ip], "f_free": e["f0"], "f_p0": float(with_eps(e["fraw"][0]))}
                            for q in PREAD:
                                i = int(np.argmin(np.abs(PGRID - q)))
                                row[f"f_{q:g}"] = float(with_eps(e["fraw"][i])); row[f"s1_{q:g}"] = e["s1"][q]; row[f"se_{q:g}"] = (1 - 2 * EPS) ** 2 * e["se"][q]
                                row[f"wratio_{q:g}"] = e["wratio"][q]; row[f"ess_{q:g}"] = e["ess"][q]; row[f"P2plus_{q:g}"] = e["P2plus"][q]
                                worstw = max(worstw, abs(e["wratio"][q] - 1)); minw = min(minw, e["ess"][q])
                            rowsR.append(row)
    perrun = pd.DataFrame(rowsR); perrun.to_csv(AN / "perrun.csv", index=False)
    checks.append({"check": "(iv) 가중치의 합 ÷ 오류가 둘 이상일 확률 − 1 (가장 큰 크기)", "value": worstw, "limit": TOL_W, "pass": worstw <= TOL_W})
    checks.append({"check": "잡음 계산의 스텝 수가 맞지 않는 파일", "value": float(missing), "limit": 0.0, "pass": missing == 0})
    checks = pd.DataFrame(checks); checks.to_csv(AN / "checks.csv", index=False)

    def vals(key, bell, tl, P, kind, i, eps=EPS):
        return np.array([with_eps(ev[(key, bell, r, tl, P, kind)]["fraw"][i], eps) for r in rs_of(key)])

    # ---- cells where K holds on the exact values
    Kex = {}
    for key, P, tl in CELLS:
        it, ip = TLAB.index(tl), PROT.index(P)
        Kex[(key, P, tl)] = A.criterion([fex[(key, "Phi+", r)][it, ip] for r in rs_of(key)], [fex[(key, "none", r)][it, ip] for r in rs_of(key)], len(rs_of(key)))
    cells_met = [c for c in CELLS if Kex[c]["met"]]
    if CONVENTION:
        ref = pd.read_csv(ROOT / "data/peps_pulse/analysis/readC.csv", dtype={"time": str})
        want = {(r.key, r.protocol, r.time) for r in ref.itertuples() if r.exact4_met}
        assert set(cells_met) == want and len(cells_met) == 18, "the cells where K holds differ from the table of the earlier study"

    # ---- (na), (na'): does the verdict survive
    rowsB = []; curves = []
    for key, P, tl in CELLS:
        n = len(rs_of(key))
        for kind in KINDS:
            met = []; stat = {}
            for i, p in enumerate(PGRID):
                b, c = vals(key, "Phi+", tl, P, kind, i), vals(key, "none", tl, P, kind, i)
                k = A.criterion(b, c, n); met.append(k["met"]); stat[float(p)] = k
                curves.append({"key": key, "protocol": P, "time": tl, "kind": kind, "p2": float(p), "bell_mean": k["bell_mean"], "bell_min": float(b.min()), "bell_max": float(b.max()),
                               "n_above": k["n_above"], "ctl_mean": k["ctl_mean"], "ctl_max": float(c.max()), "met": k["met"]})
            lab, pm = largest_p(met)
            row = {"key": key, "condition": A.NAME[key], "time": tl, "protocol": P, "kind": kind, "n_depth": depth[(key, tl)][KINDS.index(kind)], "n_real": n,
                   "exact_met": Kex[(key, P, tl)]["met"], "exact_bell": Kex[(key, P, tl)]["bell_mean"], "exact_ctl": Kex[(key, P, tl)]["ctl_mean"]}
            for q in (0.0,) + PREAD:
                k = stat[float(q)]
                row[f"bell_{q:g}"] = k["bell_mean"]; row[f"above_{q:g}"] = k["n_above"]; row[f"ctl_{q:g}"] = k["ctl_mean"]; row[f"met_{q:g}"] = k["met"]
            row["pmax_label"] = lab; row["pmax"] = pm; row["interrupted"] = bool(np.any(np.diff(np.asarray(met, int)) > 0))
            rowsB.append(row)
    readB = pd.DataFrame(rowsB); readB.to_csv(AN / "readB.csv", index=False); curves = pd.DataFrame(curves); curves.to_csv(AN / "curves.csv", index=False)
    metB = readB[readB.exact_met]
    counts = pd.DataFrame([{"kind": kind, "p2": q, "cells": int(len(metB[metB.kind == kind])), "remain": int(metB[metB.kind == kind][f"met_{q:g}"].sum())} for kind in KINDS for q in (0.0,) + PREAD])
    counts.to_csv(AN / "readB_counts.csv", index=False)
    cnt = lambda kind, q: int(counts[(counts.kind == kind) & (np.abs(counts.p2 - q) < 1e-12)].remain.iloc[0])

    # ---- (da): shots at p2 = 0.003, fine circuit
    rowsC = []; q = 0.003; iq = int(np.argmin(np.abs(PGRID - q)))
    for r_ in metB[(metB.kind == "fine") & metB[f"met_{q:g}"]].itertuples():
        key, P, tl = r_.key, r_.protocol, r_.time
        Ms = []; excl = 0
        for r in rs_of(key):
            eb, ec = ev[(key, "Phi+", r, tl, P, "fine")], ev[(key, "none", r, tl, P, "fine")]
            fb, fc = float(with_eps(eb["fraw"][iq])), float(with_eps(ec["fraw"][iq]))
            if fb <= 0.5 or fc >= 0.5:
                excl += 1; continue
            Ms.append(max(math.ceil(C.shots(fb, eb["s1"][q], True, NSIG)), math.ceil(C.shots(fc, ec["s1"][q], False, NSIG))))
        mmax = float(max(Ms)) if Ms else np.inf
        rowsC.append({"key": key, "condition": A.NAME[key], "time": tl, "protocol": P, "n_depth": r_.n_depth, "n_counted": len(Ms), "n_excluded": excl,
                      "M_median": float(np.median(Ms)) if Ms else np.nan, "M_max": mmax, "M_min": float(min(Ms)) if Ms else np.nan, "label": shots_label(mmax)})
    readC = pd.DataFrame(rowsC); readC.to_csv(AN / "readC.csv", index=False)

    # ---- (ra): where the harmful errors are
    def class_means(e):
        """Mean harm of the step gates by class (A, B, C), and the sums by class, of the other two-qubit gates and of the single-qubit places."""
        loc2, h2 = e["loc2"], e["h2"]
        step = loc2[:, 0] == C.L2_STEP
        cls = e["bond_class"][loc2[:, 3].clip(min=0)]
        mean = [float(h2[step & (cls == k)].mean()) if (step & (cls == k)).any() else np.nan for k in range(3)]
        sums = [float(h2[step & (cls == k)].sum()) for k in range(3)]
        return mean, sums, float(h2[~step].sum()), float(e["h1"].sum())

    rowsD = []; rowsDr = []; rowsS = []
    for key, P, tl in [c for c in cells_met if c[2] == "pi2"]:
        hA, hB, hC = [], [], []; S = np.zeros(5)
        for r in rs_of(key):
            e = ev[(key, "Phi+", r, tl, P, "fine")]
            mean, sums, other2, single = class_means(e)
            hA.append(mean[0]); hB.append(mean[1]); hC.append(mean[2])
            S += np.array(sums + [other2, C.P1_RATIO * single])
            rowsDr.append({"key": key, "time": tl, "protocol": P, "r": r, "hA": mean[0], "hB": mean[1], "hC": mean[2], "sum_A": sums[0], "sum_B": sums[1], "sum_C": sums[2],
                           "sum_other2": other2, "sum_single": single, "f0": e["f0"]})
            loc2 = e["loc2"]; step = loc2[:, 0] == C.L2_STEP; cls = e["bond_class"][loc2[:, 3].clip(min=0)]
            for k in range(e["n"]):
                rowsS.append({"key": key, "time": tl, "protocol": P, "r": r, "step": k, **{f"h{'ABC'[x]}": float(e["h2"][step & (cls == x) & (loc2[:, 1] == k)].mean()) for x in range(3)}})
        lab, n, nex, less = harm_label(hB, hC)
        rowsD.append({"key": key, "condition": A.NAME[key], "time": tl, "protocol": P, "n_depth": depth[(key, tl)][0], "hA": float(np.mean(hA)), "hB": float(np.mean(hB)), "hC": float(np.mean(hC)),
                      "ratio_C_over_B": float(np.mean(hC) / np.mean(hB)) if np.mean(hB) != 0 else np.nan, "n_counted": n, "n_excluded": nex, "n_less": less, "label": lab,
                      "share_A": S[0] / S.sum(), "share_B": S[1] / S.sum(), "share_C": S[2] / S.sum(), "share_other2": S[3] / S.sum(), "share_single": S[4] / S.sum()})
    readD = pd.DataFrame(rowsD); readD.to_csv(AN / "readD.csv", index=False); pd.DataFrame(rowsDr).to_csv(AN / "readD_perrun.csv", index=False)
    steps = pd.DataFrame(rowsS)
    if len(steps):
        steps.groupby(["key", "time", "protocol", "step"], sort=False)[["hA", "hB", "hC"]].mean().reset_index().to_csv(AN / "harm_steps.csv", index=False)

    # ---- section 7: tables without a verdict
    rowsE = []                                                   # read-out error
    for key, P, tl in cells_met:
        for q in PREAD:
            i = int(np.argmin(np.abs(PGRID - q)))
            for eps in EPS_LIST:
                k = A.criterion(vals(key, "Phi+", tl, P, "fine", i, eps), vals(key, "none", tl, P, "fine", i, eps), len(rs_of(key)))
                rowsE.append({"key": key, "time": tl, "protocol": P, "p2": q, "eps": eps, "bell_mean": k["bell_mean"], "n_above": k["n_above"], "ctl_mean": k["ctl_mean"], "met": k["met"]})
    pd.DataFrame(rowsE).to_csv(AN / "eps.csv", index=False)
    rowsF = []                                                   # first-order estimate against the full calculation (Bell-pair runs, no read-out error)
    for key, P, tl in cells_met:
        for q in PREAD:
            i = int(np.argmin(np.abs(PGRID - q)))
            full, lin = [], []
            for r in rs_of(key):
                e = ev[(key, "Phi+", r, tl, P, "fine")]
                full.append(e["fraw"][i]); lin.append(e["f0"] - q * e["h2"].sum() - C.P1_RATIO * q * e["h1"].sum())
            rowsF.append({"key": key, "time": tl, "protocol": P, "p2": q, "f0": float(np.mean([ev[(key, "Phi+", r, tl, P, "fine")]["f0"] for r in rs_of(key)])),
                          "full": float(np.mean(full)), "first_order": float(np.mean(lin)), "difference": float(np.mean(lin) - np.mean(full))})
    pd.DataFrame(rowsF).to_csv(AN / "first_order.csv", index=False)
    rowsG = []                                                   # echo against the reversal (and the circuit without pulses)
    for key, name, *_ in A.COND:
        for tl in TLAB:
            for kind in KINDS:
                row = {"key": key, "time": tl, "kind": kind, "n_depth": depth[(key, tl)][KINDS.index(kind)]}
                for P in PROT:
                    row[f"gates2_{P}"] = int(ev[(key, "Phi+", rs_of(key)[0], tl, P, kind)]["N2"])
                    for q in (0.0,) + PREAD:
                        i = int(np.argmin(np.abs(PGRID - q)))
                        row[f"{P}_{q:g}"] = float(vals(key, "Phi+", tl, P, kind, i).mean()); row[f"{P}ctl_{q:g}"] = float(vals(key, "none", tl, P, kind, i).mean())
                rowsG.append(row)
    pd.DataFrame(rowsG).to_csv(AN / "protocols.csv", index=False)

    # 6x6: first-order estimate from the class harms of 4x4 (an estimate, not a prediction)
    p6 = ROOT / "data/peps_pulse/analysis/readC.csv"
    if CONVENTION and p6.exists():
        ref = pd.read_csv(p6, dtype={"time": str}); rowsH = []
        for key, P, tl in cells_met:
            rr = ref[(ref.key == key) & (ref.protocol == P) & (ref.time == tl)].iloc[0]
            if not bool(rr.evaluable):
                continue
            loss = {}
            for bell in BELLS:
                acc4 = np.zeros(2); acc6 = np.zeros(2)                                      # (two-qubit, single-qubit) sums of harms
                for r in rs_of(key):
                    e = ev[(key, bell, r, tl, P, "fine")]
                    _, sums, other2, _ = class_means(e)
                    far = ~np.isin(e["loc1"][:, 2], PAIR4 + NB4)                             # single-qubit places on sites that are neither the pair nor its neighbours
                    s_far, s_near = float(e["h1"][far].sum()), float(e["h1"][~far].sum())
                    acc4 += [sum(sums) + other2, s_far + s_near]
                    acc6 += [sum(x * c6 / c4 for x, c6, c4 in zip(sums, COUNT6, COUNT4)) + other2, s_near + s_far * SITES6_OTHER / SITES4_OTHER]
                loss[bell] = (acc4 / len(rs_of(key)), acc6 / len(rs_of(key)))
            for q in PREAD:
                i = int(np.argmin(np.abs(PGRID - q)))
                est = {b: float(with_eps((rr.peps6_bell if b == "Phi+" else rr.peps6_ctl) - q * loss[b][1][0] - C.P1_RATIO * q * loss[b][1][1])) for b in BELLS}
                lin4 = {b: float(with_eps(np.mean([ev[(key, b, r, tl, P, "fine")]["f0"] for r in rs_of(key)]) - q * loss[b][0][0] - C.P1_RATIO * q * loss[b][0][1])) for b in BELLS}
                full4 = {b: float(vals(key, b, tl, P, "fine", i).mean()) for b in BELLS}
                rowsH.append({"key": key, "time": tl, "protocol": P, "p2": q, "n_depth": depth[(key, tl)][0], "peps6_bell": float(with_eps(rr.peps6_bell)), "peps6_ctl": float(with_eps(rr.peps6_ctl)),
                              "est6_bell": est["Phi+"], "est6_ctl": est["none"], "lin4_bell": lin4["Phi+"], "full4_bell": full4["Phi+"], "lin4_ctl": lin4["none"], "full4_ctl": full4["none"],
                              "loss6_two": q * loss["Phi+"][1][0], "loss4_two": q * loss["Phi+"][0][0]})
        pd.DataFrame(rowsH).to_csv(AN / "extrap6.csv", index=False)

    # ---- verdicts and expectations
    n1pi = {r.key: (r.n1, r.found1) for r in at_pi2.itertuples()}
    ce1_main = all(n <= 12 and f for n, f in n1pi.values())
    ce1_detail = n1pi["bondhz2"][0] == 12 and n1pi["uni2.31"][0] == 12 and all(n1pi[k][0] <= 8 for k in ("uni0", "uni4.62", "rand8"))
    ncell = len(cells_met)
    expect = [
        {"item": "CE1", "expected": "첫 되살아남 시각의 n_1이 모두 12 이하; (e)와 (b)에서 12, 나머지는 8 이하", "observed": "; ".join(f"{k} {n1pi[k][0]}" for k in n1pi), "hit": bool(ce1_main and ce1_detail),
         "note": f"모두 12 이하: {ce1_main}; 세부(12, 12, 나머지 8 이하): {ce1_detail}"},
        {"item": "CE2a", "expected": "p2 = 0.001에서 모두 남는다", "observed": f"{cnt('fine', 0.001)}/{ncell}", "hit": cnt("fine", 0.001) == ncell, "note": ""},
        {"item": "CE2b", "expected": "p2 = 0.003에서 14칸 이상 남는다", "observed": f"{cnt('fine', 0.003)}/{ncell}", "hit": cnt("fine", 0.003) >= 14, "note": ""},
        {"item": "CE2c", "expected": "p2 = 0.01에서 남는 칸은 6칸 이하", "observed": f"{cnt('fine', 0.01)}/{ncell}", "hit": cnt("fine", 0.01) <= 6, "note": ""},
        {"item": "CE3", "expected": "성긴 회로에서 p2 = 0.003에 남는 칸의 수가 촘촘한 회로보다 적지 않다", "observed": f"성긴 {cnt('coarse', 0.003)}, 촘촘한 {cnt('fine', 0.003)}", "hit": cnt("coarse", 0.003) >= cnt("fine", 0.003), "note": ""},
    ]
    if len(readC):
        expect.append({"item": "CE4", "expected": "p2 = 0.003에서 남는 칸의 M의 중앙값이 모두 1,000 이하", "observed": f"가장 큰 중앙값 {readC.M_median.max():.0f}",
                       "hit": bool((readC.M_median <= 1000).all()), "note": f"남는 칸 {len(readC)}"})
    else:
        expect.append({"item": "CE4", "expected": "p2 = 0.003에서 남는 칸의 M의 중앙값이 모두 1,000 이하", "observed": "남는 칸 없음", "hit": None, "note": "해당 없음"})
    e5 = readD[(readD.protocol == "E") & readD.key.isin(["uni4.62", "rand8", "bondhz2"])] if len(readD) else readD
    if len(e5) == 3 and not (e5.label == "해당 없음").any():
        expect.append({"item": "CE5", "expected": "(c), (d), (e)의 echo 칸은 '먼 게이트의 오류는 덜 해롭다'", "observed": "; ".join(f"{r.key}: {r.label}" for r in e5.itertuples()),
                       "hit": bool((e5.label == "먼 게이트의 오류는 덜 해롭다").all()), "note": ""})
    else:
        expect.append({"item": "CE5", "expected": "(c), (d), (e)의 echo 칸은 '먼 게이트의 오류는 덜 해롭다'", "observed": "; ".join(f"{r.key}: {r.label}" for r in e5.itertuples()) if len(e5) else "칸 없음", "hit": None, "note": "해당 없음(칸이 빠지거나 판정할 실현이 없음)"})
    expect = pd.DataFrame(expect); expect.to_csv(AN / "expectations.csv", index=False)
    verd = [{"reading": "(가)", "label": labelA}]
    verd += [{"reading": f"(나) p2 = {q:g}", "label": f"{cnt('fine', q)}/{ncell}칸 남는다"} for q in PREAD]
    verd += [{"reading": f"(나′) p2 = {q:g}", "label": f"{cnt('coarse', q)}/{ncell}칸 남는다"} for q in PREAD]
    verd += [{"reading": f"(다) {r.key} {r.time} {r.protocol}", "label": r.label} for r in readC.itertuples()]
    verd += [{"reading": f"(라) {r.key} {r.protocol}", "label": r.label} for r in readD.itertuples()]
    pd.DataFrame(verd).to_csv(AN / "verdicts.csv", index=False)

    # ---- summary
    L = ["# 게이트 회로: 미리 정한 읽기의 결과 (scripts/circuit_test.py)", "",
         f"자료 `{DATA}`, 정확한 값 `{A.EXACT}`, 결합 {A.JU:g}, 실현 {A.RS}. 잡음이 든 값은 읽기 오류 {EPS}, p1 = p2/10.", "", "## 점검", "", md(checks, fmt="{:.3g}"), "",
         f"표본: 가장 작은 유효 표본 수 {minw:.0f}(세 판정 값의 p2에서; 자료 묶음 {len(perrun)}개).", "",
         "## (가) Trotter 스텝 수", "", md(readA, ["condition", "time", "n_real", "n1", "n2", "found1", "found2"] + [f"maxdev_{n}" for n in NLIST], "{:.4f}"), "", f"판정: **{labelA}**", "",
         "## (나) 게이트 오차 아래에서 판정이 남는가 (정확한 값에서 K를 충족하는 칸)", "", md(counts, fmt="{:g}"), ""]
    for kind in KINDS:
        L += [f"### {'촘촘한' if kind == 'fine' else '성긴'} 회로", "",
              md(metB[metB.kind == kind], ["condition", "time", "protocol", "n_depth", "exact_bell", "exact_ctl", "bell_0", "ctl_0", "bell_0.001", "ctl_0.001", "met_0.001", "bell_0.003", "ctl_0.003", "met_0.003",
                                           "bell_0.01", "ctl_0.01", "met_0.01", "pmax_label", "interrupted"]), ""]
    L += ["## (다) 측정 횟수 (p2 = 0.003, 촘촘한 회로, 남는 칸)", "", md(readC, fmt="{:.0f}") if len(readC) else "남는 칸 없음", "",
          "## (라) 해로운 오류의 자리 (Jt = π/2, 촘촘한 회로, Bell 쌍 실행)", "", md(readD) if len(readD) else "칸 없음", "",
          "## 사전 예상", "", md(expect), "",
          f"해당하는 {int(expect.hit.notna().sum())}개 가운데 {int((expect.hit == True).sum())}개가 맞았다."]  # noqa: E712
    (AN / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if not checks["pass"].all():
        print("\n*** 점검 가운데 통과하지 못한 것이 있다 — 읽기를 쓰기 전에 확인할 것 ***")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["selfcheck", "test"])
    a = ap.parse_args()
    {"selfcheck": selfcheck, "test": test}[a.part]()

#!/usr/bin/env python
"""Gate circuit of the three pair-only read-outs with depolarising errors: one job (report/D_circuit_plan.md).

  --part scan     one run (condition, realisation, Bell pair or control): error-free pair states at the depths n = 2 .. 24, two times,
                  three protocols  ->  <out>/<dir>/eta{eta}_r{r:04d}_scan.npz (+ .json)
  --part depths   all scan files against the exact continuous-time values  ->  <out>/depths.csv  (n_1: within 0.01, n_2: within 0.02)
  --part noise    one circuit (run, time, protocol) at the depths n_1 and n_2 of its condition and time: no error, every single error,
                  samples with two or more errors  ->  <out>/<dir>/eta{eta}_r{r:04d}_noise_{080|pi2}_{N|R|E}.npz (+ .json)

<dir> = L{L}_hx{hx}_J{J}_{Phi+|none}[_W{W}][_hz{hz}] (the directory names of scripts/run_pulse.py).  Model and landscapes as everywhere:
H = sum J_ij Z_i Z_j + h_x sum X_i + sum h_i Z_i, h_i = eta u_i + hz, J_ij = J (1 + W u_ij), realisation r, master seed 20261106.

Arrays of a noise file, per depth n (prefix "n{n}_"; pair basis |00>, |01>, |10>, |11>, first label = site a):
  rho0            pair state without errors
  r2[g], loc2[g]  pair state averaged over the 15 Paulis at the two-qubit location g; loc2 = (type 0 Bell preparation / 1 step gate /
                  2 gate of R, step (or index of the R gate), sublayer, bond index)
  r1[g], loc1[g]  the same for the single-qubit locations (3 Paulis); loc1 = (type 0 after the preparation / 1 after a single-qubit
                  layer / 2 before the read-out, layer, site)
  rs[s], k2[s], k1[s], ref[s]   pair states of sampled runs with two or more errors, their numbers of two- and single-qubit errors, and
                  the reference rate they were drawn at (index into p2_ref)
The noise average at any two-qubit error rate follows from these with tnent.circuit.noisy_pair_state.

Examples
  python scripts/run_circuit.py --part scan --bell Phi+ --bond-W 2 --hz 4.62 --r 3 --out data/circuit
  python scripts/run_circuit.py --part depths --out data/circuit --exact data/exact_pulse
  python scripts/run_circuit.py --part noise --bell Phi+ --bond-W 2 --hz 4.62 --r 3 --tk 1 --prot E --out data/circuit
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_exact import git_hash, versions  # noqa: E402
from tnent import Lattice, landscape  # noqa: E402
from tnent import circuit as C  # noqa: E402
from tnent.disorder import bond_couplings, bond_landscape  # noqa: E402

#: key, W, hz, eta of the five conditions (as in the earlier studies of the three read-outs)
COND = [("uni0", 0.0, 0.0, 0.0), ("uni2.31", 0.0, 2.31, 0.0), ("uni4.62", 0.0, 4.62, 0.0), ("rand8", 0.0, 0.0, 8.0), ("bondhz2", 2.0, 4.62, 0.0)]
TIMES = (0.8, float(np.round(np.pi / 2, 10)))
TLAB = ("080", "pi2")
PROT = "NRE"
BELLS = ("Phi+", "none")
TOLS = (0.01, 0.02)             # tolerances of n_1 (fine circuit) and n_2 (coarse circuit)
SEED_TAG = 7001


def dir_name(L: int, hx: float, J: float, bell: str, W: float, hz: float) -> str:
    return f"L{L}_hx{hx:g}_J{J:g}_{bell}" + (f"_W{W:g}" if W != 0.0 else "") + (f"_hz{hz:g}" if hz != 0.0 else "")


def cond_key(W: float, hz: float, eta: float) -> str:
    for key, w, h, e in COND:
        if abs(w - W) < 1e-12 and abs(h - hz) < 1e-12 and abs(e - eta) < 1e-12:
            return key
    raise ValueError("not one of the five conditions")


def build(L, hx, J, hz, eta, W, r, master_seed):
    lat = Lattice(L)
    u = landscape(lat, master_seed, r)
    ub = bond_landscape(lat, master_seed, r)
    h = eta * u + hz
    Jb = np.asarray(bond_couplings(ub, J, W), dtype=float)
    return lat, C.Circuit(lat, Jb, hx, h), u, ub


def base_meta(a, part):
    return {"part": part, "L": a.L, "N": a.L * a.L, "J": a.J, "hx": a.hx, "bell": a.bell, "hz": a.hz, "eta": a.eta, "bond_W": a.bond_W, "r": a.r,
            "master_seed": a.master_seed, "host": socket.gethostname(), "platform": platform.platform(), "versions": versions(), "git": git_hash()}


def need(n: int) -> int:
    """'At least 90 % of n': 9 of 10, 1 of 1."""
    return int(math.ceil(0.9 * n - 1e-9))


def fphi(rho):
    rho = np.asarray(rho)
    return (rho[..., 0, 0].real + rho[..., 3, 3].real) / 2 + np.abs(rho[..., 0, 3])


# ---------------------------------------------------------------------- scan
def part_scan(a):
    out = Path(a.out) / dir_name(a.L, a.hx, a.J, a.bell, a.bond_W, a.hz)
    stem = out / f"eta{a.eta:g}_r{a.r:04d}_scan"
    if stem.with_suffix(".npz").exists() and not a.force:
        print(f"skip (exists): {stem}.npz"); return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    lat, c, u, ub = build(a.L, a.hx, a.J, a.hz, a.eta, a.bond_W, a.r, a.master_seed)
    bell = a.bell != "none"
    rho = np.zeros((len(TIMES), len(PROT), len(C.NLIST), 4, 4), complex)
    for it, t in enumerate(TIMES):
        for ip, P in enumerate(PROT):
            for i, n in enumerate(C.NLIST):
                rho[it, ip, i] = c.error_free(P, t, n, bell)
    meta = base_meta(a, "scan"); meta.update({"pair": [int(c.a), int(c.b)], "seconds": time.perf_counter() - t0, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    np.savez_compressed(stem.with_suffix(".npz"), meta=json.dumps(meta), times=np.array(TIMES), nlist=np.array(C.NLIST), rho_free=rho, h_field=c.h, u_field=u, J_bond=c.Jb,
                        u_bond=ub, bond_class=c.bond_class(), rev=np.array(c.rev), neighbours=np.array(c.neighbours), sublayer=np.array([q for m in range(len(c.bonds)) for q, s in enumerate(c.sub) if m in s]))
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"scan {stem.name}: {meta['seconds']:.1f} s")


# ---------------------------------------------------------------------- depths
def exact_f(exact_root: Path, J: float, key: str, bell: str, r: int) -> np.ndarray:
    """f_phi of the exact continuous-time run at the two times, protocols N, R, E: array (2, 3)."""
    _, W, hz, eta = next(x for x in COND if x[0] == key)
    z = np.load(exact_root / dir_name(4, 0.5, J, bell, W, hz) / f"eta{eta:g}_r{r:04d}.npz", allow_pickle=True)
    tt, te = np.asarray(z["times"], float), np.asarray(z["times_echo"], float)
    out = np.zeros((len(TIMES), 3))
    for it, t in enumerate(TIMES):
        i, j = int(np.argmin(np.abs(tt - t))), int(np.argmin(np.abs(te - t)))
        assert abs(tt[i] - t) < 1e-9 and abs(te[j] - t) < 1e-9, "the exact run does not hold this time"
        out[it] = [fphi(z["rho_N"][i]), fphi(z["rho_R"][i, 0]), fphi(z["rho_E"][j])]
    return out


def depth_rule(dev: np.ndarray, tol: float):
    """dev[bell, protocol, realisation, depth] = |f(circuit) - f(exact)|.  Smallest depth index at which, for every protocol, at least 90 % of the
    realisations of the Bell-pair runs and of the controls are within tol; None if no depth of the list does."""
    nreal = dev.shape[2]
    ok = ((dev <= tol).sum(axis=2) >= need(nreal)).all(axis=(0, 1))
    k = np.flatnonzero(ok)
    return int(k[0]) if k.size else None


def part_depths(a):
    out, ex = Path(a.out), Path(a.exact)
    rs_all = [int(x) for x in a.rs.split()]
    rows = []
    for key, W, hz, eta in COND:
        rs = rs_all if (W != 0.0 or eta != 0.0) else [0]
        dev = np.zeros((len(TIMES), 2, 3, len(rs), len(C.NLIST)))
        for ib, bell in enumerate(BELLS):
            for ir, r in enumerate(rs):
                z = np.load(out / dir_name(4, 0.5, a.J, bell, W, hz) / f"eta{eta:g}_r{r:04d}_scan.npz", allow_pickle=True)
                assert tuple(z["nlist"]) == C.NLIST and np.abs(np.asarray(z["times"]) - np.array(TIMES)).max() < 1e-12
                fe = exact_f(ex, a.J, key, bell, r)                                   # (time, protocol)
                dev[:, ib, :, ir, :] = np.abs(fphi(z["rho_free"]) - fe[:, :, None])   # (time, protocol, depth)
        for it, tl in enumerate(TLAB):
            k1, k2 = depth_rule(dev[it], TOLS[0]), depth_rule(dev[it], TOLS[1])
            row = {"key": key, "tlab": tl, "t": TIMES[it], "n_real": len(rs),
                   "n1": C.NLIST[k1] if k1 is not None else C.NLIST[-1], "n2": C.NLIST[k2] if k2 is not None else C.NLIST[-1],
                   "found1": int(k1 is not None), "found2": int(k2 is not None)}
            for i, n in enumerate(C.NLIST):
                row[f"maxdev_{n}"] = float(dev[it, :, :, :, i].max())
            rows.append(row)
    with open(out / "depths.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r_ in rows:
        print(f"{r_['key']:8s} {r_['tlab']}  n1 = {r_['n1']:2d} (found {r_['found1']})  n2 = {r_['n2']:2d} (found {r_['found2']})")


def read_depths(out: Path, key: str, tlab: str):
    with open(out / "depths.csv") as f:
        for row in csv.DictReader(f):
            if row["key"] == key and row["tlab"] == tlab:
                return int(row["n1"]), int(row["n2"])
    raise KeyError((key, tlab))


# ---------------------------------------------------------------------- noise
def part_noise(a):
    root = Path(a.out)
    out = root / dir_name(a.L, a.hx, a.J, a.bell, a.bond_W, a.hz)
    tl, P = TLAB[a.tk], a.prot
    stem = out / f"eta{a.eta:g}_r{a.r:04d}_noise_{tl}_{P}"
    if stem.with_suffix(".npz").exists() and not a.force:
        print(f"skip (exists): {stem}.npz"); return
    out.mkdir(parents=True, exist_ok=True)
    key = cond_key(a.bond_W, a.hz, a.eta)
    depths = sorted(set(read_depths(root, key, tl))) if a.depths is None else sorted({int(x) for x in a.depths.split(",")})
    lat, c, u, ub = build(a.L, a.hx, a.J, a.hz, a.eta, a.bond_W, a.r, a.master_seed)
    bell = a.bell != "none"
    t = TIMES[a.tk]
    arrays, info = {}, {}
    wall0 = time.perf_counter()
    for n in depths:
        seed = [a.master_seed, SEED_TAG, a.r, [x[0] for x in COND].index(key), BELLS.index(a.bell), a.tk, PROT.index(P), n]
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        t0 = time.perf_counter()
        ops, loc = c.program(P, t, n, bell)
        ck = c.checkpoints(ops)
        t1 = time.perf_counter()
        r2, r1, c2, c1 = c.single_errors(ops, loc, ck)
        t2 = time.perf_counter()
        rs, k2, k1, ref = c.samples(ops, loc, ck, a.nper, rng)
        t3 = time.perf_counter()
        pre = f"n{n}_"
        arrays.update({pre + "rho0": c.pair_state(ck[-1]), pre + "r2": r2, pre + "r1": r1, pre + "loc2": c2.astype(np.int16), pre + "loc1": c1.astype(np.int16),
                       pre + "rs": rs, pre + "k2": k2.astype(np.int16), pre + "k1": k1.astype(np.int16), pre + "ref": ref.astype(np.int8)})
        info[str(n)] = {"seed": seed, "ops": len(ops), "N2": int(len(r2)), "N1": int(len(r1)), "runs_single": int(15 * len(r2) + 3 * len(r1)), "samples": int(len(rs)),
                        "seconds_free": t1 - t0, "seconds_single": t2 - t1, "seconds_samples": t3 - t2}
        del ck
    meta = base_meta(a, "noise")
    meta.update({"key": key, "tlab": tl, "t": t, "protocol": P, "depths": depths, "n_per_ref": a.nper, "p2_ref": list(C.P2_REF), "p1_ratio": C.P1_RATIO, "pair": [int(c.a), int(c.b)],
                 "per_depth": info, "wall_seconds": time.perf_counter() - wall0, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    np.savez_compressed(stem.with_suffix(".npz"), meta=json.dumps(meta), depths=np.array(depths), t=t, p2_ref=np.array(C.P2_REF), h_field=c.h, J_bond=c.Jb,
                        bond_class=c.bond_class(), **arrays)
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"noise {stem.name}: depths {depths}, {meta['wall_seconds']:.1f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["scan", "depths", "noise"])
    ap.add_argument("--L", type=int, default=4); ap.add_argument("--hx", type=float, default=0.5); ap.add_argument("--J", type=float, default=1.0)
    ap.add_argument("--bell", default="Phi+", choices=list(BELLS)); ap.add_argument("--hz", type=float, default=0.0); ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--bond-W", type=float, default=0.0); ap.add_argument("--r", type=int, default=0); ap.add_argument("--master-seed", type=int, default=20261106)
    ap.add_argument("--tk", type=int, default=0, choices=[0, 1], help="time index: 0 = 0.80, 1 = pi/2")
    ap.add_argument("--prot", default="N", choices=list(PROT)); ap.add_argument("--nper", type=int, default=1500, help="samples with two or more errors per reference rate")
    ap.add_argument("--depths", default=None, help="comma-separated depths instead of those of depths.csv (tests only)")
    ap.add_argument("--out", default="data/circuit"); ap.add_argument("--exact", default="data/exact_pulse"); ap.add_argument("--rs", default="0 1 2 3 4 5 6 7 8 9")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"scan": part_scan, "depths": part_depths, "noise": part_noise}[a.part](a)


if __name__ == "__main__":
    main()

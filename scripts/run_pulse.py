#!/usr/bin/env python
"""Reading the Bell pair alone, with pi pulses on the pair: one exact run (report/D_pulse_plan.md).

One run = one condition (Bell pair or control, fields, couplings, disorder realisation) -> one NPZ + JSON in
    <out>/L{L}_hx{hx}_J{J}_{Phi+|none}[_W{W}][_hz{hz}]/eta{eta}_r{r:04d}.npz
(the directory names of scripts/run_exact.py).  Model: H = sum J_ij Z_i Z_j + h_x sum X_i + sum h_i Z_i, h_i = eta u_i + hz,
J_ij = J (1 + W u_ij), with the project's common-random-number landscapes (realisation r).

Stored (pair basis |00>, |01>, |10>, |11>; first label = site a):
  times                 output grid: 0.05 steps and the revival times n pi/2 (as run_exact.py --revival-times)
  rho_N[t]              pair state without pulses
  rho_R[t, v]           pair state after the reversal (pi on the pair, wait with the drive off, pi on the pair) for the variants
                        v = (delta, eps) of tnent.pulse.VARIANTS (v = 0: exact pulses, waiting time = t)
  f_phi[t], f_loc[t]    pair alone / neighbours read out, from tnent.localize (f_loc must equal f_phi of rho_R[t, 0])
  times_echo, rho_E[e]  ordinary echo (pi on the pair at t/2, the drive stays on) at the times 0.2, 0.4, .. and n pi/2
  rho_E4[e]             with --cpmg4: four equally spaced pi pulses during the driven evolution
  norm[t], h_field, u_field, J_bond, u_bond, nb_sites, nb_owner, nb_J, J_ab, variants

Example:  python scripts/run_pulse.py --bell Phi+ --bond-W 2 --hz 4.62 --r 3 --out data/exact_pulse
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_exact import git_hash, versions  # noqa: E402
from tnent import Lattice, exact, landscape, localize, measures, pulse  # noqa: E402
from tnent.disorder import bond_couplings, bond_landscape  # noqa: E402

DT_OUT = 0.05
DT_ECHO = 0.2


def dir_name(L: int, hx: float, J: float, bell: str, W: float, hz: float) -> str:
    return f"L{L}_hx{hx:g}_J{J:g}_{bell}" + (f"_W{W:g}" if W != 0.0 else "") + (f"_hz{hz:g}" if hz != 0.0 else "")


def time_grids(tmax: float):
    """(output times, echo times): 0.05 grid plus n pi/2; 0.2 grid plus n pi/2 (all rounded to 1e-10 as in run_exact.py)."""
    rev = np.round(np.array([n * np.pi / 2 for n in range(1, int(2 * tmax / np.pi) + 1)]), 10)
    times = np.unique(np.concatenate([np.round(np.arange(0.0, tmax + 1e-9, DT_OUT), 10), rev]))
    te = np.unique(np.concatenate([np.round(np.arange(DT_ECHO, tmax + 1e-9, DT_ECHO), 10), rev]))
    return times, te


def run(L: int, hx: float, J: float, bell: str, hz: float, eta_s: float, W: float, r: int, master_seed: int, tmax: float, cpmg4: bool, m_max: int, tol: float):
    t0 = time.perf_counter()
    lat = Lattice(L)
    N = lat.N
    a, b = lat.pair()
    u = landscape(lat, master_seed, r)
    h = eta_s * u + hz
    u_bond = bond_landscape(lat, master_seed, r)
    J_bond = bond_couplings(u_bond, J, W)
    Jarg = J_bond if W != 0.0 else J
    psi0 = np.asarray(exact.initial_state(lat, None if bell == "none" else bell))
    times, te = time_grids(tmax)
    half = te / 2
    allt = np.unique(np.concatenate([times, half]))
    is_out = np.isin(allt, times)
    is_half = np.isin(allt, half)
    assert is_out.sum() == len(times) and is_half.sum() == len(half)
    nb_sites, nb_owner = localize.outer_neighbours(lat)
    nb_J = localize.neighbour_couplings(lat, Jarg, nb_sites, nb_owner)
    rev = pulse.Reversal(lat, Jarg, h)
    flip = pulse.flip_index(lat)
    T, nv, ne = len(times), len(pulse.VARIANTS), len(te)
    out = {"times": times, "rho_N": np.zeros((T, 4, 4), complex), "rho_R": np.zeros((T, nv, 4, 4), complex), "f_phi": np.zeros(T), "f_loc": np.zeros(T), "norm": np.zeros(T),
           "times_echo": te, "rho_E": np.zeros((ne, 4, 4), complex)}

    fwd = pulse.Stepper(lat, Jarg, hx, h, m_max, tol)
    psi, tc, ko, kh, keep = psi0, 0.0, 0, 0, [None] * ne
    for k, t in enumerate(allt):
        psi = fwd.advance(psi, float(t) - tc)
        tc = float(t)
        if is_out[k]:
            G = localize.pair_blocks(psi, lat, nb_sites)
            q = localize.quantities(G, tc, nb_J)
            out["rho_N"][ko], out["f_phi"][ko], out["f_loc"][ko] = G.sum(0), q["f_phi"], q["f_loc"]
            out["norm"][ko] = float(np.vdot(psi, psi).real)
            for v, (dl, ep) in enumerate(pulse.VARIANTS):
                out["rho_R"][ko, v] = rev.rho(G, tc, dl, ep)
            ko += 1
        if is_half[k]:
            keep[kh] = psi.copy()
            kh += 1
    t_fwd = time.perf_counter() - t0

    ech = pulse.Stepper(lat, Jarg, hx, h, m_max, tol)
    for e in range(ne):
        out["rho_E"][e] = measures.rdm(pulse.echo(ech, keep[e], float(half[e]), flip), [a, b], N)
        keep[e] = None
    t_echo = time.perf_counter() - t0 - t_fwd

    st4 = pulse.Stepper(lat, Jarg, hx, h, m_max, tol)
    if cpmg4:
        out["rho_E4"] = np.zeros((ne, 4, 4), complex)
        for e in range(ne):
            out["rho_E4"][e] = measures.rdm(pulse.cpmg(st4, psi0, float(te[e]), 4, flip), [a, b], N)
    t_e4 = time.perf_counter() - t0 - t_fwd - t_echo

    out.update({"h_field": h, "u_field": u, "J_bond": np.asarray(J_bond, float), "u_bond": u_bond, "nb_sites": np.array(nb_sites), "nb_owner": np.array(nb_owner), "nb_J": nb_J,
                "J_ab": np.array(rev.Jab), "variants": np.array(pulse.VARIANTS)})
    ks = lambda s: {"steps": s.steps, "matvecs": s.matvecs, "max_dim": s.max_dim, "halvings": s.halvings, "max_err": s.max_err}
    meta = {"L": L, "N": N, "J": J, "hx": hx, "bell": bell, "hz": hz, "eta": eta_s, "bond_W": W, "r": r, "master_seed": master_seed, "tmax": tmax, "dt_out": DT_OUT, "dt_echo": DT_ECHO,
            "cpmg4": bool(cpmg4), "pair": [int(a), int(b)], "variants": [list(v) for v in pulse.VARIANTS], "m_max": m_max, "tol": tol,
            "krylov": ks(fwd.stats), "krylov_echo": ks(ech.stats), "krylov_e4": ks(st4.stats), "norm_dev_max": float(np.max(np.abs(out["norm"] - 1))),
            "seconds_forward": t_fwd, "seconds_echo": t_echo, "seconds_e4": t_e4, "wall_seconds": time.perf_counter() - t0,
            "host": socket.gethostname(), "platform": platform.platform(), "versions": versions(), "git": git_hash(), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return out, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=4); ap.add_argument("--hx", type=float, default=0.5); ap.add_argument("--J", type=float, default=1.0)
    ap.add_argument("--bell", default="Phi+", choices=["Phi+", "none"], help="Phi+ = Bell pair on the two centre sites; none = control, all spins |+>")
    ap.add_argument("--hz", type=float, default=0.0); ap.add_argument("--eta", type=float, default=0.0); ap.add_argument("--bond-W", type=float, default=0.0)
    ap.add_argument("--r", type=int, default=0); ap.add_argument("--master-seed", type=int, default=20261106); ap.add_argument("--tmax", type=float, default=10.0)
    ap.add_argument("--cpmg4", action="store_true", help="also four equally spaced pi pulses during the driven evolution")
    ap.add_argument("--m-max", type=int, default=48); ap.add_argument("--tol", type=float, default=1e-11)
    ap.add_argument("--out", default="data/exact_pulse"); ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    outdir = Path(a.out) / dir_name(a.L, a.hx, a.J, a.bell, a.bond_W, a.hz); outdir.mkdir(parents=True, exist_ok=True)
    npz = outdir / f"eta{a.eta:g}_r{a.r:04d}.npz"; js = outdir / f"eta{a.eta:g}_r{a.r:04d}.json"
    if npz.exists() and not a.overwrite:
        print(f"skip {outdir.name}/{npz.name} (exists)", flush=True); return
    res, meta = run(a.L, a.hx, a.J, a.bell, a.hz, a.eta, a.bond_W, a.r, a.master_seed, a.tmax, a.cpmg4, a.m_max, a.tol)
    np.savez_compressed(npz, meta=json.dumps(meta), **res); js.write_text(json.dumps(meta, indent=1))
    print(f"done {outdir.name}/{npz.name}: wall {meta['wall_seconds']:.1f}s (forward {meta['seconds_forward']:.1f}, echo {meta['seconds_echo']:.1f}, four pulses {meta['seconds_e4']:.1f}), "
          f"krylov steps {meta['krylov']['steps'] + meta['krylov_echo']['steps'] + meta['krylov_e4']['steps']}, max dim {max(meta['krylov']['max_dim'], meta['krylov_echo']['max_dim'])}, "
          f"halvings {meta['krylov']['halvings'] + meta['krylov_echo']['halvings'] + meta['krylov_e4']['halvings']}", flush=True)


if __name__ == "__main__":
    main()

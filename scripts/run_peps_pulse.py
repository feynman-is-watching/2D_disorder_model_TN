#!/usr/bin/env python
"""Reading the Bell pair alone, with pi pulses on the pair, from a PEPS: one run (report/D_pepspulse_plan.md).

One run = one condition (lattice, Bell pair or control, fields, couplings, disorder realisation) -> one NPZ + JSON in
    <out>/L{L}_hx{hx}_J{J}_{Phi+|none}[_W{W}][_hz{hz}]_D{D}/eta{eta}_r{r:04d}.npz
(the directory names of scripts/run_pulse.py plus the bond dimension).  Model and landscapes as in scripts/run_pulse.py:
H = sum J_ij Z_i Z_j + h_x sum X_i + sum h_i Z_i, h_i = eta u_i + hz, J_ij = J (1 + W u_ij).

Protocols at equal driven time t (tnent.peps_pulse): N no pulse, R reversal (pulse, seven reversal gates, pulse on a copy of the
state at t), E ordinary echo (a copy taken at t/2, pulsed and evolved to t).  Output times: 0.2, 0.4, .. and n pi/2 - the echo grid of
scripts/run_pulse.py - for all three protocols.

Stored per output time (pair basis |00>, |01>, |10>, |11>; first label = site a), for P in N, R, E:
  rho_loop_P, rho_bp_P   pair state from BP with the loop-series correction (generalised loops up to --gloops tensors) / from BP alone
  bp_conv_P, bp_iter_P, bp_mdiff_P
  cum_P                  cumulative truncation indicator along the path of the protocol (sum over Trotter steps of the positive part of
                         the largest gate indicator; for R plus the largest indicator of the reversal gates)
  rho_dense_P, norm_dense_P   with --dense (L <= 4): pair state of the PEPS contracted to a state vector (no contraction error)
and  disc_R (indicators of the reversal gates), bond_spec (simple-update spectra of the forward evolution), max_bond, max_bond_E,
sec_N, sec_R, sec_E (seconds), rho_bp_t0 (pair state at t = 0 from BP), times, h_field, u_field, J_bond, u_bond.

Example:  python scripts/run_peps_pulse.py --L 6 --bell Phi+ --bond-W 2 --hz 4.62 --r 3 --out data/peps_pulse
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning)
warnings.filterwarnings("ignore", message=".*deprecated.*")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_exact import git_hash, versions  # noqa: E402
from tnent import Lattice, landscape, peps, peps_pulse  # noqa: E402
from tnent.disorder import bond_couplings, bond_landscape  # noqa: E402

DT_ECHO = 0.2
PROTOCOLS = "NRE"


def dir_name(L: int, hx: float, J: float, bell: str, W: float, hz: float, D: int) -> str:
    return f"L{L}_hx{hx:g}_J{J:g}_{bell}" + (f"_W{W:g}" if W != 0.0 else "") + (f"_hz{hz:g}" if hz != 0.0 else "") + f"_D{D}"


def time_grid(tmax: float) -> np.ndarray:
    """0.2 grid plus n pi/2, rounded to 1e-10: the echo grid of scripts/run_pulse.py."""
    rev = np.round(np.array([n * np.pi / 2 for n in range(1, int(2 * tmax / np.pi) + 1)]), 10)
    return np.unique(np.concatenate([np.round(np.arange(DT_ECHO, tmax + 1e-9, DT_ECHO), 10), rev]))


def run(L: int, hx: float, J: float, bell: str, hz: float, eta_s: float, W: float, r: int, master_seed: int, tmax: float, D: int, dt: float,
        gloops: int, bp_tol: float, cutoff: float, dense: bool):
    t_start = time.perf_counter()
    lat = Lattice(L)
    a, b = lat.pair()
    u = landscape(lat, master_seed, r)
    h = eta_s * u + hz
    u_bond = bond_landscape(lat, master_seed, r)
    J_bond = bond_couplings(u_bond, J, W)
    Jarg = J_bond if W != 0.0 else J
    te = time_grid(tmax)
    half = te / 2
    stops = np.unique(np.concatenate([te, half]))
    is_out, is_half = np.isin(stops, te), np.isin(stops, half)
    assert is_out.sum() == len(te) and is_half.sum() == len(half)
    T, nb, nrev = len(te), len(lat.bonds()), len(peps_pulse.pair_bonds(lat))
    out = {"times": te, "disc_R": np.zeros((T, nrev)), "bond_spec": np.zeros((T, nb, D)), "max_bond": np.zeros(T, dtype=int), "max_bond_E": np.zeros(T, dtype=int)}
    for P in PROTOCOLS:
        out.update({f"rho_loop_{P}": np.zeros((T, 4, 4), complex), f"rho_bp_{P}": np.zeros((T, 4, 4), complex), f"bp_conv_{P}": np.zeros(T, dtype=bool),
                    f"bp_iter_{P}": np.zeros(T, dtype=int), f"bp_mdiff_{P}": np.zeros(T), f"cum_{P}": np.zeros(T), f"sec_{P}": np.zeros(T)})
        if dense:
            out.update({f"rho_dense_{P}": np.zeros((T, 4, 4), complex), f"norm_dense_{P}": np.zeros(T)})

    def read(ev, P, k):
        rec = peps_pulse.read_pair(ev, gloops, bp_tol)
        out[f"rho_loop_{P}"][k], out[f"rho_bp_{P}"][k] = rec["loop"], rec["bp"]
        out[f"bp_conv_{P}"][k], out[f"bp_iter_{P}"][k], out[f"bp_mdiff_{P}"][k] = rec["converged"], rec["iterations"], rec["mdiff"]
        if dense:
            out[f"rho_dense_{P}"][k], out[f"norm_dense_{P}"][k] = peps_pulse.pair_dense(ev)

    ev = peps.PEPSEvolver(peps.initial_peps(lat, None if bell == "none" else bell), lat, Jarg, hx, h, D, cutoff=cutoff)
    bp0, _ = peps.run_bp(ev.state(), tol=bp_tol)
    out["rho_bp_t0"] = peps.rdm_bp(bp0, lat, [a, b])          # pair state at t = 0 (BP is exact for the initial state): a check of the read-out
    sec_forward, steps_E = 0.0, 0
    for k, t in enumerate(stops):
        t0 = time.perf_counter()
        ev.advance(float(t), dt)
        sec_forward += time.perf_counter() - t0
        if is_half[k]:                                    # the echo of driven time 2 t branches off here
            e = int(np.searchsorted(te, 2 * t))
            assert te[e] == 2 * t
            t0 = time.perf_counter()
            c = peps_pulse.protocol_E(ev, float(te[e]), dt)
            steps_E += c.nsteps - ev.nsteps
            read(c, "E", e)
            out["cum_E"][e], out["max_bond_E"][e] = peps_pulse.cumulative_truncation(c), c.psi.max_bond()
            out["sec_E"][e] = time.perf_counter() - t0
        if is_out[k]:
            o = int(np.searchsorted(te, t))
            assert te[o] == t
            t0 = time.perf_counter()
            read(ev, "N", o)
            out["cum_N"][o], out["bond_spec"][o], out["max_bond"][o] = peps_pulse.cumulative_truncation(ev), ev.bond_spectra(), ev.psi.max_bond()
            out["sec_N"][o] = time.perf_counter() - t0
            t0 = time.perf_counter()
            c, disc = peps_pulse.protocol_R(ev, float(t))
            read(c, "R", o)
            out["disc_R"][o] = disc
            out["cum_R"][o] = out["cum_N"][o] + max(max(disc), 0.0)
            out["sec_R"][o] = time.perf_counter() - t0
            if o % 10 == 0 or o == T - 1:
                print(f"progress output {o + 1}/{T} t={t:.4f} elapsed={time.perf_counter() - t_start:.0f}s max_bond={out['max_bond'][o]} cum_N={out['cum_N'][o]:.1e}", flush=True)
    out.update({"h_field": h, "u_field": u, "J_bond": np.asarray(J_bond, float), "u_bond": u_bond, "pair": np.array([a, b]), "rev_bonds": np.array(peps_pulse.pair_bonds(lat))})
    undefined = {P: int((~np.isfinite(out[f"rho_loop_{P}"]).all(axis=(1, 2))).sum()) for P in PROTOCOLS}
    meta = {"L": L, "N": lat.N, "J": J, "hx": hx, "bell": bell, "hz": hz, "eta": eta_s, "bond_W": W, "r": r, "master_seed": master_seed, "tmax": tmax, "dt_echo": DT_ECHO, "n_times": T,
            "D": D, "dt": dt, "cutoff": cutoff, "gloops": gloops, "bp_tol": bp_tol, "dense": bool(dense), "pair": [int(a), int(b)], "reversal_bonds": nrev, "reversal_max_bond": D,
            "trotter": "second order, H_D | H_X splitting", "steps_forward": ev.nsteps, "steps_echo_branches": steps_E, "gates_forward": ev.stats.gates,
            "max_bond": int(ev.stats.max_bond), "undefined_loop_states": undefined, "bp_unconverged": {P: int((~out[f"bp_conv_{P}"]).sum()) for P in PROTOCOLS},
            "seconds_forward": sec_forward, "seconds_N": float(out["sec_N"].sum()), "seconds_R": float(out["sec_R"].sum()), "seconds_E": float(out["sec_E"].sum()),
            "wall_seconds": time.perf_counter() - t_start, "host": socket.gethostname(), "platform": platform.platform(), "versions": versions(), "git": git_hash(),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return out, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=4); ap.add_argument("--hx", type=float, default=0.5); ap.add_argument("--J", type=float, default=1.0)
    ap.add_argument("--bell", default="Phi+", choices=["Phi+", "none"], help="Phi+ = Bell pair on the two centre sites; none = control, all spins |+>")
    ap.add_argument("--hz", type=float, default=0.0); ap.add_argument("--eta", type=float, default=0.0); ap.add_argument("--bond-W", type=float, default=0.0)
    ap.add_argument("--r", type=int, default=0); ap.add_argument("--master-seed", type=int, default=20261106); ap.add_argument("--tmax", type=float, default=10.0)
    ap.add_argument("--D", type=int, default=8); ap.add_argument("--dt", type=float, default=0.025); ap.add_argument("--gloops", type=int, default=8)
    ap.add_argument("--bp-tol", type=float, default=1e-10); ap.add_argument("--cutoff", type=float, default=1e-10)
    ap.add_argument("--dense", action="store_true", help="also store the pair states of the PEPS contracted to a state vector (L <= 4)")
    ap.add_argument("--out", default="data/peps_pulse"); ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.dense and a.L > 4:
        ap.error("--dense is for L <= 4")
    outdir = Path(a.out) / dir_name(a.L, a.hx, a.J, a.bell, a.bond_W, a.hz, a.D); outdir.mkdir(parents=True, exist_ok=True)
    npz = outdir / f"eta{a.eta:g}_r{a.r:04d}.npz"; js = outdir / f"eta{a.eta:g}_r{a.r:04d}.json"
    if npz.exists() and not a.overwrite:
        print(f"skip {outdir.name}/{npz.name} (exists)", flush=True); return
    res, meta = run(a.L, a.hx, a.J, a.bell, a.hz, a.eta, a.bond_W, a.r, a.master_seed, a.tmax, a.D, a.dt, a.gloops, a.bp_tol, a.cutoff, a.dense)
    np.savez_compressed(npz, meta=json.dumps(meta), **res); js.write_text(json.dumps(meta, indent=1))
    print(f"done {outdir.name}/{npz.name}: wall {meta['wall_seconds']:.1f}s (forward {meta['seconds_forward']:.1f}, N {meta['seconds_N']:.1f}, R {meta['seconds_R']:.1f}, E {meta['seconds_E']:.1f}), "
          f"steps {meta['steps_forward']} + {meta['steps_echo_branches']}, max bond {meta['max_bond']}, undefined loop states {sum(meta['undefined_loop_states'].values())}, "
          f"BP unconverged {sum(meta['bp_unconverged'].values())}", flush=True)


if __name__ == "__main__":
    main()

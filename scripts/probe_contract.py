#!/usr/bin/env python
"""Contraction-error probe: evolve the PEPS exactly as scripts/run_peps.py does and, at a few output times, contract the SAME PEPS
exactly (quimb partial_trace_exact) next to the BP and the loop-corrected contractions. The difference between the loop-corrected
and the exactly contracted reduced density matrix is the contraction error alone -- it needs no exact state vector, so it can be
measured on lattices beyond 5x5 (at bond dimensions where the exact contraction is affordable: D = 4 on 6x6).

  python scripts/probe_contract.py --L 6 --D 4 --eta 4 --r0 0 --tmax 5 --every 0.25 --out data/peps_probe6
  python scripts/probe_contract.py --L 4 --D 4 --eta 4 --r0 0 --tmax 1 --every 0.25 --dense-check --out scratch/probe6/test   # exact contraction against the state vector

Model, landscapes, initial state, Trotter splitting and truncation are those of run_peps.py (same library calls). Output: one NPZ + JSON per run:
times, bp/loop/exact reduced density matrices of the pair (and of --regions), the truncation indicator per output interval (trunc_sum, as in
run_peps.py), BP convergence, wall times. Nothing here is compared with an exact state (except with --dense-check on small lattices)."""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tnent import Lattice, landscape, eta_field, bond_landscape, bond_couplings  # noqa: E402
from tnent import measures, peps  # noqa: E402


def run(L, hx, J, bell, eta_s, r, bond_W, bond_mode, D, dt, times, gloops, regions, master_seed, dense_check, bp_tol=1e-10):
    lat = Lattice(L); a, b = lat.pair(); N = lat.N
    u = landscape(lat, master_seed, r); eta = eta_field(u, eta_s)
    u_bond = bond_landscape(lat, master_seed, r); J_bond = bond_couplings(u_bond, J, bond_W, bond_mode, None)
    Jarg = J_bond if bond_W != 0.0 else J
    reg_all = {"pair": [a, b], **{k: v for k, v in lat.regions().items() if k in regions}}
    T = len(times)
    out = {"times": np.asarray(times, float), "max_bond": np.zeros(T, dtype=int), "trunc_max": np.zeros(T), "trunc_sum": np.zeros(T), "bp_converged": np.zeros(T, dtype=bool),
           "bp_wall": np.zeros(T), "loop_wall": np.zeros(T), "exact_wall": np.zeros(T), "bond_spec": np.zeros((T, len(lat.bonds()), D))}
    for name, sites in reg_all.items():
        for pre in ("bp", "loop", "exact") + (("dense",) if dense_check else ()):
            out[f"{pre}_rho_{name}"] = np.full((T, 2 ** len(sites), 2 ** len(sites)), np.nan, dtype=complex)
    prev = [0]; t_start = time.perf_counter()

    def callback(k, t, ev):
        psi = ev.state(); out["max_bond"][k] = psi.max_bond()
        hist = ev.stats.history[prev[0]:]; prev[0] = len(ev.stats.history)
        out["trunc_max"][k] = max([h[1] for h in hist], default=0.0); out["trunc_sum"][k] = sum(max(h[1], 0.0) for h in hist)      # as in run_peps.py
        out["bond_spec"][k] = ev.bond_spectra()
        t0 = time.perf_counter(); bp, info = peps.run_bp(psi, tol=bp_tol); out["bp_converged"][k] = info.converged; out["bp_wall"][k] = time.perf_counter() - t0
        for name, sites in reg_all.items():
            out[f"bp_rho_{name}"][k] = peps.rdm_bp(bp, lat, sites)
            t0 = time.perf_counter(); out[f"loop_rho_{name}"][k] = peps.rdm_bp(bp, lat, sites, gloops=gloops, method="loop"); out["loop_wall"][k] += time.perf_counter() - t0
            t0 = time.perf_counter(); out[f"exact_rho_{name}"][k] = peps.rdm_exact_contract(psi, lat, sites); out["exact_wall"][k] += time.perf_counter() - t0
        if dense_check:
            v = ev.to_dense(); v = v / np.linalg.norm(v)
            for name, sites in reg_all.items():
                out[f"dense_rho_{name}"][k] = measures.rdm(v, sites, N)
        lp, xp = out["loop_rho_pair"][k], out["exact_rho_pair"][k]
        td = 0.5 * float(np.abs(np.linalg.eigvalsh((lp - xp + (lp - xp).conj().T) / 2)).sum()) if np.all(np.isfinite(lp)) else float("nan")
        print(f"progress k={k}/{T - 1} t={t:.3f} elapsed={time.perf_counter() - t_start:.0f}s max_bond={out['max_bond'][k]} exact_wall={out['exact_wall'][k]:.1f}s loop_wall={out['loop_wall'][k]:.1f}s "
              f"td(loop, exact)={td:.2e}", flush=True)

    ev = peps.evolve_peps(lat, Jarg, hx, eta, bell, times, D, dt, callback)
    out["eta_field"] = eta; out["J_bond"] = J_bond
    meta = {"L": L, "N": N, "J": J, "hx": hx, "bell": bell, "eta": eta_s, "r": r, "master_seed": master_seed, "bond_W": bond_W, "bond_mode": bond_mode, "pair": [a, b], "regions": reg_all,
            "D": D, "dt": dt, "gloops": gloops, "bp_tol": bp_tol, "tmax": float(times[-1]), "n_times": T, "dense_check": dense_check, "wall_seconds": time.perf_counter() - t_start,
            "host": socket.gethostname(), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": ev.nsteps}
    return out, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=6); ap.add_argument("--hx", type=float, default=0.5); ap.add_argument("--J", type=float, default=1.0); ap.add_argument("--bell", default="Phi+")
    ap.add_argument("--eta", type=float, default=0.0); ap.add_argument("--bond-W", type=float, default=0.0); ap.add_argument("--bond-mode", default="signed", choices=["signed", "abs"])
    ap.add_argument("--r0", type=int, default=0); ap.add_argument("--master-seed", type=int, default=20261106)
    ap.add_argument("--D", type=int, default=4); ap.add_argument("--dt", type=float, default=0.025); ap.add_argument("--tmax", type=float, default=5.0); ap.add_argument("--every", type=float, default=0.25)
    ap.add_argument("--gloops", type=int, default=8); ap.add_argument("--regions", nargs="*", default=[]); ap.add_argument("--dense-check", action="store_true")
    ap.add_argument("--out", default="data/peps_probe6"); ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    times = np.round(np.arange(0, a.tmax + 1e-9, a.every), 10)
    tag = "" if a.bond_W == 0 else (f"_W{a.bond_W:g}abs" if a.bond_mode == "abs" else f"_W{a.bond_W:g}")
    outdir = Path(a.out) / f"L{a.L}_hx{a.hx:g}_J{a.J:g}_{a.bell}{tag}_D{a.D}_dt{a.dt:g}_g{a.gloops}"; outdir.mkdir(parents=True, exist_ok=True)
    f = outdir / f"eta{a.eta:g}_r{a.r0:04d}.npz"
    if f.exists() and not a.overwrite:
        print(f"skip {f.name}: exists"); return
    out, meta = run(a.L, a.hx, a.J, a.bell, a.eta, a.r0, a.bond_W, a.bond_mode, a.D, a.dt, times, a.gloops, a.regions, a.master_seed, a.dense_check)
    np.savez_compressed(f, meta=json.dumps(meta), **out); f.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"done {f.name}: wall {meta['wall_seconds']:.1f}s, exact contraction {out['exact_wall'].sum():.1f}s, loop {out['loop_wall'].sum():.1f}s")


if __name__ == "__main__":
    main()

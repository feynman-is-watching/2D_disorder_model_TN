#!/usr/bin/env python
"""Reading the Bell pair alone, with pi pulses on the pair, from a state vector on numpy or on the GPU: one exact run
(report/D_l5pulse_plan.md; the 5x5 benchmark).

One run = one condition (lattice, Bell pair or control, fields, couplings, disorder realisation) -> one NPZ + JSON in
    <out>/L{L}_hx{hx}_J{J}_{Phi+|none}[_W{W}][_hz{hz}]/eta{eta}_r{r:04d}.npz
(the directory names of scripts/run_pulse.py).  Model and landscapes as there: H = sum J_ij Z_i Z_j + h_x sum X_i + sum h_i Z_i,
h_i = eta u_i + hz, J_ij = J (1 + W u_ij).

Protocols at equal driven time t (tnent.pulse_xp): N no pulse, R reversal, E ordinary echo.  Exact values are produced inside a window:
  times_NR   the output grid 0.2, 0.4, .. and n pi/2 up to --tmax             -> rho_N, rho_R
  times_E    0.4, 0.8, .., 4.0 with pi/2 and pi; beyond 4 the integer times   -> rho_E
(pair basis |00>, |01>, |10>, |11>; first label = site a).  Also h_field, u_field, J_bond, u_bond, pair.

Example:  python scripts/run_pulse_xp.py --L 5 --bell Phi+ --bond-W 2 --hz 4.62 --r 3 --tmax 4 --backend cupy --out data/exact_l5pulse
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
from tnent import Lattice, landscape, pulse_xp  # noqa: E402
from tnent.disorder import bond_couplings, bond_landscape  # noqa: E402


def dir_name(L: int, hx: float, J: float, bell: str, W: float, hz: float) -> str:
    return f"L{L}_hx{hx:g}_J{J:g}_{bell}" + (f"_W{W:g}" if W != 0.0 else "") + (f"_hz{hz:g}" if hz != 0.0 else "")


def run(L: int, hx: float, J: float, bell: str, hz: float, eta_s: float, W: float, r: int, master_seed: int, tmax: float, backend: str, m_max: int, tol: float, dt_max: float):
    t_start = time.perf_counter()
    lat = Lattice(L)
    a, b = lat.pair()
    u = landscape(lat, master_seed, r)
    h = eta_s * u + hz
    u_bond = bond_landscape(lat, master_seed, r)
    J_bond = bond_couplings(u_bond, J, W)
    Jarg = J_bond if W != 0.0 else J
    t_out, t_e = pulse_xp.grid(tmax), pulse_xp.echo_times(tmax)
    g = pulse_xp.PairReadout(lat, Jarg, hx, h, backend, m_max, tol, dt_max)
    res, sec = g.run(g.initial(None if bell == "none" else bell), t_out, t_e)
    pool_gib = None
    if backend == "cupy":
        import cupy
        cupy.cuda.Stream.null.synchronize()
        pool_gib = cupy.get_default_memory_pool().total_bytes() / 2 ** 30
    out = {"times_NR": t_out, "times_E": t_e, "rho_N": res["N"], "rho_R": res["R"], "rho_E": res["E"], "h_field": h, "u_field": u, "J_bond": np.asarray(J_bond, float), "u_bond": u_bond, "pair": np.array([a, b])}
    tr = np.concatenate([np.trace(res[k], axis1=1, axis2=2).real for k in "NRE"])
    s = g.stats
    meta = {"L": L, "N": lat.N, "J": J, "hx": hx, "bell": bell, "hz": hz, "eta": eta_s, "bond_W": W, "r": r, "master_seed": master_seed, "tmax": tmax, "n_times_NR": len(t_out), "n_times_E": len(t_e),
            "pair": [int(a), int(b)], "backend": backend, "m_max": m_max, "tol": tol, "dt_max": dt_max,
            "krylov": {"steps": s.steps, "matvecs": s.matvecs, "max_dim": s.max_dim, "min_dim": int(min(s.dims)) if s.dims else 0, "halvings": s.halvings, "max_err": float(s.max_err)},
            "evolution_units": float(t_out.max() + (t_e / 2).sum()), "trace_dev_max": float(np.max(np.abs(tr - 1))), "gpu_pool_gib": pool_gib,
            "seconds_forward": sec["forward"], "seconds_N": sec["N"], "seconds_R": sec["R"], "seconds_E": sec["E"], "wall_seconds": time.perf_counter() - t_start,
            "host": socket.gethostname(), "platform": platform.platform(), "versions": versions(), "git": git_hash(), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return out, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=5); ap.add_argument("--hx", type=float, default=0.5); ap.add_argument("--J", type=float, default=1.0)
    ap.add_argument("--bell", default="Phi+", choices=["Phi+", "none"], help="Phi+ = Bell pair on the two centre sites; none = control, all spins |+>")
    ap.add_argument("--hz", type=float, default=0.0); ap.add_argument("--eta", type=float, default=0.0); ap.add_argument("--bond-W", type=float, default=0.0)
    ap.add_argument("--r", type=int, default=0); ap.add_argument("--master-seed", type=int, default=20261106)
    ap.add_argument("--tmax", type=float, default=4.0, help="window of the exact values (driven time)")
    ap.add_argument("--backend", default="numpy", choices=["numpy", "cupy"])
    ap.add_argument("--m-max", type=int, default=40); ap.add_argument("--tol", type=float, default=1e-10); ap.add_argument("--dt-max", type=float, default=0.1)
    ap.add_argument("--out", default="data/exact_l5pulse"); ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    outdir = Path(a.out) / dir_name(a.L, a.hx, a.J, a.bell, a.bond_W, a.hz); outdir.mkdir(parents=True, exist_ok=True)
    npz = outdir / f"eta{a.eta:g}_r{a.r:04d}.npz"; js = outdir / f"eta{a.eta:g}_r{a.r:04d}.json"
    if npz.exists() and not a.overwrite:
        print(f"skip {outdir.name}/{npz.name} (exists)", flush=True); return
    res, meta = run(a.L, a.hx, a.J, a.bell, a.hz, a.eta, a.bond_W, a.r, a.master_seed, a.tmax, a.backend, a.m_max, a.tol, a.dt_max)
    np.savez_compressed(npz, meta=json.dumps(meta), **res); js.write_text(json.dumps(meta, indent=1))
    k = meta["krylov"]
    print(f"done {outdir.name}/{npz.name}: wall {meta['wall_seconds']:.1f}s (forward {meta['seconds_forward']:.1f}, echo {meta['seconds_E']:.1f}), units {meta['evolution_units']:.2f}, "
          f"krylov steps {k['steps']}, dims {k['min_dim']}-{k['max_dim']}, halvings {k['halvings']}, max err {k['max_err']:.1e}, trace dev {meta['trace_dev_max']:.1e}", flush=True)


if __name__ == "__main__":
    main()

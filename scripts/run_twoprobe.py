#!/usr/bin/env python
"""Two probes outside the lattice: two-time correlators of Z and the second-order two-probe signals (report/D_twoprobe_plan.md).

One run = one condition (state, longitudinal field, disorder realisation) -> one NPZ + JSON in
    <out>/L{L}_hx{hx}_J{J}_{plus|Phi+|inf}[_hz{hz}]/eta{eta}_r{r:04d}.npz

States:  plus = all spins |+> (no Bell pair);  Phi+ = Bell pair on the two centre sites, |+> elsewhere;  inf = infinite temperature
(average over --nvec random states).  Field h_i = eta u_i + hz with the project's common-random-number landscape u (realisation r).

Quench runs (plus, Phi+) store, with site indices s = L row + col:
  times (0.05 grid), mZ[t, s] = <Z_s(t)>, cov_eq[t, a, b] = <dZ_a dZ_b>(t)
  T_ramsey, G_ramsey[T, a, b] = <A_a|A_b> of the pulse-free filter for all sites  (chi = Re G / 2;  W at probe frequency 0 = G / 4)
  cut0[t, a, b] = <Z_a(t) Z_b(0)>  (not connected; subtract mZ[t, a] mZ[0, b])
  with --rich, for the six sites around the pair (sites6): T_echo, G_echo, T_xy8, G_xy8, w_relax, T_relax, G_relax[w, T, a, b]
Infinite-temperature runs store C_stat[v, t, a, b] = <r_v| Z_a(t) Z_b(0) |r_v> for the six sites (0.05 grid) and the seeds.

Example:  python scripts/run_twoprobe.py --state plus --hz 2.31 --rich --out data/exact_twoprobe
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
from tnent import Lattice, exact, landscape, twoprobe  # noqa: E402

DT_OUT = 0.05
T_RAMSEY = np.arange(0.5, 10 + 1e-9, 0.5)
T_ECHO = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
T_XY8 = np.array([1.6, 3.2, 4.8, 6.4, 8.0, 9.6])
W_RELAX = np.array([0.0, 1.0, 2.0, 4.0, 6.0, 8.0])
T_RELAX = np.arange(1.0, 10 + 1e-9, 1.0)
INF_STREAM = 9001  # entry of the SeedSequence of the random states: [master_seed, INF_STREAM, r, v]


def centre_sites(lat: Lattice) -> list[int]:
    """The pair and the sites around it that the earlier runs stored as regions: (0,1), (0,2), (1,0), (1,1), (1,2), (1,3) for L = 4."""
    reg = lat.regions()
    return sorted(set(reg["plaq"]) | set(reg["line4"]))


def dir_name(L, hx, J, state, hz) -> str:
    return f"L{L}_hx{hx:g}_J{J:g}_{state}" + (f"_hz{hz:g}" if hz != 0.0 else "")


def run(L, hx, J, state, hz, eta_s, r, master_seed, tmax, dtf, rich, nvec, m_max, tol):
    lat = Lattice(L); N = lat.N; u = landscape(lat, master_seed, r); h = eta_s * u + hz
    ev = twoprobe.Evolver(lat, J, hx, h, m_max, tol); stride = int(round(DT_OUT / dtf)); assert abs(stride * dtf - DT_OUT) < 1e-12
    out = {"h_field": h, "u_field": u, "times": np.arange(int(round(tmax / DT_OUT)) + 1) * DT_OUT}; t0 = time.perf_counter(); sites6 = centre_sites(lat) if L >= 4 else list(range(min(N, 6)))
    out["sites6"] = np.array(sites6); extra = {}
    if state == "inf":
        seeds = [[int(master_seed), INF_STREAM, int(r), v] for v in range(nvec)]
        out["C_stat"] = np.array([ev.stationary(twoprobe.random_state(2 ** N, np.random.SeedSequence(s)), sites6, tmax, DT_OUT) for s in seeds]); out["seeds"] = np.array(seeds)
    else:
        psi0 = np.asarray(exact.initial_state(lat, None if state == "plus" else state))
        P, m = ev.trajectory(psi0, tmax, dtf); extra["norm_dev_max"] = float(np.abs(np.linalg.norm(P, axis=1) - 1).max()); extra["energy_t0"] = exact.energy(psi0, ev.diag, hx, N)
        out["mZ"] = m[::stride]; out["cov_eq"] = ev.equal_time_cov(P, m, stride)
        tr = T_RAMSEY[T_RAMSEY <= tmax + 1e-9]; _, got = ev.filtered(P, m, range(N), dtf, float(tr[-1]), collect=tr)
        out["T_ramsey"] = tr; out["G_ramsey"] = np.array([got[float(T)] for T in tr])
        out["cut0"] = ev.response_cut(P, range(N), dtf, stride)
        if rich:
            te = T_ECHO[T_ECHO <= tmax + 1e-9]; tx = T_XY8[T_XY8 <= tmax + 1e-9]; trel = T_RELAX[T_RELAX <= tmax + 1e-9]
            out["T_echo"] = te; out["G_echo"] = np.array([twoprobe.gram(ev.filtered(P, m, sites6, dtf, float(T), twoprobe.switch_times(float(T), 1))) for T in te])
            out["T_xy8"] = tx; out["G_xy8"] = np.array([twoprobe.gram(ev.filtered(P, m, sites6, dtf, float(T), twoprobe.switch_times(float(T), 8))) for T in tx])
            G = []
            for w in W_RELAX:
                _, got = ev.filtered(P, m, sites6, dtf, float(trel[-1]), w=float(w), collect=trel); G.append([got[float(T)] for T in trel])
            out["w_relax"] = W_RELAX; out["T_relax"] = trel; out["G_relax"] = np.array(G)
    st = ev.stats
    meta = {"L": L, "N": N, "J": J, "hx": hx, "state": state, "hz": hz, "eta": eta_s, "r": r, "master_seed": master_seed, "tmax": tmax, "dtf": dtf, "dt_out": DT_OUT, "rich": bool(rich),
            "nvec": nvec if state == "inf" else 0, "inf_stream": INF_STREAM, "sites6": sites6, "pair": list(lat.pair()), "m_max": m_max, "tol": tol,
            "krylov": {"steps": st.steps, "matvecs": st.matvecs, "max_dim": st.max_dim, "halvings": st.halvings, "max_err": st.max_err},
            "wall_seconds": time.perf_counter() - t0, "host": socket.gethostname(), "platform": platform.platform(), "versions": versions(), "git": git_hash(),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
    return out, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=4); ap.add_argument("--hx", type=float, default=0.5); ap.add_argument("--J", type=float, default=1.0)
    ap.add_argument("--state", default="plus", choices=["plus", "Phi+", "inf"]); ap.add_argument("--hz", type=float, default=0.0); ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--r", type=int, default=0); ap.add_argument("--master-seed", type=int, default=20261106); ap.add_argument("--tmax", type=float, default=10.0)
    ap.add_argument("--dtf", type=float, default=0.025, help="fine time step of the integration (the output grid is 0.05)")
    ap.add_argument("--rich", action="store_true", help="also echo, eight pulses and relaxometry for the six sites around the pair")
    ap.add_argument("--nvec", type=int, default=16, help="random states of an infinite-temperature run")
    ap.add_argument("--m-max", type=int, default=40); ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--out", default="data/exact_twoprobe"); ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    outdir = Path(a.out) / dir_name(a.L, a.hx, a.J, a.state, a.hz); outdir.mkdir(parents=True, exist_ok=True)
    npz = outdir / f"eta{a.eta:g}_r{a.r:04d}.npz"; js = outdir / f"eta{a.eta:g}_r{a.r:04d}.json"
    if npz.exists() and not a.overwrite:
        print(f"skip {outdir.name}/{npz.name} (exists)", flush=True); return
    res, meta = run(a.L, a.hx, a.J, a.state, a.hz, a.eta, a.r, a.master_seed, a.tmax, a.dtf, a.rich, a.nvec, a.m_max, a.tol)
    np.savez_compressed(npz, meta=json.dumps(meta), **res); js.write_text(json.dumps(meta, indent=1))
    print(f"done {outdir.name}/{npz.name}: wall {meta['wall_seconds']:.1f}s, krylov steps {meta['krylov']['steps']}, max dim {meta['krylov']['max_dim']}, halvings {meta['krylov']['halvings']}", flush=True)


if __name__ == "__main__":
    main()

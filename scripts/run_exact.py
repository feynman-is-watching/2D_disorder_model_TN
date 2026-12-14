#!/usr/bin/env python
"""Exact statevector dynamics sweep for the local Bell pair in the 2D disordered TFIM.

Writes one NPZ (+ JSON sidecar) per (L, h_x, Bell, eta, realisation) and appends a row to
<out>/summary.csv. Every file records the seed, the full eta_i field, all parameters,
package versions and timings.

Examples
  python scripts/run_exact.py --L 4 --hx 0.5 --eta 0 0.5 1 2 4 8 16 --nreal 100 --out data/exact
  python scripts/run_exact.py --L 5 --hx 0.5 --eta 0 1 4 16 --nreal 20 --backend cupy --out data/exact
  python scripts/run_exact.py --L 4 --hx 0.5 --eta 4 --nreal 100 --bell none --out data/exact   # control
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tnent import Lattice, landscape, eta_field, bond_landscape, bond_couplings, sign_field
from tnent import exact, measures
from tnent import localize


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def append_summary(summary: Path, row: dict) -> None:
    """Append one row to a summary CSV under an exclusive lock (parallel drivers finish runs at the same moment).
    The header of an existing file decides the columns, so files written before a column was added keep their schema."""
    import fcntl

    with summary.open("a+", newline="") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        header = fh.readline().strip()
        fields = header.split(",") if header else list(row)
        fh.seek(0, 2)
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="")
        if not header:
            w.writeheader()
        w.writerow(row)


def disorder_dir_tag(bond_W: float, bond_mode: str = "signed", bond_mag: float | None = None) -> str:
    """Directory-name suffix that marks bond-disorder runs (empty for W = 0, so earlier paths are unchanged).
    Transformed couplings (report/D_sign_plan.md) add "abs" or "sgn<mag>": _W2abs, _W2sgn1.48."""
    if bond_W == 0.0:
        if bond_mode != "signed":
            raise ValueError("--bond-mode other than 'signed' needs --bond-W != 0")
        return ""
    if bond_mode == "signed":
        return f"_W{bond_W:g}"
    if bond_mode == "abs":
        return f"_W{bond_W:g}abs"
    if bond_mode == "sign":
        if bond_mag is None:
            raise ValueError("--bond-mode sign needs --bond-mag")
        return f"_W{bond_W:g}sgn{bond_mag:g}"
    raise ValueError(f"unknown bond mode {bond_mode!r}")


def field_dir_tag(hz: float) -> str:
    """Directory-name suffix of runs with a uniform longitudinal field h_z on every site (report/D_hz_plan.md): _hz0.5, _hz2.31.
    Empty for h_z = 0, so earlier paths are unchanged."""
    return "" if hz == 0.0 else f"_hz{hz:g}"


def sign_dir_tag(hs: float, hs_p: float = 0.5, hs_pattern: str = "landscape") -> str:
    """Directory-name suffix of runs with a longitudinal field of constant size and site-dependent sign (report/D_binary_plan.md):
    _hs2.31p0.5 (sites flipped with probability p, from the landscape), _hs2.31staggered, _hs2.31only_b, _hs2.31pair.
    Empty for hs = 0, so earlier paths are unchanged."""
    if hs == 0.0:
        return ""
    return f"_hs{hs:g}p{hs_p:g}" if hs_pattern == "landscape" else f"_hs{hs:g}{hs_pattern}"


ETA_MODES = ("signed", "abs")


def eta_dir_tag(eta_mode: str = "signed") -> str:
    """Directory-name suffix of runs whose on-site field keeps the sizes of the landscape and drops its signs, h_i = eta |u_i|
    (report/D_absfield_plan.md): _etaabs. Empty for the default 'signed' (h_i = eta u_i), so earlier paths are unchanged."""
    if eta_mode not in ETA_MODES:
        raise ValueError(f"unknown eta mode {eta_mode!r}")
    return "" if eta_mode == "signed" else "_etaabs"


def onsite_field(u: np.ndarray, eta_s: float, eta_mode: str = "signed") -> np.ndarray:
    """On-site field of the landscape u: eta u_i ('signed', the default: the same call as before) or eta |u_i| ('abs': one sign, random size)."""
    if eta_mode not in ETA_MODES:
        raise ValueError(f"unknown eta mode {eta_mode!r}")
    return eta_field(np.abs(u) if eta_mode == "abs" else u, eta_s)


def versions() -> dict:
    out = {"python": sys.version.split()[0], "numpy": np.__version__}
    for name in ("scipy", "quimb", "cvxpy", "cupy"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


def run_one(L: int, hx: float, bell: str | None, eta_s: float, r: int, master_seed: int, times: np.ndarray,
            gmn_every: int, regions: list[str], backend: str, m_max: int, tol: float, J: float = 1.0,
            schmidt_k: int = 32, do_gmn: bool = False, gmn_solver: str = "auto", reorth: bool = False,
            schmidt_every: int = 1, bond_W: float = 0.0, bond_mode: str = "signed", bond_mag: float | None = None, hz: float = 0.0,
            hs: float = 0.0, hs_p: float = 0.5, hs_pattern: str = "landscape", eta_mode: str = "signed", nb_blocks: bool = False) -> dict:
    xp = exact.get_xp(backend)
    lat = Lattice(L)
    N = lat.N
    a, b = lat.pair()
    u = landscape(lat, master_seed, r)
    eta = onsite_field(u, eta_s, eta_mode)  # eta u_i; with eta_mode 'abs' eta |u_i| (report/D_absfield_plan.md)
    if hz != 0.0:  # uniform longitudinal field on top of the random one: h_i = eta u_i + hz (report/D_hz_plan.md); untouched for hz = 0
        eta = eta + hz
    if hs != 0.0:  # field of constant size hs with site-dependent sign, h_i = eta u_i + hz + hs s_i (report/D_binary_plan.md); untouched for hs = 0
        eta = eta + sign_field(u, hs, hs_p, hs_pattern, lat)
    # bond disorder J_ij = J (1 + W u_ij); for W = 0 the scalar J is passed on, so earlier runs are reproduced bit for bit
    u_bond = bond_landscape(lat, master_seed, r)
    J_bond = bond_couplings(u_bond, J, bond_W, bond_mode, bond_mag)
    Jarg = J_bond if bond_W != 0.0 else J
    reg = {k: v for k, v in lat.regions().items() if k in regions}
    left, right = lat.half_cut()
    psi0 = exact.initial_state(lat, bell, xp)
    T = len(times)
    out = {
        "times": times,
        "C_ab": np.zeros(T), "neg_ab": np.zeros(T), "fef_ab": np.zeros(T), "purity_ab": np.zeros(T),
        "tau_a": np.zeros(T), "tau_b": np.zeros(T), "sumC2_a": np.zeros(T), "sumC2_b": np.zeros(T),
        "residual_a": np.zeros(T), "residual_b": np.zeros(T),
        "C_a": np.full((T, N), np.nan), "C_b": np.full((T, N), np.nan),
        "Z": np.zeros((T, N)), "X": np.zeros((T, N)),
        "S_half": np.zeros(T), "schmidt": np.zeros((T, schmidt_k)),
        "norm": np.zeros(T), "step_time": np.zeros(T),
    }
    for name, sites in reg.items():
        nq = len(sites)
        out[f"qfi_max_{name}"] = np.zeros(T)
        out[f"qfi_dir_{name}"] = np.zeros((T, 3))
        out[f"qfi_xyz_{name}"] = np.zeros((T, 3))
        out[f"depth_{name}"] = np.zeros(T, dtype=int)
        out[f"purity_{name}"] = np.zeros(T)
        out[f"gmn_{name}"] = np.full(T, np.nan)
        out[f"rho_{name}"] = np.zeros((T, 2**nq, 2**nq), dtype=complex)
    if nb_blocks:  # pair blocks for every outcome of Z measurements on the outer neighbours of the pair (report/D_meas_plan.md); nothing is added without the option
        nb_sites, nb_owner = localize.outer_neighbours(lat)
        nb_J = localize.neighbour_couplings(lat, Jarg, nb_sites, nb_owner)
        nz = 2 ** len(nb_sites)
        nb_special = {k: m for m, k in enumerate(localize.special_indices(times))}
        nb_full = np.zeros((len(nb_special), nz, 4, 4), dtype=complex)
        for key in ("nb_f_phi", "nb_f_loc", "nb_L_opt", "nb_L_C"):
            out[key] = np.zeros(T)
        out["nb_p00"], out["nb_p11"], out["nb_c"] = np.zeros((T, nz)), np.zeros((T, nz)), np.zeros((T, nz), dtype=complex)
    gmn_fail = []
    t_last = [time.perf_counter()]

    def callback(k, t, psi):
        out["norm"][k] = float(exact.to_numpy(xp.linalg.norm(psi)))
        rho_ab = measures.rdm(psi, [a, b], N, xp)
        pm = measures.pair_metrics(rho_ab)
        out["C_ab"][k], out["neg_ab"][k], out["fef_ab"][k], out["purity_ab"][k] = pm["C"], pm["neg"], pm["fef"], pm["purity"]
        for site, tag in ((a, "a"), (b, "b")):
            led = measures.ckw_ledger(psi, site, N, xp)
            out[f"tau_{tag}"][k] = led["tau"]
            out[f"sumC2_{tag}"][k] = led["sumC2"]
            out[f"residual_{tag}"][k] = led["residual"]
            out[f"C_{tag}"][k] = led["C"]
        for s in range(N):
            r1 = measures.rdm(psi, [s], N, xp)
            out["Z"][k, s] = np.trace(r1 @ measures.SZ).real
            out["X"][k, s] = np.trace(r1 @ measures.SX).real
        for name, sites in reg.items():
            nq = len(sites)
            rho = measures.rdm(psi, sites, N, xp)
            out[f"rho_{name}"][k] = rho
            Fmax, n, G = measures.qfi_max(rho, nq)
            out[f"qfi_max_{name}"][k] = Fmax
            out[f"qfi_dir_{name}"][k] = n
            out[f"qfi_xyz_{name}"][k] = np.diag(G)
            out[f"depth_{name}"][k] = measures.depth_lower_bound(Fmax, nq)
            out[f"purity_{name}"][k] = measures.purity(rho)
            if do_gmn and k % gmn_every == 0:
                try:
                    out[f"gmn_{name}"][k] = measures.gmn(rho, nq, solver=gmn_solver)
                except Exception as exc:  # noqa: BLE001
                    gmn_fail.append((name, k, str(exc)))
        if nb_blocks:
            G = localize.pair_blocks(psi, lat, nb_sites)
            q = localize.quantities(G, float(t), nb_J)
            out["nb_f_phi"][k], out["nb_f_loc"][k], out["nb_L_opt"][k], out["nb_L_C"][k] = q["f_phi"], q["f_loc"], q["L_opt"], q["L_C"]
            out["nb_p00"][k], out["nb_p11"][k], out["nb_c"][k] = G[:, 0, 0].real, G[:, 3, 3].real, G[:, 0, 3]
            if k in nb_special:
                nb_full[nb_special[k]] = G
        if k % schmidt_every == 0:
            p = measures.schmidt_spectrum(psi, left, right, xp)
            out["S_half"][k] = measures.entropy(p)
            out["schmidt"][k, :min(schmidt_k, len(p))] = p[:schmidt_k]
        else:
            out["S_half"][k] = np.nan
            out["schmidt"][k] = np.nan
        now = time.perf_counter()
        out["step_time"][k] = now - t_last[0]
        t_last[0] = now

    t0 = time.perf_counter()
    diag = exact.diagonal(lat, Jarg, eta, xp)
    e0 = exact.energy(psi0, diag, hx, N, xp)
    del diag
    stats = exact.evolve(psi0, lat, Jarg, hx, eta, times, callback, xp=xp, m_max=m_max, tol=tol, reorth=reorth)
    wall = time.perf_counter() - t0
    meta = {
        "L": L, "N": N, "J": J, "hx": hx, "bell": bell or "none", "eta": eta_s, "r": r, "master_seed": master_seed, "bond_W": bond_W,
        "bond_mode": bond_mode, "bond_mag": bond_mag, "hz": hz, "hs": hs, "hs_p": hs_p, "hs_pattern": hs_pattern, "eta_mode": eta_mode, "nb_blocks": bool(nb_blocks),
        "pair": [a, b], "regions": reg, "half_cut_left": left, "tmax": float(times[-1]), "dt_out": float(times[1] - times[0]) if T > 1 else 0.0,
        "gmn_every": gmn_every, "gmn_inline": do_gmn, "n_times": len(times), "gmn_solver": gmn_solver, "schmidt_every": schmidt_every, "backend": backend, "m_max": m_max, "tol": tol, "reorth": reorth, "energy_t0": e0,
        "krylov": {"steps": stats.steps, "matvecs": stats.matvecs, "max_dim": stats.max_dim, "halvings": stats.halvings, "max_err": stats.max_err},
        "gmn_failures": gmn_fail, "wall_seconds": wall, "host": socket.gethostname(), "platform": platform.platform(),
        "versions": versions(), "git": git_hash(), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out["eta_field"] = eta
    out["u_field"] = u
    out["J_bond"] = J_bond  # one coupling per bond, in the order of Lattice.bonds()
    out["u_bond"] = u_bond
    out["krylov_dims"] = np.array(stats.dims)
    if nb_blocks:
        out["nb_sites"], out["nb_owner"], out["nb_J"] = np.array(nb_sites), np.array(nb_owner), nb_J
        out["nb_full"], out["nb_full_times"] = nb_full, times[sorted(nb_special)]
    return out, meta


def nearest(times, t):
    return int(np.argmin(np.abs(times - t)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--hx", type=float, default=0.5)
    ap.add_argument("--J", type=float, default=1.0)
    ap.add_argument("--bell", default="Phi+", help="Phi+|Phi-|Psi+|Psi-|none (none = Bell-less control)")
    ap.add_argument("--eta", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    ap.add_argument("--bond-W", type=float, default=0.0,
                    help="bond disorder: J_ij = J (1 + W u_ij), u_ij ~ U[-1, 1] per bond (common random numbers); output directory gets the suffix _W<W>")
    ap.add_argument("--bond-mode", default="signed", choices=["signed", "abs", "sign"],
                    help="signed (default): couplings as drawn; abs: |J_ij| (sizes kept, signs removed); sign: bond-mag * sign(J_ij) (signs kept, one size). Suffix abs / sgn<mag>")
    ap.add_argument("--bond-mag", type=float, default=None, help="size of every coupling for --bond-mode sign")
    ap.add_argument("--hz", type=float, default=0.0, help="uniform longitudinal field added to every site: h_i = eta u_i + hz (0 = none; directory suffix _hz<value>)")
    ap.add_argument("--hs", type=float, default=0.0, help="longitudinal field of constant size and site-dependent sign: h_i = eta u_i + hz + hs s_i (0 = none; directory suffix _hs<value>p<p> or _hs<value><pattern>)")
    ap.add_argument("--hs-p", type=float, default=0.5, help="probability that a site is flipped for --hs-pattern landscape (s_i = -1 where u_i < 2p - 1)")
    ap.add_argument("--hs-pattern", default="landscape", choices=["landscape", "only_b", "pair", "staggered"], help="sign pattern of --hs")
    ap.add_argument("--eta-mode", default="signed", choices=list(ETA_MODES), help="signed (default): on-site field eta u_i; abs: eta |u_i| (sizes of the landscape, one sign; directory suffix _etaabs)")
    ap.add_argument("--nb-blocks", action="store_true",
                    help="also store the pair blocks for every outcome of Z measurements on the outer neighbours of the pair and f_phi, f_loc, L_opt, L_C "
                         "(report/D_meas_plan.md; numpy backend; without the option the run and its arrays are as before)")
    ap.add_argument("--nreal", type=int, default=1)
    ap.add_argument("--r0", type=int, default=0)
    ap.add_argument("--master-seed", type=int, default=20261106)
    ap.add_argument("--tmax", type=float, default=10.0)
    ap.add_argument("--dt-out", type=float, default=0.05)
    ap.add_argument("--gmn-every", type=int, default=5, help="evaluate GMN every k-th output time")
    ap.add_argument("--gmn-inline", action="store_true", help="compute GMN inside the run (default: save region RDMs, run scripts/compute_gmn.py later)")
    ap.add_argument("--schmidt-every", type=int, default=1, help="evaluate the half-cut Schmidt spectrum every k-th output time")
    ap.add_argument("--gmn-solver", default="auto", help="auto (CLARABEL<=3 qubits, SCS for 4) | SCS | CLARABEL")
    ap.add_argument("--regions", nargs="+", default=["tri", "plaq", "line4"])
    ap.add_argument("--backend", default="numpy", choices=["numpy", "cupy"])
    ap.add_argument("--m-max", type=int, default=48)
    ap.add_argument("--tol", type=float, default=1e-11)
    ap.add_argument("--reorth", action="store_true", help="Lanczos with full reorthogonalisation (default: plain Lanczos; identical to 1e-14 in tests)")
    ap.add_argument("--out", default="data/exact")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--revival-times", action="store_true",
                    help="add the exact revival times n*pi/2 (n = 1..floor(2 tmax/pi)) to the output grid")
    args = ap.parse_args(argv)

    bell = None if args.bell.lower() == "none" else args.bell
    if args.nb_blocks and args.backend != "numpy":
        raise SystemExit("--nb-blocks is implemented for the numpy backend only")
    times = np.round(np.arange(0.0, args.tmax + 1e-9, args.dt_out), 10)
    if args.revival_times:
        rev = np.array([n * np.pi / 2 for n in range(1, int(2 * args.tmax / np.pi) + 1)])
        times = np.unique(np.concatenate([times, np.round(rev, 10)]))
    outdir = Path(args.out) / f"L{args.L}_hx{args.hx:g}_J{args.J:g}_{args.bell}{disorder_dir_tag(args.bond_W, args.bond_mode, args.bond_mag)}{field_dir_tag(args.hz)}{sign_dir_tag(args.hs, args.hs_p, args.hs_pattern)}{eta_dir_tag(args.eta_mode)}"
    outdir.mkdir(parents=True, exist_ok=True)
    summary = Path(args.out) / "summary.csv"
    for eta_s in args.eta:
        for r in range(args.r0, args.r0 + args.nreal):
            # NB: build the names by concatenation; Path.with_suffix would treat ".5_r0000" in "eta0.5_r0000" as a suffix
            stem = outdir / f"eta{eta_s:g}_r{r:04d}"
            npz_path = outdir / f"eta{eta_s:g}_r{r:04d}.npz"
            json_path = outdir / f"eta{eta_s:g}_r{r:04d}.json"
            if npz_path.exists() and not args.overwrite:
                print(f"skip {stem.name} (exists)", flush=True)
                continue
            res, meta = run_one(args.L, args.hx, bell, eta_s, r, args.master_seed, times, args.gmn_every,
                                args.regions, args.backend, args.m_max, args.tol, args.J, do_gmn=args.gmn_inline,
                                gmn_solver=args.gmn_solver, reorth=args.reorth, schmidt_every=args.schmidt_every, bond_W=args.bond_W,
                                bond_mode=args.bond_mode, bond_mag=args.bond_mag, hz=args.hz, hs=args.hs, hs_p=args.hs_p, hs_pattern=args.hs_pattern, eta_mode=args.eta_mode,
                                nb_blocks=args.nb_blocks)
            np.savez_compressed(npz_path, meta=json.dumps(meta), **res)
            json_path.write_text(json.dumps(meta, indent=1))
            k2 = nearest(times, np.pi / 2)
            k4 = nearest(times, np.pi / 4)
            row = {
                "L": args.L, "hx": args.hx, "J": args.J, "bell": args.bell, "eta": eta_s, "r": r, "master_seed": args.master_seed,
                "C_ab_pi4": res["C_ab"][k4], "C_ab_pi2": res["C_ab"][k2], "fef_ab_pi2": res["fef_ab"][k2],
                "C_ab_min": res["C_ab"].min(), "C_ab_tmax": res["C_ab"][-1], "residual_a_pi4": res["residual_a"][k4],
                "S_half_max": float(np.nanmax(res["S_half"])), "S_half_tmax": res["S_half"][-1],
                "norm_dev_max": float(np.max(np.abs(res["norm"] - 1))), "krylov_max_dim": meta["krylov"]["max_dim"],
                "krylov_halvings": meta["krylov"]["halvings"], "wall_seconds": meta["wall_seconds"], "host": meta["host"], "file": npz_path.name,
                "bond_W": args.bond_W,  # dropped when appending to a summary written before 2026-11-10
                "hz": args.hz,  # dropped when appending to a summary written before 2026-11-15
                "hs": args.hs, "hs_p": args.hs_p, "hs_pattern": args.hs_pattern,  # dropped when appending to a summary written before 2026-11-24
                "eta_mode": args.eta_mode,  # last column; dropped when appending to a summary written before the option existed
            }
            append_summary(summary, row)
            print(f"done {stem.name}: wall {meta['wall_seconds']:.1f}s, krylov max dim {meta['krylov']['max_dim']}, "
                  f"halvings {meta['krylov']['halvings']}, C_ab(pi/2)={res['C_ab'][k2]:.4f}", flush=True)


if __name__ == "__main__":
    main()

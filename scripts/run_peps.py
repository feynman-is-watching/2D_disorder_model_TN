#!/usr/bin/env python
"""PEPS (simple update) + belief-propagation dynamics for the local Bell pair (step D).

Same model, initial state, disorder landscape and output grid as scripts/run_exact.py, so every
file can be compared realisation by realisation with the exact data. Per output time the file holds
  * dense-state observables (``--dense``, L <= 5): the exact.py/measures.py quantities computed from
    the PEPS contracted to a statevector (C_ab, fef_ab, CKW ledgers, Z, X, S_half, region RDMs
    ``rho_<region>``). Their difference to the exact data is the time-evolution error
    (Trotter + truncation), free of any contraction error.
  * BP observables: region RDMs from the BP fixed point (``bp_rho_<region>``) and from the loop
    series expansion with generalised loops up to ``--gloops`` tensors (``loop_rho_<region>``),
    pair metrics from both. Their difference to the dense-state RDMs is the contraction error.
  * loop-series weights |Z_l| by loop size every ``--loop-every`` output times, and the fitted decay
    rate c of |Z_l| ~ exp(-c |l|) (hypothesis 3), plus BP convergence and truncation indicators.

Examples
  python scripts/run_peps.py --L 4 --eta 4 --nreal 1 --D 4 --dt 0.025 --dense --out data/peps
  python scripts/run_peps.py --L 5 --eta 16 --D 8 --dt 0.0125 --dense --times-from data/exact/L5_hx0.5_J1_Phi+/eta16_r0000.npz
"""
from __future__ import annotations

import argparse
import csv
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

from tnent import Lattice, landscape, eta_field, bond_landscape, bond_couplings, sign_field
from tnent import measures, peps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_exact import git_hash, versions, append_summary, disorder_dir_tag, field_dir_tag, sign_dir_tag, eta_dir_tag, onsite_field, ETA_MODES  # noqa: E402


def fit_decay(sizes: np.ndarray, w: np.ndarray) -> float:
    """Slope c of log(max |Z_l| at size) = const - c * size over sizes with w > 0."""
    m = w > 0
    if m.sum() < 2:
        return np.nan
    c = -np.polyfit(sizes[m], np.log(w[m]), 1)[0]
    return float(c)


def run_one(L, hx, bell, eta_s, r, master_seed, times, D, dt, cutoff, regions, dense, gloops, loop_max,
            loop_every, bp_tol, J=1.0, schmidt_k=32, bond_order="alternate", dense_every=1, bond_W=0.0, dense_pad=False,
            bond_mode="signed", bond_mag=None, hz=0.0, hs=0.0, hs_p=0.5, hs_pattern="landscape", eta_mode="signed"):
    lat = Lattice(L)
    N = lat.N
    a, b = lat.pair()
    u = landscape(lat, master_seed, r)
    eta = onsite_field(u, eta_s, eta_mode)  # eta u_i; with eta_mode 'abs' eta |u_i| (report/D_absfield_plan.md)
    if hz != 0.0:  # uniform longitudinal field on top of the random one: h_i = eta u_i + hz (report/D_hz_plan.md); untouched for hz = 0
        eta = eta + hz
    if hs != 0.0:  # field of constant size hs with site-dependent sign (report/D_binary_plan.md); untouched for hs = 0
        eta = eta + sign_field(u, hs, hs_p, hs_pattern, lat)
    # bond disorder J_ij = J (1 + W u_ij); for W = 0 the scalar J is passed on (same gates as earlier runs)
    u_bond = bond_landscape(lat, master_seed, r)
    J_bond = bond_couplings(u_bond, J, bond_W, bond_mode, bond_mag)
    Jarg = J_bond if bond_W != 0.0 else J
    nb = len(lat.bonds())
    reg = {k: v for k, v in lat.regions().items() if k in regions}
    reg_all = {"pair": [a, b], **reg}
    left, right = lat.half_cut()
    T = len(times)
    sizes = np.arange(4, loop_max + 1)
    out = {
        "times": times, "norm": np.zeros(T), "step_time": np.zeros(T), "max_bond": np.zeros(T, dtype=int),
        "trunc_max": np.zeros(T), "trunc_sum": np.zeros(T), "trunc_gatesum": np.zeros(T),
        "bp_iterations": np.zeros(T, dtype=int), "bp_converged": np.zeros(T, dtype=bool), "bp_mdiff": np.zeros(T), "bp_wall": np.zeros(T),
        "loop_sizes": sizes, "loop_wmax": np.full((T, len(sizes)), np.nan), "loop_wmean": np.full((T, len(sizes)), np.nan),
        "loop_count": np.zeros((T, len(sizes)), dtype=int), "loop_c": np.full(T, np.nan), "loop_wall": np.zeros(T),
        "loop_failures": np.zeros(T, dtype=bool),
        # normalised squared simple-update singular values per bond (order of Lattice.bonds(), descending, zero-padded to D)
        "bond_spec": np.zeros((T, nb, D)), "bonds": np.array(lat.bonds(), dtype=int),
    }
    for name, sites in reg_all.items():
        nq = len(sites)
        for pre in ("bp", "loop"):
            out[f"{pre}_rho_{name}"] = np.zeros((T, 2**nq, 2**nq), dtype=complex)
    for pre in ("bp", "loop"):
        for q in ("C_ab", "neg_ab", "fef_ab", "purity_ab"):
            out[f"{pre}_{q}"] = np.zeros(T)
    if dense:
        out.update({
            "C_ab": np.zeros(T), "neg_ab": np.zeros(T), "fef_ab": np.zeros(T), "purity_ab": np.zeros(T),
            "tau_a": np.zeros(T), "tau_b": np.zeros(T), "sumC2_a": np.zeros(T), "sumC2_b": np.zeros(T),
            "residual_a": np.zeros(T), "residual_b": np.zeros(T),
            "C_a": np.full((T, N), np.nan), "C_b": np.full((T, N), np.nan),
            "Z": np.zeros((T, N)), "X": np.zeros((T, N)),
            "S_half": np.full(T, np.nan), "schmidt": np.full((T, schmidt_k), np.nan), "dense_wall": np.zeros(T),
            "dense_computed": np.zeros(T, dtype=bool),
        })
        for key in ("C_ab", "neg_ab", "fef_ab", "purity_ab", "tau_a", "tau_b", "sumC2_a", "sumC2_b", "residual_a", "residual_b", "norm"):
            out[key][:] = np.nan
        out["Z"][:] = np.nan
        out["X"][:] = np.nan
        for name, sites in reg_all.items():
            nq = len(sites)
            out[f"rho_{name}"] = np.full((T, 2**nq, 2**nq), np.nan, dtype=complex)
    t_last = [time.perf_counter()]
    t_start = t_last[0]
    prev_gates = [0]

    def callback(k, t, ev: peps.PEPSEvolver):
        psi = ev.state()
        out["max_bond"][k] = psi.max_bond()
        hist = [h for h in ev.stats.history[prev_gates[0]:]]
        prev_gates[0] = len(ev.stats.history)
        # trunc_max: largest per-gate indicator in the interval; trunc_sum: sum over Trotter steps of the per-step MAXIMUM
        # positive indicator (the quantity accumulated into the section-5 rule, see report/D_report.md); trunc_gatesum: sum over all gates.
        out["trunc_max"][k] = max([h[1] for h in hist], default=0.0)
        out["trunc_sum"][k] = sum(max(h[1], 0.0) for h in hist)
        out["trunc_gatesum"][k] = sum(h[2] for h in hist)
        out["bond_spec"][k] = ev.bond_spectra()
        # --- BP and loop-corrected RDMs
        bp, info = peps.run_bp(psi, tol=bp_tol)
        out["bp_iterations"][k], out["bp_converged"][k], out["bp_mdiff"][k], out["bp_wall"][k] = info.iterations, info.converged, info.max_mdiff, info.wall
        for name, sites in reg_all.items():
            out[f"bp_rho_{name}"][k] = peps.rdm_bp(bp, lat, sites)
            out[f"loop_rho_{name}"][k] = peps.rdm_bp(bp, lat, sites, gloops=gloops, method="loop")
        for pre in ("bp", "loop"):
            rho_pair = out[f"{pre}_rho_pair"][k]
            if np.all(np.isfinite(rho_pair)):
                pm = measures.pair_metrics(rho_pair)
                out[f"{pre}_C_ab"][k], out[f"{pre}_neg_ab"][k], out[f"{pre}_fef_ab"][k], out[f"{pre}_purity_ab"][k] = pm["C"], pm["neg"], pm["fef"], pm["purity"]
            else:
                out[f"{pre}_C_ab"][k] = out[f"{pre}_neg_ab"][k] = out[f"{pre}_fef_ab"][k] = out[f"{pre}_purity_ab"][k] = np.nan
                out["loop_failures"][k] = True
        # --- loop weights
        if k % loop_every == 0:
            t0 = time.perf_counter()
            try:
                lw = peps.loop_weights(bp, loop_max)
            except (OverflowError, FloatingPointError, np.linalg.LinAlgError):
                lw = []
            for i, sz in enumerate(sizes):
                ws = np.array([abs(w) for l, w in lw if l == sz])
                if ws.size:
                    out["loop_wmax"][k, i], out["loop_wmean"][k, i], out["loop_count"][k, i] = ws.max(), ws.mean(), ws.size
            out["loop_c"][k] = fit_decay(sizes.astype(float), np.nan_to_num(out["loop_wmax"][k]))
            out["loop_wall"][k] = time.perf_counter() - t0
        # --- dense-state observables
        if dense and (k % dense_every == 0 or k == T - 1):
            out["dense_computed"][k] = True
            t0 = time.perf_counter()
            v = ev.to_dense(pad=dense_pad)
            out["norm"][k] = float(np.linalg.norm(v))
            v = v / out["norm"][k]
            pm = measures.pair_metrics(measures.rdm(v, [a, b], N))
            out["C_ab"][k], out["neg_ab"][k], out["fef_ab"][k], out["purity_ab"][k] = pm["C"], pm["neg"], pm["fef"], pm["purity"]
            for site, tag in ((a, "a"), (b, "b")):
                led = measures.ckw_ledger(v, site, N)
                out[f"tau_{tag}"][k], out[f"sumC2_{tag}"][k], out[f"residual_{tag}"][k], out[f"C_{tag}"][k] = led["tau"], led["sumC2"], led["residual"], led["C"]
            for s in range(N):
                r1 = measures.rdm(v, [s], N)
                out["Z"][k, s] = np.trace(r1 @ measures.SZ).real
                out["X"][k, s] = np.trace(r1 @ measures.SX).real
            for name, sites in reg_all.items():
                out[f"rho_{name}"][k] = measures.rdm(v, sites, N)
            p = measures.schmidt_spectrum(v, left, right)
            out["schmidt"][k] = 0.0
            out["S_half"][k] = measures.entropy(p)
            out["schmidt"][k, :min(schmidt_k, len(p))] = p[:schmidt_k]
            out["dense_wall"][k] = time.perf_counter() - t0
        now = time.perf_counter()
        out["step_time"][k] = now - t_last[0]
        t_last[0] = now
        if k % 10 == 0 or k == T - 1:  # progress line for the per-run log (2026-11-08); the drivers only parse lines starting with done/skip
            print(f"progress k={k}/{T - 1} t={t:.3f} elapsed={now - t_start:.0f}s step={out['step_time'][k]:.1f}s max_bond={out['max_bond'][k]} "
                  f"loop_fef={out['loop_fef_ab'][k]:.4f} bp_fef={out['bp_fef_ab'][k]:.4f} trunc_sum={out['trunc_sum'][k]:.1e}", flush=True)

    t0 = time.perf_counter()
    ev = peps.evolve_peps(lat, Jarg, hx, eta, bell, times, D, dt, callback, cutoff=cutoff, bond_order=bond_order)
    wall = time.perf_counter() - t0
    meta = {
        "L": L, "N": N, "J": J, "hx": hx, "bell": bell or "none", "eta": eta_s, "r": r, "master_seed": master_seed, "bond_W": bond_W,
        "bond_mode": bond_mode, "bond_mag": bond_mag, "hz": hz, "hs": hs, "hs_p": hs_p, "hs_pattern": hs_pattern, "eta_mode": eta_mode,
        "pair": [a, b], "regions": reg_all, "half_cut_left": left, "tmax": float(times[-1]), "n_times": T,
        "D": D, "dt": dt, "cutoff": cutoff, "bond_order": bond_order, "trotter": "second order, H_D | H_X splitting",
        "gloops": gloops, "loop_max": loop_max, "loop_every": loop_every, "bp_tol": bp_tol, "dense": dense, "dense_every": dense_every, "dense_pad": dense_pad,
        "trunc": {"gates": ev.stats.gates, "max_bond": ev.stats.max_bond, "max_indicator": ev.stats.max_discarded,
                  "sum_positive": ev.stats.sum_discarded, "wall_gates": ev.stats.wall_gates, "steps": ev.nsteps},
        "wall_seconds": wall, "host": socket.gethostname(), "platform": platform.platform(), "versions": versions(),
        "git": git_hash(), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out["eta_field"] = eta
    out["u_field"] = u
    out["J_bond"] = J_bond  # one coupling per bond, in the order of Lattice.bonds()
    out["u_bond"] = u_bond
    return out, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--hx", type=float, default=0.5)
    ap.add_argument("--J", type=float, default=1.0)
    ap.add_argument("--bell", default="Phi+")
    ap.add_argument("--eta", type=float, nargs="+", default=[0.0, 4.0, 16.0])
    ap.add_argument("--bond-W", type=float, default=0.0,
                    help="bond disorder: J_ij = J (1 + W u_ij), u_ij ~ U[-1, 1] per bond (common random numbers); output directory gets _W<W> after the Bell tag")
    ap.add_argument("--bond-mode", default="signed", choices=["signed", "abs", "sign"],
                    help="signed (default): couplings as drawn; abs: |J_ij| (sizes kept, signs removed); sign: bond-mag * sign(J_ij) (signs kept, one size). Suffix abs / sgn<mag>")
    ap.add_argument("--bond-mag", type=float, default=None, help="size of every coupling for --bond-mode sign")
    ap.add_argument("--hz", type=float, default=0.0, help="uniform longitudinal field added to every site: h_i = eta u_i + hz (0 = none; directory suffix _hz<value>)")
    ap.add_argument("--hs", type=float, default=0.0, help="longitudinal field of constant size and site-dependent sign: h_i = eta u_i + hz + hs s_i (0 = none; directory suffix _hs<value>p<p> or _hs<value><pattern>)")
    ap.add_argument("--hs-p", type=float, default=0.5, help="probability that a site is flipped for --hs-pattern landscape (s_i = -1 where u_i < 2p - 1)")
    ap.add_argument("--hs-pattern", default="landscape", choices=["landscape", "only_b", "pair", "staggered"], help="sign pattern of --hs")
    ap.add_argument("--eta-mode", default="signed", choices=list(ETA_MODES), help="signed (default): on-site field eta u_i; abs: eta |u_i| (sizes of the landscape, one sign; directory suffix _etaabs)")
    ap.add_argument("--nreal", type=int, default=1)
    ap.add_argument("--r0", type=int, default=0)
    ap.add_argument("--master-seed", type=int, default=20261106)
    ap.add_argument("--tmax", type=float, default=10.0)
    ap.add_argument("--dt-out", type=float, default=0.05)
    ap.add_argument("--revival-times", action="store_true")
    ap.add_argument("--times-from", default=None, help="take the output grid from this exact NPZ file")
    ap.add_argument("--D", type=int, default=4)
    ap.add_argument("--dt", type=float, default=0.025, help="Trotter step (sub-steps of the output interval)")
    ap.add_argument("--cutoff", type=float, default=1e-10)
    ap.add_argument("--bond-order", default="alternate", choices=["alternate", "fixed"])
    ap.add_argument("--regions", nargs="+", default=["tri", "plaq", "line4"])
    ap.add_argument("--dense", action="store_true", help="also contract to a statevector (L <= 5) for the time-evolution error")
    ap.add_argument("--dense-every", type=int, default=1, help="contract to a statevector only every k-th output time (plus the last); 5x5 D=8 takes ~4 min per contraction")
    ap.add_argument("--dense-pad", action="store_true", help="zero-pad every bond to the largest bond dimension before the statevector contraction "
                    "(same contraction tree as for equal bonds; avoids very large trees when a few bonds lag behind). The state is unchanged")
    ap.add_argument("--gloops", type=int, default=8, help="max generalised-loop size for the loop-series RDMs (8: plaquette error 3-4x below 6 at ~0.5 s/region; 10 is 5-10x slower)")
    ap.add_argument("--loop-max", type=int, default=8, help="max loop size for the |Z_l| decay fit")
    ap.add_argument("--loop-every", type=int, default=5)
    ap.add_argument("--bp-tol", type=float, default=1e-10)
    ap.add_argument("--out", default="data/peps")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--eta0-all", action="store_true", help="also run r > 0 at eta = 0 (eta_i = 0 for every i, so all realisations are the same computation; by default only r = 0 runs, 2026-11-08)")
    args = ap.parse_args(argv)

    bell = None if args.bell.lower() == "none" else args.bell
    if args.times_from:
        times = np.load(args.times_from, allow_pickle=False)["times"]
    else:
        times = np.round(np.arange(0.0, args.tmax + 1e-9, args.dt_out), 10)
        if args.revival_times:
            rev = np.array([n * np.pi / 2 for n in range(1, int(2 * args.tmax / np.pi) + 1)])
            times = np.unique(np.concatenate([times, np.round(rev, 10)]))
    outdir = Path(args.out) / f"L{args.L}_hx{args.hx:g}_J{args.J:g}_{args.bell}{disorder_dir_tag(args.bond_W, args.bond_mode, args.bond_mag)}{field_dir_tag(args.hz)}{sign_dir_tag(args.hs, args.hs_p, args.hs_pattern)}{eta_dir_tag(args.eta_mode)}_D{args.D}_dt{args.dt:g}_g{args.gloops}"
    outdir.mkdir(parents=True, exist_ok=True)
    summary = Path(args.out) / "summary.csv"
    for eta_s in args.eta:
        for r in range(args.r0, args.r0 + args.nreal):
            npz_path = outdir / f"eta{eta_s:g}_r{r:04d}.npz"
            json_path = outdir / f"eta{eta_s:g}_r{r:04d}.json"
            if npz_path.exists() and not args.overwrite:
                print(f"skip {npz_path.name} (exists)", flush=True)
                continue
            if eta_s == 0 and args.bond_W == 0 and r > 0 and not args.eta0_all and not (args.hs != 0 and args.hs_pattern == "landscape"):
                print(f"skip {npz_path.name} (eta=0: all realisations are identical, r=0 only; --eta0-all overrides)", flush=True)
                continue
            res, meta = run_one(args.L, args.hx, bell, eta_s, r, args.master_seed, times, args.D, args.dt, args.cutoff,
                                args.regions, args.dense, args.gloops, args.loop_max, args.loop_every, args.bp_tol,
                                J=args.J, bond_order=args.bond_order, dense_every=args.dense_every, bond_W=args.bond_W, dense_pad=args.dense_pad,
                                bond_mode=args.bond_mode, bond_mag=args.bond_mag, hz=args.hz, hs=args.hs, hs_p=args.hs_p, hs_pattern=args.hs_pattern, eta_mode=args.eta_mode)
            np.savez_compressed(npz_path, meta=json.dumps(meta), **res)
            json_path.write_text(json.dumps(meta, indent=1))
            k2 = int(np.argmin(np.abs(times - np.pi / 2)))
            if args.dense and not res["dense_computed"][k2]:  # nearest dense-computed time for the summary row
                kd = np.flatnonzero(res["dense_computed"])
                k2d = int(kd[np.argmin(np.abs(times[kd] - np.pi / 2))])
            else:
                k2d = k2
            # NB: fef values here are at the output time nearest to pi/2 (a log, not the revival-window peak of the analysis scripts)
            row = {"L": args.L, "hx": args.hx, "J": args.J, "bell": args.bell, "eta": eta_s, "r": r, "D": args.D, "dt": args.dt, "gloops": args.gloops,
                   "bp_fef_pi2": res["bp_fef_ab"][k2], "loop_fef_pi2": res["loop_fef_ab"][k2],
                   "fef_pi2": res["fef_ab"][k2d] if args.dense else np.nan, "dense_every": args.dense_every, "t_dense_pi2": float(times[k2d]) if args.dense else np.nan,
                   "trunc_max": meta["trunc"]["max_indicator"], "bp_unconverged": int((~res["bp_converged"]).sum()), "loop_failures": int(res["loop_failures"].sum()),
                   "wall_seconds": meta["wall_seconds"], "host": meta["host"], "file": str(npz_path.relative_to(args.out)),
                   "bond_W": args.bond_W,  # dropped when appending to a summary written before 2026-11-10
                   "hz": args.hz,  # dropped when appending to a summary written before 2026-11-15
                   "hs": args.hs, "hs_p": args.hs_p, "hs_pattern": args.hs_pattern,  # dropped when appending to a summary written before 2026-11-24
                   "eta_mode": args.eta_mode}  # last column; dropped when appending to a summary written before the option existed
            # column set: schema of 2026-11-07 (+ bond_W in summaries created from 2026-11-10); the existing header decides
            append_summary(summary, row)
            print(f"done {npz_path.name}: wall {meta['wall_seconds']:.1f}s, max bond {meta['trunc']['max_bond']}, trunc max {meta['trunc']['max_indicator']:.2e}, "
                  f"fef(pi/2) dense={row['fef_pi2']:.4f} bp={row['bp_fef_pi2']:.4f} loop={row['loop_fef_pi2']:.4f}", flush=True)


if __name__ == "__main__":
    main()

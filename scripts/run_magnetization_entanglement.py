#!/usr/bin/env python
"""One TFIM realization: j|rest and AB|rest entropies, and radial correlations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from tnent import Lattice, bond_couplings, bond_landscape, landscape
from tnent import exact, measures, magnetization as mag


def time_schedule(tmax, dt_out):
    if dt_out is None:
        from run_peps_pulse import time_grid

        handover_times = time_grid(tmax)
        times = np.r_[0.0, handover_times]
        if tmax > 0 and not np.any(np.isclose(handover_times, tmax, rtol=0, atol=1e-10)):
            times = np.sort(np.r_[times, tmax])
        # Preserve the forward (N) PEPS step boundaries of the reference run.
        stops = np.unique(np.r_[times, handover_times / 2])
    else:
        regular = np.round(dt_out * np.arange(1, int(np.floor(tmax / dt_out)) + 1), 12)
        times = np.unique(np.r_[0.0, regular[regular < tmax - 1e-12], tmax])
        stops = times
    return times, stops


def run(args, lat, pair, anchor, targets, paths, times, stops):
    t0 = time.perf_counter()
    u_field = landscape(lat, args.master_seed, args.r)
    h_field = args.eta * u_field + args.hz
    u_bond = bond_landscape(lat, args.master_seed, args.r)
    j_bond = bond_couplings(u_bond, args.J, args.bond_W)
    j_arg = j_bond if args.bond_W else args.J
    bell = None if args.bell.lower() == "none" else args.bell
    anchor_index = pair.index(anchor)
    count = len(times)
    out = {"h_field": h_field, "u_field": u_field, "J_bond": j_bond, "u_bond": u_bond}

    def put(k, prefix, values):
        for name, value in values.items():
            key = f"{prefix}_{name}"
            if key not in out:
                value = np.asarray(value)
                out[key] = np.full((count, *value.shape), np.nan, dtype=value.dtype)
            out[key][k] = value

    def read_entropy(k, prefix, rho_ab):
        put(k, prefix, mag.entropy_observables(rho_ab, anchor_index, args.rdm_tol))

    def read_correlations(k, prefix, read_pair, supports=paths):
        rows = [mag.correlation_observables(read_pair(target.site, support))
                for target, support in zip(targets, supports)]
        names = ("corr_raw", "corr_connected", "corr_m_anchor", "corr_m_target", "corr_min_eig")
        put(k, prefix, dict(zip(names, (np.array(column) for column in zip(*rows)))))

    def read_vector(k, prefix, vector):
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise FloatingPointError(f"invalid state norm at t={times[k]:g}")
        key = f"{prefix}_state_norm"
        if key not in out:
            out[key] = np.empty(count)
        out[key][k] = norm
        vector = vector / norm
        read_entropy(k, prefix, measures.rdm(vector, pair, lat.N))
        read_correlations(k, prefix, lambda site, _: measures.rdm(vector, [anchor, site], lat.N))

    def progress(k):
        if k % 10 == 0 or k == count - 1:
            print(f"progress {k + 1}/{count} t={times[k]:.6g} elapsed={time.perf_counter() - t0:.1f}s",
                  flush=True)

    if args.engine == "exact":
        def read_exact(k, _t, vector):
            read_vector(k, "exact", vector)
            progress(k)

        exact.evolve(exact.initial_state(lat, bell), lat, j_arg, args.hx, h_field, times, read_exact)
    else:
        from tnent import peps

        out["bp_converged"] = np.empty(count, dtype=bool)
        out["bp_iterations"] = np.empty(count, dtype=int)
        out["bp_mdiff"] = np.empty(count)
        out["max_bond"] = np.empty(count, dtype=int)
        out["cumulative_truncation"] = np.empty(count)
        measured_indices = {float(t): k for k, t in enumerate(times)}
        loop_regions = None

        def read_peps(_step, t, ev):
            nonlocal loop_regions
            if t not in measured_indices:
                return
            k = measured_indices[t]
            if args.dense:
                read_vector(k, "dense", ev.to_dense())
            psi = ev.state()
            bp, info = peps.run_bp(psi, tol=args.bp_tol)
            out["bp_converged"][k] = info.converged
            out["bp_iterations"][k] = info.iterations
            out["bp_mdiff"][k] = info.max_mdiff
            out["max_bond"][k] = psi.max_bond()
            out["cumulative_truncation"][k] = ev.stats.sum_discarded
            read_entropy(k, "bp", peps.rdm_bp(bp, lat, pair))

            def read_corr(site, path):
                try:
                    return mag.corridor_rdm(bp, lat, anchor, site, path)
                except (FloatingPointError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError):
                    return np.full((4, 4), np.nan, dtype=complex)

            read_correlations(k, "bp", read_corr)
            if args.gloops:
                # The central readout also normalizes this BP fixed point
                # for the radial loop excitations.
                read_entropy(k, "loop", peps.rdm_bp(bp, lat, pair, gloops=args.gloops, method="loop"))
                if loop_regions is None:
                    loop_regions = [mag.corridor_loop_regions(bp, lat, path, cutoff)
                                    for path, cutoff in zip(paths, args.corr_loop_max_sites)]
                    out["loop_corr_terms"] = np.array([len(regions) - 1 for regions in loop_regions])
                    out["corr_loop_max_sites"] = np.asarray(args.corr_loop_max_sites)

                def read_loop(site, regions):
                    try:
                        return mag.corridor_loop_rdm(bp, lat, anchor, site, regions)
                    except (FloatingPointError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError):
                        return np.full((4, 4), np.nan, dtype=complex)

                read_correlations(k, "loop", read_loop, loop_regions)
            progress(k)

        peps.evolve_peps(lat, j_arg, args.hx, h_field, bell, stops, args.D, args.dt,
                         read_peps, cutoff=args.cutoff)

    metadata = {"x_only_exact_by_symmetry": bool(np.all(h_field == 0)),
                "wall_seconds": time.perf_counter() - t0}
    return out, metadata


def atomic_write(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        staging = Path(tmp.name)
        try:
            write(tmp)
        except BaseException:
            tmp.close()
            staging.unlink(missing_ok=True)
            raise
    try:
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=int, default=4)
    parser.add_argument("--bell", default="Phi+", choices=[*exact.BELL, "none"])
    parser.add_argument("--anchor", choices=("A", "B"), default="A")
    parser.add_argument("--eta", type=float, default=0.0, help="half-width of longitudinal disorder")
    parser.add_argument("--hz", type=float, default=0.0, help="uniform longitudinal field")
    parser.add_argument("--hx", type=float, default=0.5)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--bond-W", type=float, default=0.0, help="relative bond disorder in J*(1+W*u)")
    parser.add_argument("--r", type=int, default=0)
    parser.add_argument("--master-seed", type=int, default=20261106)
    parser.add_argument("--tmax", type=float, default=10.0)
    parser.add_argument("--dt-out", type=float, help="use a regular output grid instead of the handover grid")
    shells = parser.add_mutually_exclusive_group()
    shells.add_argument("--shell-d2", type=int, nargs="+", help="squared Euclidean distances, e.g. 1 2 4")
    shells.add_argument("--max-shells", type=int, help="measure only the first N available distance shells")
    parser.add_argument("--include-partner", action="store_true", help="choose the other Bell site at distance 1")
    parser.add_argument("--corr-padding", type=int, default=0, help="layers of sites added around the BP path")
    parser.add_argument("--engine", choices=("peps", "exact"), default="peps")
    parser.add_argument("--dense", action="store_true", help="also read the dense PEPS vector, for L <= 4")
    parser.add_argument("--D", type=int, default=8)
    parser.add_argument("--dt", type=float, default=0.025)
    parser.add_argument("--gloops", type=int, default=8, help="base loop-region size cutoff; 0 disables LCE")
    parser.add_argument("--corr-loop-extra", type=int, default=2,
                        help="minimum number of sites allowed outside the BP corridor for radial loops")
    parser.add_argument("--bp-tol", type=float, default=1e-10)
    parser.add_argument("--cutoff", type=float, default=1e-10)
    parser.add_argument("--rdm-tol", type=float, default=1e-10, help="negative-eigenvalue tolerance for entropy")
    parser.add_argument("--out", type=Path, default=Path("data/magnetization_entanglement"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    numbers = (args.eta, args.hz, args.hx, args.J, args.bond_W, args.tmax, args.dt,
               args.bp_tol, args.cutoff, args.rdm_tol)
    if not all(np.isfinite(numbers)) or (args.dt_out is not None and not np.isfinite(args.dt_out)):
        parser.error("numeric arguments must be finite")
    if args.L < 2 or args.D < 1 or args.r < 0 or args.master_seed < 0:
        parser.error("L >= 2, D >= 1, and nonnegative seed and realization required")
    if min(args.eta, args.bond_W, args.tmax, args.cutoff, args.gloops, args.corr_padding,
           args.corr_loop_extra, args.rdm_tol) < 0:
        parser.error("disorder widths, tmax, cutoff, loop cutoff, padding and RDM tolerance must be nonnegative")
    if args.dt <= 0 or args.bp_tol <= 0 or (args.dt_out is not None and args.dt_out <= 0):
        parser.error("dt, dt-out and bp-tol must be positive")
    if args.max_shells is not None and args.max_shells < 1:
        parser.error("--max-shells must be positive")
    if (args.dense or args.engine == "exact") and args.L > 4:
        parser.error("dense PEPS and ED are limited to L <= 4")
    if args.dense and args.engine == "exact":
        parser.error("--dense is a PEPS readout option")

    lat = Lattice(args.L)
    pair = lat.pair()
    anchor, partner = pair if args.anchor == "A" else pair[::-1]
    try:
        targets = mag.radial_targets(lat, anchor, partner, args.shell_d2,
                                     args.max_shells, args.include_partner)
    except ValueError as exc:
        parser.error(str(exc))
    paths = [mag.corridor(lat, anchor, target.site, args.corr_padding) for target in targets]
    args.corr_loop_max_sites = ([min(lat.N, max(args.gloops, len(path) + args.corr_loop_extra))
                                for path in paths] if args.engine == "peps" and args.gloops else [])
    times, stops = time_schedule(args.tmax, args.dt_out)
    config = {key: value for key, value in vars(args).items()
              if key not in {"out", "overwrite", "r", "eta"}}
    config.update({"format_version": 2, "times": times.tolist(), "pair": list(pair),
                   "anchor_site": anchor, "target_sites": [t.site for t in targets],
                   "distance_squared": [t.distance_squared for t in targets],
                   "axis_order": list(mag.AXES), "corr_cluster_sites": [list(p) for p in paths],
                   "time_units": "inverse Hamiltonian energy units (hbar=1)"})
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    directory = args.out / f"L{args.L}_{args.bell}_{args.engine}_{args.anchor}_{digest}"
    # Use a round-tripping representation for eta to avoid collisions between close floats.
    stem = f"eta{args.eta!r}_r{args.r:04d}"
    npz, sidecar = (directory / f"{stem}.{suffix}" for suffix in ("npz", "json"))
    directory.mkdir(parents=True, exist_ok=True)
    if npz.is_file() and not args.overwrite:
        if not sidecar.is_file():
            with np.load(npz, allow_pickle=False) as saved:
                prior = str(saved["meta"].item())
            atomic_write(sidecar, lambda file: file.write(prior.encode()))
        print(f"skip {npz} (exists)", flush=True)
        return

    result, diagnostics = run(args, lat, pair, anchor, targets, paths, times, stops)
    meta = {**config, "eta": args.eta, "r": args.r, **diagnostics}
    payload = json.dumps(meta, indent=2, allow_nan=False)
    sites = np.asarray(config["target_sites"], dtype=int)
    d2 = np.asarray(config["distance_squared"], dtype=int)
    atomic_write(npz, lambda file: np.savez_compressed(
        file, meta=payload, times=times, pair=pair, anchor_site=anchor, target_sites=sites,
        anchor_coord=lat.coords(anchor), target_coords=np.asarray([lat.coords(s) for s in sites]),
        distance_squared=d2, distance=np.sqrt(d2), axes=mag.AXES, **result,
    ))
    atomic_write(sidecar, lambda file: file.write(payload.encode()))
    print(f"done {npz} wall={diagnostics['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

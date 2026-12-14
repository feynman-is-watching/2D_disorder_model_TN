#!/usr/bin/env python
"""Compare one PEPS run (scripts/run_peps.py) with the exact run of the same realisation.

Per output time it writes
  * time-evolution error (Trotter + truncation), from the dense PEPS state vs exact:
    trace distance of the region RDMs ``td_evo_<region>``, |dC_ab|, |dfef_ab|, |dS_half|, max_s |dZ_s|;
  * contraction error, BP (and loop-corrected) RDM vs the dense PEPS RDM: ``td_bp_<region>``, ``td_loop_<region>``;
  * total error, BP (loop) RDM vs exact: ``td_bptot_<region>``, ``td_looptot_<region>``;
and prints the maxima over t <= 1, 2, 5, 10. The pair RDM of the exact run is obtained from rho_tri by
tracing out the third site.

Usage: python scripts/compare_peps_exact.py <peps.npz> <exact.npz> --out <csv>
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd


def trace_distance(r1, r2) -> float:
    if not (np.all(np.isfinite(r1)) and np.all(np.isfinite(r2))):
        return np.nan
    if np.linalg.eigvalsh((r1 + r1.conj().T) / 2).min() < -0.05 or np.linalg.eigvalsh((r2 + r2.conj().T) / 2).min() < -0.05:
        return np.nan  # grossly non-physical matrix: failed expansion, not a distance
    w = np.linalg.eigvalsh((r1 - r2 + (r1 - r2).conj().T) / 2)
    return 0.5 * float(np.abs(w).sum())


def ptrace_last(rho):
    """Trace out the last qubit of an n-qubit density matrix."""
    n = int(np.log2(rho.shape[0]))
    r = rho.reshape([2] * (2 * n))
    r = np.trace(r, axis1=n - 1, axis2=2 * n - 1)
    return r.reshape(2 ** (n - 1), 2 ** (n - 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("peps")
    ap.add_argument("exact")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    P = np.load(args.peps, allow_pickle=False)
    E = np.load(args.exact, allow_pickle=False)
    mp, me = json.loads(str(P["meta"])), json.loads(str(E["meta"]))
    for key in ("L", "eta", "r", "hx", "J", "bell", "master_seed"):
        assert mp[key] == me[key], f"different runs: {key} {mp[key]} vs {me[key]}"
    assert np.allclose(P["eta_field"], E["eta_field"]), "different disorder field"
    assert mp.get("bond_W", 0.0) == me.get("bond_W", 0.0), f"different bond disorder: {mp.get('bond_W', 0.0)} vs {me.get('bond_W', 0.0)}"
    if "J_bond" in P.files and "J_bond" in E.files:
        assert np.allclose(P["J_bond"], E["J_bond"]), "different bond couplings"
    # bond filling from the simple-update spectra (runs from 2026-11-10): entropy per bond and the weight of the D-th value
    if "bond_spec" in P.files:
        spec = np.asarray(P["bond_spec"], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            bond_S = -np.sum(np.where(spec > 0, spec * np.log(spec), 0.0), axis=2)
        bond_plast = spec[:, :, -1]
    else:
        bond_S = bond_plast = None
    for reg in ("tri", "plaq", "line4"):
        assert list(mp["regions"][reg]) == list(me["regions"][reg]), f"different region {reg}"
    tp, te = P["times"], E["times"]
    # align on common times
    common, ip, ie = np.intersect1d(np.round(tp, 8), np.round(te, 8), return_indices=True)
    regions = [k[4:] for k in E.files if k.startswith("rho_")]
    rows = []
    dense_all = "fef_ab" in P.files
    computed = P["dense_computed"] if "dense_computed" in P.files else np.ones(len(tp), dtype=bool)
    for j, t in enumerate(common):
        kp, ke = ip[j], ie[j]
        dense = dense_all and bool(computed[kp])
        row = {"t": t, "dense": dense, "max_bond": int(P["max_bond"][kp]), "trunc_max": float(P["trunc_max"][kp]),
               "trunc_cum": float(np.nansum(P["trunc_sum"][:kp + 1])),  # internal indicator: accumulated positive truncation weight
               "bp_converged": bool(P["bp_converged"][kp]), "bp_iterations": int(P["bp_iterations"][kp]), "loop_c": float(P["loop_c"][kp])}
        if bond_S is not None:
            row["bond_S_max"], row["bond_S_mean"] = float(bond_S[kp].max()), float(bond_S[kp].mean())
            row["bond_plast_max"] = float(bond_plast[kp].max())  # largest weight of the D-th singular value over bonds
        rho_e = {name: E[f"rho_{name}"][ke] for name in regions}
        if "tri" in rho_e:
            rho_e["pair"] = ptrace_last(rho_e["tri"])
        for name, re_ in rho_e.items():
            if f"bp_rho_{name}" in P.files:
                rb, rl = P[f"bp_rho_{name}"][kp], P[f"loop_rho_{name}"][kp]
                row[f"td_bploop_{name}"] = trace_distance(rb, rl)  # internal indicator: needs no exact data
                row[f"td_bptot_{name}"] = trace_distance(rb, re_)
                row[f"td_looptot_{name}"] = trace_distance(rl, re_)
                if dense:
                    rd = P[f"rho_{name}"][kp]
                    row[f"td_evo_{name}"] = trace_distance(rd, re_)
                    row[f"td_bp_{name}"] = trace_distance(rb, rd)
                    row[f"td_loop_{name}"] = trace_distance(rl, rd)
        if dense:
            row["dC_ab"] = abs(P["C_ab"][kp] - E["C_ab"][ke])
            row["dfef_ab"] = abs(P["fef_ab"][kp] - E["fef_ab"][ke])
            row["dS_half"] = abs(P["S_half"][kp] - E["S_half"][ke])
            row["dZ_max"] = float(np.max(np.abs(P["Z"][kp] - E["Z"][ke])))
            row["dresidual_a"] = abs(P["residual_a"][kp] - E["residual_a"][ke])
            row["norm_dev"] = abs(P["norm"][kp] - 1)
        for pre in ("bp", "loop"):
            ok = np.isfinite(row.get(f"td_{pre}tot_pair", np.nan))
            row[f"{pre}_dC_ab"] = abs(P[f"{pre}_C_ab"][kp] - E["C_ab"][ke]) if ok else np.nan
            row[f"{pre}_dfef_ab"] = abs(P[f"{pre}_fef_ab"][kp] - E["fef_ab"][ke]) if ok else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    cols = [c for c in ["td_evo_pair", "td_evo_plaq", "td_bp_pair", "td_bp_plaq", "td_loop_pair", "td_loop_plaq", "td_bptot_pair", "td_looptot_pair",
                        "dfef_ab", "bp_dfef_ab", "loop_dfef_ab", "dS_half", "trunc_max"] if c in df]
    print(f"{args.peps}  vs  {args.exact}  (D={mp['D']}, dt={mp['dt']}, gloops={mp['gloops']})")
    for T in (1.0, 2.0, 5.0, 10.0):
        sub = df[df.t <= T + 1e-9]
        print(f"  max over t<={T:>4}: " + "  ".join(f"{c}={sub[c].max():.2e}" for c in cols))
    print(f"  loop_c (finite): min {np.nanmin(df.loop_c):.2f} at t={df.t[np.nanargmin(df.loop_c)]:.2f}; values at t=0.25,0.5,1,2,5: " +
          ", ".join(f"{df.loop_c[np.argmin(np.abs(df.t - x))]:.2f}" for x in (0.25, 0.5, 1, 2, 5)))


if __name__ == "__main__":
    main()

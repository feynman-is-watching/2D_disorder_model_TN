#!/usr/bin/env python
"""eta_c on matched eta grids and realisation ranges (pre-specified reading of the 6x6 refinement, data/peps/PILOT_D.md 03:10Z entry).

eta_c = linear-interpolation crossing of 0.5 by the mean F(pi/2) over realisations (and by the fraction F > 0.5), on a given eta grid,
restricted to a given realisation range (common random numbers: the same r is the same landscape on every lattice). Same `cross`
convention as scripts/stats_C2.py, restricted to upward crossings. Bootstrap resamples realisation indices jointly for all eta of a
case (and jointly for both members of a pair case), 5000 replicates by default. The rows use complete cases: realisations with a value
at every grid eta (n_r).

Replicates without a crossing inside the grid (codex reviews D3 and D4, 2026-11-10). Two intervals are reported.
  * conditional (ci_lo, ci_hi): percentiles of the replicates that HAVE a crossing inside the grid. This is the plain percentile
    interval only when frac_no_crossing = 0.
  * outer (ci_lo_outer, ci_hi_outer): every replicate is kept with the RANGE in which its eta_c can lie -- a point for a crossing
    inside the grid; [0, lowest grid eta] when the curve is >= 0.5 on the whole grid (the crossing lies under the grid; eta >= 0);
    [highest grid eta, inf) when it is < 0.5 on the whole grid; [0, inf) for any other curve without an upward crossing. The lower
    limit is the 2.5 % point of the lower ends, the upper limit the 97.5 % point of the upper ends. A percentile cannot decrease when
    any element increases, so the 2.5 % and 97.5 % points of the true values lie inside this interval whatever the unresolved
    crossings are (given eta_c >= 0 and that the crossing of an unresolved replicate lies in the range assigned to it; this bounds the
    percentile points of the bootstrap distribution, it is not a separate proof of 95 % coverage). When the 2.5 % position falls among
    the replicates whose crossing is under the grid (its lower neighbour is one of them) the lower limit is reported as unresolved
    (lower_unresolved; printed "below grid", stored as 0) instead of an interpolated number, likewise upper_unresolved.
  For a pair, the range of eta_c(a) - eta_c(b) in a replicate is [a_lo - b_hi, a_hi - b_lo] (and [a_lo / b_hi - 1, a_hi / b_lo - 1] for
  the relative difference); the outer interval is built from these ranges in the same way. An unresolved member does NOT make the
  difference smaller or larger than every other replicate -- only its range is known -- so the replicates are not ranked as -inf/+inf.
  diff_q025_max and diff_q975_min are the opposite ends (2.5 % point of the upper ends, 97.5 % point of the lower ends): each
  percentile of the true differences lies in [diff_ci_lo_outer, diff_q025_max] and [diff_q975_min, diff_ci_hi_outer].
The bootstrap covers the sampling of realisations only (no interpolation error between grid points, no PEPS or Trotter error).

Sources: PEPS pilot per-run table (data/peps/pilot/perrun.csv from scripts/analyze_pilot.py; F = loop-series pair fidelity at the exact
pi/2 output time, column fef_grid1, survivors usable1 only) and exact per-realisation CSVs (scripts/resonance.py; column fef_grid1,
exact pi/2 time in data/exact_rt).

  python scripts/etac_grids.py --out data/peps/pilot/etac_grids.csv --md report/pilot_etac_grids.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd

LEVEL = 0.5


def cross(x, y, level=LEVEL):
    """First upward crossing of `level` by y along increasing x (linear interpolation); NaN if there is none."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    for i in range(len(x) - 1):
        if y[i] <= level <= y[i + 1] and y[i] < y[i + 1]:
            return x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
    return np.nan


def curve(A, mode):
    return A.mean(axis=0) if mode == "mean" else (A > LEVEL).mean(axis=0)


def etac_from_matrix(A, etas, mode):
    return cross(etas, curve(A, mode))


ETA_MIN = 0.0   # eta is a disorder strength: a crossing cannot lie below 0


def etac_bounds(A, etas, mode):
    """(lo, hi): the range in which eta_c of this sample can lie (see the module docstring)."""
    y = curve(A, mode)
    e = cross(etas, y)
    if np.isfinite(e):
        return e, e
    if np.all(y >= LEVEL):
        return ETA_MIN, float(etas[0])
    if np.all(y < LEVEL):
        return float(etas[-1]), np.inf
    return ETA_MIN, np.inf


def pct(v, q):
    """Percentile q (0-100) by linear interpolation as np.percentile, safe for infinite entries: an infinite neighbour is returned
    as it is (-inf can only occur in vectors of lower ends, +inf only in vectors of upper ends, so this is the conservative choice)."""
    v = np.sort(np.asarray(v, float))
    pos = q / 100 * (len(v) - 1)
    i, j = int(np.floor(pos)), int(np.ceil(pos))
    if v[i] == v[j] or np.isinf(v[i]):
        return float(v[i])
    if np.isinf(v[j]):
        return float(v[j])
    return float(v[i] + (pos - i) * (v[j] - v[i]))


def boot_bounds(A, etas, mode, idx):
    """Per-replicate (lo, hi) of eta_c for the resampled row indices idx (boot x n)."""
    out = np.array([etac_bounds(A[i], etas, mode) for i in idx])
    return out[:, 0], out[:, 1]


def load_peps(path):
    df = pd.read_csv(path)
    df = df[df.usable1.astype(str).str.lower().isin(["true", "1"])]
    return df[["L", "eta", "r", "fef_grid1"]].rename(columns={"fef_grid1": "F"})


def load_exact(paths):
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        frames.append(d[["L", "eta", "r", "fef_grid1"]].rename(columns={"fef_grid1": "F"}).assign(src=p))
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset=["L", "eta", "r"], keep="last")


def wide(df, L, grid, r_lo, r_hi):
    d = df[(df.L == L) & (df.eta.isin(grid)) & (df.r >= r_lo) & (df.r <= r_hi)]
    W = d.pivot(index="r", columns="eta", values="F").reindex(columns=grid).dropna()
    return W


CASES = [
    # label, source, L, grid, r_lo, r_hi
    ("L6peps_full_r0-49", "peps", 6, [0.5, 1, 1.5, 2, 3, 4, 16], 0, 49),
    ("L6peps_le3_r0-49", "peps", 6, [0.5, 1, 1.5, 2, 3], 0, 49),
    ("L6peps_C2grid_r0-49", "peps", 6, [1, 1.5, 2, 3], 0, 49),
    ("L8peps_pilotgrid_r0-49", "peps", 8, [1, 2, 4, 16], 0, 49),
    ("L4ex_full_r0-99", "exact", 4, [0.5, 1, 1.5, 2, 3, 4], 0, 99),
    ("L4ex_full_r0-49", "exact", 4, [0.5, 1, 1.5, 2, 3, 4], 0, 49),
    ("L4ex_le3_r0-49", "exact", 4, [0.5, 1, 1.5, 2, 3], 0, 49),
    ("L4ex_C2grid_r0-99", "exact", 4, [1, 1.5, 2, 3], 0, 99),
    ("L4ex_C2grid_r0-49", "exact", 4, [1, 1.5, 2, 3], 0, 49),
    ("L5ex_C2grid_r0-99", "exact", 5, [1, 1.5, 2, 3], 0, 99),
    ("L5ex_C2grid_r0-49", "exact", 5, [1, 1.5, 2, 3], 0, 49),
]
PAIRS = [  # (case_a, case_b): eta_c(a) - eta_c(b) and relative (a - b)/b, joint bootstrap over common r
    ("L6peps_le3_r0-49", "L4ex_le3_r0-49"),
    ("L6peps_C2grid_r0-49", "L4ex_C2grid_r0-49"),
    ("L6peps_C2grid_r0-49", "L5ex_C2grid_r0-49"),
    ("L5ex_C2grid_r0-49", "L4ex_C2grid_r0-49"),
    ("L6peps_le3_r0-49", "L5ex_C2grid_r0-49"),  # each crossing bracketed by its own grid (6x6 between 0.5 and 1, 5x5 between 1 and 1.5)
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perrun", default="data/peps/pilot/perrun.csv")
    ap.add_argument("--exact", nargs="+", default=["data/exact_rt/perreal/L4_Phi+.csv", "data/exact_rt/perreal/L5_Phi+.csv"])
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    peps, ex = load_peps(args.perrun), load_exact(args.exact)
    src = {"peps": peps, "exact": ex}
    mats = {}
    rows = []
    for label, s, L, grid, lo, hi in CASES:
        W = wide(src[s], L, grid, lo, hi)
        mats[label] = W
        A, etas = W.values, np.array(W.columns, float)
        for mode in ("mean", "frac"):
            pt = etac_from_matrix(A, etas, mode)
            n = A.shape[0]
            idx = np.array([rng.integers(0, n, n) for _ in range(args.boot)])
            lo_b, hi_b = boot_bounds(A, etas, mode, idx)
            ok = lo_b == hi_b                                     # crossing inside the grid
            below = (~ok) & (hi_b == etas[0]) & (lo_b == ETA_MIN)
            above = (~ok) & (lo_b == etas[-1]) & np.isinf(hi_b)
            other = ~(ok | below | above)
            e = lo_b[ok]
            y = curve(A, mode)
            # the 2.5 % point falls among replicates whose lower end is only the trivial bound 0 -> not bounded from below by this grid
            k_lo = int(np.floor(0.025 * (args.boot - 1))); k_hi = int(np.ceil(0.975 * (args.boot - 1)))
            lower_unres = bool(k_lo < int((below | other).sum()))
            upper_unres = bool(k_hi >= args.boot - int((above | other).sum()))
            rows.append({"case": label, "source": s, "L": L, "grid": " ".join(f"{g:g}" for g in grid), "r_lo": lo, "r_hi": hi,
                         "n_r": n, "mode": mode, "values": " ".join(f"{v:.3f}" for v in y), "eta_c": pt,
                         "ci_lo": np.percentile(e, 2.5) if ok.sum() > 10 else np.nan,
                         "ci_hi": np.percentile(e, 97.5) if ok.sum() > 10 else np.nan,
                         "frac_no_crossing": float(1 - ok.mean()),
                         "frac_below_grid": float(below.mean()), "frac_above_grid": float(above.mean()), "frac_other": float(other.mean()),
                         "ci_lo_outer": ETA_MIN if lower_unres else pct(lo_b, 2.5), "ci_hi_outer": np.inf if upper_unres else pct(hi_b, 97.5),
                         "lower_unresolved": lower_unres, "upper_unresolved": upper_unres})
    prow = []
    for a, b in PAIRS:
        Wa, Wb = mats[a], mats[b]
        common = Wa.index.intersection(Wb.index)
        Aa, Ab = Wa.loc[common].values, Wb.loc[common].values
        ea, eb = np.array(Wa.columns, float), np.array(Wb.columns, float)
        n = len(common)
        for mode in ("mean", "frac"):
            pa, pb = etac_from_matrix(Aa, ea, mode), etac_from_matrix(Ab, eb, mode)
            idx = np.array([rng.integers(0, n, n) for _ in range(args.boot)])
            alo, ahi = boot_bounds(Aa, ea, mode, idx); blo, bhi = boot_bounds(Ab, eb, mode, idx)
            a_res, b_res = alo == ahi, blo == bhi
            both = a_res & b_res
            d = alo[both] - blo[both]; rel = d / blo[both]             # replicates in which both members cross inside their grids
            with np.errstate(divide="ignore", invalid="ignore"):
                d_lo, d_hi = alo - bhi, ahi - blo                       # range of the difference in every replicate
                r_lo = np.where(np.isinf(bhi), -1.0, alo / bhi - 1.0)
                r_hi = np.where(blo > 0, ahi / blo - 1.0, np.inf)
            prow.append({"case_a": a, "case_b": b, "n_common": n, "mode": mode, "eta_c_a": pa, "eta_c_b": pb, "diff": pa - pb,
                         "rel": (pa - pb) / pb if np.isfinite(pb) else np.nan,
                         "diff_ci_lo": np.percentile(d, 2.5) if both.sum() > 10 else np.nan,
                         "diff_ci_hi": np.percentile(d, 97.5) if both.sum() > 10 else np.nan,
                         "rel_ci_lo": np.percentile(rel, 2.5) if both.sum() > 10 else np.nan,
                         "rel_ci_hi": np.percentile(rel, 97.5) if both.sum() > 10 else np.nan,
                         "frac_no_crossing": float(1 - both.mean()),
                         "frac_a_unresolved": float((~a_res & b_res).mean()), "frac_b_unresolved": float((a_res & ~b_res).mean()),
                         "frac_both_unresolved": float((~a_res & ~b_res).mean()),
                         "diff_ci_lo_outer": pct(d_lo, 2.5), "diff_ci_hi_outer": pct(d_hi, 97.5),
                         "diff_q025_max": pct(d_hi, 2.5), "diff_q975_min": pct(d_lo, 97.5),
                         "rel_ci_lo_outer": pct(r_lo, 2.5), "rel_ci_hi_outer": pct(r_hi, 97.5),
                         "rel_q025_max": pct(r_hi, 2.5), "rel_q975_min": pct(r_lo, 97.5)})
    out = pd.DataFrame(rows); pout = pd.DataFrame(prow)
    out.to_csv(args.out, index=False)
    pout.to_csv(args.out.replace(".csv", "_pairs.csv"), index=False)
    try:
        git = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        git = "n/a"
    meta = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "git": git, "boot": args.boot, "seed": args.seed,
            "perrun": args.perrun, "exact": args.exact}
    def f(v, fmt="{:.3f}"):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        if isinstance(v, float) and np.isinf(v):
            return "-inf" if v < 0 else "inf"
        return fmt.format(v)

    def outer(r):
        lo_s = "below grid" if r["lower_unresolved"] else f(r["ci_lo_outer"])
        hi_s = "above grid" if r["upper_unresolved"] else f(r["ci_hi_outer"])
        return f"[{lo_s}, {hi_s}]"

    lines = ["# eta_c on matched eta grids and realisation ranges (scripts/etac_grids.py)", "",
             f"meta: `{json.dumps(meta)}`", "",
             "eta_c = linear interpolation of the upward crossing of 0.5 by the realisation mean of F(pi/2) (mode mean) or by the fraction F > 0.5 (mode frac);",
             "bootstrap over realisations (jointly over eta; pairs jointly over common r). PEPS = 6x6/8x8 pilot (loop-series pair RDM, exact pi/2 time,",
             "survivors of the section-5 rule); exact = data/exact_rt (exact pi/2 time). n_r = realisations with a value at every grid eta (complete cases).",
             "no crossing = share of bootstrap replicates without an upward crossing inside the grid; below grid = share whose curve is >= 0.5 on the whole grid",
             "(the crossing then lies between 0 and the lowest grid eta).",
             "CI (conditional) = 2.5/97.5 percentiles of the replicates WITH a crossing. CI (outer) keeps every replicate with the range in which its eta_c can lie:",
             "lower limit = 2.5 % point of the lower ends, upper limit = 97.5 % point of the upper ends. 'below grid' as the lower limit means that the 2.5 % point",
             "falls among the replicates whose crossing is under the grid, i.e. this grid does not bound eta_c from below.",
             "The bootstrap covers sampling of realisations only: no interpolation error between grid points, no PEPS/Trotter systematic error.", "",
             "| case | mode | n_r | grid | mean F or frac per eta | eta_c | CI (conditional) | no crossing | below grid | CI (outer) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['mode']} | {r['n_r']} | {r['grid']} | {r['values']} | {f(r['eta_c'])} | [{f(r['ci_lo'])}, {f(r['ci_hi'])}] | "
                     f"{r['frac_no_crossing']:.4f} | {r['frac_below_grid']:.4f} | {outer(r)} |")
    lines += ["", "## Paired differences eta_c(a) - eta_c(b) on common realisations (joint bootstrap)", "",
              "diff CI (conditional): replicates in which both members cross inside their grids. a / b unresolved: share of replicates in which only that member has no",
              "crossing inside its grid (both: neither has). In such a replicate only the RANGE of the difference is known, [a_lo - b_hi, a_hi - b_lo] with the member's",
              "eta_c between 0 and its lowest grid eta. diff CI (outer) = [2.5 % point of the lower ends, 97.5 % point of the upper ends]: it contains the 2.5 % and",
              "97.5 % points of the true differences whatever the unresolved crossings are. The last two columns give the range of each of these two percentiles.", "",
              "| a | b | mode | n_common | eta_c_a | eta_c_b | diff | diff CI (conditional) | rel | rel CI (conditional) | no crossing | a unresolved | b unresolved | both | diff CI (outer) | rel CI (outer) | range of the 2.5 % point | range of the 97.5 % point |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in prow:
        lines.append(f"| {r['case_a']} | {r['case_b']} | {r['mode']} | {r['n_common']} | {f(r['eta_c_a'])} | {f(r['eta_c_b'])} | {f(r['diff'], '{:+.3f}')} | "
                     f"[{f(r['diff_ci_lo'], '{:+.3f}')}, {f(r['diff_ci_hi'], '{:+.3f}')}] | {f(r['rel'], '{:+.1%}')} | [{f(r['rel_ci_lo'], '{:+.1%}')}, {f(r['rel_ci_hi'], '{:+.1%}')}] | "
                     f"{r['frac_no_crossing']:.4f} | {r['frac_a_unresolved']:.4f} | {r['frac_b_unresolved']:.4f} | {r['frac_both_unresolved']:.4f} | "
                     f"[{f(r['diff_ci_lo_outer'], '{:+.3f}')}, {f(r['diff_ci_hi_outer'], '{:+.3f}')}] | [{f(r['rel_ci_lo_outer'], '{:+.1%}')}, {f(r['rel_ci_hi_outer'], '{:+.1%}')}] | "
                     f"[{f(r['diff_ci_lo_outer'], '{:+.3f}')}, {f(r['diff_q025_max'], '{:+.3f}')}] | [{f(r['diff_q975_min'], '{:+.3f}')}, {f(r['diff_ci_hi_outer'], '{:+.3f}')}] |")
    open(args.md, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {args.out}, {args.out.replace('.csv', '_pairs.csv')}, {args.md}")


if __name__ == "__main__":
    main()

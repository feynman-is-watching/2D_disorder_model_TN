#!/usr/bin/env python
"""Pre-registered analysis of the step-D pilot (data/peps/PILOT_D.md) from PEPS runs without an exact reference.

Per run (NPZ of scripts/run_peps.py):
  * t_rule: trusted time by the section-5 *pair* rule of report/D_report.md -- the last output time before the first
    violation of: cumulative truncation (sum of trunc_sum over output times) <= theta_tr, trace distance between the BP and
    the loop-series pair RDM <= theta_bl, BP converged, loop pair RDM physical. Any undefined value (NaN in the truncation
    indicator or in either RDM) counts as a violation. No re-entry; a run is censored when t_rule reaches the end of the
    requested time range (meta tmax).
  * revival values at n*pi/2 (nearest output time; exact when the run used --revival-times): loop-series F (LU-Bell
    fidelity) and C, BP-only F, the window peak max_{|t - n*pi/2| <= 0.1} F; usable if n*pi/2 + 0.1 <= t_rule.
    fef_g05_{n} is the same F at the 0.05-grid point nearest n*pi/2 (t = 1.55 for n = 1), which every run has.
Aggregates per (L, eta, n): survivors, survivor mean and SE, fraction F > 0.5 (Clopper-Pearson 95%), 5% quantile,
t_rule median and quartiles; where exact per-realisation values exist on the same lattice (perreal CSVs of scripts/resonance.py)
the exact mean over the survivors and over all runs' r measures the selection bias of the rule.

Time matching (2026-11-10, codex review D3). The pilot runs (6x6, 8x8) and the C2 exact files (data/exact_rt) contain the exact
n*pi/2 output times ("rt"). The 4x4/5x5 PEPS benchmark runs and the step-C exact files (data/exact) only have the 0.05 grid
("g05"). F(1.55) - F(pi/2) is up to 0.004 on a single lattice (timegrid.csv), so every difference is taken at ONE time on both
sides: at n*pi/2 when both sides have it, otherwise at the common 0.05-grid point. The columns time_kind (rt | g05) and t_cmp
say which. paired_crossL_g05.csv repeats the cross-lattice differences with both sides on the 0.05 grid wherever possible
(robustness of the finite-size shift to the output time).

Outputs: <out>/perrun.csv, agg.csv, paired.csv (consecutive lattices PEPS - PEPS, PEPS - exact on the same lattice),
paired_crossL.csv (PEPS(L) - exact(L'), exact(L2) - exact(L1) on common r), paired_crossL_g05.csv, timegrid.csv, selection.csv
(exact values over the survivors of the rule against all runs), etac.csv and a markdown summary.
"""
from __future__ import annotations
import argparse, glob, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta

THETA_TR, THETA_BL = 1e-4, 7.5e-2   # section-5 pair rule (data/peps/indicators_D_L4.csv; held out on 5x5)
NREV = 6
RNG_SEED = 20261108
G05 = 0.05                          # spacing of the regular output grid


def trace_distance(r1, r2) -> float:
    if not (np.all(np.isfinite(r1)) and np.all(np.isfinite(r2))):
        return np.nan
    if np.linalg.eigvalsh((r1 + r1.conj().T) / 2).min() < -0.05 or np.linalg.eigvalsh((r2 + r2.conj().T) / 2).min() < -0.05:
        return np.nan
    w = np.linalg.eigvalsh((r1 - r2 + (r1 - r2).conj().T) / 2)
    return 0.5 * float(np.abs(w).sum())


def first_exceed(t, x, theta):
    """Last time before x first exceeds theta; any non-finite value (NaN, +inf, -inf) counts as exceeding; t[-1] if never."""
    x = np.asarray(x, dtype=float)
    bad = np.flatnonzero(~np.isfinite(x) | (np.nan_to_num(x, nan=np.inf) > theta))
    if bad.size == 0:
        return float(t[-1])
    k = bad[0]
    return float(t[k - 1]) if k > 0 else 0.0


def first_false(t, ok):
    bad = np.flatnonzero(~np.asarray(ok, dtype=bool))
    if bad.size == 0:
        return float(t[-1])
    return float(t[bad[0] - 1]) if bad[0] > 0 else 0.0


def nearest_finite(t, x, t0, t_max=np.inf):
    """(value, time): the finite value of x nearest to t0 among the output times t <= t_max (the trusted window) and the time at
    which it was stored. The loop weights are stored every 5th output time, so the time read can differ from t0 (1.95 for t0 = 2 on
    the runs whose output grid contains pi/2)."""
    m = np.isfinite(x) & (t <= t_max + 1e-9)
    if not m.any():
        return np.nan, np.nan
    k = np.argmin(np.abs(t[m] - t0))
    return float(x[m][k]), float(t[m][k])


def t_g05(n: int) -> float:
    """The 0.05-grid time nearest n*pi/2 (1.55, 3.15, 4.70, 6.30, 7.85, 9.40)."""
    return float(G05 * np.round(n * np.pi / 2 / G05))


def analyse_run(path: Path, theta_tr=THETA_TR, theta_bl=THETA_BL) -> dict:
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    t = d["times"]
    ts = np.asarray(d["trunc_sum"], dtype=float)
    trunc_cum = np.cumsum(ts)   # an undefined indicator (NaN) propagates through the sum: a violation from that time on
    td_bl = np.array([trace_distance(d["bp_rho_pair"][k], d["loop_rho_pair"][k]) for k in range(len(t))])
    t_tr = first_exceed(t, trunc_cum, theta_tr)
    t_bl = first_exceed(t, td_bl, theta_bl)
    t_bp = first_false(t, d["bp_converged"])
    t_rule = min(t_tr, t_bl, t_bp)
    tmax = float(meta.get("tmax", t[-1]))
    row = {"L": meta["L"], "D": meta["D"], "dt": meta["dt"], "gloops": meta.get("gloops"), "eta": float(meta["eta"]), "r": int(meta["r"]),
           "t_rule": t_rule, "t_tr": t_tr, "t_bl": t_bl, "t_bp": t_bp,
           "censored": bool(t_rule >= t[-1] - 1e-9 and t[-1] >= tmax - 1e-9),
           "trunc_cum_end": float(trunc_cum[-1]), "td_bl_max": float(np.nanmax(td_bl)) if np.isfinite(td_bl).any() else np.nan,
           "loop_nan": int(np.sum(d["loop_failures"])), "max_bond_end": int(d["max_bond"][-1]), "t_end": float(t[-1]),
           "wall_s": meta.get("wall_seconds"), "host": meta.get("host"), "git": meta.get("git"), "file": str(path)}
    fef_l, fef_b, C_l = d["loop_fef_ab"], d["bp_fef_ab"], d["loop_C_ab"]
    for n in range(1, NREV + 1):
        tn = n * np.pi / 2
        k = int(np.argmin(np.abs(t - tn)))
        w = np.abs(t - tn) <= 0.1 + 1e-9
        row[f"fef_grid{n}"] = float(fef_l[k]); row[f"t_off{n}"] = float(t[k] - tn)
        row[f"bp_fef_grid{n}"] = float(fef_b[k]); row[f"C_grid{n}"] = float(C_l[k])
        row[f"fef_peak{n}"] = float(np.nanmax(fef_l[w])) if np.isfinite(fef_l[w]).any() else np.nan
        row[f"usable{n}"] = bool(tn + 0.1 <= t_rule + 1e-9) and np.isfinite(fef_l[k])
    c_times = {}
    for tc in (1.0, 2.0, 5.0):   # auxiliary loop decay rate, read inside the trusted window only (nominal times 1, 2, 5)
        row[f"loop_c_t{tc:g}"], c_times[tc] = nearest_finite(t, d["loop_c"], tc, t_rule) if tc <= t_rule else (np.nan, np.nan)
    for n in range(1, NREV + 1):  # the same F on the regular 0.05 grid (new columns appended after the 2026-11-09 schema)
        kg = int(np.argmin(np.abs(t - t_g05(n))))
        ok = abs(t[kg] - t_g05(n)) < 1e-6
        row[f"fef_g05_{n}"] = float(fef_l[kg]) if ok else np.nan
        row[f"t_g05_{n}"] = float(t[kg]) if ok else np.nan
    row["trunc_nan"] = int((~np.isfinite(ts)).sum())
    for tc, tv in c_times.items():   # time at which loop_c_t{tc} was actually stored
        row[f"loop_c_t{tc:g}_time"] = tv
    row["tmax"] = tmax
    return row


def clopper_pearson(k, n, alpha=0.05):
    if n == 0:
        return np.nan, np.nan
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def load_exact(paths) -> pd.DataFrame:
    """Per-realisation exact values of one time kind: columns L, eta, r, fef_grid{n}, fef_peak{n}, source. fef_grid{n} is the value
    at the output time nearest n*pi/2 (scripts/resonance.py): exactly n*pi/2 in data/exact_rt, the 0.05-grid point in data/exact.
    eta = 0 is one computation per L (eta_i = 0 on every site): the lowest r is kept."""
    frames = []
    for p in paths:
        if not Path(p).exists():
            continue
        df = pd.read_csv(p)
        keep = ["L", "eta", "r"] + [c for c in df.columns if re.fullmatch(r"fef_(grid|peak)\d", c)]
        df = df[keep].copy(); df["source"] = p
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["L", "eta", "r", "source"])
    ex = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["L", "eta", "r"], keep="last")
    z = ex[ex.eta == 0].sort_values("r").drop_duplicates(["L", "eta"], keep="first")
    return pd.concat([ex[ex.eta != 0], z], ignore_index=True)


def peps_series(sub: pd.DataFrame, n: int):
    """Loop-series F over r for the rows of one (L, eta): (at exactly n*pi/2 -- only runs whose output grid contains it, at the
    0.05-grid point nearest n*pi/2)."""
    if not len(sub):
        return pd.Series(dtype=float), pd.Series(dtype=float)
    rt = sub[np.abs(sub[f"t_off{n}"]) < 1e-6].set_index("r")[f"fef_grid{n}"].astype(float).dropna()
    g = sub.set_index("r")[f"fef_g05_{n}"].astype(float).dropna()
    return rt, g


def exact_series(ex: pd.DataFrame, L, eta, n: int):
    col = f"fef_grid{n}"
    if not len(ex) or col not in ex.columns:
        return pd.Series(dtype=float), ""
    e = ex[(ex.L == L) & (ex.eta == eta)]
    return e.set_index("r")[col].astype(float).dropna(), "+".join(sorted(set(e.source.astype(str))))


def matched(a_rt, a_g, b_rt, b_g, force_g05=False):
    """Values of a and b on their common r at ONE time: n*pi/2 when both have it, else the common 0.05-grid point.
    Returns (a, b, time_kind) or None when there is no common realisation at a common time."""
    if not force_g05:
        c = a_rt.index.intersection(b_rt.index)
        if len(c):
            return a_rt.loc[c], b_rt.loc[c], "rt"
    c = a_g.index.intersection(b_g.index)
    if len(c):
        return a_g.loc[c], b_g.loc[c], "g05"
    return None


def t_of(kind: str, n: int) -> float:
    return n * np.pi / 2 if kind == "rt" else t_g05(n)


def aggregate(per: pd.DataFrame, ex_rt: pd.DataFrame, ex_g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (L, eta), g in per.groupby(["L", "eta"]):
        base = {"L": L, "eta": eta, "N": len(g), "t_rule_median": g.t_rule.median(), "t_rule_q25": g.t_rule.quantile(0.25),
                "t_rule_q75": g.t_rule.quantile(0.75), "frac_censored": g.censored.mean(), "loop_nan_runs": int((g.loop_nan > 0).sum())}
        cfit = {}
        for tc in ("1", "2", "5"):   # loop decay rate c_fit at t = 1, 2, 5: runs whose trusted window contains that time
            v = g[f"loop_c_t{tc}"].dropna()
            cfit[f"c_fit_t{tc}_median"] = float(v.median()) if len(v) else np.nan
            cfit[f"c_fit_t{tc}_n"] = int(len(v))
            tv = g[f"loop_c_t{tc}_time"].dropna()
            cfit[f"c_fit_t{tc}_time_min"] = float(tv.min()) if len(tv) else np.nan
            cfit[f"c_fit_t{tc}_time_max"] = float(tv.max()) if len(tv) else np.nan
        for n in range(1, NREV + 1):
            s = g[g[f"usable{n}"]]
            F = s[f"fef_grid{n}"].values
            k = int((F > 0.5).sum()); lo, hi = clopper_pearson(k, len(F))
            row = {**base, "n": n, "t_rev": n * np.pi / 2, "n_surv": len(F),
                   "mean_F": F.mean() if len(F) else np.nan, "se_F": F.std(ddof=1) / np.sqrt(len(F)) if len(F) > 1 else np.nan,
                   "frac_gt_half": k / len(F) if len(F) else np.nan, "frac_lo": lo, "frac_hi": hi,
                   "q05_F": np.quantile(F, 0.05) if len(F) else np.nan,
                   "mean_Fpeak": s[f"fef_peak{n}"].mean() if len(s) else np.nan,
                   "mean_bpF": s[f"bp_fef_grid{n}"].mean() if len(s) else np.nan,
                   "mean_loop_corr": (s[f"fef_grid{n}"] - s[f"bp_fef_grid{n}"]).abs().mean() if len(s) else np.nan,
                   "exact_mean_surv": np.nan, "exact_mean_all": np.nan, "exact_n_all": 0, "peps_minus_exact_surv": np.nan,
                   "exact_time_kind": "", **cfit}
            # exact values on the SAME lattice at the SAME time as the PEPS value (selection bias of the rule, PEPS - exact)
            e_rt, _ = exact_series(ex_rt, L, eta, n); e_g, _ = exact_series(ex_g, L, eta, n)
            a_rt, a_g = peps_series(g, n)
            m_all = matched(a_rt, a_g, e_rt, e_g)
            if m_all is not None:
                _, ea, kind = m_all
                row["exact_n_all"] = len(ea); row["exact_mean_all"] = float(ea.mean()); row["exact_time_kind"] = kind
                s_rt, s_g = peps_series(s, n)
                ps, es_src = (s_rt, e_rt) if kind == "rt" else (s_g, e_g)
                c = ps.index.intersection(es_src.index)
                if len(c) == len(s) and len(s):
                    row["exact_mean_surv"] = float(es_src.loc[c].mean()); row["peps_minus_exact_surv"] = float((ps.loc[c] - es_src.loc[c]).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def dedupe_eta0(per: pd.DataFrame):
    """eta = 0 has eta_i = 0 on every site, so all realisations are the same computation (differences are contraction-path
    rounding): keep one run (lowest r) per L for the statistics and return the spread of F(pi/2) over the duplicates."""
    z = per[per.eta == 0]
    keep = z.sort_values("r").drop_duplicates(["L", "eta"], keep="first")
    spread = z.groupby("L")["fef_grid1"].agg(lambda x: float(x.max() - x.min())) if len(z) else pd.Series(dtype=float)
    return pd.concat([per[per.eta != 0], keep], ignore_index=True), spread


def bootstrap_mean(x, nboot=5000, seed=RNG_SEED):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(nboot, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def diff_stats(d) -> dict:
    d = np.asarray(d, dtype=float)
    lo, hi = bootstrap_mean(d)
    return {"n_common": len(d), "mean_diff": float(d.mean()) if len(d) else np.nan,
            "se_diff": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan, "ci_lo": lo, "ci_hi": hi,
            "max_abs_diff": float(np.abs(d).max()) if len(d) else np.nan}


def paired(per: pd.DataFrame, ex_rt: pd.DataFrame, ex_g: pd.DataFrame) -> pd.DataFrame:
    """PEPS - PEPS on consecutive lattices and PEPS - exact on the same lattice, on common realisations and at one time."""
    rows = []
    Ls = sorted(per.L.unique())
    for n in range(1, NREV + 1):
        use = f"usable{n}"
        for eta in sorted(per.eta.unique()):
            sub = per[(per.eta == eta) & per[use]]
            ser = {L: peps_series(sub[sub.L == L], n) for L in Ls}
            for L1, L2 in zip(Ls[:-1], Ls[1:]):          # consecutive lattices: 5-4, 6-5, 8-6
                m = matched(*ser[L2], *ser[L1])
                if m is None:
                    continue
                b, a, kind = m
                rows.append({"n": n, "eta": eta, "pair": f"L{L2}-L{L1}", "kind": "peps-peps", **diff_stats((b - a).values),
                             "time_kind": kind, "t_cmp": t_of(kind, n)})
            for L in Ls:                                    # PEPS - exact on the same lattice (4x4, 5x5)
                e_rt, _ = exact_series(ex_rt, L, eta, n); e_g, _ = exact_series(ex_g, L, eta, n)
                m = matched(*ser[L], e_rt, e_g)
                if m is None:
                    continue
                p, e, kind = m
                rows.append({"n": n, "eta": eta, "pair": f"L{L}", "kind": "peps-exact", **diff_stats((p - e).values),
                             "time_kind": kind, "t_cmp": t_of(kind, n)})
    return pd.DataFrame(rows)


def paired_cross_L(per: pd.DataFrame, ex_rt: pd.DataFrame, ex_g: pd.DataFrame, force_g05=False) -> pd.DataFrame:
    """Finite-size shift on common realisations (common random numbers): PEPS F on lattice L minus the exact value on a smaller
    lattice L' (kind peps-exactL), and exact L2 minus exact L1 for consecutive exact lattices (kind exact-exact). Both sides are
    read at one time (time_kind rt = n*pi/2, g05 = the 0.05-grid point nearest n*pi/2; t_cmp is that time). force_g05 = True
    reads both sides on the 0.05 grid whenever both have it."""
    rows = []
    exL = sorted(set(ex_rt.L.unique() if len(ex_rt) else []) | set(ex_g.L.unique() if len(ex_g) else []))
    for n in range(1, NREV + 1):
        use = f"usable{n}"
        for eta in sorted(per.eta.unique()):
            sub = per[(per.eta == eta) & per[use]]
            exs = {Lx: (exact_series(ex_rt, Lx, eta, n), exact_series(ex_g, Lx, eta, n)) for Lx in exL}
            for L in sorted(sub.L.unique()):
                a_rt, a_g = peps_series(sub[sub.L == L], n)
                for Lx in exL:
                    if Lx >= L:
                        continue
                    (b_rt, s_rt), (b_g, s_g) = exs[Lx]
                    m = matched(a_rt, a_g, b_rt, b_g, force_g05)
                    if m is None:
                        continue
                    a, b, kind = m
                    d = (a - b).values; st = diff_stats(d)
                    rows.append({"n": n, "eta": eta, "pair": f"L{L}-L{Lx}ex", "kind": "peps-exactL", "n_common": st["n_common"],
                                 "mean_L": float(a.mean()), "mean_ref": float(b.mean()), "mean_diff": st["mean_diff"], "se_diff": st["se_diff"],
                                 "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "frac_pos": float((d > 0).mean()),
                                 "exact_source": s_rt if kind == "rt" else s_g, "time_kind": kind, "t_cmp": t_of(kind, n),
                                 "max_abs_diff": st["max_abs_diff"]})
            for L1, L2 in zip(exL[:-1], exL[1:]):
                (a_rt, sa_rt), (a_g, sa_g) = exs[L2]; (b_rt, sb_rt), (b_g, sb_g) = exs[L1]
                m = matched(a_rt, a_g, b_rt, b_g, force_g05)
                if m is None:
                    continue
                a, b, kind = m
                d = (a - b).values; st = diff_stats(d)
                src = "+".join(sorted(set(filter(None, [sa_rt, sb_rt] if kind == "rt" else [sa_g, sb_g]))))
                rows.append({"n": n, "eta": eta, "pair": f"L{L2}ex-L{L1}ex", "kind": "exact-exact", "n_common": st["n_common"],
                             "mean_L": float(a.mean()), "mean_ref": float(b.mean()), "mean_diff": st["mean_diff"], "se_diff": st["se_diff"],
                             "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "frac_pos": float((d > 0).mean()),
                             "exact_source": src, "time_kind": kind, "t_cmp": t_of(kind, n), "max_abs_diff": st["max_abs_diff"]})
    return pd.DataFrame(rows)


def selection_table(per: pd.DataFrame, ex_rt: pd.DataFrame, ex_g: pd.DataFrame) -> pd.DataFrame:
    """Selection effect of the rule (pre-registered): the exact F_n of a lattice with an exact reference, averaged over the
    realisations that SURVIVE the rule on the PEPS lattice L and over ALL realisations run on L (both restricted to the r for which
    the exact value exists). Only one lattice and one time enter each row, so no time matching is needed; the exact n*pi/2 value
    is used where it exists, else the 0.05-grid one."""
    rows = []
    exL = sorted(set(ex_rt.L.unique() if len(ex_rt) else []) | set(ex_g.L.unique() if len(ex_g) else []))
    for n in range(1, NREV + 1):
        for (L, eta), g in per.groupby(["L", "eta"]):
            surv = set(g[g[f"usable{n}"]].r)
            for Lx in exL:
                if Lx > L:
                    continue
                e, kind = exact_series(ex_rt, Lx, eta, n)[0], "rt"
                if not len(e.index.intersection(list(g.r))):
                    e, kind = exact_series(ex_g, Lx, eta, n)[0], "g05"
                r_all = e.index.intersection(sorted(g.r)); r_s = e.index.intersection(sorted(surv))
                if not len(r_all):
                    continue
                rows.append({"n": n, "L": L, "eta": eta, "N": len(g), "n_surv": len(surv), "exact_L": Lx, "exact_time_kind": kind,
                             "n_all_with_exact": len(r_all), "n_surv_with_exact": len(r_s), "exact_mean_all": float(e.loc[r_all].mean()),
                             "exact_mean_surv": float(e.loc[r_s].mean()) if len(r_s) else np.nan,
                             "surv_minus_all": float(e.loc[r_s].mean() - e.loc[r_all].mean()) if len(r_s) else np.nan})
    return pd.DataFrame(rows)


def timegrid_table(per: pd.DataFrame, ex_rt: pd.DataFrame, ex_g: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity of F to the output time: F(0.05-grid point nearest n*pi/2) - F(n*pi/2) on the same run (PEPS runs that contain
    both times, usable only) and on the same exact realisation (lattices and eta that have both file kinds)."""
    rows = []
    for n in range(1, NREV + 1):
        for (L, eta), g in per.groupby(["L", "eta"]):
            rt, gg = peps_series(g[g[f"usable{n}"]], n)
            c = rt.index.intersection(gg.index)
            if len(c):
                st = diff_stats((gg.loc[c] - rt.loc[c]).values)
                rows.append({"n": n, "source": "peps", "L": L, "eta": eta, "t_g05": t_g05(n), "t_rt": n * np.pi / 2,
                             **{k: st[k] for k in ("n_common", "mean_diff", "se_diff", "max_abs_diff")}})
        if len(ex_rt) and len(ex_g):
            for L in sorted(set(ex_rt.L.unique()) & set(ex_g.L.unique())):
                for eta in sorted(set(ex_rt[ex_rt.L == L].eta.unique()) & set(ex_g[ex_g.L == L].eta.unique())):
                    (rt, _), (gg, _) = exact_series(ex_rt, L, eta, n), exact_series(ex_g, L, eta, n)
                    c = rt.index.intersection(gg.index)
                    if len(c):
                        st = diff_stats((gg.loc[c] - rt.loc[c]).values)
                        rows.append({"n": n, "source": "exact", "L": L, "eta": eta, "t_g05": t_g05(n), "t_rt": n * np.pi / 2,
                                     **{k: st[k] for k in ("n_common", "mean_diff", "se_diff", "max_abs_diff")}})
    return pd.DataFrame(rows)


def eta_c_from_means(etas, means, level=0.5):
    """Linear interpolation of the first upward crossing of `means` through `level` along increasing eta."""
    for i in range(len(etas) - 1):
        y0, y1 = means[i], means[i + 1]
        if np.isfinite(y0) and np.isfinite(y1) and y0 <= level <= y1 and y0 < y1:
            return etas[i] + (level - y0) * (etas[i + 1] - etas[i]) / (y1 - y0), (etas[i], etas[i + 1])
    return np.nan, (np.nan, np.nan)


def eta_c_table(per: pd.DataFrame, min_surv=20, nboot=5000, n=1) -> pd.DataFrame:
    """eta_c per lattice from the survivor means (per-eta survivors). Bootstrap replicates without an upward crossing are counted
    and split into 'below' (every mean >= 0.5: the crossing lies under the lowest grid eta) and other; ci_lo/ci_hi are percentiles
    of the replicates WITH a crossing, i.e. a CONDITIONAL interval. Intervals that keep every replicate are computed in
    scripts/etac_grids.py (complete cases, range propagation); the numbers quoted in the report come from there."""
    rows = []
    col, use = f"fef_grid{n}", f"usable{n}"
    for L, g in per.groupby("L"):
        etas = sorted(e for e in g.eta.unique() if e > 0)
        surv = {e: g[(g.eta == e) & g[use]].set_index("r")[col] for e in etas}
        ok_etas = [e for e in etas if len(surv[e]) >= min_surv]
        if len(ok_etas) < 2:
            rows.append({"L": L, "n": n, "etas": " ".join(f"{e:g}" for e in ok_etas), "eta_c": np.nan, "note": f"fewer than 2 eta values with >= {min_surv} survivors"})
            continue
        means = np.array([surv[e].mean() for e in ok_etas])
        ec, (lo_b, hi_b) = eta_c_from_means(np.array(ok_etas), means)
        rng = np.random.default_rng(RNG_SEED); rs = sorted(set(g.r)); boots = []; below = other = 0
        for _ in range(nboot):
            pick = rng.choice(rs, size=len(rs), replace=True)
            m = []
            for e in ok_etas:
                v = surv[e].reindex(pick).dropna().values
                m.append(v.mean() if len(v) else np.nan)
            m = np.array(m)
            b, _ = eta_c_from_means(np.array(ok_etas), m)
            if np.isfinite(b): boots.append(b)
            elif np.all(m >= 0.5): below += 1
            else: other += 1
        rows.append({"L": L, "n": n, "etas": " ".join(f"{e:g}" for e in ok_etas), "means": " ".join(f"{m:.3f}" for m in means),
                     "eta_c": ec, "bracket_lo": lo_b, "bracket_hi": hi_b,
                     "ci_lo": np.quantile(boots, 0.025) if boots else np.nan, "ci_hi": np.quantile(boots, 0.975) if boots else np.nan,
                     "boot_no_crossing": below + other, "boot_below_grid": below, "boot_other": other,
                     "note": "coarse grid: bracket is the honest statement; ci_lo/ci_hi are conditional on a crossing"})
    return pd.DataFrame(rows)


INT_COLS = {"L", "N", "n", "n_surv", "exact_n_all", "n_common", "loop_nan_runs", "boot_no_crossing", "boot_below_grid", "boot_other", "exact_L",
            "n_all_with_exact", "n_surv_with_exact", "c_fit_t1_n", "c_fit_t2_n", "c_fit_t5_n"}


def md_table(df: pd.DataFrame, cols, fmt=None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating, int, np.integer)) and c in INT_COLS:
                cells.append("" if not np.isfinite(v) else str(int(v)))
            elif isinstance(v, (float, np.floating)):
                cells.append(("-inf" if v < 0 else "inf") if np.isinf(v) else "" if not np.isfinite(v) else (fmt.get(c, "{:.3f}")).format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", default=["data/peps/L*_hx0.5_J1_Phi+_D8_dt0.025_g8"], help="run directories (globs)")
    ap.add_argument("--exact-g05", nargs="+", default=["data/exact/perreal/L4_Phi+.csv", "data/exact/perreal/L5_Phi+.csv"],
                    help="per-realisation exact CSVs on the 0.05 output grid (step C)")
    ap.add_argument("--exact-rt", nargs="+", default=["data/exact_rt/perreal/L4_Phi+.csv", "data/exact_rt/perreal/L5_Phi+.csv"],
                    help="per-realisation exact CSVs that contain the exact n*pi/2 output times (C2)")
    ap.add_argument("--theta-tr", type=float, default=THETA_TR)
    ap.add_argument("--theta-bl", type=float, default=THETA_BL)
    ap.add_argument("--min-surv", type=int, default=20, help="minimum survivors per eta for the eta_c interpolation")
    ap.add_argument("--out", default="data/peps/pilot")
    ap.add_argument("--report", default="report/pilot_D_stats.md")
    args = ap.parse_args(argv)
    files = sorted(f for pat in args.dirs for d in glob.glob(pat) for f in glob.glob(f"{d}/eta*_r*.npz"))
    if not files:
        raise SystemExit("no NPZ files found")
    per = pd.DataFrame([analyse_run(Path(f), args.theta_tr, args.theta_bl) for f in files])
    ex_g, ex_rt = load_exact(args.exact_g05), load_exact(args.exact_rt)
    per_stat, eta0_spread = dedupe_eta0(per)  # perrun.csv keeps every run; the statistics count eta = 0 once per L
    agg, pr, ec = aggregate(per_stat, ex_rt, ex_g), paired(per_stat, ex_rt, ex_g), eta_c_table(per_stat, args.min_surv)
    pc, pc_g = paired_cross_L(per_stat, ex_rt, ex_g), paired_cross_L(per_stat, ex_rt, ex_g, force_g05=True)
    tg = timegrid_table(per_stat, ex_rt, ex_g)
    sel = selection_table(per_stat, ex_rt, ex_g)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "perrun.csv", index=False); agg.to_csv(out / "agg.csv", index=False)
    pr.to_csv(out / "paired.csv", index=False); ec.to_csv(out / "etac.csv", index=False); pc.to_csv(out / "paired_crossL.csv", index=False)
    pc_g.to_csv(out / "paired_crossL_g05.csv", index=False); tg.to_csv(out / "timegrid.csv", index=False)
    sel.to_csv(out / "selection.csv", index=False)
    # --- markdown summary
    dfmt = {"eta": "{:g}", "mean_L": "{:.4f}", "mean_ref": "{:.4f}", "mean_diff": "{:+.4f}", "se_diff": "{:.4f}", "ci_lo": "{:+.4f}", "ci_hi": "{:+.4f}",
            "frac_pos": "{:.2f}", "t_cmp": "{:.4f}", "max_abs_diff": "{:.4f}"}
    lines = [f"# Step-D pilot statistics (scripts/analyze_pilot.py; rule theta_tr={args.theta_tr:g}, theta_bl={args.theta_bl:g})",
             f"runs: {len(per)} from {len(files)} files ({len(per_stat)} after counting eta = 0 once per L); lattices {sorted(int(x) for x in per.L.unique())}; "
             f"eta {sorted(float(x) for x in per.eta.unique())}; r per (L, eta): {per.groupby(['L', 'eta']).size().min()}-{per.groupby(['L', 'eta']).size().max()}",
             "eta = 0 enters the statistics as one realisation per L (eta_i = 0 on every site, so all r are the same computation); "
             + ("duplicate eta = 0 runs differ in F(pi/2) by at most " + ", ".join(f"L{L}: {v:.1e}" for L, v in eta0_spread.items())
                + " (contraction-path rounding)." if len(eta0_spread) else "no eta = 0 runs."),
             f"undefined truncation indicator (non-finite trunc_sum) in {int((per.trunc_nan > 0).sum())} runs; runs that stop before tmax: {int((per.t_end < per.tmax - 1e-9).sum())}.",
             "Every difference below is taken at one time on both sides: time_kind rt = exactly n pi/2 (pilot runs, data/exact_rt), "
             "g05 = the 0.05-grid point nearest n pi/2 (t = 1.55 for n = 1; 4x4/5x5 PEPS benchmark runs and data/exact only have this grid).", "",
             "## Trusted time t_rule per (L, eta)",
             md_table(agg[agg.n == 1], ["L", "eta", "N", "t_rule_median", "t_rule_q25", "t_rule_q75", "frac_censored", "loop_nan_runs"],
                      {"eta": "{:g}", "t_rule_median": "{:.2f}", "t_rule_q25": "{:.2f}", "t_rule_q75": "{:.2f}", "frac_censored": "{:.2f}"}), "",
             "## First revival F (loop-series pair RDM) at the output time nearest pi/2, survivors only",
             "4x4 and 5x5 rows are the PEPS benchmark runs at t = 1.55; their exact columns are the exact values at the same time (exact_time_kind).",
             md_table(agg[agg.n == 1], ["L", "eta", "N", "n_surv", "mean_F", "se_F", "frac_gt_half", "frac_lo", "frac_hi", "q05_F", "mean_bpF", "mean_Fpeak",
                                        "exact_mean_surv", "exact_mean_all", "exact_n_all", "exact_time_kind"],
                      {"eta": "{:g}", "se_F": "{:.4f}", "frac_gt_half": "{:.2f}", "frac_lo": "{:.2f}", "frac_hi": "{:.2f}"}), "",
             "## Later revivals: survivors and survivor mean F(n pi/2)"]
    piv_n = agg.pivot_table(index=["L", "eta"], columns="n", values="n_surv").reset_index()
    piv_m = agg.pivot_table(index=["L", "eta"], columns="n", values="mean_F").reset_index()
    piv = piv_n.merge(piv_m, on=["L", "eta"], suffixes=("_surv", "_meanF"))
    piv.columns = [str(c) for c in piv.columns]
    lines += [md_table(piv, list(piv.columns), {c: ("{:.0f}" if c.endswith("_surv") else "{:.3f}") for c in piv.columns if c not in ("L", "eta")} | {"eta": "{:g}"}), "",
              "## Paired differences on common realisations, first revival (one time on both sides)",
              md_table(pr[pr.n == 1], ["eta", "pair", "kind", "n_common", "mean_diff", "se_diff", "ci_lo", "ci_hi", "max_abs_diff", "time_kind", "t_cmp"], dfmt), "",
              "## Finite-size shift of the first-revival F on common realisations: PEPS(L) - exact(L'), exact(L2) - exact(L1)",
              md_table(pc[pc.n == 1], ["eta", "pair", "kind", "n_common", "mean_L", "mean_ref", "mean_diff", "se_diff", "ci_lo", "ci_hi", "frac_pos", "time_kind", "t_cmp", "exact_source"],
                       dfmt) if len(pc) else "(no common realisations)", "",
              "## The same shift with both sides on the 0.05 grid (t = 1.55) wherever both have it",
              md_table(pc_g[pc_g.n == 1], ["eta", "pair", "kind", "n_common", "mean_L", "mean_ref", "mean_diff", "se_diff", "ci_lo", "ci_hi", "frac_pos", "time_kind", "t_cmp"],
                       dfmt) if len(pc_g) else "(no common realisations)", "",
              "## Sensitivity to the output time: F(1.55) - F(pi/2) on the same run or exact realisation",
              md_table(tg[tg.n == 1], ["source", "L", "eta", "n_common", "mean_diff", "se_diff", "max_abs_diff"], dfmt) if len(tg) else "(none)", "",
              "## Selection effect of the rule: exact F_n of a smaller (or the same) lattice over the survivors and over all runs (rows with some but not all runs surviving)",
              md_table(sel[(sel.n_surv_with_exact < sel.n_all_with_exact) & (sel.n_surv_with_exact > 0)],
                       ["n", "L", "eta", "N", "n_surv", "exact_L", "exact_time_kind", "n_all_with_exact", "n_surv_with_exact", "exact_mean_all", "exact_mean_surv", "surv_minus_all"],
                       {"eta": "{:g}", "surv_minus_all": "{:+.3f}"}) if len(sel) else "(none)", "",
              "## Loop decay rate c_fit (relative indicator only; median over runs whose trusted window contains the nominal time 1, 2 or 5)",
              "The loop weights are stored every 5th output time; time_min-time_max is the range of the times actually read (1.95 instead of 2 on the pilot runs).",
              md_table(agg[agg.n == 1], ["L", "eta", "N", "c_fit_t1_median", "c_fit_t1_n", "c_fit_t1_time_min", "c_fit_t1_time_max", "c_fit_t2_median", "c_fit_t2_n", "c_fit_t2_time_min",
                                        "c_fit_t2_time_max", "c_fit_t5_median", "c_fit_t5_n", "c_fit_t5_time_min", "c_fit_t5_time_max"],
                       {"eta": "{:g}"} | {f"c_fit_t{k}_{q}": "{:.2f}" for k in "125" for q in ("median", "time_min", "time_max")}), "",
              "## eta_c on the pilot grid (survivor mean F(pi/2) = 0.5; bootstrap over r)",
              "ci_lo/ci_hi: percentiles of the bootstrap replicates that have a crossing (a conditional interval); boot_below_grid: replicates whose means are all >= 0.5 "
              "(crossing under the lowest grid eta). Intervals over all replicates: scripts/etac_grids.py -> report/pilot_etac_grids.md.",
              md_table(ec, [c for c in ["L", "etas", "means", "eta_c", "bracket_lo", "bracket_hi", "ci_lo", "ci_hi", "boot_no_crossing", "boot_below_grid", "boot_other", "note"] if c in ec.columns],
                       {"eta_c": "{:.2f}", "bracket_lo": "{:g}", "bracket_hi": "{:g}", "ci_lo": "{:.2f}", "ci_hi": "{:.2f}"}), "",
              "Survivor means are upper-biased when the rule drops weak-revival realisations; compare exact_mean_surv with exact_mean_all where available."]
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}/perrun.csv, agg.csv, paired.csv, paired_crossL.csv, paired_crossL_g05.csv, timegrid.csv, selection.csv, etac.csv and {args.report}")


if __name__ == "__main__":
    main()

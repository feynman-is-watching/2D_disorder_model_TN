#!/usr/bin/env python
"""Mechanism behind the (t, eta) trust region of PEPS + BP-LCE dynamics (step D follow-up, 2026-11-09).

Two error channels are separated in data/peps/compare (scripts/compare_peps_exact.py):
  E_evo = dense PEPS vs exact (Trotter + truncation), E_con = BP / loop RDM vs dense PEPS (contraction).

Hypothesis T (truncation): E_evo is set by the half-cut entanglement the state builds *beyond the commuting
(h_x = 0) evolution*, which a D = 2 PEPS represents exactly at all times. Exact-side proxy
  dS(t) = S_half(t) - S0(t),   S0 = half-cut entropy of the h_x = 0 evolution (eta- and realisation-independent),
  dS_max(t) = max_{t' <= t} dS(t').
Compared with the raw S_half (which oscillates with period pi/2 through the ZZ gates), with the deviation of the
local <X_i> from the h_x = 0 closed form, X0_i(t) = cos(2 eta_i t) cos(2Jt)^deg(i) (0 on the pair), and with the
PEPS's own cumulative truncation indicator.
Hypothesis C (contraction): the plain-BP error follows the leading loop weights of the norm network (size-4
plaquettes); the loop-corrected error follows the weights of the largest computed loops (size 8, the tail of
the expansion). Connected correlations along the 4-site line through the pair are a crude state-side proxy.

For every run (L, D, eta, r) with an exact reference the script writes one row per output time
(points_L{L}.csv), the state of all proxies when the run first breaks each criterion (break_L{L}.csv),
single-threshold matching of the break times by each proxy (threshold_L{L}.csv), the half-cut spectrum at the
Clifford times n pi/2 where S0 = ln 2 exactly (clifford_L{L}.csv), and figures M1-M3 in report/figures.
Tolerances are those of report/D_report.md: |dF| <= 0.01, trace distance <= 0.02; rule thresholds
theta_tr = 1e-4, theta_bl = 7.5e-2 (pair rule).

  python scripts/mechanism_D.py --L 4 --D 2 4 8
  python scripts/mechanism_D.py --L 5 --D 4 8
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from compare_peps_exact import trace_distance  # noqa: E402  (same distance as the D tables)
from indicators_D import first_exceed  # noqa: E402
from table_D import PAT  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

F_TOL, TD_TOL = 0.01, 0.02
THETA_TR, THETA_BL = 1e-4, 7.5e-2
LN2 = float(np.log(2))
REGIONS = ("pair", "tri", "plaq", "line4")


# ----------------------------------------------------------------------------- helpers
def load_S0(L: int):
    z = np.load(ROOT / f"data/exact/agg_L{L}_hx0_J1_Phi+.npz", allow_pickle=True)
    return np.asarray(z["times"], float), np.asarray(z["S_half_mean_eta0"], float)


def x0_profile(lat: Lattice, eta_field: np.ndarray, times: np.ndarray, J=1.0) -> np.ndarray:
    """<X_i>(t) of the h_x = 0 evolution from the Bell pair + |+> product state (Heisenberg picture):
    cos(2 eta_i t) prod_{j ~ i} cos(2 J_ij t), 0 on the pair. J is a scalar or one coupling per bond."""
    a, b = lat.pair()
    if np.ndim(J) == 0:
        deg = np.array([lat.degree(s) for s in range(lat.N)], float)
        X0 = np.cos(2.0 * np.outer(times, eta_field)) * (np.cos(2.0 * J * times)[:, None] ** deg[None, :])
    else:
        X0 = np.cos(2.0 * np.outer(times, eta_field))
        for (i, j), Jk in zip(lat.bonds(), np.asarray(J, float)):
            c = np.cos(2.0 * Jk * times)
            X0[:, i] *= c
            X0[:, j] *= c
    X0[:, [a, b]] = 0.0
    return X0


def bond_entropy_baseline(lat: Lattice, Jb: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Simple-update bond entropies of the h_x = 0 evolution, (T, n_bonds): the spectrum of a bond outside the pair
    is (cos^2, sin^2)(J_k t) and the pair bond stays at ln 2 (tests/test_bond_disorder.py)."""
    c2 = np.cos(np.outer(times, Jb)) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        S0 = -(np.where(c2 > 0, c2 * np.log(c2), 0.0) + np.where(c2 < 1, (1 - c2) * np.log(1 - c2), 0.0))
    S0[:, lat.bonds().index(tuple(lat.pair()))] = LN2
    return S0


def _op4(P: np.ndarray, q: int) -> np.ndarray:
    mats = [np.eye(2)] * 4
    mats[q] = P
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


_Z = np.diag([1.0, -1.0])
_X = np.array([[0.0, 1.0], [1.0, 0.0]])


def connected(rho: np.ndarray, P: np.ndarray, i: int, j: int) -> np.ndarray:
    """|<P_i P_j> - <P_i><P_j>| over time for a stack of 4-qubit RDMs (T, 16, 16)."""
    Oi, Oj = _op4(P, i), _op4(P, j)
    e = lambda O: np.einsum("tij,ji->t", rho, O).real  # noqa: E731
    return np.abs(e(Oi @ Oj) - e(Oi) * e(Oj))


def needed_rank(p: np.ndarray, eps: float) -> float:
    """Smallest k with sum of the k largest Schmidt weights >= 1 - eps; NaN if the stored top-32 cannot resolve it."""
    p = np.sort(np.nan_to_num(np.asarray(p, float), nan=0.0))[::-1]
    c = np.cumsum(p)
    if c[-1] < 1.0 - eps:
        return np.nan
    return float(np.argmax(c >= 1.0 - eps) + 1)


def break_info(t: np.ndarray, bad: np.ndarray):
    """(last good time, first bad time, censored) for a boolean 'bad' series; NaNs must already be mapped."""
    idx = np.flatnonzero(bad)
    if idx.size == 0:
        return float(t[-1]), np.nan, True
    k = int(idx[0])
    return (float(t[k - 1]) if k > 0 else 0.0), float(t[k]), False


def at_time(df: pd.DataFrame, col: str, t: float) -> float:
    k = int(np.argmin(np.abs(df.t.values - t)))
    return float(df[col].values[k])


def nearest_dense_value(df: pd.DataFrame, col: str, t: float) -> float:
    d = df[df.dense.astype(bool)]
    if len(d) == 0:
        return np.nan
    k = int(np.argmin(np.abs(d.t.values - t)))
    return float(d[col].values[k])


# ----------------------------------------------------------------------------- one run
def analyse_run(L: int, D: int, eta: float, r: int, csv: Path, lat: Lattice, S0t, S0v, peps=None, exact=None):
    """One PEPS run against its exact reference. `peps` / `exact` override the on-site file locations
    (scripts/mechanism_bond.py passes the bond-disorder files and the per-realisation baseline S0)."""
    df = pd.read_csv(csv).sort_values("t").reset_index(drop=True)
    if peps is None:
        peps = ROOT / f"data/peps/L{L}_hx0.5_J1_Phi+_D{D}_dt0.025_g8/eta{eta:g}_r{r:04d}.npz"
    if exact is None:
        exact = ROOT / f"data/exact/L{L}_hx0.5_J1_Phi+/eta{eta:g}_r{r:04d}.npz"
    P, E = np.load(peps), np.load(exact)
    t = df.t.values
    tE = np.asarray(E["times"])
    assert np.allclose(t, tE), f"time grids differ: {csv}"
    assert np.allclose(P["eta_field"], E["eta_field"])
    meta = json.loads(str(P["meta"]))
    # internal indicators recomputed from the NPZ (older CSVs lack them)
    trunc_cum = np.cumsum(np.nan_to_num(P["trunc_sum"], nan=0.0))
    td_bl = np.array([trace_distance(P["bp_rho_pair"][k], P["loop_rho_pair"][k]) for k in range(len(t))])
    sizes = list(P["loop_sizes"])
    lw = P["loop_wmax"]
    out = pd.DataFrame({"L": L, "D": D, "eta": eta, "r": r, "t": t, "dense": df.dense.astype(bool).values,
                        "max_bond": P["max_bond"], "trunc_cum": trunc_cum, "trunc_max": P["trunc_max"], "td_bploop_pair": td_bl,
                        "loop_c": P["loop_c"], "bp_converged": P["bp_converged"]})
    for s in (4, 6, 7, 8):
        out[f"lw{s}"] = lw[:, sizes.index(s)] if s in sizes else np.nan
    # loop weights are computed every loop_every outputs: forward-fill a copy for time matching
    for s in (4, 8):
        out[f"lw{s}_ff"] = pd.Series(out[f"lw{s}"]).ffill().values
    for c in ["td_evo_pair", "td_evo_tri", "td_evo_plaq", "td_evo_line4", "dfef_ab", "dC_ab", "dS_half",
              "td_bp_pair", "td_loop_pair", "td_bp_tri", "td_loop_tri", "td_bp_plaq", "td_loop_plaq", "td_bp_line4", "td_loop_line4",
              "td_bptot_pair", "td_looptot_pair", "td_looptot_tri", "td_looptot_plaq", "td_looptot_line4",
              "bp_dfef_ab", "loop_dfef_ab", "loop_dC_ab", "bp_dC_ab"]:
        out[c] = df[c].values if c in df else np.nan
    # contraction-only fidelity errors (loop/BP fef vs dense fef of the same PEPS)
    out["con_dF_loop"] = np.abs(P["loop_fef_ab"] - P["fef_ab"])
    out["con_dF_bp"] = np.abs(P["bp_fef_ab"] - P["fef_ab"])
    # exact-side proxies
    S_half = np.asarray(E["S_half"], float)
    S0 = np.interp(t, S0t, S0v)
    dS = S_half - S0
    out["S_half"] = S_half
    out["S0"] = S0
    out["dS"] = dS
    out["dS_max"] = np.maximum.accumulate(dS)
    out["S_half_max"] = np.maximum.accumulate(S_half)
    bond_dis = meta.get("bond_W", 0.0) != 0.0
    Jb = np.asarray(E["J_bond"], float) if bond_dis else np.full(len(lat.bonds()), float(meta["J"]))
    X0 = x0_profile(lat, np.asarray(E["eta_field"], float), t, J=Jb if bond_dis else float(meta["J"]))
    dX = np.abs(np.asarray(E["X"]) - X0)
    out["dX_max"] = dX.max(1)
    out["dX_max_run"] = np.maximum.accumulate(dX.max(1))
    out["dX_rms"] = np.sqrt((dX ** 2).mean(1))
    rho4 = np.asarray(E["rho_line4"])
    out["czz3"] = connected(rho4, _Z, 0, 3)
    out["cxx3"] = connected(rho4, _X, 0, 3)
    out["czz2"] = np.maximum(connected(rho4, _Z, 0, 2), connected(rho4, _Z, 1, 3))
    out["cxx2"] = np.maximum(connected(rho4, _X, 0, 2), connected(rho4, _X, 1, 3))
    schm = np.asarray(E["schmidt"], float)
    out["R_1e2"] = [needed_rank(p, 1e-2) for p in schm]
    out["R_1e3"] = [needed_rank(p, 1e-3) for p in schm]
    out["schmidt_tail32"] = 1.0 - np.nan_to_num(schm, nan=0.0).sum(1)
    # PEPS dense-state entropy (where dense)
    out["S_half_peps"] = np.asarray(P["S_half"], float) if "S_half" in P.files else np.nan
    # bond filling from the simple-update spectra (runs from 2026-11-10): entropy of every bond, its excess over the
    # h_x = 0 closed form, and the weight of the D-th singular value; all are internal (no exact reference needed)
    bond_cols = []
    spec_src = P if "bond_spec" in P.files else None
    if spec_src is None:  # runs made before 2026-11-10: spectra recovered by scripts/bond_spectra.py (gates-only re-evolution)
        alt = ROOT / "data/peps/bondspec" / Path(peps).parent.name / Path(peps).name
        if alt.exists():
            spec_src = np.load(alt)
            assert np.allclose(spec_src["times"], t), f"bond-spectrum file on a different time grid: {alt}"
    if spec_src is not None:
        spec = np.asarray(spec_src["bond_spec"], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            Sb = -np.sum(np.where(spec > 0, spec * np.log(spec), 0.0), axis=2)
        dSb = Sb - bond_entropy_baseline(lat, Jb, t)
        out["bond_S_max"] = Sb.max(1)
        out["bond_fill_max"] = Sb.max(1) / np.log(D)
        out["bond_dS_max"] = dSb.max(1)
        out["bond_dS_mean"] = dSb.mean(1)
        out["bond_dS_max_run"] = np.maximum.accumulate(dSb.max(1))
        out["bond_dS_mean_run"] = np.maximum.accumulate(dSb.mean(1))
        out["bond_plast_max"] = spec[:, :, -1].max(1)
        bond_cols = ["bond_S_max", "bond_fill_max", "bond_dS_max_run", "bond_dS_mean_run", "bond_plast_max"]

    # ------------------------------------------------------------------ break table
    dense = out.dense.values
    nan_bad = lambda x: np.nan_to_num(np.asarray(x, float), nan=np.inf)  # noqa: E731
    rows = []

    def record(crit, sub_mask, bad):
        tt = t[sub_mask]
        tg, tb, cens = break_info(tt, bad)
        row = {"L": L, "D": D, "eta": eta, "r": r, "criterion": crit, "t_good": tg, "t_bad": tb, "censored": cens}
        for c in ["dS_max", "dS", "S_half", "S_half_max", "dX_max_run", "trunc_cum", "max_bond", "lw4_ff", "lw8_ff", "loop_c",
                  "czz3", "cxx3", "td_bploop_pair", "R_1e2", "R_1e3"] + bond_cols:
            row[f"{c}_good"] = at_time(out, c, tg)
            row[f"{c}_bad"] = at_time(out, c, tb) if not cens else np.nan
        return row

    # time-evolution error alone (dense points), pair criterion
    bad = (nan_bad(out.td_evo_pair[dense]) > TD_TOL) | (nan_bad(out.dfef_ab[dense]) > F_TOL)
    rows.append(record("evo_pair", dense, bad))
    # time-evolution error alone, full criterion (+C_ab, tri, plaq, line4)
    bad_all = bad | (nan_bad(out.dC_ab[dense]) > F_TOL)
    for reg in REGIONS[1:]:
        bad_all |= nan_bad(out[f"td_evo_{reg}"][dense]) > TD_TOL
    rows.append(record("evo_all", dense, bad_all))
    # contraction error alone (dense points): BP, loop
    rows.append(record("con_bp_pair", dense, (nan_bad(out.td_bp_pair[dense]) > TD_TOL) | (nan_bad(out.con_dF_bp[dense]) > F_TOL)))
    rows.append(record("con_loop_pair", dense, (nan_bad(out.td_loop_pair[dense]) > TD_TOL) | (nan_bad(out.con_dF_loop[dense]) > F_TOL)))
    rows.append(record("con_loop_plaq", dense, nan_bad(out.td_loop_plaq[dense]) > TD_TOL))
    # total (loop-corrected BP vs exact), pair and full criteria, all output times
    allm = np.ones(len(t), bool)
    bad_tot = (nan_bad(out.td_looptot_pair) > TD_TOL) | (nan_bad(out.loop_dfef_ab) > F_TOL)
    row = record("tot_loop_pair", allm, bad_tot)
    if not row["censored"]:
        tb = row["t_bad"]
        ev, co = nearest_dense_value(out, "td_evo_pair", tb), nearest_dense_value(out, "td_loop_pair", tb)
        evF, coF = nearest_dense_value(out, "dfef_ab", tb), nearest_dense_value(out, "con_dF_loop", tb)
        row.update({"evo_at_bad": ev, "con_at_bad": co, "evoF_at_bad": evF, "conF_at_bad": coF,
                    "channel": "evo" if (np.nan_to_num(ev) + np.nan_to_num(evF) / 2 >= np.nan_to_num(co) + np.nan_to_num(coF) / 2) else "con"})
    rows.append(row)
    bad_tot_all = bad_tot | (nan_bad(out.loop_dC_ab) > F_TOL)
    first_fail = {}
    for reg in REGIONS[1:]:
        b = nan_bad(out[f"td_looptot_{reg}"]) > TD_TOL
        bad_tot_all |= b
    row = record("tot_loop_all", allm, bad_tot_all)
    if not row["censored"]:
        k = int(np.argmin(np.abs(t - row["t_bad"])))
        fails = []
        if nan_bad(out.loop_dfef_ab)[k] > F_TOL:
            fails.append("F")
        if nan_bad(out.loop_dC_ab)[k] > F_TOL:
            fails.append("C")
        for reg in REGIONS:
            if nan_bad(out[f"td_looptot_{reg}"])[k] > TD_TOL:
                fails.append(reg)
        row["failed"] = "+".join(fails)
        # channel for the first failing region (largest trace-distance failure)
        reg = max(REGIONS, key=lambda rg: np.nan_to_num(out[f"td_looptot_{rg}"].values[k]))
        ev, co = nearest_dense_value(out, f"td_evo_{reg}", row["t_bad"]), nearest_dense_value(out, f"td_loop_{reg}", row["t_bad"])
        row.update({"region": reg, "evo_at_bad": ev, "con_at_bad": co, "channel": "evo" if np.nan_to_num(ev) >= np.nan_to_num(co) else "con"})
    rows.append(row)
    # rule (pair) predicted time, for reference
    rows.append({"L": L, "D": D, "eta": eta, "r": r, "criterion": "rule_pair",
                 "t_good": min(first_exceed(t, trunc_cum, THETA_TR), first_exceed(t, td_bl, THETA_BL)), "t_bad": np.nan, "censored": False})
    return out, rows


# ----------------------------------------------------------------------------- matching
def match_threshold(pts: pd.DataFrame, proxy: str, targets: dict, grid=None):
    """Single-threshold rule 'trust while proxy <= p': choose p minimising the mean |t_rule(p) - t_break| over runs.
    Returns (p*, mean abs residual, residual sd, per-run residuals dict)."""
    runs = {k: g.sort_values("t") for k, g in pts.groupby(["D", "eta", "r"]) if k in targets}
    if not runs:
        return None
    vals = pts[proxy].replace([np.inf, -np.inf], np.nan).dropna()
    vals = vals[vals > 0]
    if grid is None:
        grid = np.unique(np.quantile(vals, np.linspace(0.02, 0.995, 120)))
    best = None
    for p in grid:
        res = {k: first_exceed(g.t.values, g[proxy].values, p) - targets[k] for k, g in runs.items()}
        arr = np.array(list(res.values()))
        score = float(np.mean(np.abs(arr)))
        if best is None or score < best[1]:
            best = (float(p), score, float(arr.std()), res)
    return best


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--D", type=int, nargs="+", default=[8])
    ap.add_argument("--out", default=str(ROOT / "data/peps/mechanism"))
    ap.add_argument("--figdir", default=str(ROOT / "report/figures"))
    args = ap.parse_args()
    L = args.L
    lat = Lattice(L)
    S0t, S0v = load_S0(L)
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    pts, brk = [], []
    for D in args.D:
        for f in sorted(glob.glob(str(ROOT / f"data/peps/compare/L{L}_hx0.5_J1_Phi+_D{D}_dt0.025_g8_eta*_r*.csv"))):
            m = PAT.search(Path(f).stem)
            eta, r = float(m["eta"]), int(m["r"])
            o, rows = analyse_run(L, D, eta, r, Path(f), lat, S0t, S0v)
            pts.append(o); brk.extend(rows)
    pts = pd.concat(pts, ignore_index=True)
    brk = pd.DataFrame(brk)
    pts.to_csv(outdir / f"points_L{L}.csv", index=False)
    brk.to_csv(outdir / f"break_L{L}.csv", index=False)
    lines = [f"# 메커니즘 분석 L = {L} (scripts/mechanism_D.py)\n"]

    # --- check of the h_x = 0 closed form for <X_i> against the stored h_x = 0 run (eta = 4, r = 0 shares the landscape)
    try:
        z0 = np.load(ROOT / f"data/exact/agg_L{L}_hx0_J1_Phi+.npz", allow_pickle=True)
        ex = np.load(ROOT / f"data/exact/L{L}_hx0.5_J1_Phi+/eta4_r0000.npz")
        key = "X_mean_eta4"
        if key in z0.files:
            X0 = x0_profile(lat, np.asarray(ex["eta_field"], float), np.asarray(z0["times"], float))
            lines.append(f"h_x = 0 닫힌 식 ⟨X_i⟩ 대 저장된 h_x = 0 실행(η = 4, r = 0): 최대 편차 {np.max(np.abs(np.asarray(z0[key]) - X0)):.2e}\n")
    except Exception as e:  # pragma: no cover
        lines.append(f"(h_x = 0 ⟨X_i⟩ 대조 생략: {e})\n")

    # --- Spearman correlations over all points with t > 0
    lines.append("## 상관 (Spearman, 모든 (실행, 시각) 점, t > 0; 시간 증가와 조건 차이를 함께 반영)\n")
    lines.append("| D | 오차 | dS_max | S_half_max | dX_max_run | trunc_cum | lw4 | lw8 | loop_c | czz3 | n |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for D in args.D:
        sub = pts[(pts.D == D) & (pts.t > 0)]
        for err in ("td_evo_pair", "td_bp_pair", "td_loop_pair", "td_looptot_pair", "td_loop_plaq"):
            cells = []
            n = 0
            for pr in ("dS_max", "S_half_max", "dX_max_run", "trunc_cum", "lw4", "lw8", "loop_c", "czz3"):
                s = sub[[pr, err]].replace([np.inf, -np.inf], np.nan).dropna()
                n = max(n, len(s))
                cells.append(f"{spearmanr(s[pr], s[err]).statistic:+.2f}" if len(s) > 10 else "–")
            lines.append(f"| {D} | {err} | " + " | ".join(cells) + f" | {n} |")

    # --- break table summary
    lines.append("\n## 기준이 처음 깨질 때의 상태 (마지막 통과 시각의 값; 실현 평균 ± 표준편차; 변수값은 t = 10까지 깨지지 않은(검열) 실행 제외)\n")
    for crit in ("evo_pair", "evo_all", "con_bp_pair", "con_loop_pair", "con_loop_plaq", "tot_loop_pair", "tot_loop_all"):
        b = brk[brk.criterion == crit]
        lines.append(f"### {crit}\n")
        lines.append("| D | η | n | 검열 | t_good (전체) | t_good (검열 제외) | dS_max | S_half | dX_max_run | trunc_cum | lw4 | lw8 | loop_c | czz3 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for (D, eta), g in b.groupby(["D", "eta"]):
            gu = g[~g.censored.astype(bool)]

            def ms(c, fmt, h=gu):
                if h[c].notna().sum() > 1:
                    return f"{h[c].mean():{fmt}} ± {h[c].std():{fmt}}"
                return f"{h[c].mean():{fmt}}" if h[c].notna().any() else "–"
            lines.append(f"| {D} | {eta:g} | {len(g)} | {int(g.censored.sum())} | {ms('t_good', '.2f', g)} | {ms('t_good', '.2f')} | {ms('dS_max_good', '.2f')} | {ms('S_half_good', '.2f')} | "
                         f"{ms('dX_max_run_good', '.3f')} | {ms('trunc_cum_good', '.1e')} | {ms('lw4_ff_good', '.1e')} | {ms('lw8_ff_good', '.1e')} | {ms('loop_c_good', '.2f')} | {ms('czz3_good', '.3f')} |")
        if crit.startswith("tot") and "channel" in b:
            cnt = b[~b.censored].groupby(["D", "channel"]).size()
            lines.append("\n채널 (깨지는 시각에서 더 큰 오차): " + ", ".join(f"D={D} {ch}: {n}" for (D, ch), n in cnt.items()))
            if crit == "tot_loop_all" and "failed" in b:
                lines.append("처음 어긴 항목: " + ", ".join(f"{k}: {v}" for k, v in b[~b.censored].failed.value_counts().items()))
        lines.append("")

    # --- across-eta uniformity of the proxy value at the break (which variable gives a universal threshold?)
    lines.append("## 깨지는 순간의 변수값이 η에 걸쳐 얼마나 균일한가 (η별 평균의 변동계수; 작을수록 보편 문턱에 가깝다)\n")
    lines.append("(S_half의 running max는 ZZ 봉우리 L·ln 2에 고정되어 균일해 보일 뿐이므로 뺐다.)\n")
    lines.append("| D | 기준 | dS_max | S_half | dX_max_run | trunc_cum | lw4 | lw8 | n_runs(uncensored) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for crit in ("evo_pair", "evo_all", "con_bp_pair", "con_loop_pair", "con_loop_plaq", "tot_loop_all"):
        for D in args.D:
            b = brk[(brk.criterion == crit) & (brk.D == D) & (~brk.censored)]
            if len(b) < 3:
                continue
            cells = []
            for c in ("dS_max_good", "S_half_good", "dX_max_run_good", "trunc_cum_good", "lw4_ff_good", "lw8_ff_good"):
                per = b.groupby("eta")[c].mean()
                per = per[np.isfinite(per) & (per > 0)]
                cells.append(f"{per.std() / per.mean():.2f}" if len(per) > 1 and per.mean() > 0 else "–")
            lines.append(f"| {D} | {crit} | " + " | ".join(cells) + f" | {len(b)} |")

    # --- single-threshold matching of break times
    lines.append("\n## 단일 문턱 규칙으로 깨지는 시각을 맞추기 (p*: 평균 |t_rule − t_break| 최소; 잔차 = t_rule − t_break)\n")
    lines.append("| D | 기준 | 변수 | p* | 평균|잔차| | 잔차 sd | η별 평균 잔차 |")
    lines.append("|---|---|---|---|---|---|---|")
    thr_rows = []
    for crit, proxies in (("evo_pair", ("dS_max", "S_half_max", "dX_max_run", "trunc_cum")),
                          ("con_bp_pair", ("lw4_ff", "lw8_ff", "dS_max", "czz3", "cxx3")),
                          ("con_loop_pair", ("lw8_ff", "lw4_ff", "dS_max", "czz3")),
                          ("con_loop_plaq", ("lw8_ff", "lw4_ff", "dX_max_run", "dS_max")),
                          ("tot_loop_pair", ("dS_max", "trunc_cum", "lw8_ff"))):
        for D in args.D:
            b = brk[(brk.criterion == crit) & (brk.D == D) & (~brk.censored)]
            targets = {(D, row.eta, row.r): row.t_good for row in b.itertuples()}
            if len(targets) < 3:
                continue
            sub = pts[pts.D == D]
            for pr in proxies:
                best = match_threshold(sub, pr, targets)
                if best is None:
                    continue
                p, score, sd, res = best
                per = pd.Series(res).groupby(level=1).mean()
                thr_rows.append({"L": L, "D": D, "criterion": crit, "proxy": pr, "p_star": p, "mean_abs_resid": score, "resid_sd": sd, "n": len(res),
                                 **{f"resid_eta{e:g}": v for e, v in per.items()}})
                lines.append(f"| {D} | {crit} | {pr} | {p:.3g} | {score:.2f} | {sd:.2f} | " + ", ".join(f"η={e:g}: {v:+.2f}" for e, v in per.items()) + " |")
    pd.DataFrame(thr_rows).to_csv(outdir / f"threshold_L{L}.csv", index=False)

    # --- capacity rule: excess entanglement at the evo break per crossing bond and per ln D
    lines.append("\n## 용량 규칙: evo 깨짐 시각의 dS_max 를 (절단 가로지르는 bond 수 L_cut = L) × ln D 로 나눈 값 (검열 제외 실행)\n")
    lines.append("| D | η | n_unc | dS_max 평균 ± sd | dS_max / (L ln D) | 단일 문턱 p*(dS_max) / (L ln D) |")
    lines.append("|---|---|---|---|---|---|")
    cap_rows = []
    for D in args.D:
        b = brk[(brk.criterion == "evo_pair") & (brk.D == D) & (~brk.censored)]
        pstar = next((x["p_star"] for x in thr_rows if x["D"] == D and x["criterion"] == "evo_pair" and x["proxy"] == "dS_max"), np.nan)
        for eta, g in b.groupby("eta"):
            cap_rows.append({"L": L, "D": D, "eta": eta, "n_unc": len(g), "dS_break_mean": g.dS_max_good.mean(), "dS_break_sd": g.dS_max_good.std(),
                             "cap_ratio": g.dS_max_good.mean() / (L * np.log(D)), "p_star": pstar, "p_star_ratio": pstar / (L * np.log(D))})
            lines.append(f"| {D} | {eta:g} | {len(g)} | {g.dS_max_good.mean():.2f} ± {g.dS_max_good.std():.2f} | {g.dS_max_good.mean() / (L * np.log(D)):.2f} | {pstar / (L * np.log(D)):.2f} |")
        if len(b):
            lines.append(f"| {D} | 전체 | {len(b)} | {b.dS_max_good.mean():.2f} ± {b.dS_max_good.std():.2f} | {b.dS_max_good.mean() / (L * np.log(D)):.2f} | |")
    pd.DataFrame(cap_rows).to_csv(outdir / f"capacity_L{L}.csv", index=False)

    # --- overview table for the report
    lines.append("\n## 개요: 기준별 깨짐 시각 (실현 평균; 괄호 = t = 10까지 안 깨진 실행 수) 와 지배 채널\n")
    lines.append("| D | η | evo pair | con BP pair | con loop pair | con loop plaq | total pair (채널) | total 전체 (처음 어긴 항목) | 규칙(pair) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")

    def cell(crit, D, eta, extra=None):
        g = brk[(brk.criterion == crit) & (brk.D == D) & (brk.eta == eta)]
        if not len(g):
            return "–"
        s = f"{g.t_good.mean():.2f}" + (f" ({int(g.censored.sum())})" if g.censored.any() else "")
        if extra and extra in g and g[~g.censored][extra].notna().any():
            vc = g[~g.censored][extra].value_counts()
            s += " " + "/".join(f"{k}:{v}" for k, v in vc.items())
        return s
    for D in args.D:
        for eta in sorted(brk[brk.D == D].eta.unique()):
            lines.append(f"| {D} | {eta:g} | {cell('evo_pair', D, eta)} | {cell('con_bp_pair', D, eta)} | {cell('con_loop_pair', D, eta)} | {cell('con_loop_plaq', D, eta)} | "
                         f"{cell('tot_loop_pair', D, eta, 'channel')} | {cell('tot_loop_all', D, eta, 'failed')} | {cell('rule_pair', D, eta)} |")

    # --- Clifford times
    lines.append("\n## Clifford 시각 t = nπ/2 (격자 최근접점)의 반분할 스펙트럼: S_X = S_half − S0 (X가 만든 얽힘), 필요 랭크 R_ε (상위 32개로 해석 불가면 –)\n")
    cl = []
    for (D, eta, r), g in pts.groupby(["D", "eta", "r"]):
        g = g.sort_values("t")
        for n in range(1, 7):
            tn = n * np.pi / 2
            k = int(np.argmin(np.abs(g.t.values - tn)))
            row = {"L": L, "D": D, "eta": eta, "r": r, "n": n, "t": g.t.values[k], "S_half": g.S_half.values[k], "S_X": g.dS.values[k],
                   "R_1e2": g.R_1e2.values[k], "R_1e3": g.R_1e3.values[k], "max_bond": g.max_bond.values[k], "trunc_cum": g.trunc_cum.values[k]}
            dk = np.flatnonzero(g.dense.values)
            if dk.size:
                kd = dk[np.argmin(np.abs(g.t.values[dk] - tn))]
                if abs(g.t.values[kd] - tn) <= 0.05:
                    row["td_evo_pair"] = g.td_evo_pair.values[kd]; row["dfef_ab"] = g.dfef_ab.values[kd]
            cl.append(row)
    cl = pd.DataFrame(cl)
    cl.to_csv(outdir / f"clifford_L{L}.csv", index=False)
    Dref = max(args.D)
    sub = cl[cl.D == Dref]
    lines.append(f"(D = {Dref} 실행의 정확 참조에서; S_X·R은 D와 무관)\n")
    lines.append("(필요 랭크 R_ε는 저장된 상위 32개로는 대부분 해석 불가라 CSV에만 둔다.)\n")
    lines.append("| η | " + " | ".join(f"n={n} (t={n * np.pi / 2:.2f}) S_X / td_evo" for n in range(1, 7)) + " |")
    lines.append("|---|" + "---|" * 6)
    for eta, g in sub.groupby("eta"):
        cells = []
        for n in range(1, 7):
            h = g[g.n == n]
            tde = f"{h.td_evo_pair.mean():.1e}" if "td_evo_pair" in h and h.td_evo_pair.notna().any() else "–"
            cells.append(f"{h.S_X.mean():.2f} ± {h.S_X.std():.2f} / {tde}")
        lines.append(f"| {eta:g} | " + " | ".join(cells) + " |")

    # --- entanglement growth from the aggregated exact data (all realisations) and predicted evo break times
    agg = np.load(ROOT / f"data/exact/agg_L{L}_hx0.5_J1_Phi+.npz", allow_pickle=True)
    tagg = np.asarray(agg["times"], float)
    S0a = np.interp(tagg, S0t, S0v)
    lines.append("\n## 전체 실현 평균의 초과 얽힘 dS(t) = S_half − S0 (정확, agg 파일) 과 그것으로 예측한 evo 깨짐 시각\n")
    evo = brk[(brk.criterion == "evo_pair")]
    best_dS = {D: next((x for x in thr_rows if x["D"] == D and x["criterion"] == "evo_pair" and x["proxy"] == "dS_max"), None) for D in args.D}
    hdr = "| η | n_r | dS(t=1) | dS(2) | dS(5) | dS(10) | max dS | S_half(10) |" + "".join(f" t_pred(D={D}) | t_break(D={D}) |" for D in args.D if best_dS[D])
    lines.append(hdr); lines.append("|" + "---|" * (hdr.count("|") - 1))
    dS_curves = {}
    for eta in agg["etas"]:
        key = f"S_half_mean_eta{eta:g}"
        if key not in agg.files:
            continue
        Sm = np.asarray(agg[key], float); dSm = Sm - S0a
        dS_curves[float(eta)] = dSm
        nr = int(agg[f"nreal_eta{eta:g}"]) if f"nreal_eta{eta:g}" in agg.files else -1
        at = lambda x: dSm[int(np.argmin(np.abs(tagg - x)))]  # noqa: E731
        cells = f"| {eta:g} | {nr} | {at(1):.2f} | {at(2):.2f} | {at(5):.2f} | {at(10):.2f} | {dSm.max():.2f} | {Sm[-1]:.2f} |"
        for D in args.D:
            if not best_dS[D]:
                continue
            tp = first_exceed(tagg, np.maximum.accumulate(dSm), best_dS[D]["p_star"])
            tb = evo[(evo.D == D) & (evo.eta == eta)].t_good
            cells += f" {tp:.2f} | {tb.mean():.2f} ({int(tb.count())}) |" if len(tb) else " {:.2f} | – |".format(tp)
        lines.append(cells)

    # --- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figdir = Path(args.figdir); figdir.mkdir(parents=True, exist_ok=True)
        etas = sorted(dS_curves)
        cmap = plt.get_cmap("viridis")
        col = {e: cmap(i / max(1, len(etas) - 1)) for i, e in enumerate(etas)}
        # M1: dS(t) per eta with break markers; trunc_cum per eta
        fig, ax = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True)
        for e in etas:
            ax[0].plot(tagg, dS_curves[e], color=col[e], label=f"η = {e:g}")
            b = evo[(evo.D == Dref) & (evo.eta == e) & (~evo.censored)]
            if len(b):
                ax[0].plot(b.t_good, b.dS_max_good, "x", color=col[e], ms=8, mew=2)
        if best_dS[Dref]:
            ax[0].axhline(best_dS[Dref]["p_star"], color="k", ls="--", lw=1, label=f"dS* (D = {Dref})")
        ax[0].set_ylabel("dS = S_half − S0  (exact, mean over all realisations)")
        ax[0].set_title(f"L = {L}: excess half-cut entanglement dS(t); × = dS_max at the dense-PEPS pair break (D = {Dref})", fontsize=10)
        ax[0].legend(fontsize=8, ncol=2)
        for e in etas:
            g = pts[(pts.D == Dref) & (pts.eta == e)].groupby("t").trunc_cum.mean()
            ax[1].semilogy(g.index, g.values + 1e-16, color=col[e])
        ax[1].axhline(THETA_TR, color="k", ls="--", lw=1, label="θ_tr = 1e−4")
        ax[1].set_ylabel(f"cumulative truncation (PEPS D = {Dref})"); ax[1].set_xlabel("t J"); ax[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(figdir / f"M1_dS_vs_t_L{L}.png", dpi=150); plt.close(fig)
        # M2: scatter errors vs proxies
        fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
        sub = pts[(pts.D == Dref) & (pts.t > 0) & pts.dense]
        for e in etas:
            s = sub[sub.eta == e]
            ax[0].semilogy(s.dS_max, s.td_evo_pair + 1e-8, ".", ms=3, color=col[e], label=f"η = {e:g}")
            s4 = s[np.isfinite(s.lw4) & np.isfinite(s.td_bp_pair)]
            ax[1].loglog(s4.lw4 + 1e-12, s4.td_bp_pair + 1e-8, ".", ms=4, color=col[e])
            s8 = s[np.isfinite(s.lw8) & np.isfinite(s.td_loop_pair)]
            ax[2].loglog(s8.lw8 + 1e-12, s8.td_loop_pair + 1e-8, ".", ms=4, color=col[e])
        ax[0].axhline(TD_TOL, color="k", ls=":", lw=1); ax[1].axhline(TD_TOL, color="k", ls=":", lw=1); ax[2].axhline(TD_TOL, color="k", ls=":", lw=1)
        ax[0].set_xlabel("dS_max (exact)"); ax[0].set_ylabel("td_evo_pair (dense PEPS vs exact)"); ax[0].legend(fontsize=7, ncol=2)
        ax[1].set_xlabel("max |Z_l|, loops of size 4"); ax[1].set_ylabel("td_bp_pair (BP vs dense)")
        ax[2].set_xlabel("max |Z_l|, loops of size 8"); ax[2].set_ylabel("td_loop_pair (loop ≤ 8 vs dense)")
        fig.suptitle(f"L = {L}, D = {Dref}: error channels against their proposed controlling variables")
        fig.tight_layout(); fig.savefig(figdir / f"M2_scatter_L{L}_D{Dref}.png", dpi=150); plt.close(fig)
        # M3: (t, eta) map of dS with trust boundaries
        fig, ax = plt.subplots(figsize=(8, 4.5))
        M = np.array([dS_curves[e] for e in etas])
        im = ax.imshow(M, aspect="auto", origin="lower", extent=[tagg[0], tagg[-1], -0.5, len(etas) - 0.5], cmap="magma")
        ax.set_yticks(range(len(etas))); ax.set_yticklabels([f"{e:g}" for e in etas]); ax.set_ylabel("η"); ax.set_xlabel("t J")
        fig.colorbar(im, ax=ax, label="dS = S_half − S0 (exact, mean)")
        for crit, mk, lab in (("evo_pair", "x", "dense PEPS, pair"), ("tot_loop_pair", "o", "BP+loop vs exact, pair"), ("tot_loop_all", "s", "BP+loop vs exact, full")):
            b = brk[(brk.criterion == crit) & (brk.D == Dref)]
            ys, xs = [], []
            for i, e in enumerate(etas):
                g = b[b.eta == e]
                if len(g):
                    xs.append(g.t_good.mean()); ys.append(i)
            ax.plot(xs, ys, mk + "-", color="w" if mk != "s" else "c", mfc="none", ms=8, label=lab)
        if best_dS[Dref]:
            ax.contour(tagg, range(len(etas)), np.maximum.accumulate(M, axis=1), levels=[best_dS[Dref]["p_star"]], colors="lime", linewidths=1.2)
        ax.legend(fontsize=7, loc="lower right"); ax.set_title(f"L = {L}, D = {Dref}: trust boundaries (realisation means) on the dS map; green: dS_max = dS*", fontsize=10)
        fig.tight_layout(); fig.savefig(figdir / f"M3_map_L{L}_D{Dref}.png", dpi=150); plt.close(fig)
        lines.append(f"\n그림: report/figures/M1_dS_vs_t_L{L}.png, M2_scatter_L{L}_D{Dref}.png, M3_map_L{L}_D{Dref}.png")
    except Exception as e:  # pragma: no cover
        lines.append(f"\n(그림 생략: {e})")

    text = "\n".join(lines) + "\n"
    (outdir / f"summary_L{L}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

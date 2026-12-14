#!/usr/bin/env python
"""5x5, new landscapes r = 5..8 for the combined coupling + on-site disorder comparison (report/D_mix_plan5.md, predictions U1-U8).

W = 0.5, eta in {4, 16}, D = 8, with both pure edges on the SAME new landscapes (on-site only eta = 4, 16; coupling only W = 0.5):
20 new PEPS runs in data/peps_mix. Exact references: data/exact_mix (W > 0; h_x = 0.5 and the commuting limit h_x = 0) and the
step-C files data/exact (on-site only). The earlier 5x5 check (report/D_mix_plan3.md, scripts/mechanism_mix_L5.py, landscapes
r = 0..2) is not touched; its per-run table data/peps_mix/mechanism/perrun_L5.csv is read for the pooled seven-landscape tables.

Every run goes through the same per-run code as the earlier rounds (mechanism_mix2.run_record with L = 5). On 5x5 the dense PEPS
state exists only every 0.5 in time: the evolution-only and contraction-only break times are on a 0.5 grid, the total-error trust
times T_pair and T_all on the 0.05 grid. The statistical unit is the landscape (n = 4 new, 7 pooled); the 20 runs are not independent.

  --part seen : what was known before the runs (4x4 values on the same landscapes, 5x5 values on r 0..2) -> L5b_seen_*.csv, L5b_seen_summary.md
  --part dry  : the test code applied to the existing 5x5 runs of r 0..2 (stand-in data), written to scratch/dry_L5b/ and compared
                with the stored pred_L5.csv / perrun_L5.csv (run scratch/onsite_merged_L5.py first)
  --part test : the new runs -> data/peps_mix/mechanism/L5b_{perrun,points,break,map,paired,size,pooled,pred,verdicts,rules,cost}.csv, L5b_summary.md
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import mechanism_mix2 as m2  # noqa: E402
import mechanism_mix_L5 as m5  # noqa: E402
from mechanism_D import load_S0  # noqa: E402
from mechanism_mix import CRITS, RULE_NAMES, fmt, mse, read_rss  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D, W1 = 5, 8, 0.5
ETAS, RS_NEW, RS_OLD = (4.0, 16.0), (5, 6, 7, 8), (0, 1, 2)
XM, PM = ROOT / "data/exact_mix", ROOT / "data/peps_mix"
OUT = PM / "mechanism"
ORDERS = ("시간진화", "수축", "동시", "둘 다 검열")
GRID = [(0.0, 4.0), (0.0, 16.0), (W1, 0.0), (W1, 4.0), (W1, 16.0)]
FAMS = ("결합 + on-site", "결합만", "on-site만")

# ---- thresholds of the predictions (report/D_mix_plan5.md section 4); fixed before the runs
U1B_MIN_PASS, U1B_MAX_LOST = 2, 1     # eta = 16: mixed runs that never violate up to t = 10 (of 4); landscapes that pass on-site-only but break with coupling disorder
U1C_TOL = 1.0                         # |mean paired difference T_pair(0.5, 4) - T_pair(0, 4)|
U2_MIN4, U2_MIN16 = 1.0, 3.0          # mean paired difference T_pair(0.5, eta) - T_pair(0.5, 0) larger than this
U4B_RUNS, U4B_LATE = 1, 0.30          # on-site pair rule: at most this many late runs (of 20), none later than this
FILL_LO, FILL_HI = 0.52, 0.66         # group mean of the fullest-bond filling at the last passing dense time


def locate_new(W, eta, r):
    """All three families of the new landscapes live in the mix trees; the on-site-only exact reference is the step-C file."""
    name = f"eta{eta:g}_r{r:04d}"; wtag = f"_W{W:g}" if W > 0 else ""
    pdir = f"L{L}_hx0.5_J1_Phi+{wtag}_D{D}_dt0.025_g8"
    xroot = XM if W > 0 else ROOT / "data/exact"
    return {"csv": PM / "compare" / f"{pdir}_{name}.csv", "peps": PM / pdir / f"{name}.npz", "exact": xroot / f"L{L}_hx0.5_J1_Phi+{wtag}" / f"{name}.npz",
            "exact0": (XM / f"L{L}_hx0_J1_Phi+{wtag}" / f"{name}.npz") if W > 0 else None}


def records(rs, locate):
    m2.L = L; m2.locate = locate
    lat = Lattice(L); S0u = load_S0(L)
    recs, pts, brk, missing = [], [], [], []
    for W, eta in GRID:
        for r in rs:
            p = locate(W, eta, r)
            if not all(p[k] is None or p[k].exists() for k in ("csv", "peps", "exact", "exact0")):
                missing.append((W, eta, r)); continue
            rec, o, rows = m2.run_record(W, eta, r, lat, S0u)
            rec["family"] = m2.family(W, eta); recs.append(rec); pts.append(o); brk.extend(rows)
    return pd.DataFrame(recs), pts, brk, missing


def paired(R, rs, label):
    """Paired differences over the landscapes rs (mean, SE, range, 95 % interval from the t distribution)."""
    def get(W, eta, col):
        return R[np.isclose(R.W, W) & np.isclose(R.eta, eta) & R.r.isin(rs)].set_index("r")[col]
    rows = []
    for col in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "S5", "dS5", "A", "F155", "con_td_T3"):
        for eta in ETAS:
            comps = [("minus_onsite_only", get(W1, eta, col) - get(0.0, eta, col)), ("minus_bond_only", get(W1, eta, col) - get(W1, 0.0, col))]
            if col in ("t_tot_loop_pair", "t_tot_loop_all"):
                comps.append(("minus_midpoint", get(W1, eta, col) - 0.5 * (get(0.0, eta, col) + get(W1, 0.0, col))))
            for lab, d in comps:
                d = d.dropna(); m, s, n = mse(d.values); both_c = np.nan
                if col.startswith("t_") and lab != "minus_midpoint":
                    cc = "cens_" + col[2:]; ref = (0.0, eta) if lab == "minus_onsite_only" else (W1, 0.0)
                    both_c = int((get(W1, eta, cc).astype(bool) & get(ref[0], ref[1], cc).astype(bool)).sum())
                tq = float(stats.t.ppf(0.975, n - 1)) if n > 1 else np.nan
                rows.append({"sample": label, "quantity": col, "W": W1, "eta": eta, "comparison": lab, "mean_diff": m, "se": s, "n": n, "min": float(d.min()) if n else np.nan,
                             "max": float(d.max()) if n else np.nan, "both_censored": both_c, "ci95_lo": m - tq * s, "ci95_hi": m + tq * s})
    return pd.DataFrame(rows)


def mapping(R, rs, label):
    QUANT = (("t_tot_loop_pair", "cens_tot_loop_pair"), ("t_tot_loop_all", "cens_tot_loop_all"), ("t_evo_pair", "cens_evo_pair"), ("t_con_loop_pair", "cens_con_loop_pair"),
             ("A", None), ("S5", None), ("S0_5", None), ("dS5", None), ("F155", None), ("F0_155", None), ("con_td_T3", None))
    rows = []
    for W, eta in GRID:
        g = R[np.isclose(R.W, W) & np.isclose(R.eta, eta) & R.r.isin(rs)]
        row = {"sample": label, "W": W, "eta": eta, "n": len(g), "family": m2.family(W, eta)}
        for col, cen in QUANT:
            m, s, _ = mse(g[col]); row[col] = m; row[col + "_se"] = s
            if cen:
                row[col + "_censored"] = int(g[cen].astype(bool).sum())
        for k in ORDERS:
            row["order_" + k] = int((g.order == k).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def predictions(R, rs):
    """U1-U8 on the runs of the landscapes rs (all five grid points). Returns (items, verdicts)."""
    N = R[R.r.isin(rs)]; MAP = mapping(N, rs, "x"); PA = paired(N, rs, "x")
    mp = lambda W, eta: MAP[np.isclose(MAP.W, W) & np.isclose(MAP.eta, eta)].iloc[0]   # noqa: E731
    pa = lambda col, eta, lab: PA[(PA.quantity == col) & np.isclose(PA.eta, eta) & (PA.comparison == lab)].iloc[0]   # noqa: E731
    get = lambda W, eta, col: N[np.isclose(N.W, W) & np.isclose(N.eta, eta)].set_index("r")[col]   # noqa: E731
    n = len(rs); P = []
    add = lambda name, eta, value, ref, crit, holds, detail="": P.append({"prediction": name, "eta": eta, "value": value, "reference": ref, "criterion": crit, "holds": bool(holds), "detail": detail})   # noqa: E731
    for eta in ETAS:
        x = pa("t_tot_loop_pair", eta, "minus_midpoint")
        add("U1a", eta, x.mean_diff, 0.0, "mean T_pair above the midpoint of the two pure values", x.mean_diff > 0,
            f"mixed {mp(W1, eta).t_tot_loop_pair:.2f}, on-site only {mp(0.0, eta).t_tot_loop_pair:.2f}, coupling only {mp(W1, 0.0).t_tot_loop_pair:.2f}; SE of the paired difference {x.se:.2f}")
    cm, co = get(W1, 16.0, "cens_tot_loop_pair").astype(bool), get(0.0, 16.0, "cens_tot_loop_pair").astype(bool)
    npass, lost = int(cm.sum()), sorted(int(r) for r in cm.index[co & ~cm])
    add("U1b", 16.0, npass, U1B_MIN_PASS, f"at least {U1B_MIN_PASS} of {n} mixed runs never violate up to t = 10, and at most {U1B_MAX_LOST} landscape passes on-site-only but breaks with coupling disorder",
        npass >= U1B_MIN_PASS and len(lost) <= U1B_MAX_LOST, f"on-site only passes {int(co.sum())} of {n}; passes on-site-only but breaks with coupling disorder: landscapes {lost}")
    x = pa("t_tot_loop_pair", 4.0, "minus_onsite_only")
    add("U1c", 4.0, x.mean_diff, U1C_TOL, f"|mean paired difference to on-site only| <= {U1C_TOL}", abs(x.mean_diff) <= U1C_TOL + 1e-9,
        f"SE {x.se:.2f}; 95% [{x.ci95_lo:+.2f}, {x.ci95_hi:+.2f}]; per landscape {x['min']:+.2f} .. {x['max']:+.2f}")
    for eta, thr in ((4.0, U2_MIN4), (16.0, U2_MIN16)):
        x = pa("t_tot_loop_pair", eta, "minus_bond_only")
        add("U2", eta, x.mean_diff, thr, f"mean paired difference to coupling only > {thr}", x.mean_diff > thr, f"SE {x.se:.2f}; per landscape {x['min']:+.2f} .. {x['max']:+.2f}")
    a4, a16, a0 = mp(W1, 4.0).A, mp(W1, 16.0).A, mp(W1, 0.0).A
    add("U3", np.nan, a16, 0.5 * a0, "A(0.5,16) < A(0.5,4) and A(0.5,16) <= A(0.5,0)/2", a16 < a4 and a16 <= 0.5 * a0, f"A(0.5, 0 / 4 / 16) = {a0:.3f} / {a4:.3f} / {a16:.3f}")
    unc = N[~N.cens_tot_loop_pair.astype(bool)]
    det = lambda nm: (f"smallest margin among the {len(unc)} runs that end before t = 10: {unc['margin_' + nm].min():+.2f}" if len(unc) else "no run ends before t = 10")   # noqa: E731
    nlp = int(N.late_primary.astype(bool).sum()); late0 = N[N.late_R0.astype(bool)]; ml0 = float((-late0.margin_R0).max()) if len(late0) else 0.0
    add("U4a", np.nan, nlp, 0, f"primary rule never later than T_pair ({len(N)} runs)", nlp == 0, det("primary"))
    add("U4b", np.nan, len(late0), U4B_RUNS, f"on-site pair rule late in at most {U4B_RUNS} of {len(N)} runs and never by more than {U4B_LATE}", len(late0) <= U4B_RUNS and ml0 <= U4B_LATE + 1e-9,
        f"largest lateness {ml0:.2f}; " + det("R0"))
    for nm, fam in (("U5a", "결합 + on-site"), ("U5b", "결합만")):
        g = N[N.family == fam]; nc = int((g.order == "수축").sum())
        add(nm, np.nan, nc, 0, f"contraction breaks before evolution in none of the {len(g)} runs of '{fam}' (0.5 grid)", nc == 0, " / ".join(f"{o} {int((g.order == o).sum())}" for o in ORDERS))
    for eta in ETAS:
        x = pa("t_tot_loop_all", eta, "minus_midpoint")
        add("U6", eta, x.mean_diff, 0.0, "mean T_all above the midpoint of the two pure values", x.mean_diff > 0,
            f"mixed {mp(W1, eta).t_tot_loop_all:.2f}, on-site only {mp(0.0, eta).t_tot_loop_all:.2f}, coupling only {mp(W1, 0.0).t_tot_loop_all:.2f}")
    A4 = pd.read_csv(OUT / "allruns_L4_r0-9.csv"); A4 = A4[A4.r.isin(rs)]
    for nm, W in (("U7a", W1), ("U7b", 0.0)):
        g4 = A4[np.isclose(A4.W, W) & np.isclose(A4.eta, 4.0)].set_index("r").t_tot_loop_pair; d = (get(W, 4.0, "t_tot_loop_pair") - g4).dropna(); m, s, _ = mse(d.values)
        add(nm, 4.0, m, 0.0, f"mean of T_pair(5x5) - T_pair(4x4) on the same landscapes > 0 ({m2.family(W, 4.0)})", m > 0, f"SE {s:.2f}; per landscape {d.min():+.2f} .. {d.max():+.2f}")
    ng = 0; bad = []
    for W, eta in GRID:
        g = N[np.isclose(N.W, W) & np.isclose(N.eta, eta)]; u = g[~g.cens_evo_pair.astype(bool)]
        if len(u) >= 2:
            ng += 1; v = float(u.tg_bond_fill_max_good.mean())
            if not (FILL_LO <= v <= FILL_HI):
                bad.append(f"W={W:g}, eta={eta:g}: {v:.3f}")
    add("U8", np.nan, len(bad), 0, f"group means of the fullest-bond filling at the last passing dense time within {FILL_LO}-{FILL_HI} (groups with at least 2 broken runs)", ng > 0 and not bad,
        f"{ng} eligible groups; outside: {bad if bad else 'none'}")
    PR = pd.DataFrame(P)
    V = PR.groupby("prediction", sort=False).holds.agg(["all", "sum", "size"]).reset_index().rename(columns={"all": "holds", "sum": "n_hold", "size": "n_items"})
    return PR, V, MAP, PA


def size_table(R, rs):
    A4 = pd.read_csv(OUT / "allruns_L4_r0-9.csv"); A4 = A4[A4.r.isin(rs)]; rows = []
    for W, eta in GRID:
        g4 = A4[np.isclose(A4.W, W) & np.isclose(A4.eta, eta)].set_index("r"); g5 = R[np.isclose(R.W, W) & np.isclose(R.eta, eta) & R.r.isin(rs)].set_index("r")
        for col in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "A", "S5", "dS5", "F155"):
            d = (g5[col] - g4[col]).dropna(); m, s, n = mse(d.values); both_c = np.nan
            if col.startswith("t_"):
                cc = "cens_" + col[2:]; both_c = int((g5[cc].astype(bool) & g4[cc].astype(bool)).sum())
            rows.append({"family": m2.family(W, eta), "W": W, "eta": eta, "quantity": col, "L5": float(g5[col].mean()), "L4": float(g4[col].mean()), "mean_diff": m, "se": s, "n": n,
                         "min": float(d.min()), "max": float(d.max()), "both_censored": both_c})
    return pd.DataFrame(rows)


def rules_table(N):
    rr = []
    for fam in FAMS + ("전체",):
        g = N if fam == "전체" else N[N.family == fam]; unc = g[~g.cens_tot_loop_pair.astype(bool)]
        for nm, lab in RULE_NAMES:
            late = g[g[f"late_{nm}"].astype(bool)]; full = g[g[f"t_{nm}"] >= 10.0 - 1e-9]
            rr.append({"family": fam, "rule": nm, "label": lab, "n_runs": len(g), "n_late": len(late), "max_lateness": float((-late[f"margin_{nm}"]).max()) if len(late) else 0.0,
                       "n_rule_to_tmax": len(full), "n_rule_to_tmax_actual_censored": int(full.cens_tot_loop_pair.astype(bool).sum()), "t_rule_median": float(g[f"t_{nm}"].median()), "t_rule_min": float(g[f"t_{nm}"].min()),
                       "n_actual_uncensored": len(unc), "margin_unc_min": float(unc[f"margin_{nm}"].min()) if len(unc) else np.nan, "margin_unc_median": float(unc[f"margin_{nm}"].median()) if len(unc) else np.nan,
                       "margin_unc_max": float(unc[f"margin_{nm}"].max()) if len(unc) else np.nan, "max_dF_within": float(g[f"max_dF_within_{nm}"].max()), "max_td_within": float(g[f"max_td_within_{nm}"].max()),
                       "n_late_landscapes": int(late.r.nunique())})
    return pd.DataFrame(rr)


def cost_table(N, tag):
    rss = read_rss(PM / f"logs/rss_{tag}.log"); cost = N[["family", "W", "eta", "r", "wall_hours"]].copy(); info = {}
    if len(rss):
        pk = (rss.groupby(["W", "eta", "r"]).kB.max() / 2 ** 20).rename("peak_GiB").reset_index(); ns = rss.groupby(["W", "eta", "r"]).size().rename("n_samples").reset_index()
        cost = cost.merge(pk, on=["W", "eta", "r"], how="left").merge(ns, on=["W", "eta", "r"], how="left")
    lp = PM / f"logs/rss_{tag}.log"
    if lp.exists():
        av = [(m.group(1), int(m.group(2)) / 2 ** 20, int(m.group(3))) for m in re.finditer(r"(\S+) system MemAvailable_kB (\d+) nproc (\d+)", lp.read_text())]
        if av:
            k = int(np.argmin([a[1] for a in av])); info.update(avail_min_GiB=av[k][1], avail_min_utc=av[k][0], avail_min_nproc=av[k][2], n_avail_samples=len(av))
    lg = PM / f"logs/{tag}.log"
    if lg.exists():
        txt = lg.read_text()
        for key, pat in (("start", "start on"), ("exact_done", "exact done"), ("peps_done", "PEPS runs done"), ("all_done", "ALL DONE")):
            m = re.search(r"\[(\S+)\] [^\n]*" + pat, txt)
            if m:
                info[key] = m.group(1)
        info["n_failed"] = len(re.findall(r"^(FAILED|compare failed|missing PEPS file)", txt, flags=re.M))
        info["exact_wall"] = [float(v) for v in re.findall(r"hx0\.5 [^\n]*wall ([\d.]+)s", txt)]; info["exact0_wall"] = [float(v) for v in re.findall(r"hx0 [^\n]*wall ([\d.]+)s", txt)]
    return cost, info


def seen():
    """What is known before the runs: the 4x4 values on the landscapes r 5..8 and the 5x5 values on r 0..2."""
    OUT.mkdir(parents=True, exist_ok=True)
    A4 = pd.read_csv(OUT / "allruns_L4_r0-9.csv"); a = A4[A4.r.isin(RS_NEW)]; P5 = pd.read_csv(OUT / "perrun_L5.csv")
    rows = []
    for src, T, rs, lab in ((a, "4x4", RS_NEW, "4x4, landscapes r 5..8"), (P5, "5x5", RS_OLD, "5x5, landscapes r 0..2")):
        for W, eta in GRID:
            g = src[np.isclose(src.W, W) & np.isclose(src.eta, eta) & src.r.isin(rs)].sort_values("r")
            for col, cen in (("t_tot_loop_pair", "cens_tot_loop_pair"), ("t_tot_loop_all", "cens_tot_loop_all")):
                m, s, _ = mse(g[col])
                rows.append({"lattice": T, "sample": lab, "family": m2.family(W, eta), "W": W, "eta": eta, "quantity": col, "mean": m, "se": s, "n": len(g), "censored": int(g[cen].astype(bool).sum()),
                             "per_landscape": " ".join(f"{v:.2f}{'*' if c else ''}" for v, c in zip(g[col], g[cen].astype(bool)))})
    S = pd.DataFrame(rows); S.to_csv(OUT / "L5b_seen_values.csv", index=False)
    pa4 = paired(a.assign(family=[m2.family(W, e) for W, e in zip(a.W, a.eta)]), RS_NEW, "4x4 r 5..8"); pa5 = paired(P5, RS_OLD, "5x5 r 0..2")
    PA = pd.concat([pa4, pa5], ignore_index=True); PA.to_csv(OUT / "L5b_seen_paired.csv", index=False)
    ru5 = rules_table(P5[P5.r.isin(RS_OLD) & ~((P5.W == 0) & (P5.eta == 0))]); ru5.to_csv(OUT / "L5b_seen_rules_L5_r0-2.csv", index=False)
    lines = ["# 5×5 새 지형(r 5..8) 계산 전에 알던 값 (scripts/mechanism_mix_L5b.py --part seen)\n", "값 뒤의 *는 t = 10까지 기준을 지킨 실행.\n",
             "| 격자와 지형 | 계열 | W | η | 양 | 평균 ± SE (끝까지 통과) | 지형별 |", "|---|---|---|---|---|---|---|"]
    for x in S.itertuples():
        lines.append(f"| {x.sample} | {x.family} | {x.W:g} | {x.eta:g} | {'T_pair' if x.quantity == 't_tot_loop_pair' else 'T_all'} | {fmt(x.mean, x.se, 2)}" + (f" ({x.censored})" if x.censored else "") + f" | {x.per_landscape} |")
    lines += ["", "| 표본 | 양 | η | 비교 | 짝지은 차이 평균 ± SE [지형별 최소, 최대] |", "|---|---|---|---|---|"]
    for x in PA[PA.quantity.isin(["t_tot_loop_pair", "t_tot_loop_all"])].itertuples():
        lines.append(f"| {x.sample} | {'T_pair' if x.quantity == 't_tot_loop_pair' else 'T_all'} | {x.eta:g} | {x.comparison} | {fmt(x.mean_diff, x.se, 2, sign=True)} [{x.min:+.2f}, {x.max:+.2f}] |")
    lines += ["", "5×5, 지형 r 0..2의 15건(세 계열)에서 규칙이 늦은 실행: " + "; ".join(f"{x.label} {x.n_late}/{x.n_runs}" for x in ru5[ru5.family == "전체"].itertuples()) + "."]
    text = "\n".join(lines) + "\n"; (OUT / "L5b_seen_summary.md").write_text(text); print(text)


def run(rs, locate, outdir, tag, label, pooled_with=None):
    outdir.mkdir(parents=True, exist_ok=True)
    R, pts, brk, missing = records(rs, locate)
    if not len(R):
        raise SystemExit(f"no runs found; missing {missing}")
    R.to_csv(outdir / "L5b_perrun.csv", index=False); pd.concat(pts, ignore_index=True).to_csv(outdir / "L5b_points.csv", index=False); pd.DataFrame(brk).to_csv(outdir / "L5b_break.csv", index=False)
    PR, V, MAP, PA = predictions(R, rs)
    MAP = MAP.assign(sample=label); PA = PA.assign(sample=label)
    SZ = size_table(R, rs); RU = rules_table(R); cost, info = cost_table(R, tag)
    pooled = None
    if pooled_with is not None:
        ALL = pd.concat([pooled_with[pooled_with.r.isin(RS_OLD) & ~((pooled_with.W == 0) & (pooled_with.eta == 0))], R], ignore_index=True); rs_all = tuple(RS_OLD) + tuple(rs)
        pooled = (mapping(ALL, rs_all, "pooled r 0..2 + new"), paired(ALL, rs_all, "pooled r 0..2 + new"))
        pd.concat([MAP, pooled[0]], ignore_index=True).to_csv(outdir / "L5b_map.csv", index=False); pd.concat([PA, pooled[1]], ignore_index=True).to_csv(outdir / "L5b_paired.csv", index=False)
        pooled[1].to_csv(outdir / "L5b_pooled.csv", index=False)
    else:
        MAP.to_csv(outdir / "L5b_map.csv", index=False); PA.to_csv(outdir / "L5b_paired.csv", index=False)
    SZ.to_csv(outdir / "L5b_size.csv", index=False); PR.to_csv(outdir / "L5b_pred.csv", index=False); V.to_csv(outdir / "L5b_verdicts.csv", index=False)
    RU.to_csv(outdir / "L5b_rules.csv", index=False); cost.to_csv(outdir / "L5b_cost.csv", index=False)
    mp = lambda W, eta: MAP[np.isclose(MAP.W, W) & np.isclose(MAP.eta, eta)].iloc[0]   # noqa: E731
    n = len(rs)
    lines = [f"# 결합 + on-site 무질서: 5×5의 지형 {', '.join(str(r) for r in rs)} (W = {W1:g}, η = 4·16과 두 변, D = {D}; scripts/mechanism_mix_L5b.py; 계획과 사전 예측 report/D_mix_plan5.md)\n",
             f"실행 {len(R)}건" + (f"; **누락 {missing}**" if missing else "") + f". 표의 값은 지형 {n}개의 평균 ± 표준오차; 괄호 = t = 10까지 기준을 지킨 실행 수. 시간진화·수축의 깨짐 시각은 0.5 격자, T_pair·T_all은 0.05 격자. 독립 단위는 지형이다.\n",
             f"새 실행에서 loop 보정이 정의되지 않은 출력 시각: 쌍 RDM {int(R.n_loop_failed_pair.sum())}개, 네 영역 중 하나라도 {int(R.n_loop_failed_any.sum())}개({int((R.n_loop_failed_any > 0).sum())}개 실행); "
             f"정의되지 않은 값만으로 첫 위반이 정해진 실행: 쌍 기준 {int(R.tpair_first_violation_undefined.sum())}건, 4-사이트 포함 기준 {int(R.tall_first_violation_undefined.sum())}건. BP 미수렴 {int(R.n_bp_unconverged.sum())}개. "
             f"h_x = 0에서 on-site 장이 쌍 fidelity를 바꾸지 않음: 최대 차이 {np.nanmax(R.hx0_field_effect.values):.1e}.\n"]
    for col, title, nd, cen in (("t_tot_loop_pair", "쌍 신뢰 시각 T_pair", 2, True), ("t_tot_loop_all", "4-사이트 포함 신뢰 시각 T_all", 2, True), ("t_evo_pair", "시간진화 오차의 깨짐 시각 (쌍; 0.5 격자)", 2, True),
                                ("t_con_loop_pair", "loop 보정 수축 오차의 깨짐 시각 (쌍; 0.5 격자)", 2, True), ("con_td_T3", "loop 보정 쌍 수축 오차, t ≤ 3의 dense 시각 최댓값", 4, False),
                                ("A", "교환 극한과의 차이 A (정확 계산)", 3, False), ("F155", "쌍 fidelity F(1.55) (정확 계산)", 3, False), ("F0_155", "교환 극한 F0(1.55)", 3, False), ("S5", "반분할 엔트로피 S_half(5) (정확 계산)", 2, False)):
        lines += [f"## {title}\n", "| 계열 | W | η | 평균 ± SE |", "|---|---|---|---|"]
        for W, eta in GRID:
            x = mp(W, eta); c = f" ({int(x[col + '_censored'])})" if cen and x.get(col + "_censored", 0) else ""
            lines.append(f"| {m2.family(W, eta)} | {W:g} | {eta:g} | {fmt(x[col], x[col + '_se'], nd)}{c} |")
        lines.append("")
    lines += ["## 지형별 값 (* = t = 10까지 기준을 지킴)\n", "| 양 | 계열 | W | η | " + " | ".join(f"r = {r}" for r in rs) + " |", "|---|---|---|---|" + "---|" * n]
    for col, cen, nm in (("t_tot_loop_pair", "cens_tot_loop_pair", "T_pair"), ("t_tot_loop_all", "cens_tot_loop_all", "T_all"), ("t_primary", None, "주 규칙 시각"), ("t_R0", None, "on-site 쌍 규칙 시각")):
        for W, eta in GRID:
            g = R[np.isclose(R.W, W) & np.isclose(R.eta, eta)].set_index("r")
            lines.append(f"| {nm} | {m2.family(W, eta)} | {W:g} | {eta:g} | " + " | ".join((f"{g[col][r]:.2f}" + ("*" if (cen and bool(g[cen][r])) else "")) if r in g.index else "–" for r in rs) + " |")
    names = {"t_tot_loop_pair": "T_pair", "t_tot_loop_all": "T_all", "t_evo_pair": "시간진화 (쌍)", "t_con_loop_pair": "수축 loop (쌍)", "S5": "S_half(5)", "dS5": "dS(5)", "A": "A", "F155": "F(1.55)", "con_td_T3": "수축 오차 t ≤ 3"}
    def ptab(PX, title):
        out = ["", f"## {title}\n", "| 양 | 비교 | η = 4 | η = 16 |", "|---|---|---|---|"]
        for col in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "A", "F155", "con_td_T3"):
            nd = 2 if col.startswith("t_") else (3 if col in ("A", "F155") else 4)
            for lab, txt in (("minus_onsite_only", "− on-site만"), ("minus_bond_only", "− 결합만")) + ((("minus_midpoint", "− 중간값"),) if col in ("t_tot_loop_pair", "t_tot_loop_all") else ()):
                cells = []
                for eta in ETAS:
                    x = PX[(PX.quantity == col) & np.isclose(PX.eta, eta) & (PX.comparison == lab)].iloc[0]
                    cells.append(f"{fmt(x.mean_diff, x.se, nd, sign=True)}; 95% [{x.ci95_lo:+.{nd}f}, {x.ci95_hi:+.{nd}f}]; 지형별 [{x['min']:+.{nd}f}, {x['max']:+.{nd}f}]" + (f" {{{int(x.both_censored)}}}" if np.isfinite(x.both_censored) and x.both_censored else ""))
                out.append(f"| {names[col]} | {txt} | " + " | ".join(cells) + " |")
        return out
    lines += ptab(PA, f"같은 지형의 짝지은 차이, 새 지형 {n}개 (평균 ± SE; 95% 구간은 t 분포; 중괄호 = 두 쪽이 다 끝까지 통과한 지형 수)")
    if pooled is not None:
        pm = pooled[0]
        lines += ptab(pooled[1], f"같은 지형의 짝지은 차이, 지형 {len(RS_OLD) + n}개를 합쳐서 (r 0..2는 앞선 확인의 실행)")
        lines += ["", f"## 지형 {len(RS_OLD) + n}개를 합친 평균\n", "| 계열 | W | η | T_pair | T_all |", "|---|---|---|---|---|"]
        for x in pm.itertuples():
            lines.append(f"| {x.family} | {x.W:g} | {x.eta:g} | {fmt(x.t_tot_loop_pair, x.t_tot_loop_pair_se, 2)}" + (f" ({int(x.t_tot_loop_pair_censored)})" if x.t_tot_loop_pair_censored else "")
                         + f" | {fmt(x.t_tot_loop_all, x.t_tot_loop_all_se, 2)}" + (f" ({int(x.t_tot_loop_all_censored)})" if x.t_tot_loop_all_censored else "") + " |")
    lines += ["", f"## 5×5 − 4×4, 같은 지형 (평균 ± SE; 대괄호 = 지형별 최소·최대; 중괄호 = 두 격자 모두 끝까지 통과한 지형 수)\n", "| 계열 | W | η | 양 | 5×5 | 4×4 | 차이 |", "|---|---|---|---|---|---|---|"]
    for x in SZ[SZ.quantity.isin(["t_tot_loop_pair", "t_tot_loop_all", "A", "F155"])].itertuples():
        nd = 3 if x.quantity in ("A", "F155") else 2
        lines.append(f"| {x.family} | {x.W:g} | {x.eta:g} | {names[x.quantity]} | {x.L5:.{nd}f} | {x.L4:.{nd}f} | {fmt(x.mean_diff, x.se, nd, sign=True)} [{x.min:+.{nd}f}, {x.max:+.{nd}f}]" + (f" {{{int(x.both_censored)}}}" if np.isfinite(x.both_censored) and x.both_censored else "") + " |")
    lines += ["", "## 사전 예측의 대조 (계획서 4절; 정식 검정이 아니다; 여러 예측을 보정하지 않았다)\n", "| 예측 | η | 기준 | 값 | 기준값 | 맞음 | 비고 |", "|---|---|---|---|---|---|---|"]
    for x in PR.itertuples():
        e = "–" if not np.isfinite(x.eta) else f"{x.eta:g}"
        lines.append(f"| {x.prediction} | {e} | {x.criterion} | {x.value:.3f} | {x.reference:.3f} | {'예' if x.holds else '**아니오**'} | {x.detail} |")
    lines.append("\n예측별 판정: " + "; ".join(f"{x.prediction} {'맞음' if x.holds else '어긋남'} ({int(x.n_hold)}/{int(x.n_items)})" for x in V.itertuples()) + f". 맞은 예측 {int(V.holds.sum())}/{len(V)}.")
    lines += ["", "## 규칙 (문턱 그대로) 대 측정한 쌍 신뢰 시각\n", "| 계열 | 규칙 | 늦은 실행 (가장 늦은 정도; 늦은 지형 수) | 규칙이 t = 10까지 통과 (그중 실제로도 통과) | 규칙 시각 중앙값 [최소] | 여유 = 실제 − 규칙 (실제가 10 전에 끝난 실행): 최소 / 중앙값 / 최대 | 규칙 시각 안의 실제 오차: 최대 \\|ΔF\\| / 거리 |", "|---|---|---|---|---|---|---|"]
    for x in RU.itertuples():
        lines.append(f"| {x.family} | {x.label} | {x.n_late} / {x.n_runs} ({x.max_lateness:.2f}; {x.n_late_landscapes}) | {x.n_rule_to_tmax} ({x.n_rule_to_tmax_actual_censored}) | {x.t_rule_median:.2f} [{x.t_rule_min:.2f}] | "
                     + (f"{x.margin_unc_min:+.2f} / {x.margin_unc_median:+.2f} / {x.margin_unc_max:+.2f} (n {x.n_actual_uncensored})" if x.n_actual_uncensored else "– (n 0)") + f" | {x.max_dF_within:.4f} / {x.max_td_within:.4f} |")
    lines += ["", "## 깨지는 시각의 지표 (PEPS 상태의 쌍 기준이 마지막으로 통과한 dense 시각; 끝까지 통과한 실행 제외)\n", "| 계열 | W | η | 깨진 실행 | 그 시각 | 가장 찬 bond의 채움 S_k / ln D: 평균 [최소, 최대] |", "|---|---|---|---|---|---|"]
    for W, eta in GRID:
        g = R[np.isclose(R.W, W) & np.isclose(R.eta, eta)]; u = g[~g.cens_evo_pair.astype(bool)]
        if len(u):
            lines.append(f"| {m2.family(W, eta)} | {W:g} | {eta:g} | {len(u)} / {len(g)} | {u.t_evo_pair.mean():.2f} | {u.tg_bond_fill_max_good.mean():.3f} [{u.tg_bond_fill_max_good.min():.3f}, {u.tg_bond_fill_max_good.max():.3f}] |")
        else:
            lines.append(f"| {m2.family(W, eta)} | {W:g} | {eta:g} | 0 / {len(g)} | – | – (끝까지 통과한 실행의 최댓값 {g.fill_max_all_t.min():.3f}–{g.fill_max_all_t.max():.3f}) |")
    lines += ["", "## 비용\n"]
    if info.get("start"):
        lines.append(f"드라이버(UTC): 시작 {info.get('start')}, 정확 계산 끝 {info.get('exact_done')}, PEPS 끝 {info.get('peps_done')}, 비교까지 끝 {info.get('all_done')}; 로그의 실패 줄 {info.get('n_failed')}개. "
                     + (f"정확 계산 실행당 {min(info['exact_wall']):.0f}–{max(info['exact_wall']):.0f} s (h_x = 0.5, {len(info['exact_wall'])}건), {min(info['exact0_wall']):.0f}–{max(info['exact0_wall']):.0f} s (h_x = 0, {len(info['exact0_wall'])}건)." if info.get("exact_wall") and info.get("exact0_wall") else "") + "\n")
    lines.append(f"PEPS 실행당 벽시계 시간: " + "; ".join(f"{fam} {g.wall_hours.min():.2f}–{g.wall_hours.max():.2f} h ({len(g)}건)" for fam, g in cost.groupby("family")) + f"; 합 {cost.wall_hours.sum():.1f} 프로세스·시간.\n")
    if "peak_GiB" in cost and cost.peak_GiB.notna().any():
        lines.append(f"프로세스별 최대 상주 메모리(VmHWM 표본의 최댓값; kB는 1024 바이트): {cost.peak_GiB.min():.1f}–{cost.peak_GiB.max():.1f} GiB (표본이 있는 {int(cost.peak_GiB.notna().sum())}건).")
    if "avail_min_GiB" in info:
        lines.append(f"기계 전체의 사용 가능 메모리(표본 {info['n_avail_samples']}개): 최소 {info['avail_min_GiB']:.1f} GiB ({info['avail_min_utc']}, 그때 PEPS 프로세스 {info['avail_min_nproc']}개).")
    text = "\n".join(lines) + "\n"; (outdir / "L5b_summary.md").write_text(text); print(text)
    return R, PR, V


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["seen", "dry", "test"], required=True)
    args = ap.parse_args()
    if args.part == "seen":
        seen()
    elif args.part == "dry":        # the test code on the existing runs of r 0..2: the overlapping predictions must equal the stored Q values
        R, PR, V = run(RS_OLD, m5.locate5, ROOT / "scratch/dry_L5b", "L5", "dry (r 0..2)")
        Q = pd.read_csv(OUT / "pred_L5.csv"); P5 = pd.read_csv(OUT / "perrun_L5.csv"); P5 = P5[~((P5.W == 0) & (P5.eta == 0))]
        chk = []
        for eta in ETAS:
            q = Q[(Q.prediction == "Q1a") & np.isclose(Q.eta, eta)].iloc[0]; u = PR[(PR.prediction == "U1a") & np.isclose(PR.eta, eta)].iloc[0]
            chk.append(("U1a vs Q1a (value - midpoint)", eta, float(u.value), float(q.value - q.reference)))
            q = Q[(Q.prediction == "Q5") & np.isclose(Q.eta, eta)].iloc[0]; u = PR[(PR.prediction == "U6") & np.isclose(PR.eta, eta)].iloc[0]
            chk.append(("U6 vs Q5 (value - midpoint)", eta, float(u.value), float(q.value - q.reference)))
        chk.append(("U1c vs Q1c", 4.0, float(PR[PR.prediction == "U1c"].value.iloc[0]), float(Q[Q.prediction == "Q1c"].value.iloc[0])))
        chk.append(("U3 vs Q3", np.nan, float(PR[PR.prediction == "U3"].value.iloc[0]), float(Q[Q.prediction == "Q3"].value.iloc[0])))
        m = R.merge(P5, on=["W", "eta", "r"], suffixes=("", "_stored"))
        for c in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "t_primary", "t_R0", "A"):
            chk.append((f"per-run {c}: max |difference| to perrun_L5.csv over {len(m)} runs", np.nan, float((m[c] - m[c + "_stored"]).abs().max()), 0.0))
        C = pd.DataFrame(chk, columns=["check", "eta", "this_script", "stored"]); C["abs_diff"] = (C.this_script - C.stored).abs(); C.to_csv(ROOT / "scratch/dry_L5b/dry_check.csv", index=False)
        print(C.to_string(index=False)); print("dry run consistent:", bool((C.abs_diff < 1e-9).all()), "| runs:", len(R), "| matched stored rows:", len(m))
    else:
        run(RS_NEW, locate_new, OUT, "L5b", f"new r {RS_NEW[0]}..{RS_NEW[-1]}", pooled_with=pd.read_csv(OUT / "perrun_L5.csv"))


if __name__ == "__main__":
    main()

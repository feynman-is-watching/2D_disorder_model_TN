#!/usr/bin/env python
"""Combined coupling + on-site disorder on 4x4 at bond dimension 4: the same map as at D = 8 (report/D_mix_plan4.md, predictions S1-S7).

  python scripts/mechanism_mix_D4.py --part merge   # copies of the on-site-only D = 4 runs of r 0..4 with their bond spectra (the rule loader needs them)
  python scripts/mechanism_mix_D4.py --part seen    # the D = 4 runs that existed before the plan was written: the two edges on r 0..4 (30 runs)
  python scripts/mechanism_mix_D4.py --part test    # all 150 runs (90 mixed + 30 coupling only + 30 on-site only; 120 of them new), predictions S1-S7

Every run goes through scripts/mechanism_mix2.py (run_record) with its bond dimension set to 4, so the definitions are those of
report/D_mix.md: T_pair (loop-corrected pair RDM against exact: |dF| <= 0.01, trace distance <= 0.02; last output time before the
first violation, 10 if never violated), T_all (pair criterion plus |dC_ab| <= 0.01 and the 3-site, 2x2 and 4-site-line distances
<= 0.02), break times of the evolution and the contraction channel, their order, the rule times (thresholds unchanged), and the
filling of the fullest bond at the last time the dense PEPS state passes the pair criterion.
Files: mixed points and the edges of r 5..9 in data/peps_mix (scripts/bench_D_mix_D4.sh); the edges of r 0..4 are the older runs in
data/peps_bond (coupling only) and data/peps (on-site only; bond spectra from data/peps/bondspec, merged copies in
data/peps_mix/merged_D4). D = 8 reference: data/peps_mix/mechanism/allruns_L4_r0-9.csv (the 150 runs of the D = 8 map).
The independent unit is the landscape (ten); statistics are per grid point; differences along W or eta are paired over r.

Outputs in data/peps_mix/mechanism/: D4_seen_{perrun,groups}.csv, D4_seen_summary.md;
D4_{allruns,map,paired,pred,rules,fill,vsD8,cost}.csv, D4_summary.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import mechanism_mix2 as M2  # noqa: E402
from mechanism_D import load_S0  # noqa: E402
from mechanism_mix import CRITS, ETAS, L, RULE_NAMES, WS, mse, read_rss  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

D4 = 4
M2.D = D4                                    # run_record / locate of mechanism_mix2 read this module global
OUT = ROOT / "data/peps_mix/mechanism"
MERGED = ROOT / "data/peps_mix/merged_D4"
RS_OLD, RS_NEW, RS_ALL = tuple(range(5)), tuple(range(5, 10)), tuple(range(10))
EDGE_W = [(W, 0.0) for W in WS]              # coupling only
EDGE_E = [(0.0, eta) for eta in ETAS]        # on-site only
MIXED = [(W, eta) for W in WS for eta in ETAS]
COMBOS = MIXED + EDGE_W + EDGE_E
# ---- thresholds of the predictions (report/D_mix_plan4.md section 4); fixed before any new D = 4 run existed
S1B_TOL = 0.30            # |mean paired difference T_pair(W, 4) - T_pair(0, 4)|, all three W
S1C_MAX = 2               # eta = 16: landscapes that pass on-site-only but break with coupling disorder, per W
S2_MIN4, S2_MIN16 = 0.30, 3.0   # mean paired difference T_pair(W, eta) - T_pair(W, 0) larger than this at eta = 4, 16
S3_MIN, S3_RUNS = 0.80, 54      # mixed eta = 1, 4: mean T_pair(D8) - mean T_pair(D4) > S3_MIN at all six points; T_pair(D8) >= T_pair(D4) in at least S3_RUNS of 60 runs
S4_TOL, S4_CUT, S4_RUNS = 0.10, 1.2, 21   # mixed eta = 1, runs with T_all(D8) <= S4_CUT (23 runs): |T_all(D4) - T_all(D8)| <= S4_TOL in at least S4_RUNS of them
S5B_RUNS, S5B_LATE = 12, 0.30   # on-site pair rule late in at most S5B_RUNS of the 120 new runs and by at most S5B_LATE
FILL_LO, FILL_HI = 0.52, 0.66   # S6: group means of the fullest-bond filling at the break
S7_MIXED, S7_BOND = 54, 12      # evolution breaks first in at least 54 of the 60 mixed runs at eta = 1, 4 and 12 of the 15 new coupling-only runs

_locate = M2.locate


def locate4(W, eta, r):
    p = _locate(W, eta, r)
    if W == 0 and r < 5:                     # older on-site-only run: the copy that carries the bond spectra
        p["peps"] = MERGED / p["peps"].parent.name / p["peps"].name
    return p


M2.locate = locate4


def merge():
    """On-site-only D = 4 runs of 2026-11-07 (r 0..4) store no bond spectra and no couplings: write copies that do."""
    d = f"L{L}_hx0.5_J1_Phi+_D{D4}_dt0.025_g8"
    out = MERGED / d
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for eta in ETAS:
        for r in RS_OLD:
            name = f"eta{eta:g}_r{r:04d}.npz"
            P = np.load(ROOT / "data/peps" / d / name)
            B = np.load(ROOT / "data/peps/bondspec" / d / name)
            assert np.array_equal(P["times"], B["times"]) and np.allclose(P["trunc_sum"], B["trunc_sum"], rtol=0, atol=1e-12, equal_nan=True) \
                and np.array_equal(P["max_bond"], B["max_bond"]), name
            arrs = {k: P[k] for k in P.files}
            arrs["bond_spec"] = B["bond_spec"]; arrs["bonds"] = B["bonds"]; arrs["J_bond"] = np.ones(B["bond_spec"].shape[1])
            np.savez_compressed(out / name, **arrs)
            n += 1
    print(f"merged {n} files into {out} (gates-only re-evolution reproduces trunc_sum within 1e-12 and max_bond exactly)")


def records(combos, rs, lat, S0u):
    recs, missing = [], []
    for W, eta in combos:
        for r in rs:
            p = M2.locate(W, eta, r)
            if not all(p[k] is None or p[k].exists() for k in ("csv", "peps", "exact", "exact0")):
                missing.append((W, eta, r, [k for k in ("csv", "peps", "exact", "exact0") if p[k] is not None and not p[k].exists()]))
                continue
            rec = M2.run_record(W, eta, r, lat, S0u)[0]
            rec["family"] = M2.family(W, eta)
            recs.append(rec)
    return pd.DataFrame(recs), missing


def d8_table():
    keep = ["W", "eta", "r"] + [f"t_{c}" for c in CRITS] + [f"cens_{c}" for c in CRITS] + ["order"]
    return pd.read_csv(OUT / "allruns_L4_r0-9.csv")[keep].rename(columns={c: c + "_D8" for c in keep if c not in ("W", "eta", "r")})


def with_d8(A):
    m = A.merge(d8_table(), on=["W", "eta", "r"], how="left")
    assert m.t_tot_loop_pair_D8.notna().all(), "D = 8 reference missing for some runs"
    return m


def group_rows(A, rs):
    rows = []
    for W, eta in COMBOS:
        g = A[np.isclose(A.W, W) & np.isclose(A.eta, eta) & A.r.isin(rs)]
        if not len(g):
            continue
        row = {"family": M2.family(W, eta), "W": W, "eta": eta, "n": len(g)}
        for c in ("tot_loop_pair", "tot_loop_all", "evo_pair", "con_loop_pair"):
            m, s, _ = mse(g[f"t_{c}"])
            row[f"t_{c}"] = m; row[f"t_{c}_se"] = s; row[f"t_{c}_min"] = float(g[f"t_{c}"].min()); row[f"t_{c}_max"] = float(g[f"t_{c}"].max())
            row[f"t_{c}_censored"] = int(g[f"cens_{c}"].astype(bool).sum())
            if f"t_{c}_D8" in g:
                m8, s8, _ = mse(g[f"t_{c}_D8"]); row[f"t_{c}_D8"] = m8; row[f"t_{c}_D8_se"] = s8
        for k in M2.ORDERS:
            row["order_" + k] = int((g.order == k).sum())
        u = g[~g.cens_evo_pair.astype(bool)]
        row["n_broken_state"] = len(u); row["fill_mean"] = float(u.tg_bond_fill_max_good.mean()) if len(u) else np.nan
        row["fill_min"] = float(u.tg_bond_fill_max_good.min()) if len(u) else np.nan; row["fill_max"] = float(u.tg_bond_fill_max_good.max()) if len(u) else np.nan
        for nm, _lab in RULE_NAMES:
            late = g[g[f"late_{nm}"].astype(bool)]
            row[f"n_late_{nm}"] = len(late); row[f"max_late_{nm}"] = float((-late[f"margin_{nm}"]).max()) if len(late) else 0.0
            unc = g[~g.cens_tot_loop_pair.astype(bool)]
            row[f"margin_min_{nm}"] = float(unc[f"margin_{nm}"].min()) if len(unc) else np.nan
            row[f"t_{nm}_median"] = float(g[f"t_{nm}"].median())
        if "t_tot_loop_all_D8" in g:
            row["n_all_same_as_D8"] = int((np.abs(g.t_tot_loop_all - g.t_tot_loop_all_D8) <= S4_TOL + 1e-9).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def f2(m, s=np.nan, sign=False):
    if not np.isfinite(m):
        return "–"
    a = f"{m:+.2f}" if sign else f"{m:.2f}"
    return f"{a} ± {s:.2f}" if np.isfinite(s) and s > 1e-12 else a


def group_md(G, title):
    out = [title, "", "| 계열 | W | η | 지형 | T_pair (D = 4): 평균 ± SE [최소, 최대] (10까지 통과) | T_pair (D = 8) | T_all (D = 4) (통과) | T_all (D = 8) | 시간진화 / 수축의 깨짐 시각 (D = 4) | 먼저 깨진 쪽: 시간진화 / 수축 / 동시 / 둘 다 검열 | 가장 찬 bond의 채움 (깨진 실행) | on-site 쌍 규칙이 늦은 실행 (최대) | 주 규칙이 늦은 실행 (여유 최소) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in G.iterrows():
        out.append(f"| {x.family} | {x.W:g} | {x.eta:g} | {int(x.n)} | {f2(x.t_tot_loop_pair, x.t_tot_loop_pair_se)} [{x.t_tot_loop_pair_min:.2f}, {x.t_tot_loop_pair_max:.2f}] ({int(x.t_tot_loop_pair_censored)}) | "
                   f"{f2(x.t_tot_loop_pair_D8, x.t_tot_loop_pair_D8_se)} | {f2(x.t_tot_loop_all, x.t_tot_loop_all_se)} ({int(x.t_tot_loop_all_censored)}) | {f2(x.t_tot_loop_all_D8, x.t_tot_loop_all_D8_se)} | "
                   f"{f2(x.t_evo_pair, x.t_evo_pair_se)} / {f2(x.t_con_loop_pair, x.t_con_loop_pair_se)} | {' / '.join(str(int(x['order_' + k])) for k in M2.ORDERS)} | "
                   f"{f2(x.fill_mean)} [{f2(x.fill_min)}, {f2(x.fill_max)}] ({int(x.n_broken_state)}) | {int(x.n_late_R0)} ({x.max_late_R0:.2f}) | {int(x.n_late_primary)} ({f2(x.margin_min_primary, sign=True)}) |")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["merge", "seen", "test"], required=True)
    args = ap.parse_args(argv)
    if args.part == "merge":
        merge()
        return
    lat = Lattice(L); S0u = load_S0(L)
    OUT.mkdir(parents=True, exist_ok=True)

    if args.part == "seen":
        A, missing = records(EDGE_W + EDGE_E, RS_OLD, lat, S0u)
        assert not missing and len(A) == 30, missing
        A = with_d8(A)
        A.to_csv(OUT / "D4_seen_perrun.csv", index=False)
        G = group_rows(A, RS_OLD); G.to_csv(OUT / "D4_seen_groups.csv", index=False)
        text = "\n".join(group_md(G, "# D = 4에서 이미 있던 실행: 지도의 두 변, 지형 r 0..4 (30건) — 계획서를 쓰기 전에 본 것") +
                         ["", f"T_all이 D = 8의 값과 {S4_TOL:.2f} 안으로 같은 실행: " + ", ".join(f"{x.family} W {x.W:g} η {x.eta:g}: {int(x.n_all_same_as_D8)}/{int(x.n)}" for _, x in G.iterrows())]) + "\n"
        (OUT / "D4_seen_summary.md").write_text(text)
        print(text)
        return

    # ------------------------------------------------------------------ test
    A, missing = records(COMBOS, RS_ALL, lat, S0u)
    if missing:
        raise SystemExit(f"{len(missing)} runs not found, e.g. {missing[:5]}")
    assert len(A) == 150
    A = with_d8(A)
    A["new"] = ~((A.r < 5) & ((A.W == 0) | (A.eta == 0)))          # 120 runs made for this plan
    assert int(A.new.sum()) == 120
    A.sort_values(["W", "eta", "r"]).to_csv(OUT / "D4_allruns.csv", index=False)
    G = group_rows(A, RS_ALL); G.to_csv(OUT / "D4_map.csv", index=False)
    Gn, Go = group_rows(A, RS_NEW), group_rows(A, RS_OLD)

    def get(W, eta, col, rs):
        g = A[np.isclose(A.W, W) & np.isclose(A.eta, eta) & A.r.isin(rs)]
        return g.set_index("r")[col]

    PA = pd.DataFrame(M2.paired_rows(get, "old", RS_OLD) + M2.paired_rows(get, "new", RS_NEW) + M2.paired_rows(get, "all", RS_ALL))
    PA.to_csv(OUT / "D4_paired.csv", index=False)
    pa = lambda col, W, eta, lab, s="all": PA[(PA["sample"] == s) & (PA.quantity == col) & np.isclose(PA.W, W) & np.isclose(PA.eta, eta) & (PA.comparison == lab)].iloc[0]  # noqa: E731
    gm = lambda W, eta: G[np.isclose(G.W, W) & np.isclose(G.eta, eta)].iloc[0]  # noqa: E731

    pred = []

    def add(name, W, eta, value, ref, crit, holds, detail=""):
        pred.append({"prediction": name, "W": W, "eta": eta, "value": value, "reference": ref, "criterion": crit, "holds": bool(holds), "detail": detail})

    # S1a: above the midpoint of the two pure values (six points, eta = 4, 16)
    for W in WS:
        for eta in (4.0, 16.0):
            x = pa("t_tot_loop_pair", W, eta, "minus_midpoint")
            add("S1a", W, eta, x.mean_diff, 0.0, "mean T_pair above the midpoint of the two pure values (ten landscapes)", x.mean_diff > 0, f"SE {x.se:.2f}")
    # S1b: paired difference to the on-site-only value at eta = 4
    for W in WS:
        x = pa("t_tot_loop_pair", W, 4.0, "minus_onsite_only")
        add("S1b", W, 4.0, x.mean_diff, S1B_TOL, f"|mean paired difference to on-site only| <= {S1B_TOL}", abs(x.mean_diff) <= S1B_TOL + 1e-9, f"SE {x.se:.2f}; 95% [{x.ci95_lo:+.2f}, {x.ci95_hi:+.2f}]; range [{x['min']:+.2f}, {x['max']:+.2f}]")
    # S1c: eta = 16, landscapes that pass on-site-only but break when coupling disorder is added
    c0 = get(0.0, 16.0, "cens_tot_loop_pair", RS_ALL).astype(bool)
    for W in WS:
        cw = get(W, 16.0, "cens_tot_loop_pair", RS_ALL).astype(bool)
        lost = sorted(int(r) for r in c0.index if c0[r] and not cw[r]); gained = sorted(int(r) for r in c0.index if cw[r] and not c0[r])
        add("S1c", W, 16.0, len(lost), S1C_MAX, f"at most {S1C_MAX} landscapes pass on-site-only and break with coupling disorder", len(lost) <= S1C_MAX,
            f"on-site only passes {int(c0.sum())}/10, with coupling disorder {int(cw.sum())}/10; lost {lost}; gained {gained}")
    # S2: does not fall to the coupling-only value
    for W in WS:
        for eta, thr in ((4.0, S2_MIN4), (16.0, S2_MIN16)):
            x = pa("t_tot_loop_pair", W, eta, "minus_bond_only")
            add("S2", W, eta, x.mean_diff, thr, f"mean paired difference to coupling only > {thr}", x.mean_diff > thr, f"SE {x.se:.2f}")
    # S3: larger bond dimension, longer trust time (mixed family, eta = 1, 4)
    mx = A[(A.W > 0) & A.eta.isin([1.0, 4.0])]
    for W in WS:
        for eta in (1.0, 4.0):
            g = gm(W, eta)
            add("S3", W, eta, g.t_tot_loop_pair_D8 - g.t_tot_loop_pair, S3_MIN, f"mean T_pair(D = 8) - mean T_pair(D = 4) > {S3_MIN}", g.t_tot_loop_pair_D8 - g.t_tot_loop_pair > S3_MIN)
    k = int((mx.t_tot_loop_pair_D8 >= mx.t_tot_loop_pair - 1e-9).sum())
    add("S3", np.nan, np.nan, k, S3_RUNS, f"T_pair(D = 8) >= T_pair(D = 4) in at least {S3_RUNS} of the 60 mixed runs at eta = 1, 4", k >= S3_RUNS, f"{len(mx)} runs")
    # S4: the criterion that includes the 4-site regions does not depend on D at weak detuning
    m1 = A[(A.W > 0) & np.isclose(A.eta, 1.0)]
    m1c = m1[m1.t_tot_loop_all_D8 <= S4_CUT + 1e-9]
    assert len(m1) == 30 and len(m1c) == 23, (len(m1), len(m1c))
    k = int((np.abs(m1c.t_tot_loop_all - m1c.t_tot_loop_all_D8) <= S4_TOL + 1e-9).sum())
    kall = int((np.abs(m1.t_tot_loop_all - m1.t_tot_loop_all_D8) <= S4_TOL + 1e-9).sum())
    add("S4", np.nan, 1.0, k, S4_RUNS, f"mixed runs at eta = 1 with T_all(D = 8) <= {S4_CUT} (23 runs): |T_all(D = 4) - T_all(D = 8)| <= {S4_TOL} in at least {S4_RUNS}", k >= S4_RUNS,
        f"largest |difference| among the 23: {float(np.abs(m1c.t_tot_loop_all - m1c.t_tot_loop_all_D8).max()):.2f}; all 30 runs: {kall} within {S4_TOL}")
    # S5: rules with unchanged thresholds on the 120 new runs
    N = A[A.new]
    lp = N[N.late_primary.astype(bool)]; l0 = N[N.late_R0.astype(bool)]
    add("S5a", np.nan, np.nan, len(lp), 0, "primary rule never later than T_pair (120 new runs)", len(lp) == 0, f"largest lateness {float((-lp.margin_primary).max()) if len(lp) else 0.0:.2f}")
    w0 = float((-l0.margin_R0).max()) if len(l0) else 0.0
    add("S5b", np.nan, np.nan, len(l0), S5B_RUNS, f"on-site pair rule late in at most {S5B_RUNS} of the 120 new runs and by at most {S5B_LATE}", len(l0) <= S5B_RUNS and w0 <= S5B_LATE + 1e-9, f"largest lateness {w0:.2f}")
    # S6: fullest-bond filling at the break, group means over the ten landscapes
    fg = G[G.n_broken_state >= 2]
    n_out = int(((fg.fill_mean < FILL_LO) | (fg.fill_mean > FILL_HI)).sum())
    add("S6", np.nan, np.nan, n_out, 1, f"group means of the fullest-bond filling at the break within {FILL_LO}-{FILL_HI}; wrong if two or more groups fall outside", n_out <= 1,
        f"{len(fg)} groups with at least two broken runs; range of the means {fg.fill_mean.min():.3f}-{fg.fill_mean.max():.3f}")
    G[["family", "W", "eta", "n", "n_broken_state", "fill_mean", "fill_min", "fill_max"]].to_csv(OUT / "D4_fill.csv", index=False)
    # S7: at D = 4 the evolution channel breaks first
    k = int((mx.order == "시간진화").sum())
    add("S7", np.nan, np.nan, k, S7_MIXED, f"mixed family, eta = 1, 4: evolution breaks first in at least {S7_MIXED} of 60 runs", k >= S7_MIXED, f"{len(mx)} runs")
    bn = N[(N.W > 0) & (N.eta == 0)]
    k = int((bn.order == "시간진화").sum())
    add("S7", np.nan, 0.0, k, S7_BOND, f"coupling only, new landscapes: evolution breaks first in at least {S7_BOND} of 15 runs", k >= S7_BOND, f"{len(bn)} runs")
    PR = pd.DataFrame(pred); PR.to_csv(OUT / "D4_pred.csv", index=False)

    # verdict per prediction
    def verdict(name):
        x = PR[PR.prediction == name]
        if name == "S1a":
            return int((~x.holds).sum()) <= 1
        return bool(x.holds.all())
    names = ["S1a", "S1b", "S1c", "S2", "S3", "S4", "S5a", "S5b", "S6", "S7"]
    V = pd.DataFrame([{"prediction": n, "holds": verdict(n), "n_items": int((PR.prediction == n).sum()), "n_items_hold": int(PR[PR.prediction == n].holds.sum())} for n in names])
    V.to_csv(OUT / "D4_verdicts.csv", index=False)

    # rules: every family, new runs and all runs
    rr = []
    for sample, X in (("new", N), ("all", A)):
        for fam, g in list(X.groupby("family")) + [("전체", X)]:
            unc = g[~g.cens_tot_loop_pair.astype(bool)]
            for nm, lab in RULE_NAMES:
                late = g[g[f"late_{nm}"].astype(bool)]
                rr.append({"sample": sample, "family": fam, "rule": nm, "label": lab, "n_runs": len(g), "n_late": len(late), "max_lateness": float((-late[f"margin_{nm}"]).max()) if len(late) else 0.0,
                           "n_actual_uncensored": len(unc), "margin_unc_min": float(unc[f"margin_{nm}"].min()) if len(unc) else np.nan, "margin_unc_median": float(unc[f"margin_{nm}"].median()) if len(unc) else np.nan,
                           "t_rule_median": float(g[f"t_{nm}"].median()), "max_dF_within": float(g[f"max_dF_within_{nm}"].max()), "max_td_within": float(g[f"max_td_within_{nm}"].max())})
    RR = pd.DataFrame(rr); RR.to_csv(OUT / "D4_rules.csv", index=False)
    # D = 4 against D = 8, run by run
    vs = A[["family", "W", "eta", "r", "new", "t_tot_loop_pair", "cens_tot_loop_pair", "t_tot_loop_pair_D8", "cens_tot_loop_pair_D8", "t_tot_loop_all", "t_tot_loop_all_D8", "t_evo_pair", "t_evo_pair_D8",
            "t_con_loop_pair", "t_con_loop_pair_D8", "order", "order_D8"]]
    vs.to_csv(OUT / "D4_vsD8.csv", index=False)
    # cost
    cost = N[["family", "W", "eta", "r", "wall_hours"]].copy()
    rss = read_rss(ROOT / "data/peps_mix/logs/rss_D4.log")
    if len(rss):
        pk = rss.groupby(["W", "eta", "r"]).kB.max().rename("peak_kB").reset_index()
        cost = cost.merge(pk, on=["W", "eta", "r"], how="left"); cost["peak_GiB"] = cost.peak_kB / 1048576
    cost.to_csv(OUT / "D4_cost.csv", index=False)

    L_ = group_md(G, "# 4×4, bond 차원 4의 지도: 결합 + on-site 무질서 (지형 열)") + [""] + group_md(Gn, "## 새 지형 r 5..9만") + [""] + group_md(Go, "## 지형 r 0..4만")
    L_ += ["", "## 짝지은 차이 (지형 열; 쌍 신뢰 시각)", "", "| W | η | 함께 − on-site만: 평균 ± SE [95%] | 함께 − 결합만 | 함께 − 두 순수 값의 중간 |", "|---|---|---|---|---|"]
    for W in WS:
        for eta in ETAS:
            a, b, c = pa("t_tot_loop_pair", W, eta, "minus_onsite_only"), pa("t_tot_loop_pair", W, eta, "minus_bond_only"), pa("t_tot_loop_pair", W, eta, "minus_midpoint")
            L_.append(f"| {W:g} | {eta:g} | {f2(a.mean_diff, a.se, True)} [{a.ci95_lo:+.2f}, {a.ci95_hi:+.2f}] | {f2(b.mean_diff, b.se, True)} | {f2(c.mean_diff, c.se, True)} |")
    L_ += ["", "## 예측 대 관찰", "", "| 예측 | W | η | 값 | 기준 | 맞음 | 비고 |", "|---|---|---|---|---|---|---|"]
    for x in PR.itertuples():
        count = x.prediction in ("S1c", "S4", "S5a", "S5b", "S6", "S7") or (x.prediction == "S3" and not np.isfinite(x.W))
        L_.append(f"| {x.prediction} | {'' if not np.isfinite(x.W) else f'{x.W:g}'} | {'' if not np.isfinite(x.eta) else f'{x.eta:g}'} | {int(x.value) if count else f'{x.value:+.2f}'} | {x.criterion} | {'맞음' if x.holds else '어긋남'} | {x.detail} |")
    L_ += ["", "| 예측 | 판정 | 항목 (맞은 수 / 전체) |", "|---|---|---|"] + [f"| {x.prediction} | {'맞음' if x.holds else '어긋남'} | {x.n_items_hold} / {x.n_items} |" for x in V.itertuples()]
    L_ += ["", "## 규칙 (문턱 그대로)", "", "| 표본 | 계열 | 규칙 | 실행 | 늦은 실행 | 가장 늦은 정도 | 실제가 10 전에 끝난 실행 | 여유 최소 | 여유 중앙값 | 규칙 시각 중앙값 |", "|---|---|---|---|---|---|---|---|---|---|"]
    L_ += [f"| {x.sample} | {x.family} | {x.label} | {x.n_runs} | {x.n_late} | {x.max_lateness:.2f} | {x.n_actual_uncensored} | {f2(x.margin_unc_min, sign=True)} | {f2(x.margin_unc_median, sign=True)} | {x.t_rule_median:.2f} |" for x in RR.itertuples()]
    if "peak_GiB" in cost:
        L_ += ["", f"비용: 새 실행 {len(cost)}건, 실행당 {cost.wall_hours.min() * 60:.1f}–{cost.wall_hours.max() * 60:.1f}분(합 {cost.wall_hours.sum():.2f} 프로세스·시간), 프로세스당 최대 상주 메모리 {cost.peak_GiB.min():.2f}–{cost.peak_GiB.max():.2f} GiB(표본 최댓값)."]
    text = "\n".join(L_) + "\n"
    (OUT / "D4_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

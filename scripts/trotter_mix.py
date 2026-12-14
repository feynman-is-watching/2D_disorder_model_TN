#!/usr/bin/env python
"""Trotter-step check for the two new disorder families (report/D_trotter_plan.md, predictions V1-V6): 4x4, D = 8, the strongest
disorder of each family, time step 0.0125 against the standard 0.025.

  python scripts/trotter_mix.py --part seen   # what existed before the plan: the ten reference runs at dt = 0.025 and the on-site dt study
  python scripts/trotter_mix.py --part test   # the ten new runs at dt = 0.0125 against their dt = 0.025 partners, predictions V1-V6

Runs: coupling only W = 1 (eta = 0) and mixed W = 0.5, eta = 16, landscapes r 0..4 each.
dt = 0.025: data/peps_bond (coupling only), data/peps_mix (mixed).  dt = 0.0125: data/peps_mix (scripts/bench_trotter_mix.sh).
Every run goes through scripts/mechanism_mix2.py (run_record), so the definitions are those of report/D_mix.md: T_pair, T_all,
break times of the evolution and contraction channels, rule times (thresholds unchanged), per-time error table.
Extra per-run quantities read from the per-time table: largest evolution error of the pair (trace distance between the dense PEPS
state and exact) for t <= 1 and over the whole run, largest loop-corrected contraction error for t <= 3, cumulative truncation
indicator at t = 1, 2, 3, 10, and the last output time before that indicator first exceeds 1e-4.

Outputs in data/peps_mix/mechanism/: trotter_seen_{ref,onsite}.csv, trotter_seen_summary.md; trotter_{perrun,pairs,pred,verdicts,cost}.csv,
trotter_summary.md.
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
from mechanism_mix import L, RULE_NAMES, read_rss  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

OUT = ROOT / "data/peps_mix/mechanism"
PM = ROOT / "data/peps_mix"
COMBOS = ((1.0, 0.0), (0.5, 16.0))           # coupling only W = 1; mixed W = 0.5, eta = 16
RS = tuple(range(5))
DT_REF, DT_NEW = "0.025", "0.0125"
TH_TR = 1e-4                                  # truncation threshold of the on-site pair rule
# ---- thresholds of the predictions (report/D_trotter_plan.md section 4); fixed before any dt = 0.0125 run of these families existed
V1_TOL, V1A_RUNS, V1B_RUNS = 0.10, 9, 8       # |T(0.0125) - T(0.025)| <= V1_TOL: T_pair in >= 9 of 10 runs (same censoring in all), T_all in >= 8 of 10
V2_LO, V2_HI = 3.0, 5.0                       # mixed eta = 16: early evolution error ratio (dt 0.025 / dt 0.0125) within [3, 5] in all five runs
V2B_MIN, V2B_RUNS = 2.5, 3                    # coupling only W = 1: ratio >= 2.5 in at least 3 of 5 runs
V3_MIN = 2.0                                  # mixed eta = 16, runs that pass to t = 10 at both steps: whole-run evolution error ratio >= 2 in all of them
V4_REL, V4_ABS, V4_RUNS = 0.10, 5e-4, 9       # contraction error (t <= 3): relative change <= 10 % or absolute <= 5e-4 in >= 9 of 10 runs
V5_LO, V5_HI, V5_RUNS = 0.40, 0.60, 9         # cumulative truncation indicator at t = 2: ratio (0.0125 / 0.025) within [0.40, 0.60] in >= 9 of 10 runs
V6A_SHIFT, V6A_RUNS = 0.15, 4                 # threshold-crossing time of the indicator: never earlier (10 of 10); later by >= 0.15 in >= 4 of the 5 coupling-only runs
V6D_SHIFT, V6D_RUNS = 0.15, 2                 # coupling-only runs whose on-site pair rule ends by the truncation condition at dt = 0.025 (r 2, 3, 4): rule time later by >= 0.15 in at least 2 of the 3

_locate = M2.locate
_DT = {"dt": DT_REF}


def locate_dt(W, eta, r):
    """Paths of mechanism_mix2.locate; for the new step the PEPS file and the comparison table of the two target families are in data/peps_mix."""
    p = _locate(W, eta, r)
    if _DT["dt"] != DT_REF and (W, eta) in COMBOS:
        d = f"L{L}_hx0.5_J1_Phi+_W{W:g}_D8_dt{_DT['dt']}_g8"; name = f"eta{eta:g}_r{r:04d}"
        p["peps"] = PM / d / f"{name}.npz"; p["csv"] = PM / "compare" / f"{d}_{name}.csv"
    return p


M2.locate = locate_dt


def last_ok(t, bad):
    k = np.flatnonzero(bad)
    return float(t[-1]) if k.size == 0 else (float(t[k[0] - 1]) if k[0] > 0 else 0.0)


def record(W, eta, r, dt, lat, S0u):
    _DT["dt"] = dt
    try:
        p = M2.locate(W, eta, r)
        if not (p["csv"].exists() and p["peps"].exists()):
            return None
        rec, o, _ = M2.run_record(W, eta, r, lat, S0u)
    finally:
        _DT["dt"] = DT_REF
    g = o.sort_values("t"); t = g.t.values; cum = g.trunc_cum.values
    at = lambda x: float(cum[int(np.argmin(np.abs(t - x)))])  # noqa: E731
    out = {"family": M2.family(W, eta), "W": W, "eta": eta, "r": r, "dt": float(dt)}
    for k in ("t_tot_loop_pair", "cens_tot_loop_pair", "t_tot_loop_all", "cens_tot_loop_all", "t_evo_pair", "cens_evo_pair", "t_con_loop_pair", "cens_con_loop_pair", "order",
              "early_td_evo", "evo_td_T3", "con_td_T3", "ended_by", "wall_hours", "n_loop_failed_pair", "n_loop_failed_any"):
        out[k] = rec[k]
    for nm, _lab in RULE_NAMES:
        out[f"t_{nm}"] = rec[f"t_{nm}"]; out[f"late_{nm}"] = rec[f"late_{nm}"]; out[f"margin_{nm}"] = rec[f"margin_{nm}"]
    out["evo_all"] = float(np.nanmax(g.td_evo_pair.values))
    for x in (1.0, 2.0, 3.0):
        out[f"cum_t{x:g}"] = at(x)
    out["cum_t10"] = float(cum[-1])
    out["t_trunc"] = last_ok(t, ~np.isfinite(cum) | (cum > TH_TR))
    out["t_trunc_scaled"] = last_ok(t, ~np.isfinite(cum) | (cum > TH_TR * float(dt) / float(DT_REF)))   # threshold moved in proportion to the step (descriptive)
    return out


def onsite_study():
    """The on-site dt study of step D (data/peps, r 0..4, eta 0 / 4 / 16, dt 0.0125 / 0.025 / 0.05): trust time, indicator, rule R0 (no bond spectra stored)."""
    def td(a, b):
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return np.nan
        d = a - b; d = (d + d.conj().T) / 2
        return 0.5 * float(np.abs(np.linalg.eigvalsh(d)).sum())
    rows = []
    for dt in ("0.0125", "0.025", "0.05"):
        for eta in (0, 4, 16):
            for r in RS:
                d = f"L{L}_hx0.5_J1_Phi+_D8_dt{dt}_g8"; name = f"eta{eta}_r{r:04d}"
                z = np.load(ROOT / "data/peps" / d / f"{name}.npz"); C = pd.read_csv(ROOT / "data/peps/compare" / f"{d}_{name}.csv")
                t = z["times"]; cum = np.cumsum(z["trunc_sum"]); bl = np.array([td(z["bp_rho_pair"][k], z["loop_rho_pair"][k]) for k in range(len(t))])
                t_tr = last_ok(t, ~np.isfinite(cum) | (cum > TH_TR)); t_bl = last_ok(t, ~np.isfinite(bl) | (bl > 0.075))
                bad = (~np.isfinite(C.td_looptot_pair)) | (C.td_looptot_pair > 0.02) | (~np.isfinite(C.loop_dfef_ab)) | (C.loop_dfef_ab.abs() > 0.01)
                tp = last_ok(C.t.values, bad.values); a2 = float(cum[int(np.argmin(np.abs(t - 2.0)))])
                rows.append({"dt": float(dt), "eta": eta, "r": r, "T_pair": tp, "t_trunc": t_tr, "t_bploop": t_bl, "t_R0": min(t_tr, t_bl), "late_R0": bool(min(t_tr, t_bl) > tp + 1e-9), "cum_t2": a2,
                             "early_td_evo": float(np.nanmax(C.td_evo_pair.values[C.t.values <= 1.0 + 1e-9])), "evo_all": float(np.nanmax(C.td_evo_pair.values)),
                             "con_td_T3": float(np.nanmax(C.td_loop_pair.values[C.t.values <= 3.0 + 1e-9]))})
    return pd.DataFrame(rows)


def e(x):
    return "–" if not np.isfinite(x) else f"{x:.2e}".replace("e-0", "e−").replace("e-", "e−")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["seen", "test"], required=True)
    args = ap.parse_args(argv)
    lat = Lattice(L); S0u = load_S0(L)
    OUT.mkdir(parents=True, exist_ok=True)
    REF = pd.DataFrame([record(W, eta, r, DT_REF, lat, S0u) for W, eta in COMBOS for r in RS])
    assert len(REF) == 10

    if args.part == "seen":
        REF.to_csv(OUT / "trotter_seen_ref.csv", index=False)
        S = onsite_study(); S.to_csv(OUT / "trotter_seen_onsite.csv", index=False)
        Lm = ["# Trotter 간격 확인 — 계획서를 쓰기 전에 본 것", "", "## 대상 열 실행의 dt = 0.025 값", "",
              "| 계열 | W | η | 지형 | T_pair | T_all | 먼저 깨진 쪽 | on-site 쌍 규칙 (여유) | 주 규칙 (여유; 끝낸 조건) | t ≤ 1의 시간진화 오차 | 전체 구간의 시간진화 오차 | t ≤ 3의 수축 오차 | 누적 절단 지표 (t = 2) | 지표가 1e−4를 넘기 전의 마지막 시각 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, x in REF.iterrows():
            Lm.append(f"| {x.family} | {x.W:g} | {x.eta:g} | {int(x.r)} | {x.t_tot_loop_pair:.2f}{' (통과)' if x.cens_tot_loop_pair else ''} | {x.t_tot_loop_all:.2f} | {x.order} | {x.t_R0:.2f} ({x.margin_R0:+.2f}) | {x.t_primary:.2f} ({x.margin_primary:+.2f}; {x.ended_by}) | "
                      f"{e(x.early_td_evo)} | {e(x.evo_all)} | {e(x.con_td_T3)} | {e(x.cum_t2)} | {x.t_trunc:.2f} |")
        Lm += ["", "## on-site 계열의 간격 비교 (단계 D의 실행; 지형 r 0..4의 중앙값, T_pair는 평균)", "",
               "| η | dt | T_pair | 누적 절단 지표 (t = 2) | 지표가 1e−4를 넘기 전의 마지막 시각 | BP–loop 거리가 0.075를 넘기 전의 마지막 시각 | on-site 쌍 규칙 | 늦은 실행 | t ≤ 1의 시간진화 오차 | 전체 구간 | t ≤ 3의 수축 오차 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for (eta, dt), g in S.groupby(["eta", "dt"]):
            Lm.append(f"| {eta} | {dt:g} | {g.T_pair.mean():.2f} | {e(g.cum_t2.median())} | {g.t_trunc.median():.2f} | {g.t_bploop.median():.2f} | {g.t_R0.median():.2f} | {int(g.late_R0.sum())}/5 | {e(g.early_td_evo.median())} | {e(g.evo_all.median())} | {e(g.con_td_T3.median())} |")
        p = S.pivot_table(index=["eta", "r"], columns="dt", values="T_pair")
        Lm += ["", f"on-site 계열에서 dt = 0.0125와 0.025 사이의 T_pair 차이의 절댓값: 최대 {float((p[0.0125] - p[0.025]).abs().max()):.2f} (15건)."]
        text = "\n".join(Lm) + "\n"; (OUT / "trotter_seen_summary.md").write_text(text); print(text)
        return

    # ------------------------------------------------------------------ test
    NEW = [record(W, eta, r, DT_NEW, lat, S0u) for W, eta in COMBOS for r in RS]
    if any(x is None for x in NEW):
        raise SystemExit("some dt = 0.0125 runs are missing")
    NEW = pd.DataFrame(NEW)
    ALL = pd.concat([REF, NEW], ignore_index=True); ALL.to_csv(OUT / "trotter_perrun.csv", index=False)
    P = REF.merge(NEW, on=["family", "W", "eta", "r"], suffixes=("_ref", "_new"))
    assert len(P) == 10
    P["d_pair"] = P.t_tot_loop_pair_new - P.t_tot_loop_pair_ref; P["d_all"] = P.t_tot_loop_all_new - P.t_tot_loop_all_ref
    P["same_cens"] = P.cens_tot_loop_pair_new.astype(bool) == P.cens_tot_loop_pair_ref.astype(bool)
    P["ratio_early"] = P.early_td_evo_ref / P.early_td_evo_new; P["ratio_all"] = P.evo_all_ref / P.evo_all_new
    P["con_rel"] = (P.con_td_T3_new - P.con_td_T3_ref).abs() / P.con_td_T3_ref; P["con_abs"] = (P.con_td_T3_new - P.con_td_T3_ref).abs()
    P["cum2_ratio"] = P.cum_t2_new / P.cum_t2_ref; P["cum3_ratio"] = P.cum_t3_new / P.cum_t3_ref; P["d_trunc"] = P.t_trunc_new - P.t_trunc_ref
    P["d_R0"] = P.t_R0_new - P.t_R0_ref; P["d_primary"] = P.t_primary_new - P.t_primary_ref
    P["d_trunc_scaled"] = P.t_trunc_scaled_new - P.t_trunc_ref
    P.to_csv(OUT / "trotter_pairs.csv", index=False)
    bo, mx = P[P.eta == 0], P[P.eta > 0]
    pred = []

    def add(name, value, ref, crit, holds, detail=""):
        pred.append({"prediction": name, "value": value, "reference": ref, "criterion": crit, "holds": bool(holds), "detail": detail})

    k = int((P.d_pair.abs() <= V1_TOL + 1e-9).sum())
    add("V1a", k, V1A_RUNS, f"|T_pair(0.0125) - T_pair(0.025)| <= {V1_TOL} in at least {V1A_RUNS} of 10 runs, same censoring in all", k >= V1A_RUNS and bool(P.same_cens.all()),
        f"largest |difference| {float(P.d_pair.abs().max()):.2f}; same censoring {int(P.same_cens.sum())}/10")
    k = int((P.d_all.abs() <= V1_TOL + 1e-9).sum())
    add("V1b", k, V1B_RUNS, f"|T_all(0.0125) - T_all(0.025)| <= {V1_TOL} in at least {V1B_RUNS} of 10 runs", k >= V1B_RUNS, f"largest |difference| {float(P.d_all.abs().max()):.2f}")
    k = int(((mx.ratio_early >= V2_LO) & (mx.ratio_early <= V2_HI)).sum())
    add("V2a", k, 5, f"mixed eta = 16: early (t <= 1) evolution error drops by a factor within [{V2_LO:g}, {V2_HI:g}] in all five runs", k == 5, f"ratios {', '.join(f'{v:.2f}' for v in mx.ratio_early)}")
    k = int((bo.ratio_early >= V2B_MIN).sum())
    add("V2b", k, V2B_RUNS, f"coupling only W = 1: early evolution error drops by a factor >= {V2B_MIN:g} in at least {V2B_RUNS} of 5 runs", k >= V2B_RUNS, f"ratios {', '.join(f'{v:.2f}' for v in bo.ratio_early)}")
    ps = mx[mx.cens_tot_loop_pair_ref.astype(bool) & mx.cens_tot_loop_pair_new.astype(bool)]
    k = int((ps.ratio_all >= V3_MIN).sum())
    add("V3", k, len(ps), f"mixed eta = 16, runs that pass to t = 10 at both steps: whole-run evolution error drops by a factor >= {V3_MIN:g} in all of them", len(ps) > 0 and k == len(ps),
        f"{len(ps)} runs; ratios {', '.join(f'{v:.2f}' for v in ps.ratio_all)}")
    k = int(((P.con_rel <= V4_REL + 1e-12) | (P.con_abs <= V4_ABS)).sum())
    add("V4", k, V4_RUNS, f"contraction error (t <= 3): relative change <= {V4_REL:g} or absolute <= {V4_ABS:g} in at least {V4_RUNS} of 10 runs", k >= V4_RUNS,
        f"largest relative change {float(P.con_rel.max()):.3f}; largest absolute change {float(P.con_abs.max()):.1e}")
    k = int(((P.cum2_ratio >= V5_LO) & (P.cum2_ratio <= V5_HI)).sum())
    add("V5", k, V5_RUNS, f"cumulative truncation indicator at t = 2: ratio (0.0125 / 0.025) within [{V5_LO:g}, {V5_HI:g}] in at least {V5_RUNS} of 10 runs", k >= V5_RUNS,
        f"ratios {', '.join(f'{v:.2f}' for v in P.cum2_ratio)}")
    k1 = int((P.d_trunc >= -1e-9).sum()); k2 = int((bo.d_trunc >= V6A_SHIFT - 1e-9).sum())
    add("V6a", k2, V6A_RUNS, f"time before the indicator first exceeds 1e-4: never earlier (10 of 10) and later by >= {V6A_SHIFT} in at least {V6A_RUNS} of the 5 coupling-only runs", k1 == 10 and k2 >= V6A_RUNS,
        f"never earlier {k1}/10; shifts of the coupling-only runs {', '.join(f'{v:+.2f}' for v in bo.d_trunc)}")
    k = int(P.late_primary_new.astype(bool).sum())
    add("V6b", k, 0, "primary rule (thresholds unchanged) never later than T_pair at dt = 0.0125 (10 runs)", k == 0,
        f"largest lateness {float((-P.margin_primary_new[P.late_primary_new.astype(bool)]).max()) if k else 0.0:.2f}; smallest margin {float(P.margin_primary_new[~P.cens_tot_loop_pair_new.astype(bool)].min()):+.2f}")
    k = int(P.late_R0_new.astype(bool).sum())
    add("V6c", k, 0, "on-site pair rule (thresholds unchanged) never later than T_pair at dt = 0.0125 (10 runs)", k == 0,
        f"late in {k} of 10 (at dt = 0.025: {int(P.late_R0_ref.astype(bool).sum())}); margins of the coupling-only runs {', '.join(f'{a:+.2f} → {b:+.2f}' for a, b in zip(bo.margin_R0_ref, bo.margin_R0_new))}")
    tb = bo[np.isclose(bo.t_R0_ref, bo.t_trunc_ref)]                       # ended by the truncation condition at dt = 0.025
    assert sorted(int(r) for r in tb.r) == [2, 3, 4], sorted(int(r) for r in tb.r)
    k = int((tb.d_R0 >= V6D_SHIFT - 1e-9).sum())
    add("V6d", k, V6D_RUNS, f"coupling-only runs whose on-site pair rule ends by the truncation condition at dt = 0.025 (r 2, 3, 4): rule time later by >= {V6D_SHIFT} in at least {V6D_RUNS} of the 3", k >= V6D_RUNS,
        f"shifts {', '.join(f'r{int(r)}: {v:+.2f}' for r, v in zip(tb.r, tb.d_R0))}")
    PR = pd.DataFrame(pred); PR.to_csv(OUT / "trotter_pred.csv", index=False)
    PR[["prediction", "holds"]].to_csv(OUT / "trotter_verdicts.csv", index=False)
    cost = NEW[["family", "W", "eta", "r", "wall_hours"]].copy()
    rss = read_rss(ROOT / "data/peps_mix/logs/rss_dt.log")
    if len(rss):
        pk = rss.groupby(["W", "eta", "r"]).kB.max().rename("peak_kB").reset_index(); cost = cost.merge(pk, on=["W", "eta", "r"], how="left"); cost["peak_GiB"] = cost.peak_kB / 1048576
    cost.to_csv(OUT / "trotter_cost.csv", index=False)

    Lm = ["# Trotter 간격 0.0125 대 0.025 — 결합만 W = 1과 함께 넣은 W = 0.5, η = 16 (4×4, D = 8, 지형 r 0..4)", "",
          "| 계열 | 지형 | T_pair: 0.025 → 0.0125 | T_all | 먼저 깨진 쪽 | t ≤ 1의 시간진화 오차 (비) | 전체 구간 (비) | t ≤ 3의 수축 오차 | 누적 절단 지표 t = 2 (비) | 지표가 1e−4를 넘기 전의 시각 | on-site 쌍 규칙 (여유) | 주 규칙 (여유) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in P.iterrows():
        c = lambda v, cen: f"{v:.2f}" + ("*" if cen else "")  # noqa: E731
        Lm.append(f"| {x.family} | {int(x.r)} | {c(x.t_tot_loop_pair_ref, x.cens_tot_loop_pair_ref)} → {c(x.t_tot_loop_pair_new, x.cens_tot_loop_pair_new)} | {x.t_tot_loop_all_ref:.2f} → {x.t_tot_loop_all_new:.2f} | {x.order_ref} → {x.order_new} | "
                  f"{e(x.early_td_evo_ref)} → {e(x.early_td_evo_new)} ({x.ratio_early:.2f}) | {e(x.evo_all_ref)} → {e(x.evo_all_new)} ({x.ratio_all:.2f}) | {e(x.con_td_T3_ref)} → {e(x.con_td_T3_new)} | "
                  f"{e(x.cum_t2_ref)} → {e(x.cum_t2_new)} ({x.cum2_ratio:.2f}) | {x.t_trunc_ref:.2f} → {x.t_trunc_new:.2f} | {x.t_R0_ref:.2f} ({x.margin_R0_ref:+.2f}) → {x.t_R0_new:.2f} ({x.margin_R0_new:+.2f}) | "
                  f"{x.t_primary_ref:.2f} ({x.margin_primary_ref:+.2f}) → {x.t_primary_new:.2f} ({x.margin_primary_new:+.2f}) |")
    Lm += ["", "* = t = 10까지 기준을 지킴.", "", "## 예측 대 관찰", "", "| 예측 | 기준 | 값 | 맞음 | 비고 |", "|---|---|---|---|---|"]
    Lm += [f"| {x.prediction} | {x.criterion} | {x.value:g} | {'맞음' if x.holds else '어긋남'} | {x.detail} |" for x in PR.itertuples()]
    if "peak_GiB" in cost:
        Lm += ["", f"비용: 새 실행 {len(cost)}건, 실행당 {cost.wall_hours.min():.2f}–{cost.wall_hours.max():.2f}시간(합 {cost.wall_hours.sum():.2f} 프로세스·시간), 프로세스당 최대 상주 메모리 {cost.peak_GiB.min():.2f}–{cost.peak_GiB.max():.2f} GiB(표본 최댓값)."]
    text = "\n".join(Lm) + "\n"; (OUT / "trotter_summary.md").write_text(text); print(text)


if __name__ == "__main__":
    main()

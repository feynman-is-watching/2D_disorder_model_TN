#!/usr/bin/env python
"""5x5 check of the combined coupling + on-site disorder family (report/D_mix_plan3.md, predictions Q1-Q5): W = 0.5, eta in {4, 16},
landscapes r = 0..2, D = 8, against the two pure 5x5 families on the same landscapes (on-site only: data/peps, data/exact;
coupling only: data/peps_bond, data/exact_bond) and against the 4x4 values of the same landscapes.

Every run (the 6 new mixed runs and the 10 existing edge runs) goes through the same per-run code as the 4x4 analysis
(mechanism_mix2.run_record with L = 5; mechanism_D.analyse_run; analyze_pilot_bond.load_run). The on-site-only PEPS files of
2026-11-07 store no bond spectra; copies with the recovered spectra are made by scratch/onsite_merged_L5.py. A self-check compares
the break times of the edge runs with the stored tables of the two pure families and the rule times of the coupling-only runs with
data/peps_bond/pilot/rule_vs_actual_L5.csv.

On 5x5 the dense PEPS state exists only every 0.5 in time, so the evolution-only and contraction-only break times are on a 0.5 grid;
the total-error trust times T_pair and T_all are on the 0.05 grid. n = 3 landscapes per grid point.

Outputs in data/peps_mix/mechanism/: perrun_L5.csv, points_L5.csv, break_L5.csv, map_L5.csv, paired_L5.csv, size_L5.csv (5x5 minus 4x4
on the same landscapes), pred_L5.csv, rules_L5.csv, cost_L5.csv, summary_L5.md; figure report/figures/X4_mix_L5.png.

  python scratch/onsite_merged_L5.py && python scripts/mechanism_mix_L5.py
"""
from __future__ import annotations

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
from mechanism_D import load_S0  # noqa: E402
from mechanism_mix import CRITS, RULE_NAMES, fmt, mse, read_rss  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D, W1 = 5, 8, 0.5
ETAS, RS = (4.0, 16.0), (0, 1, 2)
XM, PM = ROOT / "data/exact_mix", ROOT / "data/peps_mix"
OUT = PM / "mechanism"
ORDERS = ("시간진화", "수축", "동시", "둘 다 검열")
GRID = [(0.0, 0.0), (0.0, 4.0), (0.0, 16.0), (W1, 0.0), (W1, 4.0), (W1, 16.0)]


def locate5(W, eta, r):
    name = f"eta{eta:g}_r{r:04d}"; wtag = f"_W{W:g}" if W > 0 else ""
    pdir = f"L{L}_hx0.5_J1_Phi+{wtag}_D{D}_dt0.025_g8"
    if W > 0 and eta > 0:
        proot, xroot, peps = PM, XM, PM / pdir / f"{name}.npz"
    elif W > 0:
        proot, xroot = ROOT / "data/peps_bond", ROOT / "data/exact_bond"; peps = proot / pdir / f"{name}.npz"
    else:      # on-site only: compare CSV and exact from the original trees, PEPS file = copy with the recovered bond spectra
        proot, xroot = ROOT / "data/peps", ROOT / "data/exact"; peps = ROOT / "scratch/onsite_merged" / pdir / f"{name}.npz"
    return {"csv": proot / "compare" / f"{pdir}_{name}.csv", "peps": peps, "exact": xroot / f"L{L}_hx0.5_J1_Phi+{wtag}" / f"{name}.npz",
            "exact0": (xroot / f"L{L}_hx0_J1_Phi+{wtag}" / f"{name}.npz") if W > 0 else None}


def main():
    m2.L = L; m2.locate = locate5          # the per-run code of the 4x4 analysis, on the 5x5 files
    lat = Lattice(L); S0u = load_S0(L)
    OUT.mkdir(parents=True, exist_ok=True)
    recs, pts, brk, missing = [], [], [], []
    for W, eta in GRID:
        for r in ((0,) if (W == 0 and eta == 0) else RS):
            p = locate5(W, eta, r)
            if not all(p[k] is None or p[k].exists() for k in ("csv", "peps", "exact", "exact0")):
                missing.append((W, eta, r)); continue
            rec, o, rows = m2.run_record(W, eta, r, lat, S0u)
            rec["family"] = m2.family(W, eta); recs.append(rec); pts.append(o); brk.extend(rows)
    R = pd.DataFrame(recs)
    N = R[R.family == "결합 + on-site"]
    if not len(N):
        raise SystemExit("no 5x5 combined runs found")
    pd.concat(pts, ignore_index=True).to_csv(OUT / f"points_L{L}.csv", index=False); pd.DataFrame(brk).to_csv(OUT / f"break_L{L}.csv", index=False); R.to_csv(OUT / f"perrun_L{L}.csv", index=False)

    # ---- self-check of the edges against the stored tables of the two pure families
    sc = {"n": 0, "max_abs_diff": 0.0, "mismatched": []}
    on_b = pd.read_csv(ROOT / "data/peps/mechanism/break_L5.csv"); on_b = on_b[on_b.D == D]
    bo_b = pd.read_csv(ROOT / "data/peps_bond/mechanism/break_L5.csv"); bo_b = bo_b[bo_b.D == D]
    rv = pd.read_csv(ROOT / "data/peps_bond/pilot/rule_vs_actual_L5.csv")
    for x in R[R.family != "결합 + on-site"].itertuples():
        ref = on_b[(on_b.eta == x.eta) & (on_b.r == x.r)] if x.W == 0 else bo_b[np.isclose(bo_b.W, x.W) & (bo_b.r == x.r)]
        for c in CRITS:
            g = ref[ref.criterion == c]
            d = abs(float(g.t_good.iloc[0]) - float(getattr(x, f"t_{c}")))
            sc["max_abs_diff"] = max(sc["max_abs_diff"], d)
            if bool(g.censored.iloc[0]) != bool(getattr(x, f"cens_{c}")):
                sc["mismatched"].append((x.W, x.eta, x.r, c))
        if x.W > 0:
            g = rv[np.isclose(rv.W, x.W) & (rv.r == x.r)].iloc[0]
            for nm in ("R0", "R1", "R2", "primary"):
                sc["max_abs_diff"] = max(sc["max_abs_diff"], abs(float(g[f"t_{nm}"]) - float(getattr(x, f"t_{nm}"))))
        sc["n"] += 1

    def get(W, eta, col):
        g = R[np.isclose(R.W, W) & np.isclose(R.eta, eta)]
        return g.set_index("r")[col]

    # ---- map (n = 3 per point; W = 0, eta = 0 is one calculation)
    QUANT = (("t_tot_loop_pair", "cens_tot_loop_pair"), ("t_tot_loop_all", "cens_tot_loop_all"), ("t_evo_pair", "cens_evo_pair"), ("t_con_loop_pair", "cens_con_loop_pair"),
             ("A", None), ("S5", None), ("S0_5", None), ("dS5", None), ("F155", None), ("F0_155", None), ("con_td_T3", None))
    rows = []
    for W, eta in GRID:
        g = R[np.isclose(R.W, W) & np.isclose(R.eta, eta)]
        row = {"W": W, "eta": eta, "n": len(g), "family": m2.family(W, eta)}
        for col, cen in QUANT:
            m, s, _ = mse(g[col]); row[col] = m; row[col + "_se"] = s
            if cen:
                row[col + "_censored"] = int(g[cen].astype(bool).sum())
        for k in ORDERS:
            row["order_" + k] = int((g.order == k).sum())
        rows.append(row)
    MAP = pd.DataFrame(rows); MAP.to_csv(OUT / f"map_L{L}.csv", index=False)
    mp = lambda W, eta: MAP[np.isclose(MAP.W, W) & np.isclose(MAP.eta, eta)].iloc[0]   # noqa: E731

    # ---- paired differences over the three landscapes
    prow = []
    for col in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "S5", "dS5", "A", "F155", "con_td_T3"):
        for eta in ETAS:
            comps = [("minus_onsite_only", get(W1, eta, col) - get(0.0, eta, col)), ("minus_bond_only", get(W1, eta, col) - get(W1, 0.0, col))]
            if col in ("t_tot_loop_pair", "t_tot_loop_all"):
                comps.append(("minus_midpoint", get(W1, eta, col) - 0.5 * (get(0.0, eta, col) + get(W1, 0.0, col))))
            for lab, d in comps:
                d = d.dropna(); m, s, n = mse(d.values)
                both_c = np.nan
                if col.startswith("t_") and lab != "minus_midpoint":
                    cc = "cens_" + col[2:]; ref = (0.0, eta) if lab == "minus_onsite_only" else (W1, 0.0)
                    both_c = int((get(W1, eta, cc).astype(bool) & get(ref[0], ref[1], cc).astype(bool)).sum())
                tq = float(stats.t.ppf(0.975, n - 1)) if n > 1 else np.nan
                prow.append({"quantity": col, "W": W1, "eta": eta, "comparison": lab, "mean_diff": m, "se": s, "n": n, "min": float(d.min()) if n else np.nan, "max": float(d.max()) if n else np.nan,
                             "both_censored": both_c, "ci95_lo": m - tq * s, "ci95_hi": m + tq * s})
    PA = pd.DataFrame(prow); PA.to_csv(OUT / f"paired_L{L}.csv", index=False)
    pa = lambda col, eta, lab: PA[(PA.quantity == col) & np.isclose(PA.eta, eta) & (PA.comparison == lab)].iloc[0]   # noqa: E731

    # ---- 5x5 minus 4x4 on the same landscapes r 0..2 (the 4x4 values are those of scripts/mechanism_mix*.py)
    A4 = pd.read_csv(OUT / "allruns_L4_r0-9.csv"); A4 = A4[A4.r.isin(RS)]
    srow = []
    for W, eta in GRID[1:]:
        g4 = A4[np.isclose(A4.W, W) & np.isclose(A4.eta, eta)].set_index("r")
        for col in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "A", "S5", "dS5", "F155"):
            d = (get(W, eta, col) - g4[col]).dropna(); m, s, n = mse(d.values)
            both_c = np.nan
            if col.startswith("t_"):
                cc = "cens_" + col[2:]; both_c = int((get(W, eta, cc).astype(bool) & g4[cc].astype(bool)).sum())
            srow.append({"family": m2.family(W, eta), "W": W, "eta": eta, "quantity": col, "L5": float(get(W, eta, col).mean()), "L4": float(g4[col].mean()), "mean_diff": m, "se": s, "n": n,
                         "min": float(d.min()), "max": float(d.max()), "both_censored": both_c})
    SZ = pd.DataFrame(srow); SZ.to_csv(OUT / f"size_L{L}.csv", index=False)

    # ---- the pre-registered predictions Q1-Q5 (report/D_mix_plan3.md section 4)
    pred = []
    for eta in ETAS:
        mid = 0.5 * (mp(0.0, eta).t_tot_loop_pair + mp(W1, 0.0).t_tot_loop_pair); val = mp(W1, eta).t_tot_loop_pair
        pred.append({"prediction": "Q1a", "eta": eta, "value": val, "reference": mid, "criterion": "mean T_pair > midpoint of the two pure values", "holds": bool(val > mid),
                     "detail": f"on-site only {mp(0.0, eta).t_tot_loop_pair:.2f}, coupling only {mp(W1, 0.0).t_tot_loop_pair:.2f}"})
    nc = int(mp(W1, 16.0).t_tot_loop_pair_censored)
    pred.append({"prediction": "Q1b", "eta": 16.0, "value": nc, "reference": 2, "criterion": "at least 2 of 3 runs never violate up to t = 10", "holds": bool(nc >= 2), "detail": f"on-site only {int(mp(0.0, 16.0).t_tot_loop_pair_censored)} of 3"})
    x = pa("t_tot_loop_pair", 4.0, "minus_onsite_only")
    pred.append({"prediction": "Q1c", "eta": 4.0, "value": x.mean_diff, "reference": 1.5, "criterion": "|paired mean of T_pair(0.5, 4) - T_pair(0, 4)| <= 1.5", "holds": bool(abs(x.mean_diff) <= 1.5), "detail": f"SE {x.se:.2f}, n {int(x.n)}; per landscape {x['min']:+.2f} .. {x['max']:+.2f}"})
    nlp, nl0 = int(N.late_primary.sum()), int(N.late_R0.sum()); uncN = N[~N.cens_tot_loop_pair]
    det = lambda nm: (f"smallest margin among the {len(uncN)} runs that end before t = 10: {uncN['margin_' + nm].min():+.2f}" if len(uncN) else "no run ends before t = 10")   # noqa: E731
    pred.append({"prediction": "Q2a", "eta": np.nan, "value": nlp, "reference": 0, "criterion": "primary rule never later than T_pair (6 runs)", "holds": bool(nlp == 0), "detail": det("primary")})
    pred.append({"prediction": "Q2b", "eta": np.nan, "value": nl0, "reference": 0, "criterion": "on-site pair rule never later than T_pair (6 runs)", "holds": bool(nl0 == 0), "detail": det("R0")})
    a4, a16, a0 = mp(W1, 4.0).A, mp(W1, 16.0).A, mp(W1, 0.0).A
    pred.append({"prediction": "Q3", "eta": np.nan, "value": a16, "reference": 0.5 * a0, "criterion": "A(0.5,16) < A(0.5,4) and A(0.5,16) <= A(0.5,0)/2", "holds": bool(a16 < a4 and a16 <= 0.5 * a0), "detail": f"A(0.5, 0 / 4 / 16) = {a0:.3f} / {a4:.3f} / {a16:.3f}"})
    ncon = int((N.order == "수축").sum())
    pred.append({"prediction": "Q4", "eta": np.nan, "value": ncon, "reference": 0, "criterion": "contraction breaks before evolution in none of the 6 runs (0.5 grid)", "holds": bool(ncon == 0),
                 "detail": " / ".join(f"{o} {int((N.order == o).sum())}" for o in ORDERS)})
    for eta in ETAS:
        mid = 0.5 * (mp(0.0, eta).t_tot_loop_all + mp(W1, 0.0).t_tot_loop_all); val = mp(W1, eta).t_tot_loop_all
        pred.append({"prediction": "Q5", "eta": eta, "value": val, "reference": mid, "criterion": "mean T_all > midpoint of the two pure values", "holds": bool(val > mid),
                     "detail": f"on-site only {mp(0.0, eta).t_tot_loop_all:.2f}, coupling only {mp(W1, 0.0).t_tot_loop_all:.2f}"})
    PR = pd.DataFrame(pred); PR.to_csv(OUT / f"pred_L{L}.csv", index=False)

    # ---- rules by family
    rr = []
    for fam in ("결합 + on-site", "결합만", "on-site만"):
        g = R[(R.family == fam) & ~((R.W == 0) & (R.eta == 0))]; unc = g[~g.cens_tot_loop_pair]
        for nm, lab in RULE_NAMES:
            late = g[g[f"late_{nm}"]]; full = g[g[f"t_{nm}"] >= 10.0 - 1e-9]
            rr.append({"family": fam, "rule": nm, "label": lab, "n_runs": len(g), "n_late": len(late), "max_lateness": float((-late[f"margin_{nm}"]).max()) if len(late) else 0.0,
                       "n_rule_to_tmax": len(full), "n_rule_to_tmax_actual_censored": int(full.cens_tot_loop_pair.sum()), "t_rule_median": float(g[f"t_{nm}"].median()), "t_rule_min": float(g[f"t_{nm}"].min()),
                       "n_actual_uncensored": len(unc), "margin_unc_min": float(unc[f"margin_{nm}"].min()) if len(unc) else np.nan, "margin_unc_max": float(unc[f"margin_{nm}"].max()) if len(unc) else np.nan,
                       "max_dF_within": float(g[f"max_dF_within_{nm}"].max()), "max_td_within": float(g[f"max_td_within_{nm}"].max())})
    RU = pd.DataFrame(rr); RU.to_csv(OUT / f"rules_L{L}.csv", index=False)

    # ---- cost of the new runs
    rss = read_rss(PM / "logs/rss_L5.log"); cost = N[["W", "eta", "r", "wall_hours"]].copy(); sysmem = []; rssnow = []
    lp = PM / "logs/rss_L5.log"
    if len(rss):
        pk = (rss.groupby(["W", "eta", "r"]).kB.max() / 2 ** 20).rename("peak_GiB").reset_index(); ns = rss.groupby(["W", "eta", "r"]).size().rename("n_samples").reset_index()
        cost = cost.merge(pk, on=["W", "eta", "r"], how="left").merge(ns, on=["W", "eta", "r"], how="left")
    if lp.exists():
        for line in lp.read_text().splitlines():
            m = re.match(r"(\S+) system MemAvailable_kB (\d+) nproc (\d+)", line)
            if m:
                sysmem.append({"utc": m.group(1), "avail_GiB": int(m.group(2)) / 2 ** 20, "nproc": int(m.group(3))})
            m = re.match(r"(\S+) \d+ L\d+ W\S+ eta\S+ r\d+ D\d+ VmRSS_kB (\d+) VmHWM_kB \d+", line)
            if m:
                rssnow.append({"utc": m.group(1), "rss_GiB": int(m.group(2)) / 2 ** 20})
    SM = pd.DataFrame(sysmem); RN = pd.DataFrame(rssnow); cost.to_csv(OUT / f"cost_L{L}.csv", index=False)
    drv = {}
    lg = PM / "logs/L5.log"
    if lg.exists():
        txt = lg.read_text()
        for key, pat in (("start", "start on"), ("exact_done", "exact done"), ("peps_done", "PEPS runs done"), ("all_done", "ALL DONE")):
            m = re.search(r"\[(\S+)\] [^\n]*" + pat, txt)
            if m:
                drv[key] = m.group(1)
        drv["n_failed"] = len(re.findall(r"^(FAILED|compare failed|missing PEPS file)", txt, flags=re.M))
        drv["exact_wall"] = [float(v) for v in re.findall(r"hx0\.5 [^\n]*wall ([\d.]+)s", txt)]; drv["exact0_wall"] = [float(v) for v in re.findall(r"hx0 [^\n]*wall ([\d.]+)s", txt)]

    # ================================================================= summary
    lines = [f"# 결합 + on-site 무질서: 5×5 확인 (W = {W1:g}, η = 4·16, 지형 r 0..2, D = {D}; scripts/mechanism_mix_L5.py; 계획과 사전 예측 report/D_mix_plan3.md)\n",
             f"새 실행 {len(N)}건(함께 넣은 5×5)" + (f"; **누락 {missing}**" if missing else "") + f". 두 변은 기존 실행(on-site만 {int((R.family == 'on-site만').sum())}건, 결합만 {int((R.family == '결합만').sum())}건). 표의 값은 세 지형의 평균 ± 표준오차; 괄호 = t = 10까지 기준을 안 어긴 실행 수. "
             "시간진화·수축의 깨짐 시각은 0.5 격자, T_pair·T_all은 0.05 격자.\n",
             f"자기 점검: 두 변의 {sc['n']}건을 이 스크립트의 경로로 다시 계산해 두 순수 계열의 저장된 표(깨짐 시각 여섯 기준; 결합만은 규칙 시각 넷도)와 견줌 — 최대 차이 {sc['max_abs_diff']:.1e}, 검열 표시가 다른 항목 {sc['mismatched'] if sc['mismatched'] else '없음'}.\n",
             f"h_x = 0에서 on-site 장이 쌍 fidelity를 바꾸지 않음: 최대 차이 {N.hx0_field_effect.max():.1e}. 새 실행에서 loop 보정이 정의되지 않은 출력 시각: 쌍 RDM {int(N.n_loop_failed_pair.sum())}개, 네 영역 중 하나라도 {int(N.n_loop_failed_any.sum())}개({int((N.n_loop_failed_any > 0).sum())}개 실행); "
             f"정의되지 않은 값만으로 첫 위반이 정해진 실행: 쌍 기준 {int(N.tpair_first_violation_undefined.sum())}건, 4-사이트 포함 기준 {int(N.tall_first_violation_undefined.sum())}건. BP 미수렴 {int(N.n_bp_unconverged.sum())}개. "
             f"t ≤ 1의 dense 시각에서 PEPS–정확 쌍 trace distance 최대: " + ", ".join(f"η = {e:g}: {N[np.isclose(N.eta, e)].early_td_evo.max():.1e}" for e in ETAS) + ".\n"]

    def table(col, title, nd=2, cen=True):
        out = [f"## {title}\n", "| W \\ η | 0 | 4 | 16 |", "|---|---|---|---|"]
        for W in (0.0, W1):
            cells = []
            for eta in (0.0,) + ETAS:
                x = mp(W, eta); c = f" ({int(x[col + '_censored'])})" if cen and x.get(col + "_censored", 0) else ""
                cells.append(fmt(x[col], x[col + "_se"], nd) + c)
            out.append(f"| {W:g} | " + " | ".join(cells) + " |")
        return out + [""]
    for col, t_, nd, cen in (("t_tot_loop_pair", "쌍 신뢰 시각 T_pair", 2, True), ("t_tot_loop_all", "4-사이트 포함 신뢰 시각 T_all", 2, True), ("t_evo_pair", "시간진화 오차의 깨짐 시각 (쌍; 0.5 격자)", 2, True),
                             ("t_con_loop_pair", "loop 보정 수축 오차의 깨짐 시각 (쌍; 0.5 격자)", 2, True), ("con_td_T3", "loop 보정 쌍 수축 오차, t ≤ 3의 dense 시각 최댓값", 4, False),
                             ("A", "교환 극한과의 차이 A (정확 계산)", 3, False), ("S5", "반분할 엔트로피 S_half(5) (정확 계산)", 2, False), ("dS5", "초과 얽힘 dS(5)", 2, False),
                             ("F155", "쌍 fidelity F(1.55) (정확 계산)", 3, False), ("F0_155", "교환 극한 F0(1.55)", 3, False)):
        lines += table(col, t_, nd, cen)
    lines += ["## 먼저 깨진 채널 (0.5 격자; 시간진화 / 수축 / 동시 / 둘 다 검열)\n", "| W \\ η | 0 | 4 | 16 |", "|---|---|---|---|"]
    for W in (0.0, W1):
        lines.append(f"| {W:g} | " + " | ".join(" / ".join(str(int(mp(W, eta)['order_' + k])) for k in ORDERS) for eta in (0.0,) + ETAS) + " |")
    lines += ["", "## 지형별 값 (* = t = 10까지 안 어김)\n", "| 양 | W | η | r = 0 | 1 | 2 |", "|---|---|---|---|---|---|"]
    for col, cen, nm in (("t_tot_loop_pair", "cens_tot_loop_pair", "T_pair"), ("t_tot_loop_all", "cens_tot_loop_all", "T_all"), ("t_primary", None, "주 규칙 시각"), ("t_R0", None, "on-site 쌍 규칙 시각")):
        for W, eta in GRID[1:]:
            v = get(W, eta, col); c = get(W, eta, cen) if cen else None
            lines.append(f"| {nm} | {W:g} | {eta:g} | " + " | ".join(f"{v[r]:.2f}" + ("*" if (c is not None and bool(c[r])) else "") for r in RS) + " |")
    names = {"t_tot_loop_pair": "T_pair", "t_tot_loop_all": "T_all", "t_evo_pair": "시간진화 (쌍)", "t_con_loop_pair": "수축 loop (쌍)", "S5": "S_half(5)", "dS5": "dS(5)", "A": "A", "F155": "F(1.55)", "con_td_T3": "수축 오차 t ≤ 3"}
    lines += ["", "## 같은 지형의 짝지은 차이 (평균 ± SE, n = 3; 대괄호 = 지형별 최소·최대; 중괄호 = 두 쪽이 다 검열된 실행 수)\n", "| 양 | 비교 | η = 4 | η = 16 |", "|---|---|---|---|"]
    for col in ("t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "S5", "dS5", "A", "F155", "con_td_T3"):
        nd = 2 if col.startswith("t_") or col in ("S5", "dS5") else (3 if col in ("A", "F155") else 4)
        for lab, txt in (("minus_onsite_only", "− on-site만"), ("minus_bond_only", "− 결합만")) + ((("minus_midpoint", "− 중간값"),) if col in ("t_tot_loop_pair", "t_tot_loop_all") else ()):
            cells = []
            for eta in ETAS:
                x = pa(col, eta, lab)
                cells.append(f"{fmt(x.mean_diff, x.se, nd, sign=True)} [{x['min']:+.{nd}f}, {x['max']:+.{nd}f}]" + (f" {{{int(x.both_censored)}}}" if np.isfinite(x.both_censored) and x.both_censored else ""))
            lines.append(f"| {names[col]} | {txt} | " + " | ".join(cells) + " |")
    lines += ["", "## 5×5 − 4×4, 같은 지형 r 0..2 (평균 ± SE; 대괄호 = 지형별 최소·최대; 중괄호 = 두 격자 모두 검열된 실행 수)\n", "| 계열 | W | η | 양 | 5×5 | 4×4 | 차이 |", "|---|---|---|---|---|---|---|"]
    for x in SZ[SZ.quantity.isin(["t_tot_loop_pair", "t_tot_loop_all", "t_evo_pair", "t_con_loop_pair", "A", "F155"])].itertuples():
        nd = 3 if x.quantity in ("A", "F155") else 2
        lines.append(f"| {x.family} | {x.W:g} | {x.eta:g} | {names[x.quantity]} | {x.L5:.{nd}f} | {x.L4:.{nd}f} | {fmt(x.mean_diff, x.se, nd, sign=True)} [{x.min:+.{nd}f}, {x.max:+.{nd}f}]" + (f" {{{int(x.both_censored)}}}" if np.isfinite(x.both_censored) and x.both_censored else "") + " |")
    lines += ["", "## 사전 예측의 대조 (계획서 4절; 정식 검정이 아니다; n = 3)\n", "| 예측 | η | 기준 | 값 | 기준값 | 맞음 | 비고 |", "|---|---|---|---|---|---|---|"]
    for x in PR.itertuples():
        e = "–" if not np.isfinite(x.eta) else f"{x.eta:g}"
        lines.append(f"| {x.prediction} | {e} | {x.criterion} | {x.value:.3f} | {x.reference:.3f} | {'예' if x.holds else '**아니오**'} | {x.detail} |")
    lines.append("\n예측별 맞은 수: " + "; ".join(f"{k} {int(g.holds.sum())}/{len(g)}" for k, g in PR.groupby("prediction")) + ".")
    lines += ["", "## 규칙 (문턱 그대로) 대 측정한 쌍 신뢰 시각\n", "| 계열 | 규칙 | 늦은 실행 (가장 늦은 정도) | 규칙이 t = 10까지 통과 (그중 실제로도 안 어김) | 규칙 시각 중앙값 [최소] | 여유 = 실제 − 규칙 (실제가 10 전에 끝난 실행): 최소 … 최대 | 규칙 시각 안의 실제 오차: 최대 \\|ΔF\\| / 거리 |", "|---|---|---|---|---|---|---|"]
    for x in RU.itertuples():
        lines.append(f"| {x.family} | {x.label} | {x.n_late} / {x.n_runs} ({x.max_lateness:.2f}) | {x.n_rule_to_tmax} ({x.n_rule_to_tmax_actual_censored}) | {x.t_rule_median:.2f} [{x.t_rule_min:.2f}] | "
                     + (f"{x.margin_unc_min:+.2f} … {x.margin_unc_max:+.2f} (n {x.n_actual_uncensored})" if x.n_actual_uncensored else "– (n 0)") + f" | {x.max_dF_within:.4f} / {x.max_td_within:.4f} |")
    lines += ["", "새 실행의 규칙 시각 / 측정한 쌍 신뢰 시각과 끝낸 조건:\n", "| η | r | on-site 쌍 규칙 | 조인 쌍 규칙 | 가장 찬 bond 규칙 | 주 규칙 | 실제 T_pair | 주 규칙을 끝낸 조건 |", "|---|---|---|---|---|---|---|---|"]
    for x in N.sort_values(["eta", "r"]).itertuples():
        lines.append(f"| {x.eta:g} | {x.r} | {x.t_R0:.2f} | {x.t_R1:.2f} | {x.t_R2:.2f} | {x.t_primary:.2f} | {x.t_tot_loop_pair:.2f}{'*' if x.cens_tot_loop_pair else ''} | {x.ended_by} |")
    lines += ["", "## 깨지는 시각의 지표 (PEPS 상태의 쌍 기준이 마지막으로 통과한 dense 시각 t_g; 검열 제외)\n", "| 계열 | W | η | 깨진 실행 | t_g | 가장 찬 bond의 채움 S_k / ln D: 평균 [최소, 최대] | 반분할 초과 얽힘의 누적 최대 ÷ (L ln D) |", "|---|---|---|---|---|---|---|"]
    cap = L * np.log(D)
    for W, eta in GRID:
        g = R[np.isclose(R.W, W) & np.isclose(R.eta, eta)]; u = g[~g.cens_evo_pair]
        if len(u):
            lines.append(f"| {m2.family(W, eta)} | {W:g} | {eta:g} | {len(u)} / {len(g)} | {u.t_evo_pair.mean():.2f} | {u.tg_bond_fill_max_good.mean():.3f} [{u.tg_bond_fill_max_good.min():.3f}, {u.tg_bond_fill_max_good.max():.3f}] | {(u.tg_dS_max_good / cap).mean():.3f} |")
        else:
            lines.append(f"| {m2.family(W, eta)} | {W:g} | {eta:g} | 0 / {len(g)} | – | – (끝까지 안 깨진 실행의 최댓값 {g.fill_max_all_t.min():.3f}–{g.fill_max_all_t.max():.3f}) | – |")
    lines += ["", "## 비용 (새 실행)\n"]
    if drv.get("start"):
        lines.append(f"드라이버(UTC): 시작 {drv.get('start')}, 정확 계산 끝 {drv.get('exact_done')}, PEPS 끝 {drv.get('peps_done')}, 비교까지 끝 {drv.get('all_done')}; 로그의 실패 줄 {drv.get('n_failed')}개. "
                     + (f"정확 계산 실행당 {min(drv['exact_wall']):.0f}–{max(drv['exact_wall']):.0f} s (h_x = 0.5, {len(drv['exact_wall'])}건), {min(drv['exact0_wall']):.0f}–{max(drv['exact0_wall']):.0f} s (h_x = 0, {len(drv['exact0_wall'])}건)." if drv.get("exact_wall") and drv.get("exact0_wall") else "") + "\n")
    lines.append(f"PEPS 실행당 벽시계 시간: 최소 {cost.wall_hours.min():.2f}, 최대 {cost.wall_hours.max():.2f} h; 합 {cost.wall_hours.sum():.1f} 프로세스·시간 ({len(cost)}건; 프로세스당 4 스레드).\n")
    if "peak_GiB" in cost:
        lines.append(f"프로세스별 최대 상주 메모리(VmHWM 표본의 최댓값; kB는 1024 바이트): {cost.peak_GiB.min():.1f}–{cost.peak_GiB.max():.1f} GiB (표본이 있는 {int(cost.peak_GiB.notna().sum())}건).")
    if len(SM):
        k = SM.avail_GiB.idxmin()
        lines.append(f"기계 전체의 사용 가능 메모리(2분 간격 표본 {len(SM)}개): 최소 {SM.avail_GiB.min():.1f} GiB ({SM.utc[k]}, 그때 PEPS 프로세스 {int(SM.nproc[k])}개).")
    if len(RN):
        tot = RN.groupby("utc").rss_GiB.sum()
        lines.append(f"같은 표본 시각의 PEPS 프로세스 상주 메모리(VmRSS) 합의 최댓값: {tot.max():.1f} GiB ({tot.idxmax()}).")

    # ---- figure: pair trust time on 4x4 (ten landscapes) and 5x5 (three landscapes) for the three families at W = 0.5
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        FCOL = {"결합만": "#eb6834", "on-site만": "#1baf7a", "결합 + on-site": "#2a78d6"}; FMK = {"결합만": "s", "on-site만": "^", "결합 + on-site": "o"}
        FLAB = {"결합만": "coupling disorder only (W = 0.5)", "on-site만": "on-site disorder only", "결합 + on-site": "both (W = 0.5 and η)"}
        INK, MUTED, GRIDC = "#0b0b0b", "#52514e", "#e6e5e1"
        plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
        A4all = pd.read_csv(OUT / "allruns_L4_r0-9.csv")
        fig, ax = plt.subplots(1, 1, figsize=(9.5, 5.6))
        groups = [("4×4, η = 4\n(10 landscapes)", 4, 4.0), ("5×5, η = 4\n(3 landscapes)", 5, 4.0), ("4×4, η = 16\n(10 landscapes)", 4, 16.0), ("5×5, η = 16\n(3 landscapes)", 5, 16.0)]
        off = {"결합만": -0.24, "on-site만": 0.0, "결합 + on-site": 0.24}
        for i, (_lab, LL, eta) in enumerate(groups):
            for fam, (W, e) in (("결합만", (W1, 0.0)), ("on-site만", (0.0, eta)), ("결합 + on-site", (W1, eta))):
                v = (A4all[np.isclose(A4all.W, W) & np.isclose(A4all.eta, e)].t_tot_loop_pair.values if LL == 4 else get(W, e, "t_tot_loop_pair").values)
                xj = i + off[fam] + np.linspace(-0.07, 0.07, len(v))
                ax.plot(xj, v, linestyle="none", marker=FMK[fam], markersize=5, color=FCOL[fam], alpha=0.5, markeredgecolor="none", zorder=2)
                m, s, _ = mse(v)
                ax.errorbar([i + off[fam]], [m], yerr=[np.nan_to_num(s)], color=FCOL[fam], marker=FMK[fam], markersize=10, markeredgecolor="white", markeredgewidth=1.4, elinewidth=1.2, capsize=3, zorder=4, label=(FLAB[fam] if i == 0 else None))
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups]); ax.set_ylabel("pair trust time T_pair  (10 = never violated up to t = 10)"); ax.set_ylim(0, 11.6)
        ax.grid(axis="y", color=GRIDC, linewidth=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=9, frameon=False, loc="upper left", ncol=3, title="small marks: landscapes; large: mean ± SE", title_fontsize=8.5)
        ax.set_title(f"D = {D}: pair trust time with coupling disorder only, on-site disorder only, and both — 4×4 and 5×5", fontsize=11, loc="left", color=INK)
        fig.tight_layout(); fig.savefig(ROOT / "report/figures/X4_mix_L5.png", dpi=150, facecolor="white"); plt.close(fig)
        lines.append("\n그림: report/figures/X4_mix_L5.png")
    except Exception as exc:  # pragma: no cover
        lines.append(f"\n(그림 생략: {exc})")
    text = "\n".join(lines) + "\n"
    (OUT / f"summary_L{L}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""4x4 versus 5x5 bond-disorder benchmarks (D = 8) on the realisations they share, and what the candidate rules allow on each
lattice compared with the measured pair trust time. Descriptive; written after both benchmarks existed (2026-11-11).

Reads data/peps_bond/mechanism/break_L{4,5}.csv (scripts/mechanism_bond.py), data/peps_bond/pilot/perrun.csv
(scripts/analyze_pilot_bond.py; rule times R0, R1, R2, primary), the comparison CSVs data/peps_bond/compare/ (error of the
loop-corrected pair RDM against the exact run at every output time) and the on-site break tables data/peps/mechanism/break_L{4,5}.csv.

Definitions (as everywhere in report/D_bond.md): break time = last output time before the criterion is first violated;
total pair = loop-corrected pair RDM against exact (|dF| <= 0.01 and trace distance <= 0.02); total all = pair criterion plus
|dC_ab| <= 0.01 and the 3-site, 2x2 and 4-site-line distances <= 0.02; evolution = dense PEPS state against exact;
contraction = loop-corrected RDM against the dense PEPS state. On 5x5 the dense state exists only every 0.5 in time, so the
evolution and contraction break times lie on a 0.5 grid there (0.05 on 4x4) and are not compared between the lattices.
The bond landscape of a realisation r is shared by all lattice sizes (common random numbers anchored at the pair), so
5x5 minus 4x4 differences are paired; the two lattices are not independent samples of the disorder. The same landscape is also
reused by the three W values, so the independent unit is the landscape (three of them): a statistic pooled over W is formed by
averaging the paired difference over W for each landscape first and its standard error is taken over the three landscapes
(corrected 2026-11-11 after the codex review, which pointed out that sd / sqrt(9) over the nine pairs treats them as independent).

For the total pair criterion the script also records where the per-channel errors were read: t_bad (first violating output time),
the nearest time with a dense state (the two can differ, by up to 0.25 on 5x5), the evolution and contraction errors there, and
which one is larger by trace distance + |dF| / 2 (the score of scripts/mechanism_D.py) and by trace distance alone. The 4-site
inclusive criterion is applied to each channel separately on the 0.5 grid (contraction: loop-corrected RDMs of the four regions
against the dense state, |dF| and |dC_ab| of the loop result against the dense state).

To compare which error channel breaks first on equal footing, the evolution and loop-corrected contraction break times of both
lattices are also evaluated on the common 0.5 time grid (columns *_g05; for 5x5 this is the grid it has). The BP-only trust time
(BP pair RDM against exact, every output time) is recomputed from the comparison CSVs with scripts/table_D.py's definition.

Outputs in data/peps_bond/mechanism/: size_compare_perrun.csv, size_compare_paired.csv, size_compare_rules.csv, size_compare_order.csv,
size_compare_order_all.csv, size_compare.md

  python scripts/bond_size_compare.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from table_D import t_trust  # noqa: E402

PB = ROOT / "data/peps_bond"
OUT = PB / "mechanism"
D = 8
WS = (0.25, 0.5, 1.0)
CRITS = ("evo_pair", "con_bp_pair", "con_loop_pair", "con_loop_plaq", "tot_loop_pair", "tot_loop_all")
RULES = (("primary", "t_primary"), ("R1", "t_R1"), ("R2", "t_R2"), ("R0", "t_R0"))
F_TOL, TD_TOL = 0.01, 0.02


def mse(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x)
    return (float(x.mean()) if n else np.nan), (float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan), n


def fmt(m, s, nd=2, sign=False):
    if not np.isfinite(m):
        return "–"
    a = f"{m:+.{nd}f}" if sign else f"{m:.{nd}f}"
    return f"{a} ± {s:.{nd}f}" if np.isfinite(s) else a


def break_g05(t, bad):
    """Last time of the 0.5 grid before the first violation (0 if the first grid point already violates); censored if none."""
    idx = np.flatnonzero(bad)
    if idx.size == 0:
        return float(t[-1]), True
    k = int(idx[0])
    return (float(t[k - 1]) if k > 0 else 0.0), False


def order_label(te, ce, tc, cc):
    """Which channel breaks first: a censored channel never counts as the first one; equal grid times are a tie."""
    return "둘 다 검열" if (ce and cc) else ("시간진화" if (cc or (not ce and te < tc)) else ("수축" if (ce or tc < te) else "동시"))


def landscape_se(R, col, Ws=WS):
    """5x5 - 4x4 on the shared landscapes, pooled over W: average over W per landscape, then mean and SE over the landscapes."""
    d = pd.DataFrame({W: R[(R.L == 5) & (R.W == W)].set_index("r")[col] - R[(R.L == 4) & (R.W == W)].set_index("r")[col] for W in Ws}).dropna()
    per_r = d.mean(axis=1)
    m, s, n = mse(per_r.values)
    return m, s, n, float(np.nanmin(d.values)), float(np.nanmax(d.values))


def main():
    per = pd.read_csv(PB / "pilot" / "perrun.csv")
    rows = []
    nb = lambda x: np.nan_to_num(np.asarray(x, float), nan=np.inf)  # noqa: E731  an undefined error counts as a violation
    for L in (4, 5):
        b = pd.read_csv(OUT / f"break_L{L}.csv")
        b = b[(b.D == D) & b.W.isin(WS)]
        pts = pd.read_csv(OUT / f"points_L{L}.csv")
        pts = pts[pts.D == D]
        for (W, r), g in b.groupby(["W", "r"]):
            row = {"L": L, "W": W, "r": int(r)}
            for c in CRITS:
                x = g[g.criterion == c].iloc[0]
                row[f"t_{c}"] = float(x.t_good); row[f"cens_{c}"] = bool(x.censored)
            p = per[(per.L == L) & (per.W == W) & (per.r == r) & (per.D == D)]
            assert len(p) == 1, (L, W, r)
            p = p.iloc[0]
            cmp_ = pd.read_csv(PB / "compare" / f"L{L}_hx0.5_J1_Phi+_W{W:g}_D{D}_dt0.025_g8_eta0_r{int(r):04d}.csv").sort_values("t")
            for name, col in RULES:
                tr = float(p[col]); row[col] = tr
                sub = cmp_[cmp_.t <= tr + 1e-9]
                # largest actual error of the loop-corrected pair RDM inside the rule time (NaN = an undefined loop RDM inside it)
                row[f"max_dF_within_{name}"] = float(sub.loop_dfef_ab.max()) if sub.loop_dfef_ab.notna().all() else np.nan
                row[f"max_td_within_{name}"] = float(sub.td_looptot_pair.max()) if sub.td_looptot_pair.notna().all() else np.nan
                row[f"unsafe_{name}"] = bool(tr > row["t_tot_loop_pair"] + 1e-9)
                row[f"margin_{name}"] = row["t_tot_loop_pair"] - tr
            row["ended_by"] = p.ended_by
            # BP alone against exact (pair criterion), every output time
            row["t_bp_tot_pair"] = t_trust(cmp_, "bp_dfef_ab", "td_bptot_pair")
            # evolution and loop-corrected contraction break times on the common 0.5 grid
            g5 = pts[(pts.W == W) & (pts.r == r)].sort_values("t")
            g5 = g5[g5.dense.astype(bool) & (np.abs(g5.t / 0.5 - np.round(g5.t / 0.5)) < 1e-9)]
            assert len(g5) == 21, (L, W, r, len(g5))
            te, ce = break_g05(g5.t.values, (nb(g5.td_evo_pair) > TD_TOL) | (nb(g5.dfef_ab) > F_TOL))
            tc, cc = break_g05(g5.t.values, (nb(g5.td_loop_pair) > TD_TOL) | (nb(g5.con_dF_loop) > F_TOL))
            row.update({"t_evo_pair_g05": te, "cens_evo_pair_g05": ce, "t_con_loop_pair_g05": tc, "cens_con_loop_pair_g05": cc})
            if L == 5:   # the 5x5 dense grid is the 0.5 grid: must reproduce the break table
                assert te == row["t_evo_pair"] and tc == row["t_con_loop_pair"], (W, r, te, tc)
            row["order_g05"] = order_label(te, ce, tc, cc)
            # where the channel errors are read when the total pair error first violates: nearest time with a dense state
            ga = pts[(pts.W == W) & (pts.r == r)].sort_values("t")
            bad_tot = (nb(ga.td_looptot_pair) > TD_TOL) | (nb(ga.loop_dfef_ab) > F_TOL)
            if bad_tot.any():
                tb = float(ga.t.values[np.flatnonzero(bad_tot)[0]])
                gd = ga[ga.dense.astype(bool)]
                kd = int(np.argmin(np.abs(gd.t.values - tb)))
                x = gd.iloc[kd]
                qe, qc = float(np.nan_to_num(x.td_evo_pair) + np.nan_to_num(x.dfef_ab) / 2), float(np.nan_to_num(x.td_loop_pair) + np.nan_to_num(x.con_dF_loop) / 2)
                row.update({"t_bad_tot_pair": tb, "t_dense_used": float(x.t), "td_evo_at_dense": float(x.td_evo_pair), "td_con_at_dense": float(x.td_loop_pair),
                            "dF_evo_at_dense": float(x.dfef_ab), "dF_con_at_dense": float(x.con_dF_loop), "score_evo": qe, "score_con": qc,
                            "larger_by_score": "evo" if qe >= qc else "con", "larger_by_td": "evo" if x.td_evo_pair >= x.td_loop_pair else "con"})
                assert row["larger_by_score"] == g[g.criterion == "tot_loop_pair"].channel.iloc[0], (L, W, r)   # the label of mechanism_D.py
            # the 4-site inclusive criterion applied to each channel separately, 0.5 grid
            z = np.load(PB / f"L{L}_hx0.5_J1_Phi+_W{W:g}_D{D}_dt0.025_g8" / f"eta0_r{int(r):04d}.npz")
            tz = np.asarray(z["times"], float); dC = np.abs(np.asarray(z["loop_C_ab"], float) - np.asarray(z["C_ab"], float))
            dCg = np.array([dC[int(np.argmin(np.abs(tz - tt)))] for tt in g5.t.values])
            assert all(abs(tz[int(np.argmin(np.abs(tz - tt)))] - tt) < 1e-9 for tt in g5.t.values)
            bad_e = (nb(g5.td_evo_pair) > TD_TOL) | (nb(g5.dfef_ab) > F_TOL) | (nb(g5.dC_ab) > F_TOL)
            bad_c = (nb(g5.td_loop_pair) > TD_TOL) | (nb(g5.con_dF_loop) > F_TOL) | (nb(dCg) > F_TOL)
            for reg in ("tri", "plaq", "line4"):
                bad_e |= nb(g5[f"td_evo_{reg}"]) > TD_TOL; bad_c |= nb(g5[f"td_loop_{reg}"]) > TD_TOL
            tea, cea = break_g05(g5.t.values, bad_e); tca, cca = break_g05(g5.t.values, bad_c)
            row.update({"t_evo_all_g05": tea, "cens_evo_all_g05": cea, "t_con_all_g05": tca, "cens_con_all_g05": cca, "order_all_g05": order_label(tea, cea, tca, cca)})
            rows.append(row)
    R = pd.DataFrame(rows).sort_values(["L", "W", "r"]).reset_index(drop=True)
    R.to_csv(OUT / "size_compare_perrun.csv", index=False)

    lines = ["# 결합 무질서: 4×4 대 5×5 벤치마크 (D = 8; scripts/bond_size_compare.py)\n",
             "깨짐 시각 = 기준을 처음 어기기 직전의 출력 시각. 총오차 = loop 보정 RDM 대 정확 계산(출력 간격 0.05). 시간진화·수축 깨짐 시각은 dense PEPS 상태가 필요해 5×5에서는 0.5 격자, 4×4에서는 0.05 격자다(격자 사이에 견주지 않는다). "
             "같은 실현 r은 두 격자에서 같은 결합 지형을 쓰므로(쌍 기준 공통 난수) 5×5 − 4×4는 짝지은 차이이고, 두 격자는 무질서의 독립 표본이 아니다. ± 는 표준오차.\n",
             "## 실행별 깨짐 시각\n",
             "| L | W | r | 시간진화 (쌍) | 수축 BP만 (쌍) | 수축 loop 보정 (쌍) | 수축 loop 보정 (2×2) | 총오차 (쌍) | 총오차 (4-사이트 포함) |", "|---|---|---|---|---|---|---|---|---|"]
    star = lambda t, c: f"{t:.2f}" + ("*" if c else "")  # noqa: E731
    for x in R.itertuples():
        lines.append(f"| {x.L} | {x.W:g} | {x.r} | " + " | ".join(star(getattr(x, f"t_{c}"), getattr(x, f"cens_{c}")) for c in CRITS) + " |")
    lines.append("\n\\* t = 10까지 기준을 어기지 않은 실행(검열).")

    # which channel breaks first, both lattices on the common 0.5 grid
    lines += ["\n## 먼저 깨진 채널 (두 격자 모두 0.5 시간 격자에서 평가; 시간진화 = dense PEPS 대 정확, 수축 = loop 보정 쌍 RDM 대 dense PEPS)\n",
              "실행 수: 시간진화 먼저 / 수축 먼저 / 같은 격자 시각 / 둘 다 t = 10까지 안 깨짐. 5×5와 지형을 공유하는 것은 r 0..2다.\n",
              "| L | 실현 | " + " | ".join(f"W = {W:g}" for W in WS) + " | 합 | 깨짐 시각의 범위: 시간진화 | 수축 (loop 보정) |", "|---|---|" + "---|" * (len(WS) + 3)]
    orows = []
    for L, rsel, label in ((4, (0, 1, 2), "r 0..2"), (4, (0, 1, 2, 3, 4), "r 0..4"), (5, (0, 1, 2), "r 0..2")):
        g = R[(R.L == L) & R.r.isin(rsel)]
        cnt = lambda h: " / ".join(str(int((h.order_g05 == k).sum())) for k in ("시간진화", "수축", "동시", "둘 다 검열"))  # noqa: E731
        lines.append(f"| {L} | {label} | " + " | ".join(cnt(g[g.W == W]) for W in WS) + f" | {cnt(g)} | {g.t_evo_pair_g05.min():.1f}–{g.t_evo_pair_g05.max():.1f} | {g.t_con_loop_pair_g05.min():.1f}–{g.t_con_loop_pair_g05.max():.1f}"
                     + (f" (검열 {int(g.cens_con_loop_pair_g05.sum())})" if g.cens_con_loop_pair_g05.any() else "") + " |")
        for W in list(WS) + [np.nan]:
            h = g if not np.isfinite(W) else g[g.W == W]
            orows.append({"L": L, "realisations": label, "W": W, "n": len(h), **{k: int((h.order_g05 == v).sum()) for k, v in (("evo_first", "시간진화"), ("con_first", "수축"), ("tie", "동시"), ("both_censored", "둘 다 검열"))},
                          "t_evo_g05_min": h.t_evo_pair_g05.min(), "t_evo_g05_max": h.t_evo_pair_g05.max(), "t_evo_g05_mean": h.t_evo_pair_g05.mean(),
                          "t_con_g05_min": h.t_con_loop_pair_g05.min(), "t_con_g05_max": h.t_con_loop_pair_g05.max(), "t_con_g05_mean": h.t_con_loop_pair_g05.mean(), "con_censored": int(h.cens_con_loop_pair_g05.sum())})
    pd.DataFrame(orows).to_csv(OUT / "size_compare_order.csv", index=False)
    lines += ["\n4-사이트 포함 기준을 채널마다 따로 적용했을 때(0.5 격자; 수축 = loop 보정 RDM 네 영역·F·C_ab 대 dense PEPS):\n",
              "| L | 실현 | " + " | ".join(f"W = {W:g}" for W in WS) + " | 합 | 깨짐 시각의 범위: 시간진화 | 수축 (loop 보정) |", "|---|---|" + "---|" * (len(WS) + 3)]
    oarows = []
    for L, rsel, label in ((4, (0, 1, 2), "r 0..2"), (4, (0, 1, 2, 3, 4), "r 0..4"), (5, (0, 1, 2), "r 0..2")):
        g = R[(R.L == L) & R.r.isin(rsel)]
        cnt = lambda h: " / ".join(str(int((h.order_all_g05 == k).sum())) for k in ("시간진화", "수축", "동시", "둘 다 검열"))  # noqa: E731
        lines.append(f"| {L} | {label} | " + " | ".join(cnt(g[g.W == W]) for W in WS) + f" | {cnt(g)} | {g.t_evo_all_g05.min():.1f}–{g.t_evo_all_g05.max():.1f} | {g.t_con_all_g05.min():.1f}–{g.t_con_all_g05.max():.1f} |")
        for W in list(WS) + [np.nan]:
            h = g if not np.isfinite(W) else g[g.W == W]
            oarows.append({"L": L, "realisations": label, "W": W, "n": len(h), **{k: int((h.order_all_g05 == v).sum()) for k, v in (("evo_first", "시간진화"), ("con_first", "수축"), ("tie", "동시"), ("both_censored", "둘 다 검열"))},
                           "t_evo_all_g05_min": h.t_evo_all_g05.min(), "t_evo_all_g05_max": h.t_evo_all_g05.max(), "t_con_all_g05_min": h.t_con_all_g05.min(), "t_con_all_g05_max": h.t_con_all_g05.max()})
    pd.DataFrame(oarows).to_csv(OUT / "size_compare_order_all.csv", index=False)
    lines += ["\n## 쌍 총오차가 처음 허용치를 넘을 때 두 채널의 크기 (가장 가까운 dense 시각에서 읽음)\n",
              "t_bad = 총오차(loop 보정 쌍 RDM 대 정확)가 처음 기준을 어긴 출력 시각. 채널별 오차는 dense 상태가 있는 가장 가까운 시각의 값이다(5×5에서는 최대 0.25 떨어진다). 점수 = trace distance + \\|ΔF\\| / 2 (`scripts/mechanism_D.py`의 분류).\n",
              "| L | W | r | t_bad | 읽은 dense 시각 | 시간진화: 거리 / \\|ΔF\\| | 수축: 거리 / \\|ΔF\\| | 점수로 큰 쪽 | 거리만으로 큰 쪽 |", "|---|---|---|---|---|---|---|---|---|"]
    kor = {"evo": "시간진화", "con": "수축"}
    for x in R.itertuples():
        lines.append(f"| {x.L} | {x.W:g} | {x.r} | {x.t_bad_tot_pair:.2f} | {x.t_dense_used:.2f} | {x.td_evo_at_dense:.4f} / {x.dF_evo_at_dense:.4f} | {x.td_con_at_dense:.4f} / {x.dF_con_at_dense:.4f} | {kor[x.larger_by_score]} | {kor[x.larger_by_td]} |")
    lines.append("\n큰 쪽의 수(시간진화 / 수축): " + "; ".join(
        f"{L}×{L} ({lab}) 점수 {int((g.larger_by_score == 'evo').sum())} / {int((g.larger_by_score == 'con').sum())}, 거리만 {int((g.larger_by_td == 'evo').sum())} / {int((g.larger_by_td == 'con').sum())}, t_bad와 읽은 시각이 다른 실행 {int((np.abs(g.t_bad_tot_pair - g.t_dense_used) > 1e-9).sum())}건"
        for L, lab, g in ((4, "W ≥ 0.25, r 0..4", R[R.L == 4]), (5, "r 0..2", R[R.L == 5]))) + ".")
    lines.append("\nBP만 쓴 쌍 신뢰 시각(BP 쌍 RDM 대 정확 계산, 출력 간격 0.05; 평균 ± SE): " + "; ".join(
        f"{L}×{L} " + " / ".join(fmt(*mse(R[(R.L == L) & (R.W == W)].t_bp_tot_pair)[:2]) for W in WS) for L in (4, 5)) + " (W = 0.25 / 0.5 / 1).")

    # group means per lattice and the clean reference of the same lattice
    lines += ["\n## 그룹 평균 (± SE)과 무질서 없는 계 대비 증가\n",
              "무질서 없는 계(on-site η = 0)는 한 번의 계산이라 표준오차가 없다. 증가 = 그룹 평균 − 무질서 없는 값, ± 는 그룹의 SE.\n",
              "| L | W | n | 총오차 (쌍) | 무질서 없음 | 증가 | 총오차 (4-사이트 포함) | 무질서 없음 | 증가 |", "|---|---|---|---|---|---|---|---|---|"]
    clean = {}
    for L in (4, 5):
        ob = pd.read_csv(ROOT / f"data/peps/mechanism/break_L{L}.csv")
        ob = ob[(ob.D == D) & (ob.eta == 0)]
        clean[L] = {c: float(ob[ob.criterion == c].t_good.mean()) for c in ("tot_loop_pair", "tot_loop_all")}
    grp = []
    for L in (4, 5):
        for W in WS:
            g = R[(R.L == L) & (R.W == W)]
            mp, sp, n = mse(g.t_tot_loop_pair); ma, sa, _ = mse(g.t_tot_loop_all)
            cp, ca = clean[L]["tot_loop_pair"], clean[L]["tot_loop_all"]
            lines.append(f"| {L} | {W:g} | {n} | {fmt(mp, sp)} | {cp:.2f} | {fmt(mp - cp, sp, sign=True)} | {fmt(ma, sa)} | {ca:.2f} | {fmt(ma - ca, sa, sign=True)} |")
            grp.append({"kind": "group", "L": L, "W": W, "n": n, "t_tot_pair": mp, "t_tot_pair_se": sp, "clean_pair": cp, "gain_pair": mp - cp, "t_tot_all": ma, "t_tot_all_se": sa, "clean_all": ca, "gain_all": ma - ca})

    # paired 5x5 - 4x4 on the shared realisations
    lines += ["\n## 같은 지형의 5×5 − 4×4 (짝지은 차이, 평균 ± SE (n) [최소, 최대])\n",
              "독립 단위는 지형(셋)이다. 같은 지형이 세 W에 다시 쓰이므로, 마지막 열은 지형마다 세 W의 차이를 먼저 평균하고 그 지형별 값 셋의 평균 ± SE를 낸 것이다(대괄호는 아홉 쌍의 최소·최대).\n",
              "| 양 | " + " | ".join(f"W = {W:g}" for W in WS) + " | 세 W 평균의 지형별 값: 평균 ± SE (지형 수) [아홉 쌍의 최소, 최대] |", "|---|" + "---|" * (len(WS) + 1)]
    pr = []
    quantities = (("총오차 (쌍)", "t_tot_loop_pair"), ("총오차 (4-사이트 포함)", "t_tot_loop_all"), ("BP만, 총오차 (쌍)", "t_bp_tot_pair"),
                  ("시간진화 (쌍; 0.5 격자)", "t_evo_pair_g05"), ("수축 loop 보정 (쌍; 0.5 격자)", "t_con_loop_pair_g05"),
                  ("시간진화 (4-사이트 포함; 0.5 격자)", "t_evo_all_g05"), ("수축 loop 보정 (4-사이트 포함; 0.5 격자)", "t_con_all_g05"), ("primary 규칙 시각", "t_primary"), ("R1 규칙 시각", "t_R1"), ("R2 규칙 시각", "t_R2"), ("R0 규칙 시각", "t_R0"))
    for name, col in quantities:
        cells, alld = [], []
        for W in WS:
            a = R[(R.L == 5) & (R.W == W)].set_index("r")[col]; b = R[(R.L == 4) & (R.W == W)].set_index("r")[col]
            d = (a - b).dropna(); alld.extend(d.values)
            m, s, n = mse(d.values)
            cells.append(f"{fmt(m, s, sign=True)} ({n}) [{d.min():+.2f}, {d.max():+.2f}]")
            pr.append({"quantity": col, "W": W, "mean_diff": m, "se": s, "n": n, "min": float(d.min()), "max": float(d.max())})
        m, s, n, lo, hi = landscape_se(R, col)
        assert abs(lo - np.min(alld)) < 1e-12 and abs(hi - np.max(alld)) < 1e-12 and abs(m - np.mean(alld)) < 1e-12
        pr.append({"quantity": col, "W": np.nan, "mean_diff": m, "se": s, "n": n, "min": lo, "max": hi})
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {fmt(m, s, sign=True)} ({n}) [{lo:+.2f}, {hi:+.2f}] |")
    pd.concat([pd.DataFrame(grp), pd.DataFrame(pr).assign(kind="paired_L5_minus_L4")], ignore_index=True).to_csv(OUT / "size_compare_paired.csv", index=False)

    # rules against the measured pair trust time
    lines += ["\n## 후보 규칙이 허락한 시각 대 실제 쌍 신뢰 시각\n",
              "R0 = on-site에서 정한 쌍 규칙(누적 절단 ≤ 1e−4, BP–loop 쌍 거리 ≤ 0.075), R1 = 조인 문턱(6.3e−5, 0.056; 4×4 결합 무질서 60건에 맞춘 값), R2 = 가장 큰 bond 초과의 누적 최대 ≤ 0.355(4×4 on-site에서 정한 값)와 BP–loop ≤ 0.075, primary = min(R1, R2). "
              "늦음 = 규칙 시각이 실제 신뢰 시각보다 늦은 실행 수. 여유 = 실제 − 규칙. 규칙 안의 실제 오차 = 규칙 시각까지 loop 보정 쌍 RDM의 최대 |ΔF|와 최대 trace distance(허용치 0.01, 0.02)의 그룹 내 최댓값.\n",
              "| L | 규칙 | 실행 | 늦음 | 규칙 시각 (평균 [최소, 최대]) | 실제 (평균 [최소, 최대]) | 여유 (평균 [최소, 최대]) | 규칙 / 실제 (평균) | 규칙 안의 최대 \\|ΔF\\| | 규칙 안의 최대 거리 |", "|---|---|---|---|---|---|---|---|---|---|"]
    rr = []
    for L in (4, 5):
        g = R[R.L == L]
        for name, col in RULES:
            mg = g[f"margin_{name}"]
            lines.append(f"| {L} | {name} | {len(g)} | {int(g[f'unsafe_{name}'].sum())} | {g[col].mean():.2f} [{g[col].min():.2f}, {g[col].max():.2f}] | {g.t_tot_loop_pair.mean():.2f} [{g.t_tot_loop_pair.min():.2f}, {g.t_tot_loop_pair.max():.2f}] | "
                         f"{mg.mean():.2f} [{mg.min():.2f}, {mg.max():.2f}] | {(g[col] / g.t_tot_loop_pair).mean():.2f} | {g[f'max_dF_within_{name}'].max():.4f} | {g[f'max_td_within_{name}'].max():.4f} |")
            for W in WS:
                h = g[g.W == W]
                rr.append({"L": L, "rule": name, "W": W, "n": len(h), "unsafe": int(h[f"unsafe_{name}"].sum()), "t_rule_mean": h[col].mean(), "t_rule_min": h[col].min(), "t_rule_max": h[col].max(),
                           "t_actual_mean": h.t_tot_loop_pair.mean(), "margin_mean": h[f"margin_{name}"].mean(), "margin_min": h[f"margin_{name}"].min(), "margin_max": h[f"margin_{name}"].max(),
                           "ratio_mean": (h[col] / h.t_tot_loop_pair).mean(), "max_dF_within": h[f"max_dF_within_{name}"].max(), "max_td_within": h[f"max_td_within_{name}"].max()})
            rr.append({"L": L, "rule": name, "W": np.nan, "n": len(g), "unsafe": int(g[f"unsafe_{name}"].sum()), "t_rule_mean": g[col].mean(), "t_rule_min": g[col].min(), "t_rule_max": g[col].max(),
                       "t_actual_mean": g.t_tot_loop_pair.mean(), "margin_mean": mg.mean(), "margin_min": mg.min(), "margin_max": mg.max(),
                       "ratio_mean": (g[col] / g.t_tot_loop_pair).mean(), "max_dF_within": g[f"max_dF_within_{name}"].max(), "max_td_within": g[f"max_td_within_{name}"].max()})
    pd.DataFrame(rr).to_csv(OUT / "size_compare_rules.csv", index=False)
    lines.append("\n주의: 5×5의 결합 지형은 4×4와 같은 난수 지형의 확장이고(쌍 주변의 결합이 같다), R1의 문턱은 그 4×4 실행들에 맞춘 값이다. 5×5는 다른 격자 크기의 시험이지 새 무질서 표본의 시험이 아니다. 지형은 세 개(r 0..2)다.")
    text = "\n".join(lines) + "\n"
    (OUT / "size_compare.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

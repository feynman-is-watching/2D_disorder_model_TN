#!/usr/bin/env python
"""Bond-disorder benchmark analysis (report/D_bond_plan.md): does the mechanism found for on-site disorder
(report/D_mechanism.md) carry over to coupling disorder J_ij = 1 + W u_ij (eta = 0)?

For every PEPS run (L, D, W, r) of scripts/bench_D_bond.sh this builds the same per-time table and break table
as scripts/mechanism_D.py, with the commuting baseline S0(t) taken from the h_x = 0 exact run of the same
couplings (it now depends on the realisation), and tests the pre-registered hypotheses:
  H1 capacity rule: the pair error of the dense PEPS breaks at dS_max ~ 0.3 L ln D (within +-0.05);
  H2 effective detuning: trust times at W are those of on-site disorder at eta = 2W (equal spread of the
     single-flip detuning, sd = 4W/sqrt3 = 2 eta/sqrt3), so W <= 1 hardly widens the trust region;
  H3 the excess entanglement dS(t) at W grows like the on-site one at eta = 2W;
  H4 the 4-site observables break at a W-independent time (loop order versus region size).
The two disorder kinds are independent random streams, so kind-to-kind differences carry unpaired standard
errors; differences between W values use the same landscape and carry paired ones. Break times of runs that
never break are censored at the last output time (t = 10); their number is always shown.
Also: transfer of the on-site internal-indicator rule (theta_tr = 1e-4, theta_bl = 7.5e-2) to bond disorder,
and the bond-filling diagnostics from the simple-update spectra (internal, usable without an exact reference).

Outputs in data/peps_bond/mechanism/: points_L{L}.csv, break_L{L}.csv, hyp_L{L}.csv, rule_L{L}.csv, curves_L{L}.csv, channel_order_L{L}.csv,
break_bonds_L{L}.csv (per run), break_heterogeneity_L{L}.csv (per group), break_constancy_L{L}.csv, bond_heterogeneity_L{L}.csv, summary_L{L}.md; figures report/figures/B1_dS_bond_L{L}.png, B2_collapse_L{L}.png, B3_capacity_L{L}.png.

  python scripts/mechanism_bond.py --L 4 --D 2 4 8 --W 0.1 0.25 0.5 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from indicators_D import first_exceed  # noqa: E402
from mechanism_D import analyse_run, bond_entropy_baseline, match_threshold, x0_profile, THETA_TR, THETA_BL  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

XB, PB = ROOT / "data/exact_bond", ROOT / "data/peps_bond"
CRITS = ("evo_pair", "con_bp_pair", "con_loop_pair", "con_loop_plaq", "tot_loop_pair", "tot_loop_all")
THETA_TR_ALL, THETA_BL_ALL = 3.98e-5, 1.0e-2  # full-criterion rule of report/D_report.md section 5


def paths(L: int, D: int, W: float, r: int):
    tag = f"L{L}_hx0.5_J1_Phi+_W{W:g}"
    return (PB / "compare" / f"{tag}_D{D}_dt0.025_g8_eta0_r{r:04d}.csv", PB / f"{tag}_D{D}_dt0.025_g8" / f"eta0_r{r:04d}.npz",
            XB / tag / f"eta0_r{r:04d}.npz", XB / f"L{L}_hx0_J1_Phi+_W{W:g}" / f"eta0_r{r:04d}.npz")


def mse(x):
    """(mean, standard error, n) of the finite entries."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, 0
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan), n


def fmt(m, s, nd=2):
    if not np.isfinite(m):
        return "–"
    return f"{m:.{nd}f} ± {s:.{nd}f}" if np.isfinite(s) else f"{m:.{nd}f}"


def bp_ok_until(g: pd.DataFrame) -> float:
    conv = g.bp_converged.astype(bool).values
    bad = np.flatnonzero(~conv)
    if bad.size == 0:
        return float(g.t.iloc[-1])
    return float(g.t.iloc[bad[0] - 1]) if bad[0] > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--D", type=int, nargs="+", default=[8])
    ap.add_argument("--W", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--rmax", type=int, default=9)
    ap.add_argument("--figdir", default=str(ROOT / "report/figures"))
    args = ap.parse_args()
    L = args.L
    lat = Lattice(L)
    a, b = lat.pair()
    ext = [k for k, (i, j) in enumerate(lat.bonds()) if (i in (a, b)) != (j in (a, b))]
    outdir = PB / "mechanism"
    outdir.mkdir(parents=True, exist_ok=True)
    pts, brk, checks, missing = [], [], [], []
    for D in args.D:
        for W in args.W:
            for r in range(args.rmax + 1):
                csv, peps, exact, exact0 = paths(L, D, W, r)
                if not exact.exists():
                    continue  # realisation not part of the design
                if not (csv.exists() and peps.exists() and exact0.exists()):
                    missing.append((D, W, r))
                    continue
                E0 = np.load(exact0)
                t0 = np.asarray(E0["times"], float)
                o, rows = analyse_run(L, D, 0.0, r, csv, lat, t0, np.asarray(E0["S_half"], float), peps=peps, exact=exact)
                o.insert(3, "W", W)
                for row in rows:
                    row["W"] = W
                pts.append(o); brk.extend(rows)
                if D == args.D[0]:  # closed forms of the commuting evolution with these couplings (once per (W, r))
                    Jb = np.asarray(E0["J_bond"], float)
                    c = np.abs(np.prod(np.cos(2 * np.outer(t0, Jb[ext])), axis=1))
                    checks.append({"W": W, "r": r, "dC": float(np.abs(E0["C_ab"] - c).max()), "dF": float(np.abs(E0["fef_ab"] - (1 + c) / 2).max()),
                                   "dX": float(np.abs(np.asarray(E0["X"]) - x0_profile(lat, np.zeros(lat.N), t0, J=Jb)).max()),
                                   "Jmin": float(Jb.min()), "Jmax": float(Jb.max())})
    if not pts:
        raise SystemExit("no bond-disorder runs found")
    pts = pd.concat(pts, ignore_index=True)
    brk = pd.DataFrame(brk)
    pts.to_csv(outdir / f"points_L{L}.csv", index=False)
    brk.to_csv(outdir / f"break_L{L}.csv", index=False)
    checks = pd.DataFrame(checks)
    Ds = sorted(pts.D.unique()); Ws = sorted(pts.W.unique()); Dref = max(Ds)
    # on-site reference (scripts/mechanism_D.py)
    on_brk = pd.read_csv(ROOT / f"data/peps/mechanism/break_L{L}.csv")
    on_pts = pd.read_csv(ROOT / f"data/peps/mechanism/points_L{L}.csv")
    on_etas = sorted(on_brk.eta.unique())

    def on_match(W):  # on-site strength with the same detuning spread, if it was run
        return next((e for e in on_etas if abs(e - 2 * W) < 1e-9), None)

    lines = [f"# 결합 무질서 벤치마크 분석 L = {L} (scripts/mechanism_bond.py)\n",
             f"실행 수: " + ", ".join(f"D = {D}: {pts[pts.D == D].groupby(['W', 'r']).ngroups}" for D in Ds) + (f"; 누락 {missing}" if missing else "") + "\n",
             f"h_x = 0 닫힌 식 대조 ({len(checks)}개 (W, r)): 최대 |C_ab − Π|cos 2J_k t|| = {checks.dC.max():.1e}, |F − (1 + C)/2| = {checks.dF.max():.1e}, "
             f"|⟨X_i⟩ − Π_j cos 2J_ij t| = {checks.dX.max():.1e}; J_ij 범위 " + ", ".join(f"W = {W:g}: [{g.Jmin.min():.2f}, {g.Jmax.max():.2f}]" for W, g in checks.groupby("W")) + "\n"]
    hyp = []

    # ------------------------------------------------------------------ overview
    lines.append("## 개요: 기준별 깨짐 시각 (실현 평균 ± SE; 괄호 = t = 10까지 안 깨진 실행 수)\n")
    lines.append("채널 표기 두 가지: '점수' = 총오차가 처음 어긴 시각에 거리 + |ΔF|/2가 더 큰 채널(evo 또는 con); '순서' = 채널별 깨짐 시각(evo pair 대 con loop pair)이 이른 쪽(같은 출력 시각이면 동시; 한쪽만 t = 10까지 안 깨졌으면 깨진 쪽; 둘 다 안 깨졌으면 순서 미확정).\n")
    lines.append("| D | W | n | evo pair | con BP pair | con loop pair | con loop plaq | total pair (점수 채널) | 먼저 깨진 채널 (순서): evo / con / 동시 | total 전체 (처음 어긴 항목) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")

    order_rows = []

    def order_counts(ev, co):
        """Which channel breaks first per run: evo, con, tie (both break at the same output time), or undetermined (both censored at
        the last output time). A censored channel never counts as the first one."""
        ev, co = ev.set_index("r"), co.set_index("r")
        out = {"evo_first": 0, "con_first": 0, "tie": 0, "both_censored": 0}
        for r_ in ev.index:
            te, tc, ce, cc = ev.t_good[r_], co.t_good[r_], bool(ev.censored[r_]), bool(co.censored[r_])
            if ce and cc:
                out["both_censored"] += 1
            elif cc or (not ce and te < tc):
                out["evo_first"] += 1
            elif ce or tc < te:
                out["con_first"] += 1
            else:
                out["tie"] += 1
        return out

    def cell(g, extra=None):
        if not len(g):
            return "–"
        m, s, _ = mse(g.t_good)
        txt = fmt(m, s) + (f" ({int(g.censored.sum())})" if g.censored.any() else "")
        if extra and extra in g and g[~g.censored.astype(bool)][extra].notna().any():
            txt += " " + "/".join(f"{k}:{v}" for k, v in g[~g.censored.astype(bool)][extra].value_counts().items())
        return txt
    for D in Ds:
        for W in Ws:
            sel = lambda c: brk[(brk.criterion == c) & (brk.D == D) & (brk.W == W)]  # noqa: E731
            oc = order_counts(sel('evo_pair'), sel('con_loop_pair'))
            order = f"{oc['evo_first']} / {oc['con_first']} / {oc['tie']}" + (f" (둘 다 검열 {oc['both_censored']})" if oc['both_censored'] else "")
            order_rows.append({"D": D, "W": W, **oc})
            lines.append(f"| {D} | {W:g} | {len(sel('evo_pair'))} | {cell(sel('evo_pair'))} | {cell(sel('con_bp_pair'))} | {cell(sel('con_loop_pair'))} | {cell(sel('con_loop_plaq'))} | "
                         f"{cell(sel('tot_loop_pair'), 'channel')} | {order} | {cell(sel('tot_loop_all'), 'failed')} |")

    pd.DataFrame(order_rows).to_csv(outdir / f"channel_order_L{L}.csv", index=False)
    on_parts = []
    for e in on_etas:
        oc = order_counts(on_brk[(on_brk.criterion == "evo_pair") & (on_brk.D == Dref) & (on_brk.eta == e)], on_brk[(on_brk.criterion == "con_loop_pair") & (on_brk.D == Dref) & (on_brk.eta == e)])
        on_parts.append(f"η = {e:g}: evo {oc['evo_first']} / con {oc['con_first']} / 동시 {oc['tie']}" + (f" / 둘 다 검열(순서 미확정) {oc['both_censored']}" if oc['both_censored'] else ""))
    lines.append("\non-site 기준(같은 '순서' 정의, D = %d): " % Dref + "; ".join(on_parts))

    # ------------------------------------------------------------------ H1 capacity
    lines.append("\n## H1 용량 규칙: dense PEPS의 pair 오차가 깨지는 순간의 dS_max (검열 제외), ÷ (L ln D)\n")
    lines.append("| D | W | n_unc | dS_max 평균 ± sd | 비율 | on-site 전체 (η 전부, 검열 제외) |")
    lines.append("|---|---|---|---|---|---|")
    for D in Ds:
        cap = L * np.log(D)
        bu = brk[(brk.criterion == "evo_pair") & (brk.D == D) & (~brk.censored.astype(bool))]
        ou = on_brk[(on_brk.criterion == "evo_pair") & (on_brk.D == D) & (~on_brk.censored.astype(bool))]
        on_txt = f"{ou.dS_max_good.mean():.2f} ± {ou.dS_max_good.std():.2f} ({ou.dS_max_good.mean() / cap:.2f}, n = {len(ou)})" if len(ou) else "–"
        for W in Ws:
            g = bu[bu.W == W]
            if len(g):
                lines.append(f"| {D} | {W:g} | {len(g)} | {g.dS_max_good.mean():.2f} ± {g.dS_max_good.std():.2f} | {g.dS_max_good.mean() / cap:.2f} | |")
                hyp.append({"hyp": "H1", "D": D, "W": W, "quantity": "dS_max_at_evo_break", "bond_mean": g.dS_max_good.mean(), "bond_sd": g.dS_max_good.std(), "n": len(g),
                            "ratio": g.dS_max_good.mean() / cap})
        if len(bu):
            ratio = bu.dS_max_good.mean() / cap
            verdict = "범위 안" if abs(ratio - 0.3) <= 0.05 else "범위 밖"
            lines.append(f"| {D} | 전체 | {len(bu)} | {bu.dS_max_good.mean():.2f} ± {bu.dS_max_good.std():.2f} | **{ratio:.2f}** ({verdict}: 0.30 ± 0.05) | {on_txt} |")
            hyp.append({"hyp": "H1", "D": D, "W": np.nan, "quantity": "dS_max_at_evo_break_all", "bond_mean": bu.dS_max_good.mean(), "bond_sd": bu.dS_max_good.std(), "n": len(bu),
                        "ratio": ratio, "site_mean": ou.dS_max_good.mean() if len(ou) else np.nan, "site_sd": ou.dS_max_good.std() if len(ou) else np.nan})

    # ------------------------------------------------------------------ H2 effective detuning
    lines.append("\n## H2 유효 detuning: 결합 무질서 W 대 on-site η = 2W의 깨짐 시각 (평균 ± SE; 차이는 비짝 SE; 괄호 = 검열 수)\n")
    lines.append("| D | 기준 | W | 결합 무질서 | on-site η = 2W | 차이 (결합 − on-site) | on-site η = 0 |")
    lines.append("|---|---|---|---|---|---|---|")
    for D in Ds:
        for crit in CRITS:
            o0 = on_brk[(on_brk.criterion == crit) & (on_brk.D == D) & (on_brk.eta == 0)]
            for W in Ws:
                g = brk[(brk.criterion == crit) & (brk.D == D) & (brk.W == W)]
                if not len(g):
                    continue
                e = on_match(W)
                o = on_brk[(on_brk.criterion == crit) & (on_brk.D == D) & (on_brk.eta == e)] if e is not None else on_brk.iloc[:0]
                mb, sb, nb_ = mse(g.t_good); mo, so, no = mse(o.t_good)
                if no:
                    d = mb - mo
                    sd = float(np.sqrt(np.nan_to_num(sb) ** 2 + np.nan_to_num(so) ** 2))
                    dtxt = f"{d:+.2f} ± {sd:.2f}"
                else:
                    d = sd = np.nan; dtxt = "–"
                cen = lambda h: f" ({int(h.censored.sum())})" if len(h) and h.censored.any() else ""  # noqa: E731
                lines.append(f"| {D} | {crit} | {W:g} | {fmt(mb, sb)}{cen(g)} | {(fmt(mo, so) + cen(o)) if no else '– (미실행)'} | {dtxt} | {fmt(*mse(o0.t_good)[:2]) if len(o0) else '–'} |")
                hyp.append({"hyp": "H2", "D": D, "W": W, "quantity": f"t_break_{crit}", "bond_mean": mb, "bond_se": sb, "n": nb_, "bond_censored": int(g.censored.sum()),
                            "site_eta": e, "site_mean": mo, "site_se": so, "site_n": no, "diff": d, "diff_se": sd})
    # paired W trend (same landscape)
    lines.append("\n### W에 따른 변화 (같은 실현의 짝지은 차이, 평균 ± SE)\n")
    lines.append("| D | 기준 | " + " | ".join(f"t(W = {W:g}) − t(W = {Ws[0]:g})" for W in Ws[1:]) + " |")
    lines.append("|---|---|" + "---|" * (len(Ws) - 1))
    for D in Ds:
        for crit in CRITS:
            piv = brk[(brk.criterion == crit) & (brk.D == D)].pivot_table(index="r", columns="W", values="t_good")
            if Ws[0] not in piv:
                continue
            cells = []
            for W in Ws[1:]:
                if W in piv:
                    m, s, n = mse(piv[W] - piv[Ws[0]])
                    cells.append(fmt(m, s) + f" (n = {n})")
                    hyp.append({"hyp": "H2-paired", "D": D, "W": W, "quantity": f"t_break_{crit}_minus_W{Ws[0]:g}", "bond_mean": m, "bond_se": s, "n": n})
                else:
                    cells.append("–")
            lines.append(f"| {D} | {crit} | " + " | ".join(cells) + " |")

    # ------------------------------------------------------------------ H3 excess entanglement growth
    lines.append("\n## H3 초과 얽힘 dS = S_half − S0 의 성장 (정확 계산, 실현 평균 ± SE; on-site는 같은 수의 실현 r)\n")
    lines.append("| W | n | dS(t = 2) | dS(5) | max_t dS | on-site η = 2W: dS(2) | dS(5) | max_t dS | on-site η = 0: dS(5) | max_t dS |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")

    def ds_stats(p, key, val):
        out = {}
        for r, g in p[p[key] == val].groupby("r"):
            g = g.sort_values("t")
            at = lambda x: float(g.dS.values[int(np.argmin(np.abs(g.t.values - x)))])  # noqa: E731
            out[r] = (at(2.0), at(5.0), float(g.dS.max()))
        return np.array(list(out.values())) if out else np.zeros((0, 3))
    pb = pts[pts.D == Dref]; po = on_pts[on_pts.D == on_pts.D.max()]
    s0 = ds_stats(po, "eta", 0.0)
    for W in Ws:
        sb_ = ds_stats(pb, "W", W)
        e = on_match(W)
        so_ = ds_stats(po, "eta", e) if e is not None else np.zeros((0, 3))
        cb = [fmt(*mse(sb_[:, k])[:2]) for k in range(3)]
        co = [fmt(*mse(so_[:, k])[:2]) if len(so_) else "–" for k in range(3)]
        lines.append(f"| {W:g} | {len(sb_)} | " + " | ".join(cb) + " | " + " | ".join(co) + f" | {fmt(*mse(s0[:, 1])[:2]) if len(s0) else '–'} | {fmt(*mse(s0[:, 2])[:2]) if len(s0) else '–'} |")
        for k, name in enumerate(("dS_t2", "dS_t5", "dS_max")):
            mb, sbb, n = mse(sb_[:, k]); mo, soo, no = mse(so_[:, k]) if len(so_) else (np.nan, np.nan, 0)
            hyp.append({"hyp": "H3", "D": np.nan, "W": W, "quantity": name, "bond_mean": mb, "bond_se": sbb, "n": n, "site_eta": e, "site_mean": mo, "site_se": soo, "site_n": no,
                        "diff": mb - mo if no else np.nan, "diff_se": float(np.sqrt(np.nan_to_num(sbb) ** 2 + np.nan_to_num(soo) ** 2)) if no else np.nan})

    # ------------------------------------------------------------------ H4 four-site observables
    lines.append("\n## H4 4-사이트 관측량: 전체 기준 깨짐 시각과 채널 (D = %d)\n" % Dref)
    lines.append("| W | t_break 평균 ± SE | 채널 | 처음 어긴 항목 | on-site η = 2W | on-site η = 0 |")
    lines.append("|---|---|---|---|---|---|")
    for W in Ws:
        g = brk[(brk.criterion == "tot_loop_all") & (brk.D == Dref) & (brk.W == W)]
        gu = g[~g.censored.astype(bool)]
        e = on_match(W)
        o = on_brk[(on_brk.criterion == "tot_loop_all") & (on_brk.D == Dref) & (on_brk.eta == e)] if e is not None else on_brk.iloc[:0]
        o0 = on_brk[(on_brk.criterion == "tot_loop_all") & (on_brk.D == Dref) & (on_brk.eta == 0)]
        ch = "/".join(f"{k}:{v}" for k, v in gu.channel.value_counts().items()) if "channel" in gu and len(gu) else "–"
        fl = "/".join(f"{k}:{v}" for k, v in gu.failed.value_counts().items()) if "failed" in gu and len(gu) else "–"
        lines.append(f"| {W:g} | {fmt(*mse(g.t_good)[:2])}{' (%d)' % g.censored.sum() if g.censored.any() else ''} | {ch} | {fl} | {fmt(*mse(o.t_good)[:2]) if len(o) else '–'} | {fmt(*mse(o0.t_good)[:2]) if len(o0) else '–'} |")

    # ------------------------------------------------------------------ rule transfer
    lines.append("\n## on-site에서 정한 내부 지표 규칙의 전이 (문턱 고정; unsafe = 규칙이 실제 신뢰 시각보다 늦게까지 허락)\n")
    lines.append("| 규칙 | D | 실행 | unsafe | 평균 회수율 | t_rule 평균 | 실제 평균 | 먼저 걸린 지표 (절단/BP–loop/BP 수렴) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    rule_rows = []
    for name, th_tr, th_bl, crit in (("pair", THETA_TR, THETA_BL, "tot_loop_pair"), ("전체", THETA_TR_ALL, THETA_BL_ALL, "tot_loop_all")):
        for D in Ds:
            rows = []
            for (W, r), g in pts[pts.D == D].groupby(["W", "r"]):
                g = g.sort_values("t")
                t_tr, t_bl, t_bp = first_exceed(g.t.values, g.trunc_cum.values, th_tr), first_exceed(g.t.values, g.td_bploop_pair.values, th_bl), bp_ok_until(g)
                tp = min(t_tr, t_bl, t_bp)
                ta = float(brk[(brk.criterion == crit) & (brk.D == D) & (brk.W == W) & (brk.r == r)].t_good.iloc[0])
                upto = g[g.t <= tp + 1e-9]
                rows.append({"rule": name, "D": D, "W": W, "r": r, "t_rule": tp, "t_tr": t_tr, "t_bl": t_bl, "t_bp": t_bp, "t_actual": ta, "unsafe": tp > ta + 1e-9,
                             "coverage": min(tp, ta) / ta if ta > 0 else 1.0, "first": "절단" if t_tr <= min(t_bl, t_bp) else ("BP–loop" if t_bl <= t_bp else "BP 수렴"),
                             "max_td_pair_to_rule": float(upto.td_looptot_pair.max()), "max_dF_to_rule": float(upto.loop_dfef_ab.max())})
            rr = pd.DataFrame(rows); rule_rows.append(rr)
            first = "/".join(str(int((rr["first"] == k).sum())) for k in ("절단", "BP–loop", "BP 수렴"))
            lines.append(f"| {name} | {D} | {len(rr)} | {int(rr.unsafe.sum())} | {rr.coverage.mean():.2f} | {rr.t_rule.mean():.2f} | {rr.t_actual.mean():.2f} | {first} |")
    rule = pd.concat(rule_rows, ignore_index=True)
    rule.to_csv(outdir / f"rule_L{L}.csv", index=False)
    un = rule[rule.unsafe]
    if len(un):
        lines.append("\nunsafe 실행 (규칙 시각까지의 실제 최대 오차; 허용치는 pair 거리 0.02, |ΔF| 0.01): " + "; ".join(
            f"{x.rule} D={x.D} W={x.W:g} r={x.r}: t_rule {x.t_rule:.2f} > 실제 {x.t_actual:.2f} (거리 {x.max_td_pair_to_rule:.3f}, |ΔF| {x.max_dF_to_rule:.3f})" for x in un.itertuples()))

    # ------------------------------------------------------------------ error curves at fixed times (threshold-free)
    lines.append("\n## 오차 곡선: t ≤ T 구간의 최대 오차 (D = %d, 실현 평균 ± SE; 문턱과 무관한 비교)\n" % Dref)
    lines.append("evo = dense PEPS 대 정확, con = loop 보정 RDM 대 dense PEPS, tot = loop 보정 RDM 대 정확 (모두 pair RDM trace distance; 허용치 0.02).\n")
    TS = (2.0, 3.0, 4.0, 5.0)
    lines.append("| 오차 | 종류 | 세기 | n | " + " | ".join(f"T = {T:g}" for T in TS) + " |")
    lines.append("|---|---|---|---|" + "---|" * len(TS))
    curve_rows = []

    def runmax(p, key, val, col):
        out = []
        for r, g in p[p[key] == val].groupby("r"):
            g = g.sort_values("t")
            out.append([float(np.nanmax(g[col].values[g.t.values <= T + 1e-9])) for T in TS])
        return np.array(out) if out else np.zeros((0, len(TS)))
    pbD, poD = pts[pts.D == Dref], on_pts[on_pts.D == Dref]
    for col, name in (("td_evo_pair", "evo"), ("td_loop_pair", "con"), ("td_looptot_pair", "tot")):
        for kind, p_, key, vals in (("on-site η", poD, "eta", [e for e in on_etas if e <= 4]), ("결합 W", pbD, "W", Ws)):
            for v in vals:
                m = runmax(p_, key, v, col)
                if not len(m):
                    continue
                cells = [fmt(*mse(m[:, k])[:2], nd=3) for k in range(len(TS))]
                lines.append(f"| {name} | {kind} | {v:g} | {len(m)} | " + " | ".join(cells) + " |")
                for k, T in enumerate(TS):
                    mm, ss, n = mse(m[:, k])
                    curve_rows.append({"error": name, "kind": kind, "strength": v, "D": Dref, "T": T, "mean": mm, "se": ss, "n": n})
    # size-8 loop weight of the norm network at fixed times (internal; the variable that tracks the loop-corrected pair error for on-site disorder)
    lines.append("\n크기 8 loop 가중치 lw8 (BP 정규화 norm 네트워크의 최대 |Z_l|; 시각 T의 값, 실현 평균 ± SE):\n")
    lines.append("| 종류 | 세기 | n | " + " | ".join(f"T = {T:g}" for T in TS) + " |")
    lines.append("|---|---|---|" + "---|" * len(TS))
    for kind, p_, key, vals in (("on-site η", poD, "eta", [e for e in on_etas if e <= 4]), ("결합 W", pbD, "W", Ws)):
        for v in vals:
            g = p_[p_[key] == v]
            cells, n = [], 0
            for T in TS:
                x = g[np.abs(g.t - T) < 1e-6].lw8.dropna()
                mm, ss, n = mse(x)
                cells.append(f"{mm:.1e} ± {ss:.0e}" if n > 1 else "–")
                curve_rows.append({"error": "lw8", "kind": kind, "strength": v, "D": Dref, "T": T, "mean": mm, "se": ss, "n": n})
            lines.append(f"| {kind} | {v:g} | {n} | " + " | ".join(cells) + " |")
    pd.DataFrame(curve_rows).to_csv(outdir / f"curves_L{L}.csv", index=False)

    # ------------------------------------------------------------------ bond quantities at the last passing time (explicit definitions)
    # t_g = last output time at which the dense PEPS still passes the pair criterion (censored runs excluded). From the
    # simple-update spectrum of bond k: filling f_k(t) = S_k(t) / ln D (no baseline), excess e_k(t) = (S_k - S_k^0)(t) / ln D
    # with the commuting baseline S_k^0 = H2(cos^2 J_k t) (ln 2 on the pair bond), per-bond running maximum
    # m_k = max over s <= t_g of e_k(s). Reported: values at t_g (instantaneous) of max_k f_k, mean_k f_k, the mean over
    # the bonds crossing the half cut, max_k e_k, mean_k e_k; and max_k m_k, mean_k m_k. The exact half-cut entropy is
    # given both raw, S_half(t_g) / (L ln D), and as the pre-registered H1 variable max over s <= t_g of (S_half - S0) / (L ln D).
    # (codex review 2026-11-10: the earlier table mixed running maxima with the words "at the break".)
    z0u = np.load(ROOT / f"data/exact/agg_L{L}_hx0_J1_Phi+.npz", allow_pickle=True)   # commuting baseline of uniform couplings (as in mechanism_D.load_S0)
    S0u_t, S0u_v = np.asarray(z0u["times"], float), np.asarray(z0u["S_half_mean_eta0"], float)
    kpair_ = lat.bonds().index((a, b))
    col_a = lat.coords(a)[1]
    cutb = [k for k, (i_, j_) in enumerate(lat.bonds()) if lat.coords(i_)[0] == lat.coords(j_)[0] and lat.coords(i_)[1] == col_a and lat.coords(j_)[1] == col_a + 1]
    bcls = ["pair" if k == kpair_ else ("touching" if (i_ in (a, b) or j_ in (a, b)) else "background") for k, (i_, j_) in enumerate(lat.bonds())]
    nb_ = len(bcls)
    brows = []

    def bond_at_break(kind, bb, key, v, D, path_of, Jb_of):
        lnD = np.log(D)
        g = bb[(bb.criterion == "evo_pair") & (bb.D == D) & (bb[key] == v) & (~bb.censored.astype(bool))]
        for x in g.itertuples():
            path = path_of(x)
            if not path.exists():
                continue
            z = np.load(path)
            spec = np.asarray(z["bond_spec"], float); tt = np.asarray(z["times"], float)
            with np.errstate(divide="ignore", invalid="ignore"):
                Sb = -np.sum(np.where(spec > 0, spec * np.log(spec), 0.0), axis=2)
            f = Sb / lnD; e = (Sb - bond_entropy_baseline(lat, Jb_of(z), tt)) / lnD
            k = int(np.argmin(np.abs(tt - x.t_good)))
            assert abs(tt[k] - x.t_good) < 1e-9
            m = e[:k + 1].max(0)
            src = pts if kind == "결합 W" else on_pts
            gr = src[(src.D == D) & (src[key] == v) & (src.r == x.r)].sort_values("t")
            gr = gr[gr.t <= tt[k] + 1e-9]
            h1_uni = float(np.max(gr.S_half.values - np.interp(gr.t.values, S0u_t, S0u_v))) / (L * lnD)   # same S_half and t_g, baseline of uniform couplings
            brows.append({"kind": kind, "strength": v, "D": D, "r": x.r, "t_good": float(tt[k]), "half_raw": x.S_half_good / (L * lnD), "half_excess_runmax": x.dS_max_good / (L * lnD),
                          "half_excess_runmax_uniform_baseline": h1_uni,
                          "half_excess_inst": x.dS_good / (L * lnD), "fill_max": f[k].max(), "fill_mean": f[k].mean(), "fill_cut_mean": f[k, cutb].mean(),
                          "excess_max_inst": e[k].max(), "excess_mean_inst": e[k].mean(), "excess_runmax_max": m.max(), "excess_runmax_mean": m.mean(),
                          "excess_runmax_pair_bond": m[kpair_], "fullest_fill_class": bcls[int(np.argmax(f[k]))], "largest_excess_class": bcls[int(np.argmax(m))]})
    for D in [d for d in Ds if d >= 4]:
        for W in Ws:
            bond_at_break("결합 W", brk, "W", W, D, lambda x, D=D, W=W: PB / f"L{L}_hx0.5_J1_Phi+_W{W:g}_D{D}_dt0.025_g8" / f"eta0_r{x.r:04d}.npz", lambda z: np.asarray(z["J_bond"], float))
        for e_ in on_etas:
            bond_at_break("on-site η", on_brk, "eta", e_, D, lambda x, D=D, e_=e_: ROOT / "data/peps/bondspec" / f"L{L}_hx0.5_J1_Phi+_D{D}_dt0.025_g8" / f"eta{e_:g}_r{x.r:04d}.npz", lambda z: np.ones(nb_))
    if brows:
        bdf = pd.DataFrame(brows)
        bdf["fill_max_over_mean"] = bdf.fill_max / bdf.fill_mean
        bdf.to_csv(outdir / f"break_bonds_L{L}.csv", index=False)
        qcols = ["t_good", "half_excess_runmax", "half_excess_runmax_uniform_baseline", "half_raw", "fill_mean", "fill_cut_mean", "fill_max", "fill_max_over_mean", "excess_max_inst", "excess_runmax_max", "excess_runmax_mean"]
        grp = bdf.groupby(["D", "kind", "strength"])
        gm = grp[qcols].mean(); gs = grp[qcols].std(ddof=1); gn = grp.size().rename("n")
        het = gm.join(gs.add_suffix("_sd")).join(gn).reset_index()
        het.to_csv(outdir / f"break_heterogeneity_L{L}.csv", index=False)
        lines.append("\n## 마지막 통과 시각의 얽힘 지표 (dense PEPS의 pair 기준; 검열 제외; 실현 평균 ± 표본 sd)\n")
        lines.append(f"t_g = dense PEPS가 pair 기준을 마지막으로 통과한 출력 시각. 채움 = 그 시각의 S_k / ln D (simple-update 스펙트럼의 엔트로피, 기준선을 빼지 않음); "
                     f"초과 = (S_k − S_k⁰) / ln D, S_k⁰ = h_x = 0 닫힌 식. '누적 최대'는 t ≤ t_g의 최댓값. 반분할 값은 정확 계산을 L ln D로 나눈 것. 반분할을 가로지르는 bond {len(cutb)}개, 전체 {nb_}개.\n")
        lines.append("| D | 종류 | 세기 | n | t_g | 반분할 초과, 누적 최대 (H1 변수) | 반분할 엔트로피 (빼지 않음) | bond 평균 채움 | 가장 찬 bond의 채움 | 가장 찬 ÷ 평균 | 초과 최대 (그 시각) | 초과 최대 (누적 최대) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        f3 = lambda m_, s_: f"{m_:.3f} ± {s_:.3f}" if np.isfinite(s_) else f"{m_:.3f}"  # noqa: E731
        for (D, kind, v), row in gm.iterrows():
            sd_ = gs.loc[(D, kind, v)]
            lines.append(f"| {D} | {kind} | {v:g} | {int(gn.loc[(D, kind, v)])} | {row.t_good:.2f} | {f3(row.half_excess_runmax, sd_.half_excess_runmax)} | {f3(row.half_raw, sd_.half_raw)} | {f3(row.fill_mean, sd_.fill_mean)} | "
                         f"{f3(row.fill_max, sd_.fill_max)} | {row.fill_max_over_mean:.2f} | {f3(row.excess_max_inst, sd_.excess_max_inst)} | {f3(row.excess_runmax_max, sd_.excess_runmax_max)} |")
        lines.append("\nH1 변수를 고른 결합의 기준선으로 다시 표현하면 (같은 S_half(t)와 같은 t_g; 빼는 S0만 결합이 고른 h_x = 0 진화의 것으로 바꿈; 결합 무질서 그룹의 평균 ± 표본 sd; 진단용 재표현이지 원인을 가른 것은 아니다):\n")
        lines.append("| D | W | n | H1 변수 (그 실현의 기준선) | 고른 결합의 기준선으로 | 반분할 엔트로피 (빼지 않음) |")
        lines.append("|---|---|---|---|---|---|")
        for (D, kind, v), row in gm.iterrows():
            if kind != "결합 W":
                continue
            sd_ = gs.loc[(D, kind, v)]
            lines.append(f"| {D} | {v:g} | {int(gn.loc[(D, kind, v)])} | {f3(row.half_excess_runmax, sd_.half_excess_runmax)} | {f3(row.half_excess_runmax_uniform_baseline, sd_.half_excess_runmax_uniform_baseline)} | {f3(row.half_raw, sd_.half_raw)} |")
        lines.append("\n어느 양이 t_g에서 덜 흩어지는가: 그룹 평균의 범위와 변동계수(표본 sd ÷ 평균; 검열을 빼고 실행이 둘 이상 남은 그룹만, 두 무질서 종류 모두, 그룹마다 같은 가중치), "
                     "t = 0의 알려진 값을 뺀 뒤의 변동계수(변동계수는 원점을 옮기면 달라진다), 그리고 실행별 최소–최대(하나만 남은 그룹의 실행도 포함). 사후 서술(변수 목록은 결과를 본 뒤 정함).\n")
        lines.append("| D | 양 | t = 0의 값 | 그룹 수 | 그룹 평균의 범위 | 변동계수 | t = 0의 값을 뺀 변동계수 | 실행별 최소–최대 (실행 수) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        names = {"t_good": "t_g (깨짐 시각 자체)", "half_excess_runmax": "반분할 초과, 누적 최대 (H1 변수)", "half_raw": "반분할 엔트로피 (빼지 않음)", "fill_mean": "bond 평균 채움",
                 "fill_cut_mean": "반분할 bond의 평균 채움", "fill_max": "가장 찬 bond의 채움", "excess_max_inst": "초과 최대 (그 시각)", "excess_runmax_max": "초과 최대 (누적 최대)"}
        cv_rows = []
        for D in sorted(bdf.D.unique()):
            ln2 = np.log(2) / np.log(D)       # the pair bond at t = 0 in units of ln D
            init = {"t_good": 0.0, "half_excess_runmax": 0.0, "half_raw": ln2 / L, "fill_mean": ln2 / nb_, "fill_cut_mean": ln2 / len(cutb), "fill_max": ln2, "excess_max_inst": 0.0, "excess_runmax_max": 0.0}
            ok = gn.loc[D] >= 2
            for c, nm in names.items():
                mu = gm.loc[D][c][ok]
                allv = bdf[bdf.D == D][c]
                cv, cv0 = mu.std(ddof=1) / mu.mean(), mu.std(ddof=1) / (mu.mean() - init[c])
                lines.append(f"| {D} | {nm} | {init[c]:.3f} | {int(ok.sum())} | {mu.min():.3f}–{mu.max():.3f} | {cv:.3f} | {cv0:.3f} | {allv.min():.3f}–{allv.max():.3f} ({len(allv)}) |")
                cv_rows.append({"D": D, "quantity": c, "initial_value": init[c], "n_groups": int(ok.sum()), "group_mean_min": mu.min(), "group_mean_max": mu.max(), "cv_group_means": cv,
                                "cv_minus_initial": cv0, "run_min": allv.min(), "run_max": allv.max(), "n_runs": len(allv)})
        pd.DataFrame(cv_rows).to_csv(outdir / f"break_constancy_L{L}.csv", index=False)
        lines.append("\n가장 찬 bond가 어디인가 (실행 수; 배경 = 쌍의 스핀에 닿지 않은 bond, 닿은 = 쌍의 스핀 하나에 닿은 bond, 쌍 = 쌍을 잇는 bond):\n")
        lines.append("| D | 종류 | n | 채움 최대: 배경 / 닿은 / 쌍 | 누적 초과 최대: 배경 / 닿은 / 쌍 | 쌍을 잇는 bond의 누적 초과 (평균 ± sd) |")
        lines.append("|---|---|---|---|---|---|")
        for (D, kind), g in bdf.groupby(["D", "kind"]):
            c1, c2 = g.fullest_fill_class.value_counts(), g.largest_excess_class.value_counts()
            cnt = lambda c: " / ".join(str(int(c.get(k_, 0))) for k_ in ("background", "touching", "pair"))  # noqa: E731
            lines.append(f"| {D} | {kind} | {len(g)} | {cnt(c1)} | {cnt(c2)} | {g.excess_runmax_pair_bond.mean():.3f} ± {g.excess_runmax_pair_bond.std(ddof=1):.3f} |")

    # ------------------------------------------------------------------ bond-filling diagnostics (internal)
    if "bond_dS_mean_run" in pts:
        lines.append("\n## bond 채움 지표 (simple-update 스펙트럼, 내부 지표): 정확 dS와의 관계와 evo 깨짐 순간의 값\n")
        lines.append("| D | Spearman(dS_max, bond 평균 초과 엔트로피) | Spearman(td_evo_pair, bond 평균 초과) | Spearman(td_evo_pair, 누적 절단) | 깨짐 순간: bond 평균 초과 ± sd | bond 최대 채움 S/ln D | D번째 값 최대 가중치 |")
        lines.append("|---|---|---|---|---|---|---|")
        for D in Ds:
            sub = pts[(pts.D == D) & (pts.t > 0)]
            sp = lambda x, y: spearmanr(*sub[[x, y]].dropna().values.T).statistic  # noqa: E731
            bu = brk[(brk.criterion == "evo_pair") & (brk.D == D) & (~brk.censored.astype(bool))]
            sden = sub[sub.dense]
            sp2 = lambda x, y: spearmanr(*sden[[x, y]].dropna().values.T).statistic  # noqa: E731
            lines.append(f"| {D} | {sp('dS_max', 'bond_dS_mean_run'):+.2f} | {sp2('td_evo_pair', 'bond_dS_mean_run'):+.2f} | {sp2('td_evo_pair', 'trunc_cum'):+.2f} | "
                         f"{bu.bond_dS_mean_run_good.mean():.3f} ± {bu.bond_dS_mean_run_good.std():.3f} | {bu.bond_fill_max_good.mean():.2f} ± {bu.bond_fill_max_good.std():.2f} | {bu.bond_plast_max_good.mean():.1e} |")
        lines.append("\n단일 문턱으로 evo_pair 깨짐 시각 맞추기 (평균 |잔차|; 같은 실행들에 문턱을 맞춘 표본 내 적합 오차이며 예측 오차가 아니다):\n")
        lines.append("| D | dS_max (정확) | bond 평균 초과 (내부) | bond 최대 초과 (내부) | 누적 절단 (내부) | n |")
        lines.append("|---|---|---|---|---|---|")
        for D in Ds:
            bu = brk[(brk.criterion == "evo_pair") & (brk.D == D) & (~brk.censored.astype(bool))]
            targets = {(D, x.W, x.r): x.t_good for x in bu.itertuples()}
            if len(targets) < 3:
                continue
            sub = pts[pts.D == D].rename(columns={"eta": "eta_zero", "W": "eta"})  # match_threshold groups by (D, eta, r)
            cells = []
            for pr in ("dS_max", "bond_dS_mean_run", "bond_dS_max_run", "trunc_cum"):
                best = match_threshold(sub, pr, targets)
                cells.append(f"{best[1]:.2f} (p* = {best[0]:.3g})" if best else "–")
                if best:
                    hyp.append({"hyp": "match", "D": D, "W": np.nan, "quantity": f"evo_pair_by_{pr}", "bond_mean": best[1], "bond_sd": best[2], "n": len(targets), "ratio": best[0]})
            lines.append(f"| {D} | " + " | ".join(cells) + f" | {len(targets)} |")

    # ------------------------------------------------------------------ bond-resolved filling: mean versus fullest bond
    het = []
    kpair = lat.bonds().index((a, b))

    def bond_tables(path, Jb, D):
        z = np.load(path)
        spec = np.asarray(z["bond_spec"], float); tt = np.asarray(z["times"], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            Sb = -np.sum(np.where(spec > 0, spec * np.log(spec), 0.0), axis=2)
        return tt, Sb / np.log(D), (Sb - bond_entropy_baseline(lat, Jb, tt)) / np.log(D)
    nb = len(lat.bonds())
    for D in [d for d in Ds if d >= 4]:
        jobs = [("결합 W", W, r, PB / f"L{L}_hx0.5_J1_Phi+_W{W:g}_D{D}_dt0.025_g8" / f"eta0_r{r:04d}.npz", None) for W in Ws for r in sorted(pts[(pts.D == D) & (pts.W == W)].r.unique())]
        jobs += [("on-site η", e, r, ROOT / "data/peps/bondspec" / f"L{L}_hx0.5_J1_Phi+_D{D}_dt0.025_g8" / f"eta{e:g}_r{r:04d}.npz", np.ones(nb))
                 for e in on_etas for r in sorted(on_pts[(on_pts.D == D) & (on_pts.eta == e)].r.unique())]
        for kind, sval, r, path, Jb in jobs:
            if not path.exists():
                continue
            if Jb is None:
                Jb = np.asarray(np.load(path)["J_bond"], float)
            tt, fill, xs = bond_tables(path, Jb, D)
            for t1, t2 in ((0.5, 1.5), (1.0, 3.0)):  # time windows: averages over the ZZ phase (period pi/2 for uniform J)
                w = (tt >= t1 - 1e-9) & (tt <= t2 + 1e-9)
                het.append({"kind": kind, "strength": sval, "D": D, "r": r, "window": f"{t1:g}–{t2:g}", "fill_mean": fill[w].mean(), "fill_max": fill[w].max(axis=1).mean(),
                            "xfill_mean": xs[w].mean(), "xfill_max": xs[w].max(axis=1).mean(), "fill_peak": fill[w].max()})
    if het:
        het = pd.DataFrame(het)
        het.to_csv(outdir / f"bond_heterogeneity_L{L}.csv", index=False)
        lines.append("\n## bond별 채움 (simple-update 스펙트럼; 채움 = S_bond / ln D, 초과 = (S_bond − h_x = 0 닫힌 식) / ln D; 시간 창 평균의 실현 평균)\n")
        lines.append("평균 = 모든 bond 평균, 최대 = 시각마다 가장 찬 bond. D = 4는 0.5–1.5, D = 8은 1–3 창이 깨지기 전 구간이다.\n")
        lines.append("| D | 시간 창 | 종류 | 세기 | 평균 채움 | 가장 찬 bond | 평균 초과 | 초과 최대 | 창 안 최고 채움 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for (D, win, kind, sval), g in het.groupby(["D", "window", "kind", "strength"]):
            lines.append(f"| {D} | {win} | {kind} | {sval:g} | {g.fill_mean.mean():.3f} | {g.fill_max.mean():.3f} | {g.xfill_mean.mean():.3f} | {g.xfill_max.mean():.3f} | {g.fill_peak.mean():.3f} |")

    pd.DataFrame(hyp).to_csv(outdir / f"hyp_L{L}.csv", index=False)

    # ------------------------------------------------------------------ figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figdir = Path(args.figdir)
        cmap = plt.get_cmap("viridis")
        colW = {W: cmap(i / max(1, len(Ws) - 1) * 0.9) for i, W in enumerate(Ws)}
        # B1: dS(t), bond (solid) vs matched on-site (dashed)
        fig, ax = plt.subplots(3, 1, figsize=(7.5, 9.5), sharex=True)
        for W in Ws:
            gW = pb[pb.W == W].groupby("t")
            ax[0].plot(gW.S_half.mean().index, gW.S_half.mean().values, color=colW[W], label=f"bond W = {W:g}")
            ax[1].plot(gW.dS.mean().index, gW.dS.mean().values, color=colW[W])
            e = on_match(W)
            if e is not None:
                gO = po[(po.eta == e) & (po.r <= pb.r.max())].groupby("t")
                ax[0].plot(gO.S_half.mean().index, gO.S_half.mean().values, color=colW[W], ls="--", lw=1, label=f"on-site η = {e:g}")
                ax[1].plot(gO.dS.mean().index, gO.dS.mean().values, color=colW[W], ls="--", lw=1)
            bu = brk[(brk.criterion == "evo_pair") & (brk.D == Dref) & (brk.W == W) & (~brk.censored.astype(bool))]
            ax[0].plot(bu.t_good, bu.S_half_good, "x", color=colW[W], ms=8, mew=2)
            ax[1].plot(bu.t_good, bu.dS_max_good, "x", color=colW[W], ms=8, mew=2)
            mt = pts[(pts.D == Dref) & (pts.W == W)].groupby("t").trunc_cum.mean()
            ax[2].semilogy(mt.index, mt.values + 1e-16, color=colW[W])
        ax[1].axhline(0.3 * L * np.log(Dref), color="k", ls=":", lw=1, label=f"0.3 L ln D (D = {Dref})")
        ax[0].set_ylabel("S_half (exact, realisation mean)"); ax[0].legend(fontsize=7, ncol=2)
        ax[1].set_ylabel("dS = S_half − S0 (S0: h_x = 0, same couplings)"); ax[1].legend(fontsize=7)
        ax[0].set_title(f"L = {L}: half-cut entanglement, bond (solid) vs on-site (dashed) disorder; × = dense-PEPS pair break (D = {Dref})", fontsize=9)
        ax[2].axhline(THETA_TR, color="k", ls="--", lw=1); ax[2].set_ylabel(f"cumulative truncation (D = {Dref})"); ax[2].set_xlabel("t J")
        fig.tight_layout(); fig.savefig(figdir / f"B1_dS_bond_L{L}.png", dpi=150); plt.close(fig)
        # B2: break time versus detuning spread, both kinds
        crits = ("evo_pair", "tot_loop_pair", "con_bp_pair", "tot_loop_all")
        fig, ax = plt.subplots(1, len(crits), figsize=(4.0 * len(crits), 3.8), sharey=True)
        for axx, crit in zip(ax, crits):
            xs, ys, es = [], [], []
            for e in on_etas:
                o = on_brk[(on_brk.criterion == crit) & (on_brk.D == Dref) & (on_brk.eta == e)]
                if len(o):
                    m, s, _ = mse(o.t_good); xs.append(2 * e / np.sqrt(3)); ys.append(m); es.append(np.nan_to_num(s))
            axx.errorbar(xs, ys, yerr=es, fmt="s-", mfc="none", color="gray", label="on-site (σ = 2η/√3)", capsize=2)
            xs, ys, es = [], [], []
            for W in Ws:
                g = brk[(brk.criterion == crit) & (brk.D == Dref) & (brk.W == W)]
                if len(g):
                    m, s, _ = mse(g.t_good); xs.append(4 * W / np.sqrt(3)); ys.append(m); es.append(np.nan_to_num(s))
            axx.errorbar(xs, ys, yerr=es, fmt="o-", color="C3", label="bond (σ = 4W/√3)", capsize=2)
            axx.set_xscale("symlog", linthresh=0.2); axx.set_xlim(-0.02, 25); axx.set_title(crit, fontsize=10); axx.set_xlabel("detuning spread σ / J")
        ax[0].set_ylabel(f"break time (D = {Dref}, mean ± SE; 10 = never)"); ax[0].legend(fontsize=7)
        fig.suptitle(f"L = {L}: trust boundaries versus the spread of the single-flip detuning", fontsize=11)
        fig.tight_layout(); fig.savefig(figdir / f"B2_collapse_L{L}.png", dpi=150); plt.close(fig)
        # B3: capacity
        fig, axx = plt.subplots(figsize=(6.5, 4.2))
        for i, D in enumerate(Ds):
            ou = on_brk[(on_brk.criterion == "evo_pair") & (on_brk.D == D) & (~on_brk.censored.astype(bool))]
            axx.plot(np.full(len(ou), i - 0.15) + np.linspace(-0.08, 0.08, max(len(ou), 1))[:len(ou)], ou.dS_max_good, "s", mfc="none", color="gray", ms=5, label="on-site" if i == 0 else None)
            for W in Ws:
                bu = brk[(brk.criterion == "evo_pair") & (brk.D == D) & (brk.W == W) & (~brk.censored.astype(bool))]
                axx.plot(np.full(len(bu), i + 0.15) + np.linspace(-0.08, 0.08, max(len(bu), 1))[:len(bu)], bu.dS_max_good, "o", color=colW[W], ms=5, label=f"bond W = {W:g}" if i == 0 else None)
            axx.plot([i - 0.35, i + 0.35], [0.3 * L * np.log(D)] * 2, "k-", lw=1.5, label="0.3 L ln D" if i == 0 else None)
        axx.set_xticks(range(len(Ds))); axx.set_xticklabels([f"D = {D}" for D in Ds]); axx.set_ylabel("dS_max when the dense-PEPS pair error breaks")
        axx.legend(fontsize=7); axx.set_title(f"L = {L}: capacity rule, on-site versus bond disorder", fontsize=10)
        fig.tight_layout(); fig.savefig(figdir / f"B3_capacity_L{L}.png", dpi=150); plt.close(fig)
        lines.append(f"\n그림: report/figures/B1_dS_bond_L{L}.png, B2_collapse_L{L}.png, B3_capacity_L{L}.png")
    except Exception as exc:  # pragma: no cover
        lines.append(f"\n(그림 생략: {exc})")

    text = "\n".join(lines) + "\n"
    (outdir / f"summary_L{L}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

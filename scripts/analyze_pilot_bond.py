#!/usr/bin/env python
"""Analysis of the bond-disorder pilot on lattices without an exact reference, as fixed in data/peps_bond/PILOT_BOND.md before the
runs existed. Reads the PEPS NPZ files of data/peps_bond (D = 8; L = 4 and 5 from the benchmarks, L = 6, 8, 10 from the pilot).

Per run: rule times (last output time before the first violation; no re-entry; a non-finite indicator, a failed loop-series pair
RDM or an unconverged BP counts as a violation)
  R0  on-site rule, for comparison:  cumulative truncation <= 1e-4    and BP-vs-loop pair distance <= 0.075
  R1  tightened:                     cumulative truncation <= 6.3e-5  and BP-vs-loop pair distance <= 0.056
  R2  fullest bond:                  running max of max_k (S_k - S_k^0) / ln D <= 0.355  and BP-vs-loop pair distance <= 0.075
  primary = min(R1, R2)
internal indicators at fixed times, failed contractions, wall time. Per (L, W): distributions of the rule times, which condition
ended the primary rule, indicator means. Between lattices on the common realisations: paired differences of the indicators and of the
pair LU-Bell fidelity F (only where both runs are inside their primary rule time), and against the exact 4x4 values of the same
realisation at the same stored times. A rule time is the time a candidate rule allows, not a validated trusted time.

Outputs in data/peps_bond/pilot/: perrun.csv, agg.csv, indicators.csv, paired.csv, points.csv, rule_vs_actual_L{4,5}.csv, memory.csv, summary.md

  python scripts/analyze_pilot_bond.py --L 4 5 6 8 10 --W 0.25 0.5 1
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from compare_peps_exact import trace_distance  # noqa: E402
from mechanism_D import bond_entropy_baseline  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

PB, XB = ROOT / "data/peps_bond", ROOT / "data/exact_bond"
RULES = {"R0": (1e-4, 0.075), "R1": (6.3e-5, 0.056)}       # (cumulative truncation, BP-vs-loop distance)
XFILL, XFILL_BL = 0.355, 0.075
T_IND = (1.0, 1.5, 2.0, 3.0)
T_F = (0.5, 1.0, 1.5)
PAT = re.compile(r"eta0_r(?P<r>\d+)\.npz")


def last_before(t, x, theta):
    """Last output time before x first exceeds theta; any non-finite value counts as exceeding."""
    x = np.asarray(x, float)
    bad = np.flatnonzero(~np.isfinite(x) | (x > theta))
    if bad.size == 0:
        return float(t[-1])
    return float(t[bad[0] - 1]) if bad[0] > 0 else 0.0


def at(t, y, x):
    k = int(np.argmin(np.abs(t - x)))
    return float(y[k]) if abs(t[k] - x) < 1e-9 else np.nan


def load_run(path: Path, L: int, D: int, W: float, r: int) -> tuple[dict, pd.DataFrame]:
    z = np.load(path)
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    lat = Lattice(L)
    t = np.asarray(z["times"], float)
    trunc_cum = np.cumsum(np.asarray(z["trunc_sum"], float))          # a NaN propagates and then counts as a violation
    td_bl = np.array([trace_distance(z["bp_rho_pair"][k], z["loop_rho_pair"][k]) for k in range(len(t))])
    conv = np.asarray(z["bp_converged"]).astype(bool)
    bp_bad = np.where(conv, 0.0, np.inf)
    spec = np.asarray(z["bond_spec"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        Sb = -np.sum(np.where(spec > 0, spec * np.log(spec), 0.0), axis=2)
    Sb[~np.isfinite(spec).all(axis=2)] = np.nan      # a non-finite spectrum is not zero entropy: it propagates and counts as a violation (2026-11-11)
    if not np.all(np.isfinite(np.asarray(z["J_bond"], float))):
        raise ValueError(f"non-finite coupling in {path}")
    lnD = np.log(D)
    fill = Sb.max(1) / lnD
    xfill = np.maximum.accumulate(((Sb - bond_entropy_baseline(lat, np.asarray(z["J_bond"], float), t)) / lnD).max(1))
    t_bp = last_before(t, bp_bad, 0.5)
    rt = {name: min(last_before(t, trunc_cum, a), last_before(t, td_bl, b), t_bp) for name, (a, b) in RULES.items()}
    rt["R2"] = min(last_before(t, xfill, XFILL), last_before(t, td_bl, XFILL_BL), t_bp)
    cond = {"절단 6.3e-5": last_before(t, trunc_cum, RULES["R1"][0]), "BP–loop 0.056": last_before(t, td_bl, RULES["R1"][1]),
            "초과 0.355": last_before(t, xfill, XFILL), "BP 수렴": t_bp}
    prim = min(rt["R1"], rt["R2"])
    ended = "끝까지 통과" if prim >= t[-1] - 1e-9 else min(cond, key=cond.get)
    sizes = [int(s) for s in z["loop_sizes"]]; lw = np.asarray(z["loop_wmax"], float)
    F = np.asarray(z["loop_fef_ab"], float)
    loop_nan = ~np.isfinite(td_bl)
    # the other stored regions (3-site, 2x2, 4-site line): their loop-series RDMs are not reported by the pilot, but an undefined one
    # (diverged series, failed contraction path or smallest eigenvalue < -0.05) is counted here (added 2026-11-11)
    reg_nan = {k: ~np.isfinite(np.asarray(z[f"loop_rho_{k}"]).reshape(len(t), -1)).all(1) for k in ("tri", "plaq", "line4") if f"loop_rho_{k}" in z.files}
    any_nan = loop_nan.copy()
    for v in reg_nan.values():
        any_nan |= v
    run = {"L": L, "D": D, "W": W, "r": r, "t_R0": rt["R0"], "t_R1": rt["R1"], "t_R2": rt["R2"], "t_primary": prim, "ended_by": ended,
           "n_times": len(t), "n_loop_failed": int(loop_nan.sum()), "n_loop_failed_within_primary": int(loop_nan[t <= prim + 1e-9].sum()), "n_bp_unconverged": int((~conv).sum()),
           "first_loop_failure_t": float(t[np.flatnonzero(loop_nan)[0]]) if loop_nan.any() else np.nan,
           "wall_hours": meta.get("wall_seconds", np.nan) / 3600.0, "finished_utc": meta.get("finished_utc", ""), "max_bond": int(np.max(z["max_bond"])),
           "fill_max_all_t": float(fill.max())}
    for k, v in reg_nan.items():
        run[f"n_loop_failed_{k}"] = int(v.sum())
    run.update({"t_last": float(t[-1]), "n_loop_failed_any": int(any_nan.sum()), "n_loop_failed_any_within_primary": int(any_nan[t <= prim + 1e-9].sum()), "n_loop_failed_any_within_R0": int(any_nan[t <= rt["R0"] + 1e-9].sum()),
                "n_loop_failed_any_at_t0": int(any_nan[t <= 1e-9].sum()), "first_any_failure_t_after0": float(t[np.flatnonzero(any_nan & (t > 1e-9))[0]]) if (any_nan & (t > 1e-9)).any() else np.nan})
    for x in T_IND:
        run[f"trunc_cum_t{x:g}"] = at(t, trunc_cum, x); run[f"td_bl_t{x:g}"] = at(t, td_bl, x); run[f"fill_max_t{x:g}"] = at(t, fill, x); run[f"xfill_t{x:g}"] = at(t, xfill, x)
        for s in (4, 8):
            run[f"lw{s}_t{x:g}"] = at(t, lw[:, sizes.index(s)], x) if s in sizes else np.nan
    for x in T_F:
        run[f"F_t{x:g}"] = at(t, F, x) if x <= prim + 1e-9 else np.nan          # F only inside the primary rule time
        run[f"F_bp_t{x:g}"] = at(t, np.asarray(z["bp_fef_ab"], float), x) if x <= prim + 1e-9 else np.nan
    pts = pd.DataFrame({"L": L, "W": W, "r": r, "t": t, "trunc_cum": trunc_cum, "td_bl": td_bl, "fill_max": fill, "xfill": xfill, "F_loop": F, "bp_converged": conv})
    return run, pts


def mse(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x)
    return (float(x.mean()) if n else np.nan), (float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan), n


def fmt(m, s, nd=3):
    if not np.isfinite(m):
        return "–"
    return f"{m:.{nd}f} ± {s:.{nd}f}" if np.isfinite(s) else f"{m:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, nargs="+", default=[4, 5, 6, 8, 10])
    ap.add_argument("--W", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--D", type=int, default=8)
    ap.add_argument("--rmax", type=int, default=9)
    args = ap.parse_args()
    out = PB / "pilot"; out.mkdir(parents=True, exist_ok=True)
    runs, pts = [], []
    for L in args.L:
        for W in args.W:
            for f in sorted(glob.glob(str(PB / f"L{L}_hx0.5_J1_Phi+_W{W:g}_D{args.D}_dt0.025_g8" / "eta0_r*.npz"))):
                r = int(PAT.search(Path(f).name)["r"])
                if r > args.rmax:
                    continue
                run, p = load_run(Path(f), L, args.D, W, r)
                runs.append(run); pts.append(p)
    if not runs:
        raise SystemExit("no runs found")
    R = pd.DataFrame(runs).sort_values(["L", "W", "r"]).reset_index(drop=True)
    R.to_csv(out / "perrun.csv", index=False)
    Ls, Ws = sorted(R.L.unique()), sorted(R.W.unique())
    pilot_L = [L for L in Ls if L >= 6]
    lines = [f"# 결합 무질서 pilot 분석 (scripts/analyze_pilot_bond.py; 명세 data/peps_bond/PILOT_BOND.md)\n",
             "D = 8. 규칙 시각은 후보 규칙이 허락한 시각이고 검증된 신뢰 시각이 아니다(L ≥ 6에는 정확 참조가 없다). L = 4·5는 벤치마크 실행이다.\n",
             "실행 수 (L × W): " + "; ".join(f"L = {L}: " + ", ".join(f"W = {W:g}: {len(R[(R.L == L) & (R.W == W)])}" for W in Ws) for L in Ls) + "\n"]

    # ---- completion, failures, cost
    lines += ["## 실행·수축 실패·비용\n", "| L | W | 실행 | 쌍 loop RDM 실패 시각 수 (전체 201 중, 실행 평균) | 그중 primary 규칙 시각 안 | BP 미수렴 시각 수 | 첫 쌍 loop 실패 시각 (최소) | 네 영역 중 하나라도 실패한 시각 수 (실행 합; 1%를 넘긴 실행 수) | 그 첫 시각 (t > 0, 최소) | 벽시계 시간 (h): 최소 / 중앙 / 최대 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (L, W), g in R.groupby(["L", "W"]):
        lines.append(f"| {L} | {W:g} | {len(g)} | {g.n_loop_failed.mean():.1f} | {g.n_loop_failed_within_primary.mean():.1f} | {g.n_bp_unconverged.mean():.1f} | "
                     f"{g.first_loop_failure_t.min() if g.first_loop_failure_t.notna().any() else float('nan'):.2f} | {int(g.n_loop_failed_any.sum())}; {int(((g.n_loop_failed_any / g.n_times) > 0.01).sum())} | "
                     f"{g.first_any_failure_t_after0.min() if g.first_any_failure_t_after0.notna().any() else float('nan'):.2f} | {g.wall_hours.min():.2f} / {g.wall_hours.median():.2f} / {g.wall_hours.max():.2f} |")
    if pilot_L:
        P = R[R.L.isin(pilot_L)]
        n_exp = len(pilot_L) * len(args.W) * (args.rmax + 1)
        lines.append(f"\n예정한 pilot 실행 {n_exp}건(L {'·'.join(str(int(x)) for x in pilot_L)} × W {'·'.join(f'{W:g}' for W in args.W)} × r 0..{args.rmax}) 중 결과 파일 {len(P)}건; 출력 시각 201개로 t = 10까지 간 실행 {int(((P.n_times == 201) & (np.abs(P.t_last - 10.0) < 1e-9)).sum())}건.")
        frac_ok = float(((P.n_loop_failed / P.n_times) <= 0.01).mean())
        lines.append(f"\n기준 (a): pilot 실행 {len(P)}건 중 출력 시각의 1% 이하만 쌍 loop RDM이 실패한 실행의 비율 = {frac_ok:.2f} (기준 0.95 이상; 실행 전에 쓴 스크립트의 정의).")
        over = P[(P.n_loop_failed / P.n_times) > 0.01]
        lines.append(f"  수축이 실패한 출력 시각: 모두 {int(P.n_loop_failed.sum())}개 / {int(P.n_times.sum())}개, 그중 primary 규칙 시각 안 {int(P.n_loop_failed_within_primary.sum())}개; BP 미수렴 {int(P.n_bp_unconverged.sum())}개. "
                     "1%를 넘긴 실행: " + ("없음" if over.empty else "; ".join(f"L = {r.L}, W = {r.W:g}, r = {r.r} ({r.n_loop_failed}개, 첫 실패 t = {r.first_loop_failure_t:.2f})" for r in over.itertuples())) + ".")
        ok_any = int(((P.n_loop_failed_any / P.n_times) <= 0.01).sum()); t0f = P[P.n_loop_failed_any_at_t0 > 0]
        lines.append(f"  네 영역(쌍·3-사이트·2×2·직선 4-사이트)의 loop RDM을 모두 세면(2026-11-11에 더한 집계; pilot은 쌍만 보고한다): 실패한 출력 시각 {int(P.n_loop_failed_any.sum())}개"
                     f"(3-사이트 {int(P.n_loop_failed_tri.sum())}, 2×2 {int(P.n_loop_failed_plaq.sum())}, 직선 {int(P.n_loop_failed_line4.sum())}, 쌍 {int(P.n_loop_failed.sum())}; 한 시각에 여러 영역이 겹칠 수 있다), "
                     f"실패가 없는 실행 {int((P.n_loop_failed_any == 0).sum())}건, 1% 이하인 실행 {ok_any} / {len(P)}건 = {ok_any / len(P):.2f}. "
                     f"t = 0의 실패 {int(P.n_loop_failed_any_at_t0.sum())}개(" + "; ".join(f"L = {r.L}, W = {r.W:g}, r = {r.r}" for r in t0f.itertuples()) + f"), 그 밖의 첫 실패는 t = {P.first_any_failure_t_after0.min():.2f}; "
                     f"primary 규칙 시각 안 {int(P.n_loop_failed_any_within_primary.sum())}개, R0 규칙 시각 안 {int(P.n_loop_failed_any_within_R0.sum())}개.")
        tab = P.groupby(["L", "W"]).t_primary.apply(lambda x: float((x >= 1.5 - 1e-9).mean()))
        lines.append("기준 (b): primary 규칙 시각이 1.5 이상인 실행의 비율 — " + "; ".join(f"L = {L}, W = {W:g}: {v:.2f}" for (L, W), v in tab.items()) + " (기준 0.90 이상).")
        n_ok = int((P.t_primary >= 1.5 - 1e-9).sum()); met = int((tab >= 0.90 - 1e-9).sum())
        below = P[P.t_primary < 1.5 - 1e-9].t_primary.value_counts().sort_index()
        lines.append(f"  기준을 채운 (L, W) 그룹: {met} / {len(tab)}. 전체로는 {n_ok} / {len(P)}건이 1.5 이상이고, 못 미친 {len(P) - n_ok}건의 규칙 시각은 " + ", ".join(f"{k:.2f} ({v}건)" for k, v in below.items()) + ".")
        for nm, c in (("R0", "t_R0"), ("R1", "t_R1"), ("R2", "t_R2")):
            lines.append(f"  참고: {nm}만 쓰면 1.5 이상인 실행은 {int((P[c] >= 1.5 - 1e-9).sum())} / {len(P)}건.")
        B4 = R[R.L == 4]
        if len(B4):
            lines.append("  참고(4×4 벤치마크, 같은 규칙): " + "; ".join(f"W = {W:g}: {int((g.t_primary >= 1.5 - 1e-9).sum())} / {len(g)}" for W, g in B4.groupby("W")) + ".")
        lines.append("")

    # ---- peak resident memory from the sampler log (VmHWM in kB of 1024 bytes, read every 5 minutes per process; added 2026-11-11)
    flog = PB / "logs" / "pilot_rss.log"
    if flog.exists():
        pat = re.compile(r"^(\S+) (\d+) L(\d+) W([\d.]+) r(\d+) D(\d+) VmHWM_kB (\d+)\s*$")
        mm = [pat.match(ln) for ln in flog.read_text().splitlines()]
        M = pd.DataFrame([(m[1], int(m[2]), int(m[3]), float(m[4]), int(m[5]), int(m[6]), int(m[7])) for m in mm if m], columns=["utc", "pid", "L", "W", "r", "D", "vmhwm_kB"])
        if len(M):
            G = M.groupby(["L", "W", "r", "D", "pid"]).agg(n_samples=("utc", "size"), first_sample=("utc", "min"), last_sample=("utc", "max"), vmhwm_kB_max=("vmhwm_kB", "max")).reset_index()
            G["GB"] = G.vmhwm_kB_max * 1024 / 1e9; G["GiB"] = G.vmhwm_kB_max / 2**20
            G.to_csv(out / "memory.csv", index=False)
            lines += ["\n## 최대 메모리 (프로세스별 VmHWM을 5분마다 읽은 값의 최댓값; 1 kB = 1024 바이트로 환산)\n",
                      "마지막 표본 뒤부터 종료까지의 peak와 자식 프로세스(경로 탐색 작업자)의 사용량은 들어 있지 않다.\n",
                      "| L | 표본이 있는 프로세스 | 최솟값–최댓값 (GB = 1e9 바이트) | 최솟값–최댓값 (GiB) |", "|---|---|---|---|"]
            for Lx, g in G[G.D == args.D].groupby("L"):
                lines.append(f"| {Lx} | {len(g)} | {g.GB.min():.2f}–{g.GB.max():.2f} | {g.GiB.min():.2f}–{g.GiB.max():.2f} |")
            lines.append("")

    # ---- rule times
    lines += ["## 규칙 시각의 분포 (중앙값 [사분위] 최소–최대)\n", "| L | W | n | R0 (on-site 규칙) | R1 (조인 문턱) | R2 (가장 찬 bond 초과) | primary = min(R1, R2) | primary를 끝낸 조건 |", "|---|---|---|---|---|---|---|---|"]
    agg = []
    dist = lambda x: f"{x.median():.2f} [{x.quantile(0.25):.2f}, {x.quantile(0.75):.2f}] {x.min():.2f}–{x.max():.2f}"  # noqa: E731
    for (L, W), g in R.groupby(["L", "W"]):
        ended = "; ".join(f"{k}: {v}" for k, v in g.ended_by.value_counts().items())
        lines.append(f"| {L} | {W:g} | {len(g)} | {dist(g.t_R0)} | {dist(g.t_R1)} | {dist(g.t_R2)} | {dist(g.t_primary)} | {ended} |")
        row = {"L": L, "W": W, "n": len(g)}
        for c in ("t_R0", "t_R1", "t_R2", "t_primary"):
            row.update({f"{c}_median": g[c].median(), f"{c}_q25": g[c].quantile(0.25), f"{c}_q75": g[c].quantile(0.75), f"{c}_min": g[c].min(), f"{c}_max": g[c].max()})
        agg.append(row)
    pd.DataFrame(agg).to_csv(out / "agg.csv", index=False)

    # ---- indicators at fixed times
    lines += ["\n## 고정 시각의 내부 지표 (실현 평균 ± SE)\n", "| 지표 | t | " + " | ".join(f"L = {L}, W = {W:g}" for L in Ls for W in Ws) + " |", "|---|---|" + "---|" * (len(Ls) * len(Ws))]
    ind = []
    for name, col, nd in (("누적 절단", "trunc_cum", None), ("BP–loop 쌍 거리", "td_bl", 3), ("크기 4 loop 가중치", "lw4", None), ("크기 8 loop 가중치", "lw8", None), ("가장 찬 bond의 채움", "fill_max", 3), ("초과 최대 (누적)", "xfill", 3)):
        for x in T_IND:
            cells = []
            for L in Ls:
                for W in Ws:
                    m, s, n = mse(R[(R.L == L) & (R.W == W)][f"{col}_t{x:g}"])
                    cells.append("–" if n == 0 else (fmt(m, s, nd) if nd else (f"{m:.1e} ± {s:.0e}" if np.isfinite(s) else f"{m:.1e}")))
                    ind.append({"indicator": col, "t": x, "L": L, "W": W, "mean": m, "se": s, "n": n})
            lines.append(f"| {name} | {x:g} | " + " | ".join(cells) + " |")
    pd.DataFrame(ind).to_csv(out / "indicators.csv", index=False)

    # ---- paired differences between lattices on the common realisations
    lines += ["\n## 격자 사이의 짝지은 차이 (같은 실현 r; 평균 ± SE, n)\n", "| 양 | t | 쌍 | " + " | ".join(f"W = {W:g}" for W in Ws) + " |", "|---|---|---|" + "---|" * len(Ws)]
    paired = []
    pairs = [(a, b) for a, b in ((6, 4), (8, 6), (10, 8), (10, 4), (5, 4), (6, 5)) if a in Ls and b in Ls]
    for name, col, times in (("누적 절단", "trunc_cum", T_IND), ("BP–loop 쌍 거리", "td_bl", T_IND), ("가장 찬 bond의 채움", "fill_max", T_IND), ("쌍 fidelity F (둘 다 primary 규칙 안)", "F", T_F),
                             ("초과 최대 (누적)", "xfill", T_IND), ("크기 4 loop 가중치", "lw4", T_IND), ("크기 8 loop 가중치", "lw8", T_IND)):
        for x in times:
            for a, b in pairs:
                cells = []
                for W in Ws:
                    A = R[(R.L == a) & (R.W == W)].set_index("r")[f"{col}_t{x:g}"]; B = R[(R.L == b) & (R.W == W)].set_index("r")[f"{col}_t{x:g}"]
                    d = (A - B).dropna()
                    m, s, n = mse(d.values)
                    cells.append("–" if n == 0 else ((f"{m:+.4f}" + (f" ± {s:.4f}" if np.isfinite(s) else "")) if col in ("F", "fill_max", "td_bl", "xfill") else (f"{m:+.1e}" + (f" ± {s:.0e}" if np.isfinite(s) else ""))) + f" ({n})")
                    paired.append({"quantity": col, "t": x, "L_a": a, "L_b": b, "W": W, "mean_diff": m, "se": s, "n": n})
                lines.append(f"| {name} | {x:g} | L{a} − L{b} | " + " | ".join(cells) + " |")
    # rule times themselves, paired over the common realisations (added 2026-11-11 after the full pilot; descriptive)
    lines += ["\n규칙 시각의 짝지은 차이 (같은 실현 r; 평균 ± SE (n) [최소, 최대]; 2026-11-11에 더한 서술 통계).\n", "| 규칙 | 쌍 | " + " | ".join(f"W = {W:g}" for W in Ws) + " |", "|---|---|" + "---|" * len(Ws)]
    for nm, col in (("primary", "t_primary"), ("R2", "t_R2"), ("R1", "t_R1"), ("R0", "t_R0")):
        for a, b in pairs:
            cells = []
            for W in Ws:
                d = (R[(R.L == a) & (R.W == W)].set_index("r")[col] - R[(R.L == b) & (R.W == W)].set_index("r")[col]).dropna()
                m, s, n = mse(d.values)
                cells.append("–" if n == 0 else f"{m:+.3f}" + (f" ± {s:.3f}" if np.isfinite(s) else "") + f" ({n}) [{d.min():+.2f}, {d.max():+.2f}]")
                paired.append({"quantity": col, "t": np.nan, "L_a": a, "L_b": b, "W": W, "mean_diff": m, "se": s, "n": n})
            lines.append(f"| {nm} | L{a} − L{b} | " + " | ".join(cells) + " |")
    # largest per-realisation |F difference| between lattices at the pre-registered times (both runs inside their primary rule time)
    lines += ["\n쌍 fidelity의 실현별 최대 |차이| (둘 다 primary 규칙 안; n).\n", "| t | 쌍 | " + " | ".join(f"W = {W:g}" for W in Ws) + " |", "|---|---|" + "---|" * len(Ws)]
    for x in T_F:
        for a, b in pairs:
            cells = []
            for W in Ws:
                d = (R[(R.L == a) & (R.W == W)].set_index("r")[f"F_t{x:g}"] - R[(R.L == b) & (R.W == W)].set_index("r")[f"F_t{x:g}"]).dropna()
                cells.append("–" if len(d) == 0 else f"{d.abs().max():.5f} ({len(d)})")
                paired.append({"quantity": "F_max_abs_diff", "t": x, "L_a": a, "L_b": b, "W": W, "mean_diff": float(d.abs().max()) if len(d) else np.nan, "se": np.nan, "n": len(d)})
            lines.append(f"| {x:g} | L{a} − L{b} | " + " | ".join(cells) + " |")
    # against the exact values of the same realisation at the same stored time (4x4; 5x5 added 2026-11-11 once its exact runs existed)
    for Lx in (4, 5):
        if not any((XB / f"L{Lx}_hx0.5_J1_Phi+_W{W:g}").exists() for W in Ws):
            continue
        lines += [f"\n정확 {Lx}×{Lx}와의 차이: F(PEPS, 격자 L) − F(정확 {Lx}×{Lx}), 같은 실현·같은 저장 시각, PEPS 실행이 primary 규칙 안일 때만. 평균 ± SE (n; 실현별 최대 |차이|).\n",
                  "| t | L | " + " | ".join(f"W = {W:g}" for W in Ws) + " |", "|---|---|" + "---|" * len(Ws)]
        for x in T_F:
            for L in Ls:
                cells = []
                for W in Ws:
                    d = []
                    for row in R[(R.L == L) & (R.W == W)].itertuples():
                        fx = XB / f"L{Lx}_hx0.5_J1_Phi+_W{W:g}" / f"eta0_r{row.r:04d}.npz"
                        v = R.loc[row.Index, f"F_t{x:g}"]
                        if fx.exists() and np.isfinite(v):
                            E = np.load(fx); d.append(v - at(np.asarray(E["times"], float), np.asarray(E["fef_ab"], float), x))
                    m, s, n = mse(d)
                    cells.append("–" if n == 0 else f"{m:+.4f}" + (f" ± {s:.4f}" if np.isfinite(s) else "") + f" ({n}; {np.max(np.abs(d)):.4f})")
                    paired.append({"quantity": f"F_minus_exact_L{Lx}", "t": x, "L_a": L, "L_b": Lx, "W": W, "mean_diff": m, "se": s, "n": n})
                    if Lx == 5 or n:
                        paired.append({"quantity": f"F_minus_exact_L{Lx}_max_abs", "t": x, "L_a": L, "L_b": Lx, "W": W, "mean_diff": float(np.max(np.abs(d))) if n else np.nan, "se": np.nan, "n": n})
                lines.append(f"| {x:g} | {L} | " + " | ".join(cells) + " |")
    # the primary rule on the benchmark lattices, where the measured pair trust time is known (descriptive, added 2026-11-11; 5x5 once its runs existed)
    for Lb in (4, 5):
        fr = PB / "mechanism" / f"rule_L{Lb}.csv"
        if not (fr.exists() and (R.L == Lb).any()):
            continue
        A = pd.read_csv(fr); A = A[(A.rule == "pair") & (A.D == args.D)][["W", "r", "t_actual"]]
        M = R[R.L == Lb][["W", "r", "t_R0", "t_R1", "t_R2", "t_primary", "ended_by"]].merge(A, on=["W", "r"])
        M["actual_minus_primary"] = M.t_actual - M.t_primary; M["primary_over_actual"] = M.t_primary / M.t_actual; M["unsafe"] = M.t_primary > M.t_actual + 1e-9
        for nm in ("R0", "R1", "R2"):
            M[f"unsafe_{nm}"] = M[f"t_{nm}"] > M.t_actual + 1e-9
        M.to_csv(out / f"rule_vs_actual_L{Lb}.csv", index=False)
        lines += [f"\n{Lb}×{Lb} 벤치마크에서 primary 규칙 시각과 실제 쌍 신뢰 시각 (loop 보정 RDM 대 정확값: |ΔF| ≤ 0.01, 거리 ≤ 0.02를 처음 어기기 전 마지막 시각; `mechanism/rule_L{Lb}.csv`). 2026-11-11에 더한 서술 통계.\n",
                  "| W | n | 실제 신뢰 시각 (평균 ± SE) | primary 규칙 시각 (평균 ± SE) | 실제 − 규칙 (평균 [최소, 최대]) | 규칙 / 실제 (평균) | 규칙이 더 늦은 실행: primary / R1 / R2 / R0 |", "|---|---|---|---|---|---|---|"]
        for W, g in M.groupby("W"):
            lines.append(f"| {W:g} | {len(g)} | {fmt(*mse(g.t_actual)[:2], 2)} | {fmt(*mse(g.t_primary)[:2], 2)} | {g.actual_minus_primary.mean():.2f} [{g.actual_minus_primary.min():.2f}, {g.actual_minus_primary.max():.2f}] | {g.primary_over_actual.mean():.2f} | "
                         f"{int(g.unsafe.sum())} / {int(g.unsafe_R1.sum())} / {int(g.unsafe_R2.sum())} / {int(g.unsafe_R0.sum())} |")
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    pd.concat(pts, ignore_index=True).to_csv(out / "points.csv", index=False)
    lines.append("\n쓰지 않는 것: 3-사이트·2×2·4-사이트 직선 RDM, QFI, GMN, CKW (규칙이 그 양들에 적용되지 않는다). L ≥ 6의 PEPS 오차 자체와 D·dt·loop 차수 수렴은 재지 않았다. 두 격자의 값이 같다는 것은 같은 근사 안의 일치다.")
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

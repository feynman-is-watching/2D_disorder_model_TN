#!/usr/bin/env python
"""Readings of the two-probe calculation (report/D_twoprobe_plan.md, section 5).  FROZEN before the results are looked at.

  python scripts/twoprobe_test.py --part selfcheck      label functions and bookkeeping on numbers made up here (no data)
  python scripts/twoprobe_test.py --part test           the readings (ga)-(ba), the check, the expectations TP1-TP7 and the tables without verdict
Output: data/exact_twoprobe/analysis/*.csv and summary.md.
Environment (rehearsal only): TP_ROOT (data root), TP_J (coupling in the directory names), TP_TMAX, TP_HZ, TP_RSQ, TP_RSB, TP_RSI (lists).

Definitions (plan 2.4).  chi_ab(T) = Re G_ab(T) / 2 from the stored Gram matrices; r_AB(T) = chi_AB / sqrt(chi_AA chi_BB);
rbar_AB = mean of r_AB(T) over T = 1, 2, ..., 10 for the pulse-free sequence.  Labels of |rbar|: >= 0.1 "크다", >= 0.03 "작다", else "보이지 않는다".
Details fixed here that the plan left open (recorded in the freeze note):
  * (da) same-size comparison: the random-field value is |mean over realisations of rbar| and its standard error is the s.e.m. of rbar;
    difference = |mean_random| - |rbar_uniform|, a side is named when |difference| > 2 s.e.
  * (ma) t_on(d): earliest time (0.05 grid, t > 0) at which |equal-time correlation coefficient| >= 0.02 for any pair at that separation;
    "non-decreasing" over d = 1, sqrt2, 2, 3; a missing t_on (never reached) counts as later than every time.
  * (ba) per condition: chi from the mean correlator over the random states (stationary Simpson rule), r from it; standard error of r by a
    jackknife over the random states; statistic = max over the 15 pairs and T = 1..10 of |r|; label of that maximum, replaced by
    "이 계산의 해상도로는 가려지지 않는다" when the maximum is below 3 jackknife s.e. at the same pair and T.
  * (na) classes d^2 = 1, 2, 4, 5, 8, 9 over all site pairs of the lattice; d* = the largest of them with |class mean of rbar| >= 0.03.
  * check: h_x = 0 runs agree with the closed forms to 1e-8.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from tnent import Lattice, twoprobe  # noqa: E402

DATA = Path(os.environ.get("TP_ROOT", ROOT / "data/exact_twoprobe")); AN = DATA / "analysis"
JTAG = float(os.environ.get("TP_J", 1.0)); TMAX = float(os.environ.get("TP_TMAX", 10.0))
_lst = lambda name, default: [float(x) for x in os.environ[name].split()] if name in os.environ else default
HZ = _lst("TP_HZ", [0, 0.5, 1, 1.5, 2, 2.31, 2.5, 3, 3.46, 4, 4.5, 4.62, 6]); RSQ = [int(x) for x in _lst("TP_RSQ", list(range(10)))]
RSB = [int(x) for x in _lst("TP_RSB", list(range(5)))]; RSI = [int(x) for x in _lst("TP_RSI", list(range(5)))]
RICH_HZ = [0.0, 2.31, 4.62]; ETAS = [4.0, 8.0]; SAME = [(4.0, 2.31), (8.0, 4.62)]
L = 4; lat = Lattice(L); N = lat.N; PA, PB = lat.pair()
BIG, SMALL = 0.1, 0.03; T_INT = [float(t) for t in range(1, int(TMAX) + 1)]
PAIRS = [(a, b) for a in range(N) for b in range(a + 1, N)]


def d2(a, b):
    (ra, ca), (rb, cb) = lat.coords(a), lat.coords(b)
    return (ra - rb) ** 2 + (ca - cb) ** 2


D2 = {p: d2(*p) for p in PAIRS}; NN = [p for p in PAIRS if D2[p] == 1]; CLASSES = [1, 2, 4, 5, 8, 9]; DLAB = {1: "1", 2: "√2", 4: "2", 5: "√5", 8: "2√2", 9: "3"}


def md(df: pd.DataFrame, fmt: str = "{:+.3f}") -> str:
    """Markdown table (the tabulate package is not installed)."""
    cols = [str(c) for c in df.columns]; rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(rows)


# ---------------------------------------------------------------- labels (plan, section 5)
def label_size(x: float) -> str:
    x = abs(x)
    return "크다" if x >= BIG else ("작다" if x >= SMALL else "보이지 않는다")


def label_field(ratios) -> str:
    r = np.asarray(ratios, float)
    return "종방향 장이 있으면 준다" if (r < 0.5).all() else ("줄지 않는다" if (r >= 0.5).all() else "장의 값에 따라 다르다")


def label_same(mean_rand: float, se: float, uni: float) -> str:
    d = abs(mean_rand) - abs(uni)
    return "구별되지 않는다" if abs(d) <= 2 * se else ("무작위 장 쪽이 크다" if d > 0 else "균일한 장 쪽이 크다")


def label_bell_seen(r0: float) -> str:
    return "쌍의 상관이 보인다" if r0 >= 0.3 else "쌍의 상관이 보이지 않는다"


def label_bell_field(delta: float) -> str:
    return "종방향 장이 클수록 더 남는다" if delta >= 0.1 else ("종방향 장이 클수록 덜 남는다" if delta <= -0.1 else "달라지지 않는다")


def label_time(t_on: dict) -> str:
    v = [np.inf if (t_on[k] is None or np.isnan(t_on[k])) else t_on[k] for k in (1, 2, 4, 9)]
    ok = all(v[i + 1] >= v[i] for i in range(3)) and (v[3] - v[0] >= 0.5)
    return "거리에 따라 늦어진다" if ok else "거리에 따라 늦어지지 않는다"


def label_inf(rmax: float, se: float) -> str:
    return "이 계산의 해상도로는 가려지지 않는다" if rmax < 3 * se else label_size(rmax)


# ---------------------------------------------------------------- files
def path(state: str, hx: float, hz: float, eta: float, r: int) -> Path:
    return DATA / (f"L{L}_hx{hx:g}_J{JTAG:g}_{state}" + (f"_hz{hz:g}" if hz != 0 else "")) / f"eta{eta:g}_r{r:04d}.npz"


def load(state, hx, hz, eta, r):
    z = np.load(path(state, hx, hz, eta, r), allow_pickle=True); meta = json.loads(str(z["meta"]))
    assert meta["state"] == state and abs(meta["hz"] - hz) < 1e-12 and abs(meta["eta"] - eta) < 1e-12 and meta["r"] == r and abs(meta["hx"] - hx) < 1e-12, path(state, hx, hz, eta, r)
    return z, meta


def conditions():
    q_uni = [("plus", 0.5, float(h), 0.0, 0) for h in HZ]; q_rand = [("plus", 0.5, 0.0, e, r) for e in ETAS for r in RSQ]
    b_uni = [("Phi+", 0.5, h, 0.0, 0) for h in RICH_HZ]; b_rand = [("Phi+", 0.5, 0.0, e, r) for e in ETAS for r in RSB]
    inf = [("inf", 0.5, h, 0.0, 0) for h in RICH_HZ] + [("inf", 0.5, 0.0, e, r) for e in ETAS for r in RSI]
    check = [("plus", 0.0, 0.0, 0.0, 0), ("Phi+", 0.0, 0.0, 0.0, 0), ("plus", 0.0, 0.0, 4.0, 0)]
    return {"Q-uni": q_uni, "Q-rand": q_rand, "B-uni": b_uni, "B-rand": b_rand, "T": inf, "check": check}


# ---------------------------------------------------------------- per-run quantities
def quench_record(z):
    """rbar (N x N), r(T) (nT, N, N), chi(T), equal-time coefficient (nt, N, N), first times."""
    T = z["T_ramsey"]; chi = 0.5 * z["G_ramsey"].real; r = twoprobe.r_coefficient(chi); sel = [int(np.argmin(np.abs(T - t))) for t in T_INT]; assert np.allclose(T[sel], T_INT)
    cov = z["cov_eq"]; var = np.einsum("taa->ta", cov); den = np.sqrt(np.clip(var[:, :, None] * var[:, None, :], 1e-300, None)); coef = cov / den
    times = z["times"]; X = z["cut0"].imag                                                              # response part: Im <Z_a(t) Z_b(0)>
    return {"T": T, "chi": chi, "r": r, "rbar": r[sel].mean(axis=0), "coef": coef, "times": times, "X": X, "sel": sel}


def first_time(times, y, thr=0.02):
    k = np.nonzero(np.abs(y[1:]) >= thr)[0]
    return float(times[k[0] + 1]) if len(k) else np.nan


def inf_record(z):
    """Mean r over random states and a jackknife standard error, for the six stored sites and T = 1..TMAX."""
    C = z["C_stat"]; nv = C.shape[0]; dt = float(z["times"][1] - z["times"][0])

    def rr(Cm):
        return np.array([twoprobe.r_coefficient(twoprobe.chi_stationary(Cm, dt, T)) for T in T_INT])

    full = rr(C.mean(axis=0)); jk = np.array([rr(np.delete(C, v, axis=0).mean(axis=0)) for v in range(nv)]); se = np.sqrt((nv - 1) / nv * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
    return full, se, np.abs(C.mean(axis=0).real).max(axis=0)


# ---------------------------------------------------------------- the readings
def part_test():
    AN.mkdir(parents=True, exist_ok=True); cond = conditions(); recs = {}; rows = []; lines = []
    say = lambda s="": lines.append(s)
    missing = [c for g in cond.values() for c in g if not path(*c).exists()]
    assert not missing, f"{len(missing)} runs missing, e.g. {missing[:3]}"
    for g in ("Q-uni", "Q-rand", "B-uni", "B-rand"):
        for c in cond[g]:
            z, meta = load(*c); q = quench_record(z); recs[c] = q
            for (a, b) in PAIRS:
                rows.append({"group": g, "state": c[0], "hz": c[2], "eta": c[3], "r": c[4], "a": a, "b": b, "d2": D2[(a, b)], "rbar": q["rbar"][a, b], "r_max_abs": np.abs(q["r"][q["sel"], a, b]).max(),
                             "coef_mean_1_10": q["coef"][q["times"] >= 1, a, b].mean(), "t_on": first_time(q["times"], q["coef"][:, a, b]), "t_resp": earlier(first_time(q["times"], q["X"][:, a, b]), first_time(q["times"], q["X"][:, b, a])),
                             "chi_aa_T4_over_8": q["chi"][int(np.argmin(np.abs(q["T"] - 4.0))), a, a] / 8 if TMAX >= 4 else np.nan, "wall_s": meta["wall_seconds"]})
    P = pd.DataFrame(rows); P.to_csv(AN / "perrun_pairs.csv", index=False)
    pair = lambda df: df[(df.a == PA) & (df.b == PB)]
    V = []  # verdict rows

    # --- check (h_x = 0)
    ck = []
    for c in cond["check"]:
        z, meta = load(*c); q = quench_record(z); T = q["T"]; off = ~np.eye(N, dtype=bool); expect = np.eye(N)
        if c[0] == "Phi+":
            expect[PA, PB] = expect[PB, PA] = 1.0
        dev_r = np.abs(q["r"] - expect[None]).max(); dev_chi = np.abs(q["chi"] - expect[None] * (T ** 2 / 2)[:, None, None]).max(); dev_cov = np.abs(z["cov_eq"] - expect[None]).max()
        ck.append({"state": c[0], "eta": c[3], "dev_r": dev_r, "dev_chi": dev_chi, "dev_cov": dev_cov, "ok": bool(max(dev_r, dev_chi, dev_cov) < 1e-8)})
    CK = pd.DataFrame(ck); CK.to_csv(AN / "checks.csv", index=False); check_ok = bool(CK.ok.all())
    say("# 두 탐침 계산: 읽기 (고정된 분석 스크립트의 출력)"); say(); say(f"자료 {DATA}, 결합 {JTAG:g}, 측정 시간 T = 1..{int(TMAX)}."); say()
    say("## 점검 (h_x = 0)"); say(); say(md(CK, "{:.2e}")); say(); say("점검 통과." if check_ok else "**점검 실패 — 아래 읽기를 쓰지 않는다.**"); say()

    # --- (ga) size
    q0 = P[(P.group == "Q-uni") & (P.hz == 0)]; ga = float(pair(q0).rbar.iloc[0]); V.append({"reading": "ga", "what": f"|rbar| of sites ({PA},{PB}), no field", "value": ga, "label": label_size(ga)})
    nn0 = q0[q0.d2 == 1].rbar
    say("## (가) 크기"); say(); say(f"안쪽의 이웃한 두 자리의 r̄ = {ga:+.3f} → **{label_size(ga)}**. 이웃 24쌍: 평균 {nn0.mean():+.3f}, 범위 {nn0.min():+.3f} … {nn0.max():+.3f}."); say()

    # --- (na) distance
    dist = q0.groupby("d2").agg(n_pairs=("rbar", "size"), rbar_mean=("rbar", "mean"), rbar_min=("rbar", "min"), rbar_max=("rbar", "max"), coef_mean=("coef_mean_1_10", "mean")).reset_index()
    dist["sep"] = dist.d2.map(lambda x: DLAB.get(int(x), f"√{int(x)}")); dist.to_csv(AN / "distance.csv", index=False)
    seen = [k for k in CLASSES if abs(float(dist.loc[dist.d2 == k, "rbar_mean"].iloc[0])) >= SMALL]; dstar = max(seen) if seen else None
    na_label = f"거리 {DLAB[dstar]}까지 보인다" if dstar else "거리 1에서도 보이지 않는다"
    V.append({"reading": "na", "what": "largest separation with |class mean rbar| >= 0.03", "value": np.sqrt(dstar) if dstar else 0.0, "label": na_label})
    say("## (나) 거리"); say(); say(md(dist[dist.d2.isin(CLASSES)][["sep", "n_pairs", "rbar_mean", "rbar_min", "rbar_max", "coef_mean"]], "{:+.3f}")); say(); say(f"**{na_label}**."); say()

    # --- (da) field
    fld = P[(P.group == "Q-uni") & (P.d2 == 1)].groupby("hz").agg(nn_mean=("rbar", "mean"), nn_min=("rbar", "min"), nn_max=("rbar", "max")).reset_index()
    fld["bulk_pair"] = [float(pair(P[(P.group == "Q-uni") & (P.hz == h)]).rbar.iloc[0]) for h in fld.hz]; base = abs(float(fld.loc[fld.hz == 0, "nn_mean"].iloc[0])); fld["ratio"] = fld.nn_mean.abs() / base
    fld.to_csv(AN / "field.csv", index=False); big = fld[fld.hz >= 2]; da_label = label_field(big.ratio.values)
    V.append({"reading": "da", "what": f"|nn mean rbar|(hz)/|nn mean rbar|(0) for the {len(big)} fields >= 2: max", "value": float(big.ratio.max()), "label": da_label})
    say("## (다) 종방향 장"); say(); say(md(fld, "{:+.3f}")); say(); say(f"장 2 이상의 {len(big)}개 값에서 비의 범위 {big.ratio.min():.3f}–{big.ratio.max():.3f} → **{da_label}**."); say()
    ss = []
    for eta, hz in SAME:
        x = pair(P[(P.group == "Q-rand") & (P.eta == eta)]).rbar; u = float(pair(P[(P.group == "Q-uni") & np.isclose(P.hz, hz)]).rbar.iloc[0]); m, se = float(x.mean()), float(x.sem())
        lab = label_same(m, se, u); ss.append({"eta": eta, "hz": hz, "n": len(x), "rand_mean": m, "rand_se": se, "uniform": u, "diff_abs": abs(m) - abs(u), "label": lab})
        V.append({"reading": f"da_same_{eta:g}", "what": f"|mean rbar| random eta={eta:g} minus |rbar| uniform hz={hz:g}", "value": abs(m) - abs(u), "label": lab})
    SS = pd.DataFrame(ss); SS.to_csv(AN / "samesize.csv", index=False); say("같은 크기의 무작위 장과 균일한 장(안쪽의 이웃한 두 자리):"); say(); say(md(SS, "{:+.4f}")); say()

    # --- (ra) Bell pair
    bl = []
    for h in RICH_HZ:
        rb = float(pair(P[(P.group == "B-uni") & np.isclose(P.hz, h)]).rbar.iloc[0]); rp = float(pair(P[(P.group == "Q-uni") & np.isclose(P.hz, h)]).rbar.iloc[0]); bl.append({"hz": h, "rbar_bell": rb, "rbar_plus": rp, "bell_minus_plus": rb - rp})
    BL = pd.DataFrame(bl); BL.to_csv(AN / "bell.csv", index=False); r0 = float(BL.loc[BL.hz == 0, "rbar_bell"].iloc[0]); dl = float(BL.rbar_bell.iloc[-1] - r0)
    V.append({"reading": "ra_seen", "what": "rbar of the pair sites with the Bell pair, no field", "value": r0, "label": label_bell_seen(r0)})
    V.append({"reading": "ra_field", "what": f"rbar(hz={RICH_HZ[-1]:g}) - rbar(0), Bell pair", "value": dl, "label": label_bell_field(dl)})
    say("## (라) 심은 Bell 쌍"); say(); say(md(BL, "{:+.3f}")); say(); say(f"**{label_bell_seen(r0)}**; r̄({RICH_HZ[-1]:g}) − r̄(0) = {dl:+.3f} → **{label_bell_field(dl)}**."); say()
    br = []
    for eta in ETAS:
        b = pair(P[(P.group == "B-rand") & (P.eta == eta)]).set_index("r").rbar; p_ = pair(P[(P.group == "Q-rand") & (P.eta == eta)]).set_index("r").rbar.loc[b.index]
        br.append({"eta": eta, "n": len(b), "bell_mean": b.mean(), "bell_se": b.sem(), "plus_mean_same_r": p_.mean(), "diff_mean": (b - p_).mean(), "diff_se": (b - p_).sem()})
    BR = pd.DataFrame(br); BR.to_csv(AN / "bell_random.csv", index=False)

    # --- (ma) time
    t_on = {k: float(np.nanmin(q0[q0.d2 == k].t_on.values)) if q0[q0.d2 == k].t_on.notna().any() else np.nan for k in CLASSES}
    t_rs = {k: float(np.nanmin(q0[q0.d2 == k].t_resp.values)) if q0[q0.d2 == k].t_resp.notna().any() else np.nan for k in CLASSES}
    TM = pd.DataFrame([{"d2": k, "sep": DLAB[k], "t_on": t_on[k], "t_response": t_rs[k]} for k in CLASSES]); TM.to_csv(AN / "time.csv", index=False); ma_label = label_time(t_on)
    V.append({"reading": "ma", "what": "t_on(3) - t_on(1)", "value": (t_on[9] - t_on[1]) if not (np.isnan(t_on[9]) or np.isnan(t_on[1])) else np.nan, "label": ma_label})
    say("## (마) 시간"); say(); say(md(TM[["sep", "t_on", "t_response"]], "{:.2f}")); say(); say(f"**{ma_label}**. (t_response는 판정 없이 보고한다.)"); say()

    # --- (ba) infinite temperature
    inf = []
    for c in cond["T"]:
        z, meta = load(*c); full, se, cmax = inf_record(z); s6 = [int(x) for x in z["sites6"]]; off = np.triu(np.ones((len(s6), len(s6)), bool), 1); a = np.abs(full) * off[None]; k = np.unravel_index(np.argmax(a), a.shape)
        rmax = float(a[k]); sek = float(se[k]); nnp = [(i, j) for i in range(len(s6)) for j in range(i + 1, len(s6)) if d2(s6[i], s6[j]) == 1]
        inf.append({"hz": c[2], "eta": c[3], "r": c[4], "nvec": int(z["C_stat"].shape[0]), "r_max_abs": rmax, "se": sek, "T_at_max": T_INT[k[0]], "site_a": s6[k[1]], "site_b": s6[k[2]], "label": label_inf(rmax, sek),
                    "nn_C_max_abs": float(max(cmax[i, j] for i, j in nnp)), "r_pair_T10": float(full[-1][s6.index(PA), s6.index(PB)]), "wall_s": meta["wall_seconds"]})
    IN = pd.DataFrame(inf); IN.to_csv(AN / "inf.csv", index=False)
    for row in IN.itertuples(index=False):
        V.append({"reading": f"ba_hz{row.hz:g}_eta{row.eta:g}_r{row.r}", "what": "max |r_AB| over 15 pairs and T, infinite temperature", "value": row.r_max_abs, "label": row.label})
    say("## (바) 편극되지 않은 시료 (무한 온도)"); say(); say(md(IN[["hz", "eta", "r", "nvec", "r_max_abs", "se", "T_at_max", "site_a", "site_b", "label", "nn_C_max_abs"]], "{:.4f}")); say()

    # --- tables without verdict
    dd, rl = [], []
    for st in ("plus", "Phi+"):
        for h in RICH_HZ:
            z, _ = load(st, 0.5, h, 0.0, 0); s6 = [int(x) for x in z["sites6"]]; ia, ib = s6.index(PA), s6.index(PB)
            for name, Tk, Gk in (("echo", "T_echo", "G_echo"), ("xy8", "T_xy8", "G_xy8")):
                if len(z[Tk]) == 0:
                    continue
                r = twoprobe.r_coefficient(0.5 * z[Gk].real)
                for t, rt, ch in zip(z[Tk], r, 0.5 * z[Gk].real):
                    offd = np.abs(rt[np.triu_indices(len(s6), 1)])
                    dd.append({"state": st, "hz": h, "seq": name, "T_meas": float(t), "r_pair": float(rt[ia, ib]), "r_max_abs_15": float(offd.max()), "chi_aa_pair": float(ch[ia, ia])})
            G = z["G_relax"]
            for wi, w in enumerate(z["w_relax"]):
                for ti, t in enumerate(z["T_relax"]):
                    g = G[wi, ti]; wab = g[ia, ib] / np.sqrt(g[ia, ia].real * g[ib, ib].real)
                    rl.append({"state": st, "hz": h, "w": float(w), "T_meas": float(t), "w_re": float(wab.real), "w_im": float(wab.imag), "W_aa": float(g[ia, ia].real / 4)})
    DDf = pd.DataFrame(dd); DDf.to_csv(AN / "pulses.csv", index=False); RL = pd.DataFrame(rl); RL.to_csv(AN / "relax.csv", index=False)
    wide = []
    for c in cond["Q-uni"] + cond["B-uni"]:
        q = recs[c]
        for T in T_INT:
            chi = q["chi"][int(np.argmin(np.abs(q["T"] - T)))]
            for a_, b_ in ((PA, PB), (PA, lat.index(1, 3)), (lat.index(1, 0), lat.index(1, 3))):                      # centres at separations 1, 2, 3 along the row of the pair
                KA = kernel(a_); KB = kernel(b_); num = KA @ chi @ KB; den = np.sqrt((KA @ chi @ KA) * (KB @ chi @ KB)); common = (KA * KB * np.diag(chi)).sum() / den
                wide.append({"state": c[0], "hz": c[2], "T_meas": T, "centre_a": a_, "centre_b": b_, "d2": d2(a_, b_), "r_wide": num / den, "common_spins": common, "from_correlations": num / den - common})
    WD = pd.DataFrame(wide); WD.to_csv(AN / "wide.csv", index=False)
    rnd = pair(P[P.group.isin(["Q-rand", "B-rand"])])[["group", "eta", "r", "rbar", "coef_mean_1_10"]]; rnd.to_csv(AN / "random_perrun.csv", index=False)
    say("## 판정 없이 보고하는 표"); say(); say("펄스 열(쌍의 두 자리): `pulses.csv`; relaxometry: `relax.csv`; 넓은 탐침: `wide.csv`; 무작위 장의 실현별 값: `random_perrun.csv`; Bell 쌍 + 무작위 장: `bell_random.csv`."); say()
    say(md(BR, "{:+.3f}")); say()

    # --- expectations
    VD = pd.DataFrame(V); VD.to_csv(AN / "verdicts.csv", index=False); lab = VD.set_index("reading").label
    dval = float(dist.loc[dist.d2 == 2, "rbar_mean"].iloc[0])
    EX = [("TP1", "(가) 크다", lab["ga"] == "크다"), ("TP1b", "(가) 값이 0.15–0.35", 0.15 <= abs(ga) <= 0.35), ("TP2", "(나) d* ≤ 2", (dstar is None) or dstar <= 4), ("TP2b", "(나) 대각선의 평균 ≥ 0.03", abs(dval) >= SMALL),
          ("TP3", "(다) 종방향 장이 있으면 준다", da_label == "종방향 장이 있으면 준다"), ("TP4", "(다) η = 4 대 2.31: 무작위 장 쪽이 크다", lab["da_same_4"] == "무작위 장 쪽이 크다"),
          ("TP5", "(라) 쌍의 상관이 보인다", lab["ra_seen"] == "쌍의 상관이 보인다"), ("TP5b", "(라) 종방향 장이 클수록 더 남는다", lab["ra_field"] == "종방향 장이 클수록 더 남는다"),
          ("TP6", "(마) 거리에 따라 늦어진다", ma_label == "거리에 따라 늦어진다"), ("TP7", "(바) 모든 조건에서 0.1 아래", bool((IN.r_max_abs < BIG).all()))]
    EXd = pd.DataFrame(EX, columns=["id", "expectation", "hit"]); EXd.to_csv(AN / "expectations.csv", index=False)
    say("## 사전 예상"); say(); say(md(EXd)); say(); say(f"{int(EXd.hit.sum())}/{len(EXd)} 맞음."); say(); say("## 판정"); say(); say(md(VD, "{:+.4f}"))
    (AN / "summary.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


def earlier(a, b):
    """earlier of two first-crossing times, ignoring missing ones (nan if both are missing)"""
    v = [x for x in (a, b) if not np.isnan(x)]
    return min(v) if v else np.nan


def kernel(centre: int, width: float = 1.0) -> np.ndarray:
    """Weight of every site for a wide probe centred on a site: (1 + rho^2 / width^2)^(-3/2), rho = lattice distance (not a dipolar kernel)."""
    return np.array([(1.0 + d2(centre, s) / width ** 2) ** -1.5 for s in range(N)])


# ---------------------------------------------------------------- self-check
def part_selfcheck():
    assert label_size(0.1) == "크다" and label_size(-0.0999) == "작다" and label_size(0.03) == "작다" and label_size(0.0299) == "보이지 않는다"
    assert label_field([0.1, 0.49]) == "종방향 장이 있으면 준다" and label_field([0.5, 0.9]) == "줄지 않는다" and label_field([0.2, 0.6]) == "장의 값에 따라 다르다"
    assert label_same(0.07, 0.02, -0.02) == "무작위 장 쪽이 크다" and label_same(0.02, 0.02, -0.06) == "구별되지 않는다" and label_same(0.01, 0.01, -0.06) == "균일한 장 쪽이 크다" and label_same(-0.07, 0.01, 0.02) == "무작위 장 쪽이 크다"
    assert label_bell_seen(0.3) == "쌍의 상관이 보인다" and label_bell_seen(0.29) == "쌍의 상관이 보이지 않는다"
    assert label_bell_field(0.1) == "종방향 장이 클수록 더 남는다" and label_bell_field(-0.1) == "종방향 장이 클수록 덜 남는다" and label_bell_field(0.05) == "달라지지 않는다"
    assert label_time({1: 0.15, 2: 0.35, 4: 0.5, 9: 1.25}) == "거리에 따라 늦어진다" and label_time({1: 0.15, 2: 0.1, 4: 0.5, 9: 1.25}) == "거리에 따라 늦어지지 않는다"
    assert label_time({1: 0.15, 2: 0.35, 4: 0.5, 9: np.nan}) == "거리에 따라 늦어진다" and label_time({1: 0.15, 2: 0.2, 4: 0.3, 9: 0.6}) == "거리에 따라 늦어지지 않는다"
    assert label_inf(0.05, 0.02) == "이 계산의 해상도로는 가려지지 않는다" and label_inf(0.05, 0.01) == "작다" and label_inf(0.2, 0.01) == "크다" and label_inf(0.02, 0.001) == "보이지 않는다"
    assert (PA, PB) == (5, 6) and len(PAIRS) == 120 and len(NN) == 24 and sorted(set(D2.values())) == [1, 2, 4, 5, 8, 9, 10, 13, 18] and [sum(v == k for v in D2.values()) for k in CLASSES] == [24, 18, 16, 24, 8, 8]
    assert first_time(np.array([0, 0.05, 0.1, 0.15]), np.array([0.5, 0.0, 0.03, 0.01])) == 0.1 and np.isnan(first_time(np.array([0, 0.05]), np.array([1.0, 0.0])))
    assert np.isnan(earlier(np.nan, np.nan)) and earlier(np.nan, 0.3) == 0.3 and earlier(0.2, 0.3) == 0.2
    k = kernel(5); assert k[5] == 1.0 and abs(k[6] - 2 ** -1.5) < 1e-12 and abs(k[10] - 3 ** -1.5) < 1e-12
    # a made-up stationary correlator: static uncorrelated spins -> chi = T^2/2 on the diagonal, r = identity; a common static part -> r = c
    t = np.arange(201) * 0.05; C = np.zeros((2, 201, 3, 3), complex); C[:] = (np.eye(3) + 0.25 * (1 - np.eye(3)))[None, None]
    ch = twoprobe.chi_stationary(C[0], 0.05, 4.0); assert np.allclose(ch, (np.eye(3) + 0.25 * (1 - np.eye(3))) * 8) and np.allclose(twoprobe.r_coefficient(ch), np.eye(3) + 0.25 * (1 - np.eye(3)))
    c = conditions(); assert [len(v) for v in c.values()] == [len(HZ), 2 * len(RSQ), 3, 2 * len(RSB), 3 + 2 * len(RSI), 3]
    if "TP_ROOT" not in os.environ:
        assert sum(len(v) for v in c.values()) == 62
    print("selfcheck passed:", {k: len(v) for k, v in c.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "test"]); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "test": part_test}[a.part]()

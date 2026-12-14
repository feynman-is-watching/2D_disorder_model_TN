#!/usr/bin/env python
"""Analysis of the study "entanglement of the Bell pair from quantities an experiment measures: reading out the neighbours"
(report/D_meas_plan.md).  Frozen before the planned runs exist (review/meas_test_asof_20261125_before_results.py): do not edit afterwards.

  python scripts/meas_test.py --part selfcheck   # definitions against the library on a small run made on the spot (no planned run is read)
  python scripts/meas_test.py --part dry         # labels and verdict lines on made-up numbers -> <root>/analysis/dry/
  python scripts/meas_test.py --part test        # runs with the Bell pair: readings A-D, expectations LM1-LM8 (the halves that need no control)
  python scripts/meas_test.py --part control     # Bell-less controls: LM1 (control half), LM3, flags of reading A
  python scripts/meas_test.py --part model       # finite numbers of shots and read-out errors, from the stored blocks

4x4, J = 1, Phi+, t in [0, 10], output step 0.05 plus the exact n pi/2.  Per run (arrays written by run_exact.py --nb-blocks):
  D    = f_loc at t = 0.80 (first time at which the pair alone has no entanglement in the commuting limit)
  Lam  = mean of f_loc over the 0.05 grid in 1 <= t <= 10;  Phibar = the same mean of f_phi
  F1   = max of the fully entangled fraction F in |t - pi/2| <= 0.1;  R = f_loc at t = pi/2
The independent unit is the landscape r.  Environment overrides, used for the rehearsal on landscapes outside the plan only:
MEAS_ROOT (data root, default data/exact_meas), MEAS_RS and MEAS_RSC (landscapes of the runs with the pair and of the controls),
MEAS_J (coupling in the directory names, default 1).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / os.environ.get("MEAS_ROOT", "data/exact_meas"); AN = OUT / "analysis"
ETAS = (1, 2, 4, 8, 16); WS = (0.5, 1, 2, 4); WBU = (0.5, 2); HZ_BU = 4.62; HZ_U = (0, 1.15, 2.31, 3.46, 4.62)
RS = [int(x) for x in os.environ["MEAS_RS"].split()] if "MEAS_RS" in os.environ else list(range(100))
RSC = [int(x) for x in os.environ["MEAS_RSC"].split()] if "MEAS_RSC" in os.environ else list(range(10))
JTAG = os.environ.get("MEAS_J", "1")
PAIRS = ((1, 0.5), (2, 1), (4, 2), (8, 4))                      # equal strength: eta = 2 W
SEEN_R = 3                                                      # landscapes r < 3 were looked at in the design calculation
T_D, TOL_CHECK, HALF = 0.80, 1e-9, 0.5
DARK = (0.80, 2.35, 3.95, 5.50, 7.05, 8.65); NREV = 6
THR_F1, THR_R, EQ_BAND, LM5_MAX, LM8_BAND = 0.6, 0.75, 0.05, 0.1, 0.05
SHOTS = (100, 300, 1000, 3000); EPS = (0.0, 0.01, 0.03); NMC = 2000; SEED = 20261125

RAND = [dict(key=f"rand{e:g}", kind="rand", label=f"무작위 장 η = {e:g}", hx=0.5, W=0.0, hz=0.0, eta=float(e)) for e in ETAS]
BOND = [dict(key=f"bond{w:g}", kind="bond", label=f"결합 무질서 W = {w:g}", hx=0.5, W=float(w), hz=0.0, eta=0.0) for w in WS]
BU = [dict(key=f"bondhz{w:g}", kind="bondhz", label=f"결합 무질서 W = {w:g} + 균일한 장 {HZ_BU:g}", hx=0.5, W=float(w), hz=HZ_BU, eta=0.0) for w in WBU]
DIS = RAND + BOND + BU                                          # the eleven conditions with disorder
UNI = [dict(key=f"uni{h:g}", kind="uni", label=("장 없음(무질서 없음)" if h == 0 else f"균일한 장 {h:g}"), hx=0.5, W=0.0, hz=float(h), eta=0.0) for h in HZ_U]
CHECK = [dict(key="chk_uniform", kind="check", label="h_x = 0, 고른 결합", hx=0.0, W=0.0, hz=0.0, eta=0.0),
         dict(key="chk_bond", kind="check", label="h_x = 0, 결합 무질서 W = 0.5", hx=0.0, W=0.5, hz=0.0, eta=0.0),
         dict(key="chk_mix", kind="check", label="h_x = 0, 결합 무질서 W = 2 + 무작위 장 η = 4", hx=0.0, W=2.0, hz=0.0, eta=4.0)]
BYKEY = {c["key"]: c for c in DIS + UNI + CHECK}


def path(c: dict, r: int, bell: str) -> Path:
    tag = (f"_W{c['W']:g}" if c["W"] else "") + (f"_hz{c['hz']:g}" if c["hz"] else "")
    return OUT / f"L4_hx{c['hx']:g}_J{JTAG}_{bell}{tag}" / f"eta{c['eta']:g}_r{r:04d}.npz"


def planned(bell: str) -> list[tuple[dict, int, Path]]:
    rs = RS if bell == "Phi+" else RSC
    return [(c, 0, path(c, 0, bell)) for c in CHECK + UNI] + [(c, r, path(c, r, bell)) for c in DIS for r in rs]


def new_files(bell: str) -> list[Path]:
    return [p for _, _, p in planned(bell)]


# ----------------------------------------------------------------------------- one run
def load(p: Path) -> dict:
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in ("times", "fef_ab", "C_ab", "nb_f_phi", "nb_f_loc", "nb_L_opt", "nb_L_C", "nb_full", "nb_full_times", "nb_J", "eta_field", "J_bond")}


def idx_at(t: np.ndarray, x: float) -> int:
    k = int(np.argmin(np.abs(t - x)))
    if abs(t[k] - x) > 1e-8:
        raise ValueError(f"output time {x} is missing")
    return k


def record(z: dict) -> dict:
    t = z["times"]; F, C, fp, fl, lo, lc = z["fef_ab"], z["C_ab"], z["nb_f_phi"], z["nb_f_loc"], z["nb_L_opt"], z["nb_L_C"]
    grid = np.abs(t / 0.05 - np.round(t / 0.05)) < 1e-6
    win = grid & (t >= 1 - 1e-9) & (t <= 10 + 1e-9)
    if win.sum() != 181:
        raise ValueError(f"{win.sum()} grid times in 1 <= t <= 10 instead of 181")
    kD, k2 = idx_at(t, T_D), idx_at(t, np.pi / 2); rev = np.abs(t - np.pi / 2) <= 0.1 + 1e-12; pos = t > 0
    out = {"D": fl[kD], "fphi_D": fp[kD], "F_D": F[kD], "C_D": C[kD], "Lopt_D": lo[kD], "LC_D": lc[kD],
           "Lam": fl[win].mean(), "Phibar": fp[win].mean(), "Fbar": F[win].mean(), "Lopt_bar": lo[win].mean(), "LC_bar": lc[win].mean(), "Cbar": C[win].mean(),
           "F1": F[rev].max(), "R": fl[k2], "fphi_R": fp[k2], "F_R": F[k2],
           "Thalf": float((fl[win] > HALF).mean()), "Thalf_phi": float((fp[win] > HALF).mean()), "TC": float((C[win] > 1e-6).mean()),
           "gap_decoder": (lo[win] - fl[win]).mean(), "gap_tomo": (F[win] - fp[win]).mean(), "gain": (fl[win] - fp[win]).mean(),
           "floc_min": fl[pos].min(), "floc_max_late": fl[t >= 0.6].max(), "dev_one": np.abs(fl - 1).max(), "dev_half": np.abs(fl - HALF).max(),
           "t_last_above_half": float(t[pos & (fl > HALF + 1e-9)].max()) if (pos & (fl > HALF + 1e-9)).any() else 0.0}
    for m, x in enumerate(DARK):
        k = idx_at(t, x); out[f"floc_dark{m}"], out[f"fphi_dark{m}"], out[f"C_dark{m}"] = fl[k], fp[k], C[k]
    for n in range(1, NREV + 1):
        k = idx_at(t, n * np.pi / 2); out[f"floc_rev{n}"], out[f"fphi_rev{n}"], out[f"F_rev{n}"] = fl[k], fp[k], F[k]
    return {k: float(v) for k, v in out.items()}


def collect(bell: str) -> tuple[pd.DataFrame, dict]:
    rows, curves = [], {}
    for c, r, p in planned(bell):
        if not p.exists():
            raise FileNotFoundError(p)
        z = load(p); rows.append({"key": c["key"], "kind": c["kind"], "label": c["label"], "r": r, "bell": bell, **record(z)})
        curves.setdefault(c["key"], []).append(np.stack([z["times"], z["fef_ab"], z["nb_f_phi"], z["nb_f_loc"], z["nb_L_opt"], z["nb_L_C"], z["C_ab"]]))
    return pd.DataFrame(rows), curves


# ----------------------------------------------------------------------------- statistics and labels
def ms(x) -> tuple[float, float, int]:
    x = np.asarray(x, dtype=float); n = len(x)
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")), n


def unpaired(x, y) -> dict:
    """mean(x) - mean(y) with the unpaired standard error and the Welch 95% interval."""
    mx, sx, nx = ms(x); my, sy, ny = ms(y); se = float(np.hypot(sx, sy))
    df = se ** 4 / (sx ** 4 / (nx - 1) + sy ** 4 / (ny - 1)) if se > 0 else float(nx + ny - 2)
    h = float(sps.t.ppf(0.975, df)) * se
    return {"d": mx - my, "se": se, "lo": mx - my - h, "hi": mx - my + h, "df": float(df)}


def label_A(mD, sD, mp, sp) -> str:
    if mp - 2 * sp > HALF:
        return "쌍만으로도 인증된다"
    if mD - 2 * sD > HALF:
        return "이웃을 읽어야 인증된다"
    if mD + 2 * sD < HALF:
        return "인증되지 않는다"
    return "미결"


def label_B(m, s) -> str:
    return "시간 평균이 ½를 넘는다" if m - 2 * s > HALF else ("넘지 못한다" if m + 2 * s < HALF else "미결")


def label_C(u: dict) -> str:
    if abs(u["d"]) >= 2 * u["se"]:
        return "무작위 장 쪽이 크다" if u["d"] > 0 else "결합 무질서 쪽이 크다"
    return "0.05 안에서 같다" if (u["lo"] > -EQ_BAND and u["hi"] < EQ_BAND) else "미결"


def label_D(mF, sF, mR, sR) -> str:
    if mF + 2 * sF < THR_F1 and mR - 2 * sR > THR_R:
        return "되살아남은 없지만 이웃을 읽으면 남아 있다"
    if mR + 2 * sR < THR_R:
        return "이웃을 읽어도 남지 않는다"
    if mF - 2 * sF > THR_F1:
        return "되살아남이 있다"
    return "미결"


def read_A(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in DIS:
        d = P[P.key == c["key"]]; u = d[d.r >= SEEN_R]; mD, sD, n = ms(d.D); mp, sp, _ = ms(d.fphi_D)
        row = {"key": c["key"], "label": c["label"], "n": n, "D": mD, "D_se": sD, "fphi_D": mp, "fphi_D_se": sp, "n_D_above_half": int((d.D > HALF).sum()), "C_D_max": float(d.C_D.max()),
               "reading": label_A(mD, sD, mp, sp)}
        if len(u) > 1:
            a, b, k = ms(u.D); e, f, _ = ms(u.fphi_D); row.update({"n_unseen": k, "D_unseen": a, "D_unseen_se": b, "reading_unseen": label_A(a, b, e, f)})
        rows.append(row)
    return pd.DataFrame(rows)


def read_B(P: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    rows = []
    for c in RAND:
        d = P[P.key == c["key"]]; u = d[d.r >= SEEN_R]; m, s, n = ms(d.Lam); mp, sp, _ = ms(d.Phibar); g, gs, _ = ms(d.Lam - d.Phibar)
        row = {"key": c["key"], "label": c["label"], "eta": c["eta"], "n": n, "Lam": m, "Lam_se": s, "Phibar": mp, "Phibar_se": sp, "gain": g, "gain_se": gs, "Thalf": float(d.Thalf.mean()), "reading": label_B(m, s)}
        if len(u) > 1:
            a, b, k = ms(u.Lam); row.update({"n_unseen": k, "Lam_unseen": a, "Lam_unseen_se": b, "reading_unseen": label_B(a, b)})
        rows.append(row)
    piv = P[P.kind == "rand"].pivot(index="r", columns="key", values="Lam"); prs = []
    for lo, hi in zip(ETAS[:-1], ETAS[1:]):
        m, s, n = ms(piv[f"rand{hi:g}"] - piv[f"rand{lo:g}"]); prs.append({"eta_low": lo, "eta_high": hi, "n": n, "d": m, "se": s, "ok": bool(m > 0 and m >= 2 * s)})
    prs = pd.DataFrame(prs)
    return pd.DataFrame(rows), prs, bool(prs.ok.all())


def read_C(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for eta, w in PAIRS:
        a, b = P[P.key == f"rand{eta:g}"], P[P.key == f"bond{w:g}"]; u = unpaired(a.Lam, b.Lam); f1 = unpaired(a.F1, b.F1)
        row = {"eta": eta, "W": w, "Lam_rand": float(a.Lam.mean()), "Lam_bond": float(b.Lam.mean()), "d": u["d"], "se": u["se"], "lo": u["lo"], "hi": u["hi"], "reading": label_C(u),
               "F1_rand": float(a.F1.mean()), "F1_bond": float(b.F1.mean()), "d_F1": f1["d"], "se_F1": f1["se"], "smaller_than_F1": bool(abs(u["d"]) < abs(f1["d"]))}
        au, bu = a[a.r >= SEEN_R], b[b.r >= SEEN_R]
        if len(au) > 1 and len(bu) > 1:
            v = unpaired(au.Lam, bu.Lam); row.update({"d_unseen": v["d"], "se_unseen": v["se"], "reading_unseen": label_C(v)})
        rows.append(row)
    return pd.DataFrame(rows)


def read_D(P: pd.DataFrame, lam_uni: float) -> pd.DataFrame:
    rows = []
    for c in BU:
        d = P[P.key == c["key"]]; u = d[d.r >= SEEN_R]; mF, sF, n = ms(d.F1); mR, sR, _ = ms(d.R); mL, sL, _ = ms(d.Lam)
        row = {"key": c["key"], "label": c["label"], "W": c["W"], "n": n, "F1": mF, "F1_se": sF, "R": mR, "R_se": sR, "Lam": mL, "Lam_se": sL, "Lam_uniform_field": lam_uni, "Lam_minus_uniform": mL - lam_uni,
               "floc_min": float(d.floc_min.min()), "reading": label_D(mF, sF, mR, sR)}
        if len(u) > 1:
            a, b, k = ms(u.F1); e, f, _ = ms(u.R); row.update({"n_unseen": k, "reading_unseen": label_D(a, b, e, f)})
        rows.append(row)
    return pd.DataFrame(rows)


def verdicts_bell(P: pd.DataFrame, A: pd.DataFrame, B: pd.DataFrame, mono: bool, C: pd.DataFrame, D: pd.DataFrame) -> pd.DataFrame:
    V = []; ok = lambda b: "맞음" if b else "어긋남"
    chk = P[P.kind == "check"]; dev = float(chk.dev_one.max())
    V.append({"id": "LM1 (Bell 쌍)", "expectation": f"점검 세 건: 모든 출력 시각에서 |f_loc − 1| ≤ {TOL_CHECK:g}", "observed": f"최대 {dev:.1e} ({len(chk)}건)", "verdict": ok(len(chk) == 3 and dev <= TOL_CHECK)})
    n_ok = int((A.reading == "이웃을 읽어야 인증된다").sum())
    V.append({"id": "LM2", "expectation": "읽기 A: 열한 조건 모두 \"이웃을 읽어야 인증된다\"", "observed": f"{n_ok}/{len(A)} 조건", "verdict": ok(n_ok == len(A) == 11)})
    rb = dict(zip(B.eta, B.reading)); low = all(rb[e] == "넘지 못한다" for e in (1, 2, 4)); hi = rb[16] == "시간 평균이 ½를 넘는다"
    V.append({"id": "LM4", "expectation": "읽기 B: \"장이 셀수록 오래 남는다\" 성립; η = 16은 \"½를 넘는다\"; η = 1, 2, 4는 \"넘지 못한다\"",
              "observed": f"단조 {'성립' if mono else '불성립'}; η = 16 \"{rb[16]}\"; η = 1, 2, 4 \"{rb[1]}\", \"{rb[2]}\", \"{rb[4]}\"; (η = 8 \"{rb[8]}\")", "verdict": ok(mono and hi and low)})
    c84, c42 = C[(C.eta == 8)].iloc[0], C[(C.eta == 4)].iloc[0]
    V.append({"id": "LM5", "expectation": f"읽기 C: (8, 4)는 \"무작위 장 쪽이 크다\"; (4, 2)는 0 < d < {LM5_MAX:g}", "observed": f"(8, 4) \"{c84.reading}\" (d = {c84.d:+.3f} ± {c84.se:.3f}); (4, 2) d = {c42.d:+.3f} ± {c42.se:.3f}",
              "verdict": ok(c84.reading == "무작위 장 쪽이 크다" and 0 < c42.d < LM5_MAX)})
    V.append({"id": "LM6", "expectation": "네 짝 모두에서 |d|가 F1의 같은 차이의 크기보다 작다", "observed": "; ".join(f"({r.eta:g}, {r.W:g}) |d| {abs(r.d):.3f} 대 {abs(r.d_F1):.3f}" for r in C.itertuples()), "verdict": ok(bool(C.smaller_than_F1.all()))})
    nD = int((D.reading == "되살아남은 없지만 이웃을 읽으면 남아 있다").sum())
    V.append({"id": "LM7", "expectation": "읽기 D: 두 조건 모두 \"되살아남은 없지만 이웃을 읽으면 남아 있다\"", "observed": "; ".join(f"W = {r.W:g} \"{r.reading}\"" for r in D.itertuples()), "verdict": ok(nD == len(D) == 2)})
    d05, d2 = D[D.W == 0.5].iloc[0], D[D.W == 2].iloc[0]
    V.append({"id": "LM8", "expectation": f"Λ: W = 0.5 + 균일한 장은 무질서 없는 균일한 장의 값과 {LM8_BAND:g} 안, W = 2는 {LM8_BAND:g} 넘게 낮다",
              "observed": f"W = 0.5 차이 {d05.Lam_minus_uniform:+.3f}; W = 2 차이 {d2.Lam_minus_uniform:+.3f} (균일한 장 {d05.Lam_uniform_field:.3f})", "verdict": ok(abs(d05.Lam_minus_uniform) <= LM8_BAND and d2.Lam_minus_uniform < -LM8_BAND)})
    return pd.DataFrame(V)


def verdicts_control(Pc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ok = lambda b: "맞음" if b else "어긋남"; chk = Pc[Pc.kind == "check"]; dev = float(chk.dev_half.max()); rows = []
    for c in DIS:
        d = Pc[Pc.key == c["key"]]; m, s, n = ms(d.D)
        rows.append({"key": c["key"], "label": c["label"], "n": n, "D_control": m, "D_control_se": s, "D_control_max": float(d.D.max()), "above_half": bool(m > HALF), "floc_max_late": float(d.floc_max_late.max()),
                     "t_last_above_half": float(d.t_last_above_half.max()), "Lam_control": float(d.Lam.mean()), "LC_bar_control": float(d.LC_bar.mean())})
    G = pd.DataFrame(rows)
    V = [{"id": "LM1 (대조군)", "expectation": f"점검 세 건의 대조군: 모든 출력 시각에서 |f_loc − ½| ≤ {TOL_CHECK:g}", "observed": f"최대 {dev:.1e} ({len(chk)}건)", "verdict": ok(len(chk) == 3 and dev <= TOL_CHECK)},
         {"id": "LM3", "expectation": "대조군의 D는 어느 조건에서도 평균이 ½를 넘지 않는다", "observed": f"½를 넘는 조건 {int(G.above_half.sum())}/{len(G)}; 평균의 최댓값 {G.D_control.max():.3f}", "verdict": ok(not G.above_half.any() and len(G) == 11)}]
    return G, pd.DataFrame(V)


def groups(P: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in P.columns if c not in ("key", "kind", "label", "r", "bell")]; rows = []
    for key, d in P.groupby("key", sort=False):
        row = {"key": key, "kind": d.kind.iloc[0], "label": d.label.iloc[0], "n": len(d)}
        for c in cols:
            m, s, _ = ms(d[c]); row[c] = m; row[c + "_se"] = s
        rows.append(row)
    return pd.DataFrame(rows)


def mean_curves(curves: dict) -> pd.DataFrame:
    out = []
    for key, lst in curves.items():
        a = np.stack(lst); n = len(a); m = a.mean(0); se = a.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full_like(m, np.nan)
        out.append(pd.DataFrame({"key": key, "n": n, "t": m[0], "F": m[1], "f_phi": m[2], "f_loc": m[3], "L_opt": m[4], "L_C": m[5], "C": m[6], "F_se": se[1], "f_phi_se": se[2], "f_loc_se": se[3]}))
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- measurement model
def _basis(name: str) -> np.ndarray:
    """Rows = the two eigenvectors (eigenvalue +1 first) of Z, X, Y or Q = (X + Y)/sqrt2, as bras."""
    ph = {"X": 1.0, "Y": 1j, "Q": np.exp(1j * np.pi / 4)}
    if name == "Z":
        return np.eye(2, dtype=complex)
    v = np.array([[1.0, ph[name]], [1.0, -ph[name]]], dtype=complex) / np.sqrt(2)
    return v.conj()


SIGN = np.array([1.0, -1.0, -1.0, 1.0])                         # product of the two outcomes, index 2 i_a + i_b (0 <-> +1)


def setting_probs(G: np.ndarray, name: str) -> np.ndarray:
    """p[s, z]: joint probability of the pair outcomes s in the setting (name on both spins) and the neighbour outcome z."""
    K = np.kron(_basis(name), _basis(name))
    return np.einsum("sa,zab,sb->sz", K, G, K.conj()).real


def confuse(p: np.ndarray, eps: float) -> np.ndarray:
    """Independent symmetric read-out error eps on every measured spin (two of the pair, the neighbours)."""
    if eps == 0:
        return p
    c2 = np.array([[1 - eps, eps], [eps, 1 - eps]]); cp = np.kron(c2, c2); cz = np.ones((1, 1))
    for _ in range(int(round(np.log2(p.shape[1])))):
        cz = np.kron(cz, c2)
    return cp @ p @ cz.T


def estimate(pz, px, py, pq, w) -> tuple[float, float]:
    """(f_phi, f_loc) estimators from four arrays p[.., s, z] (probabilities or frequencies) and the phases w[z]."""
    mzz = np.einsum("...sz,s->...", pz, SIGN); f = lambda p, ww: np.einsum("...sz,s,z->...", p, SIGN, ww); one = np.ones_like(w)
    out = []
    for ww in (one, w):
        mx, my, mq = f(px, ww), f(py, ww), f(pq, ww); c = (mx - my - 1j * (2 * mq - mx - my)) / 4
        out.append((1 + mzz) / 4 + np.abs(c))
    return out[0], out[1]


def model_rows(z: dict, key: str, r: int, rng) -> list[dict]:
    from tnent import localize
    rows = []
    for x in (T_D, np.pi / 2):
        m = idx_at(z["nb_full_times"], x); k = idx_at(z["times"], x); G = z["nb_full"][m]; w = localize.decoder_phases(float(z["times"][k]), z["nb_J"])
        P0 = [setting_probs(G, s) for s in "ZXYQ"]; f0 = estimate(*P0, w)
        if abs(f0[0] - z["nb_f_phi"][k]) > 1e-10 or abs(f0[1] - z["nb_f_loc"][k]) > 1e-10:
            raise ValueError("the four-setting estimator does not reproduce the stored values")
        for eps in EPS:
            Pe = [confuse(p, eps) for p in P0]; fe = estimate(*Pe, w)
            for n in SHOTS:
                smp = [rng.multinomial(n, np.clip(p.ravel(), 0, None) / np.clip(p.ravel(), 0, None).sum(), size=NMC).reshape(NMC, 4, -1) / n for p in Pe]
                a, b = estimate(*smp, w)
                rows.append({"key": key, "r": r, "t": float(z["times"][k]), "eps": eps, "shots": n, "f_phi_exact": float(f0[0]), "f_loc_exact": float(f0[1]), "f_phi_eps": float(fe[0]), "f_loc_eps": float(fe[1]),
                             "f_phi_mean": float(a.mean()), "f_phi_sd": float(a.std(ddof=1)), "f_loc_mean": float(b.mean()), "f_loc_sd": float(b.std(ddof=1)),
                             "f_loc_certified_2sd": float((b - 2 * b.std(ddof=1) > HALF).mean())})
    return rows


# ----------------------------------------------------------------------------- output
def md_table(df: pd.DataFrame, cols: list[str], fmt: dict | None = None) -> str:
    fmt = fmt or {}; f = lambda c, v: (fmt[c](v) if c in fmt else (f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(c, getattr(r, c)) for c in cols) + " |" for r in df.itertuples()])


def run_bell(P: pd.DataFrame, curves: dict | None, an: Path) -> pd.DataFrame:
    an.mkdir(parents=True, exist_ok=True)
    A = read_A(P); B, Bp, mono = read_B(P); C = read_C(P); lam_uni = float(P[P.key == f"uni{HZ_BU:g}"].Lam.iloc[0]); D = read_D(P, lam_uni); V = verdicts_bell(P, A, B, mono, C, D)
    P.to_csv(an / "perrun.csv", index=False); groups(P).to_csv(an / "groups.csv", index=False)
    for name, df in (("readA", A), ("readB", B), ("readB_pairs", Bp), ("readC", C), ("readD", D), ("verdicts", V)):
        df.to_csv(an / f"{name}.csv", index=False)
    if curves is not None:
        mean_curves(curves).to_csv(an / "curves.csv", index=False)
    L = ["# 이웃을 함께 읽는 측정: 분석 요약 (Bell 쌍이 있는 실행)", "", f"실행 {len(P)}건.", "", "## 읽기 A (t = 0.80)", "", md_table(A, ["label", "n", "D", "D_se", "fphi_D", "fphi_D_se", "n_D_above_half", "reading"]), "",
         "## 읽기 B (무작위 장; Λ)", "", md_table(B, ["label", "n", "Lam", "Lam_se", "Phibar", "gain", "Thalf", "reading"]), "", md_table(Bp, ["eta_low", "eta_high", "d", "se", "ok"]), "",
         f"\"장이 셀수록 오래 남는다\": {'성립' if mono else '성립하지 않음'}", "", "## 읽기 C (같은 세기)", "", md_table(C, ["eta", "W", "Lam_rand", "Lam_bond", "d", "se", "lo", "hi", "reading", "d_F1", "se_F1"]), "",
         "## 읽기 D (결합 무질서 + 균일한 장)", "", md_table(D, ["label", "n", "F1", "F1_se", "R", "R_se", "Lam", "Lam_minus_uniform", "floc_min", "reading"]), "", "## 사전 예상", "", md_table(V, ["id", "expectation", "observed", "verdict"]), ""]
    (an / "summary.md").write_text("\n".join(L)); print("\n".join(L))
    return V


def run_control(Pc: pd.DataFrame, curves: dict | None, an: Path) -> pd.DataFrame:
    an.mkdir(parents=True, exist_ok=True)
    G, V = verdicts_control(Pc); Pc.to_csv(an / "control_perrun.csv", index=False); groups(Pc).to_csv(an / "control_groups.csv", index=False)
    G.to_csv(an / "control_readA.csv", index=False); V.to_csv(an / "verdicts_control.csv", index=False)
    if curves is not None:
        mean_curves(curves).to_csv(an / "control_curves.csv", index=False)
    L = ["# 이웃을 함께 읽는 측정: 분석 요약 (대조군)", "", f"실행 {len(Pc)}건.", "", md_table(G, ["label", "n", "D_control", "D_control_se", "D_control_max", "floc_max_late", "t_last_above_half", "Lam_control", "LC_bar_control"]), "",
         md_table(V, ["id", "expectation", "observed", "verdict"]), ""]
    (an / "control_summary.md").write_text("\n".join(L)); print("\n".join(L))
    return V


# ----------------------------------------------------------------------------- parts
def part_selfcheck() -> None:
    """A short run made here (4x4, on-site eta = 4, landscape 150: outside the plan) read with the functions above and with the library."""
    import run_exact
    from tnent import Lattice, localize
    from tnent.measures import fully_entangled_fraction
    times = np.unique(np.concatenate([np.round(np.arange(0.0, 1.6 + 1e-9, 0.05), 10), [np.round(np.pi / 2, 10)]]))
    kw = dict(L=4, hx=0.5, bell="Phi+", eta_s=4.0, r=150, master_seed=20261106, times=times, gmn_every=5, regions=[], backend="numpy", m_max=48, tol=1e-11, nb_blocks=True)
    z, meta = run_exact.run_one(**kw); lat = Lattice(4)
    assert meta["nb_blocks"] and list(z["nb_sites"]) == localize.outer_neighbours(lat)[0] and np.allclose(z["nb_J"], 1.0)
    kD, k2 = idx_at(times, T_D), idx_at(times, np.pi / 2); m = idx_at(z["nb_full_times"], T_D); G = z["nb_full"][m]
    assert abs(fully_entangled_fraction(G.sum(0)) - z["fef_ab"][kD]) < 1e-10 and abs(localize.f_phi(G.sum(0)) - z["nb_f_phi"][kD]) < 1e-12
    w = localize.decoder_phases(T_D, z["nb_J"]); f0 = estimate(*[setting_probs(G, s) for s in "ZXYQ"], w)
    assert abs(f0[0] - z["nb_f_phi"][kD]) < 1e-12 and abs(f0[1] - z["nb_f_loc"][kD]) < 1e-12, "four settings"
    for s in "ZXYQ":
        p = setting_probs(G, s); assert p.min() > -1e-12 and abs(p.sum() - 1) < 1e-10
        q = confuse(p, 0.03); assert abs(q.sum() - 1) < 1e-10 and q.min() > -1e-12
    fe = estimate(*[confuse(setting_probs(G, s), 0.5) for s in "ZXYQ"], w); assert abs(fe[0] - 0.25) < 1e-12 and abs(fe[1] - 0.25) < 1e-12     # read-out error 1/2 erases everything
    z0, _ = run_exact.run_one(**dict(kw, hx=0.0)); zc, _ = run_exact.run_one(**dict(kw, hx=0.0, bell=None))
    assert np.abs(z0["nb_f_loc"] - 1).max() < TOL_CHECK and np.abs(zc["nb_f_loc"] - HALF).max() < TOL_CHECK
    assert abs(z0["nb_f_phi"][kD] - (1 + abs(np.cos(2 * T_D)) ** 6) / 2) < 1e-9                                 # the pair alone: closed form
    print(f"selfcheck passed: f_phi(0.80) {z['nb_f_phi'][kD]:.6f}, f_loc(0.80) {z['nb_f_loc'][kD]:.6f}, f_loc(pi/2) {z['nb_f_loc'][k2]:.6f}; four settings reproduce both to 1e-12; "
          f"h_x = 0: |f_loc - 1| <= {np.abs(z0['nb_f_loc'] - 1).max():.1e}, control |f_loc - 1/2| <= {np.abs(zc['nb_f_loc'] - HALF).max():.1e}")
    counts = {b: len(planned(b)) for b in ("Phi+", "none")}; assert counts == {"Phi+": 8 + len(DIS) * len(RS), "none": 8 + len(DIS) * len(RSC)}; print("planned files:", counts)


def _fake(spec: dict, rng, n_bell=None) -> pd.DataFrame:
    """Made-up per-run table: spec[key] = dict of column means; noise sd 0.02 on every column."""
    rows = []; base = {c: 0.4 for c in ("D", "fphi_D", "Lam", "Phibar", "F1", "R", "Thalf", "floc_min", "C_D", "dev_one", "dev_half", "floc_max_late", "t_last_above_half", "LC_bar")}
    for c in DIS + UNI + CHECK:
        rs = (RS if n_bell is None else list(range(n_bell))) if c in DIS else [0]
        for r in rs:
            v = {**base, **spec.get(c["kind"], {}), **spec.get(c["key"], {})}
            rows.append({"key": c["key"], "kind": c["kind"], "label": c["label"], "r": r, "bell": "Phi+", **{k: (x + (0.02 * rng.normal() if c in DIS and k not in ("dev_one", "dev_half") else 0.0)) for k, x in v.items()}})
    return pd.DataFrame(rows)


def part_dry() -> None:
    rng = np.random.default_rng(1); an = AN / "dry"
    # set 1: every expectation holds
    s1 = {"rand": {"D": 0.8, "fphi_D": 0.45}, "bond": {"D": 0.65, "fphi_D": 0.42, "Lam": 0.38, "F1": 0.40}, "bondhz": {"D": 0.95, "fphi_D": 0.49, "F1": 0.50, "R": 0.90},
          "rand1": {"Lam": 0.36, "F1": 0.46}, "rand2": {"Lam": 0.40, "F1": 0.50}, "rand4": {"Lam": 0.45, "F1": 0.62}, "rand8": {"Lam": 0.55, "F1": 0.75}, "rand16": {"Lam": 0.76, "F1": 0.87},
          "bond0.5": {"Lam": 0.37, "F1": 0.38}, "bond1": {"Lam": 0.38, "F1": 0.38}, "bond2": {"Lam": 0.40, "F1": 0.40}, "bond4": {"Lam": 0.42, "F1": 0.45},
          "bondhz0.5": {"Lam": 0.89}, "bondhz2": {"Lam": 0.77}, f"uni{HZ_BU:g}": {"Lam": 0.88}, "check": {"dev_one": 1e-13, "dev_half": 1e-13}}
    V1 = run_bell(_fake(s1, rng), None, an / "set1"); assert list(V1.verdict) == ["맞음"] * 7, V1
    A = pd.read_csv(an / "set1/readA.csv"); assert (A.reading == "이웃을 읽어야 인증된다").all() and (A.n_D_above_half == 100).all()
    C = pd.read_csv(an / "set1/readC.csv"); assert list(C.reading) == ["결합 무질서 쪽이 크다", "무작위 장 쪽이 크다", "무작위 장 쪽이 크다", "무작위 장 쪽이 크다"], C.reading   # a difference of 2 SE or more is named even when it is small
    assert label_C({"d": 0.001, "se": 0.010, "lo": -0.019, "hi": 0.021}) == "0.05 안에서 같다" and label_C({"d": 0.030, "se": 0.020, "lo": -0.010, "hi": 0.070}) == "미결"
    assert label_C({"d": -0.030, "se": 0.010, "lo": -0.050, "hi": -0.010}) == "결합 무질서 쪽이 크다" and label_C({"d": 0.0, "se": 0.030, "lo": -0.060, "hi": 0.060}) == "미결"
    assert label_A(0.60, 0.01, 0.45, 0.01) == "이웃을 읽어야 인증된다" and label_A(0.60, 0.01, 0.53, 0.01) == "쌍만으로도 인증된다" and label_A(0.51, 0.01, 0.45, 0.01) == "미결" and label_A(0.45, 0.01, 0.40, 0.01) == "인증되지 않는다"
    assert label_B(0.53, 0.01) == "시간 평균이 ½를 넘는다" and label_B(0.47, 0.01) == "넘지 못한다" and label_B(0.51, 0.01) == "미결"
    assert label_D(0.50, 0.01, 0.90, 0.01) == "되살아남은 없지만 이웃을 읽으면 남아 있다" and label_D(0.50, 0.01, 0.70, 0.01) == "이웃을 읽어도 남지 않는다" and label_D(0.80, 0.01, 0.90, 0.01) == "되살아남이 있다" and label_D(0.59, 0.01, 0.76, 0.01) == "미결"
    # set 2: every expectation fails
    s2 = {"rand": {"D": 0.45, "fphi_D": 0.40, "Lam": 0.55}, "bond": {"D": 0.60, "fphi_D": 0.56, "Lam": 0.45, "F1": 0.40}, "bondhz": {"D": 0.50, "fphi_D": 0.45, "F1": 0.70, "R": 0.70},
          "rand1": {"Lam": 0.60, "F1": 0.45}, "rand2": {"Lam": 0.55, "F1": 0.41}, "rand4": {"Lam": 0.50, "F1": 0.41}, "rand8": {"Lam": 0.30, "F1": 0.46}, "rand16": {"Lam": 0.45, "F1": 0.87},
          "bond0.5": {"Lam": 0.45}, "bond1": {"Lam": 0.45}, "bond2": {"Lam": 0.70, "F1": 0.40}, "bond4": {"Lam": 0.50, "F1": 0.45},
          "bondhz0.5": {"Lam": 0.70}, "bondhz2": {"Lam": 0.86}, f"uni{HZ_BU:g}": {"Lam": 0.88}, "check": {"dev_one": 1e-3, "dev_half": 1e-3}}
    V2 = run_bell(_fake(s2, rng), None, an / "set2"); assert list(V2.verdict) == ["어긋남"] * 7, V2
    A = pd.read_csv(an / "set2/readA.csv"); assert list(A.reading) == ["인증되지 않는다"] * 5 + ["쌍만으로도 인증된다"] * 4 + ["미결"] * 2, A.reading
    B = pd.read_csv(an / "set2/readB.csv"); assert list(B.reading) == ["시간 평균이 ½를 넘는다", "시간 평균이 ½를 넘는다", "미결", "넘지 못한다", "넘지 못한다"], B.reading
    C = pd.read_csv(an / "set2/readC.csv"); assert list(C.reading) == ["무작위 장 쪽이 크다", "무작위 장 쪽이 크다", "결합 무질서 쪽이 크다", "결합 무질서 쪽이 크다"], C.reading
    D = pd.read_csv(an / "set2/readD.csv"); assert list(D.reading) == ["이웃을 읽어도 남지 않는다", "이웃을 읽어도 남지 않는다"], D.reading
    # set 3: four landscapes only; a revival in reading D (all labels are tested directly above)
    s3 = dict(s1); s3["bondhz0.5"] = {"Lam": 0.89, "F1": 0.80, "R": 0.90}; s3["bondhz2"] = {"Lam": 0.77, "F1": 0.60, "R": 0.75}; s3["rand1"] = {"Lam": 0.40, "F1": 0.46}
    f3 = _fake(s3, rng, n_bell=4); V3 = run_bell(f3, None, an / "set3")
    D = pd.read_csv(an / "set3/readD.csv"); assert D.reading.iloc[0] == "되살아남이 있다", D.reading            # the second condition sits on both thresholds: its label depends on the noise (four landscapes)
    C = pd.read_csv(an / "set3/readC.csv"); assert C.reading.iloc[0] in ("미결", "무작위 장 쪽이 크다", "0.05 안에서 같다")
    # controls
    fc = _fake({"rand": {"D": 0.44}, "bond": {"D": 0.40}, "bondhz": {"D": 0.46}, "check": {"dev_half": 1e-13}}, rng, n_bell=10); fc["bell"] = "none"
    Vc = run_control(fc, None, an / "set1"); assert list(Vc.verdict) == ["맞음", "맞음"]
    fc2 = _fake({"rand": {"D": 0.44}, "bond": {"D": 0.40}, "bondhz": {"D": 0.46}, "rand16": {"D": 0.53}, "check": {"dev_half": 1e-3}}, rng, n_bell=10)
    Vc2 = run_control(fc2, None, an / "set2"); assert list(Vc2.verdict) == ["어긋남", "어긋남"]
    # unpaired difference against a hand value
    u = unpaired([1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 1.0, 1.0]); assert abs(u["d"] - 2.0) < 1e-12 and abs(u["se"] - np.hypot(np.std([1, 2, 3, 4], ddof=1) / 2, np.std([0, 0, 1, 1], ddof=1) / 2)) < 1e-12 and u["lo"] < 2 < u["hi"]
    print("dry run passed: labels and verdict lines agree with the hand values")


def part_test() -> None:
    P, curves = collect("Phi+"); run_bell(P, curves, AN)


def part_control() -> None:
    Pc, curves = collect("none"); run_control(Pc, curves, AN)


def part_model() -> None:
    rng = np.random.default_rng(SEED); rows = []
    for c in UNI + DIS:
        rows += model_rows(load(path(c, RS[0] if c in DIS else 0, "Phi+")), c["key"], RS[0] if c in DIS else 0, rng)
    M = pd.DataFrame(rows); AN.mkdir(parents=True, exist_ok=True); M.to_csv(AN / "model.csv", index=False)
    print(M[(M.eps == 0) & (M.shots == 1000)][["key", "t", "f_phi_exact", "f_loc_exact", "f_phi_sd", "f_loc_sd", "f_loc_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "dry", "test", "control", "model"]); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "dry": part_dry, "test": part_test, "control": part_control, "model": part_model}[a.part]()

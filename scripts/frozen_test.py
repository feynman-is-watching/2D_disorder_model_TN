"""Loss decomposition of the pair read-out: frozen neighbours (model 1) and the eight-spin cluster (model 2) against exact values
and against stored PEPS values (report/D_frozen_plan.md).  FROZEN before the realisations r 10..99 are opened: do not edit.

    python scripts/frozen_test.py --part selfcheck      # reproduces the design table from the realisations r 0..9
    python scripts/frozen_test.py --part test           # base reading (4x4, r 10..99), option A (exact 5x5), option B (PEPS 6x6 and larger)
    python scripts/frozen_test.py --part test --mock    # code-path test only: r 0..9 for the base part, scrambled model files for A and B

Definitions (plan, sections 2 and 5; freeze record, section 12):
  f        f_phi of the pair state, per realisation (fixed landscape)
  T46      Jt = 1.0, 1.2, ..., 10.0
  d_r      mean over the times of |f(model) - f(reference)|;  b_r the signed mean;  n_r = mean of f(model 1) - f(model 2)
  (a),(b)  cell mean of d_r with its 99 % t interval against 0.05 (and 0.02 for model 2)
  (c)      cell mean of b_r(model 1): interval above 0
  (d)      rank correlation of n_r with the resonance weight of the six neighbours (S_nb) and of the pair sites (S_pair)
  B        max over the output times of the comparison range of |mean_r (f(model 2) - f(PEPS))|
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from tnent import cluster, pulse
from tnent.disorder import landscape
from tnent.lattice import Lattice

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_frozen import MASTER_SEED, time_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MROOT = DATA / "exact_frozen"
ETAS = (1, 2, 4, 8, 16)
SEQ = ("N", "R", "E")
MAIN = [(8, "R"), (8, "E"), (16, "R"), (16, "E")]
THR, THR_TIGHT, BAND = 0.05, 0.02, 0.003
THR_B, BAND_B = (0.02, 0.05), 0.002
HX = 0.5
RS_TEST, RS_DESIGN, RS_SMALL = range(10, 100), range(10), range(10)
NBOOT, BOOT_SEED = 5000, 20261210
T56 = time_grid()
ON_GRID = np.abs(T56 / 0.2 - np.round(T56 / 0.2)) < 1e-6
I46 = np.flatnonzero(ON_GRID & (T56 > 1.0 - 1e-9))
IPI2 = int(np.argmin(np.abs(T56 - np.pi / 2)))
assert len(I46) == 46 and abs(T56[IPI2] - np.pi / 2) < 1e-12
B_SIZES = (6, 8, 10, 16)
MOCK_ETA = {1: 16, 2: 8, 4: 1, 8: 2, 16: 4}


# ---------------------------------------------------------------------------------------------- loading
def fphi(rho):
    rho = np.asarray(rho)
    return (rho[..., 0, 0].real + rho[..., 3, 3].real) / 2 + np.abs(rho[..., 0, 3])


def _file(d: Path, eta, r) -> Path:
    for name in (f"eta{eta:g}_r{r:04d}.npz", f"eta{float(eta)}_r{r:04d}.npz"):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"{d}: eta {eta}, r {r}")


def match(t_have, t_want) -> np.ndarray:
    """Indices into t_have of the times t_want (all must be present)."""
    t_have = np.asarray(t_have, float)
    idx = np.array([int(np.argmin(np.abs(t_have - t))) for t in np.atleast_1d(t_want)])
    assert np.abs(t_have[idx] - np.atleast_1d(t_want)).max() < 1e-9, "a time is missing"
    return idx


def subset(t_sub) -> np.ndarray:
    """Indices into T56 of the times t_sub (all must be on the model grid)."""
    return match(T56, t_sub)


def load_model(L: int, eta, r: int, mock: bool = False) -> dict:
    if mock and L != 4:
        z = np.load(_file(MROOT / "L4", MOCK_ETA[eta], (r + 3) % 10))      # scrambled: exercises the code, the numbers mean nothing
    else:
        z = np.load(_file(MROOT / f"L{L}", eta, r))
    assert np.abs(z["times"] - T56).max() < 1e-12
    out = {"h": np.asarray(z["h_field"], float), "sites": z["sites"], "outside": z["outside"]}
    for m in ("M1", "M2"):
        out[m] = {k: fphi(z[f"{m}_{k}"]) for k in SEQ}
        out[m + "_rho"] = {k: np.asarray(z[f"{m}_{k}"]) for k in SEQ}
    return out


def exact4_dir(eta, r: int) -> Path:
    if r >= 10:
        return DATA / "exact_noiseavg" / "L4_hx0.5_J1_Phi+"
    return DATA / ("exact_pulse" if eta in (4, 8) else "exact_etapulse") / "L4_hx0.5_J1_Phi+"


def load_exact4(eta, r: int) -> dict:
    z = np.load(_file(exact4_dir(eta, r), eta, r), allow_pickle=True)
    assert np.abs(np.asarray(z["times_echo"], float) - T56).max() < 1e-9
    iN = match(z["times"], T56)
    rR = z["rho_R"]
    if rR.ndim == 4:
        assert np.allclose(z["variants"][0], 0.0)
        rR = rR[:, 0]
    out = {"f": {"N": fphi(z["rho_N"][iN]), "R": fphi(rR[iN]), "E": fphi(z["rho_E"])}, "h": np.asarray(z["h_field"], float)}
    out["f_stored"] = np.asarray(z["f_phi"], float)[iN] if "f_phi" in z.files else None
    return out


def load_exact5(eta, r: int) -> dict:
    z = np.load(_file(DATA / "exact_etapulse" / "L5_hx0.5_J1_Phi+", eta, r), allow_pickle=True)
    return {"t": {"N": np.asarray(z["times_NR"], float), "R": np.asarray(z["times_NR"], float), "E": np.asarray(z["times_E"], float)},
            "f": {k: fphi(z[f"rho_{k}"]) for k in SEQ}, "h": np.asarray(z["h_field"], float)}


def peps_dir(L: int, eta, long: bool) -> Path:
    root = "peps_longwin" if long else ("peps_sizepulse" if eta == 8 else "peps_etapulse")
    return DATA / root / f"L{L}_hx0.5_J1_Phi+_D8"


def load_peps(L: int, eta, r: int, long: bool = False) -> dict:
    z = np.load(_file(peps_dir(L, eta, long), eta, r), allow_pickle=True)
    rho = {k: np.asarray(z[f"rho_loop_{k}"]) for k in SEQ}
    return {"t": np.asarray(z["times"], float), "f": {k: fphi(rho[k]) for k in SEQ}, "defined": {k: np.isfinite(rho[k]).all(axis=(1, 2)) for k in SEQ},
            "h": np.asarray(z["h_field"], float)}


def cluster_field(L: int, h) -> np.ndarray:
    """Field on the eight cluster sites, ordered by their position relative to the first spin of the pair."""
    lat = Lattice(L)
    ra, ca = lat.coords(lat.pair()[0])
    rel = sorted((lat.coords(s)[0] - ra, lat.coords(s)[1] - ca) for s in cluster.pair_cluster(lat))
    return np.array([h[lat.index(ra + dr, ca + dc)] for dr, dc in rel])


def scores(L: int, h) -> tuple[float, float]:
    lat = Lattice(L)
    C = cluster.pair_cluster(lat)
    w = [cluster.resonance_weight(lat, HX, h, s) for s in C]
    return float(w[0] + w[1]), float(sum(w[2:]))


# ---------------------------------------------------------------------------------------------- statistics
def tci(x, level: float = 0.99):
    x = np.asarray(x, float)
    n = len(x)
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))
    q = float(stats.t.ppf(0.5 + level / 2, n - 1))
    return m, se, m - q * se, m + q * se


def label_fit(lo: float, hi: float, thr: float = THR) -> str:
    lab = "맞는다" if hi < thr else ("맞지 않는다" if lo > thr else "가려지지 않는다")
    return lab + (" (경계)" if min(abs(lo - thr), abs(hi - thr)) < BAND else "")


def label_tight(hi: float) -> str:
    return ("0.02 안에서 맞는다" if hi < THR_TIGHT else "0.02 안이 아니다") + (" (경계)" if abs(hi - THR_TIGHT) < BAND else "")


def label_high(lo: float, hi: float) -> str:
    return "높게 잡는다" if lo > 0 else ("낮게 잡는다" if hi < 0 else "가려지지 않는다")


def label_B(M: float) -> str:
    lab = "0.02 안에서 같다" if M <= THR_B[0] else ("0.05 안" if M <= THR_B[1] else "다르다")
    return lab + (" (경계)" if min(abs(M - THR_B[0]), abs(M - THR_B[1])) < BAND_B else "")


def sp(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(stats.spearmanr(x, y)[0])


def mechanism(nb, s_nb, s_pair, seed) -> dict:
    nb, s_nb, s_pair = (np.asarray(v, float) for v in (nb, s_nb, s_pair))
    n = len(nb)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (NBOOT, n))
    bs = np.array([(sp(nb[i], s_nb[i]), sp(nb[i], s_pair[i])) for i in idx])
    ok = np.isfinite(bs).all(axis=1)
    bs = bs[ok]
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    r_nb, r_pair = sp(nb, s_nb), sp(nb, s_pair)
    (lo_nb, hi_nb), (lo_p, hi_p), (lo_d, hi_d) = q(bs[:, 0]), q(bs[:, 1]), q(bs[:, 0] - bs[:, 1])
    if r_nb >= 0.5 and lo_nb > 0.3 and lo_d > 0:
        lab = "이웃의 공명을 따른다"
    elif hi_nb < 0.3:
        lab = "따르지 않는다"
    else:
        lab = "가려지지 않는다"
    if abs(r_nb - 0.5) < 0.05 or abs(lo_nb - 0.3) < 0.05 or abs(lo_d) < 0.05:
        lab += " (경계)"
    return dict(n=n, rho_nb=r_nb, rho_nb_lo=lo_nb, rho_nb_hi=hi_nb, rho_pair=r_pair, rho_pair_lo=lo_p, rho_pair_hi=hi_p,
                diff=r_nb - r_pair, diff_lo=lo_d, diff_hi=hi_d, n_boot_dropped=int((~ok).sum()), label=lab)


# ---------------------------------------------------------------------------------------------- per-run quantities
def run_row(fx, m1, m2, idx) -> dict:
    """fx, m1, m2: f over the same times; idx: the times that enter the means."""
    a, b, c = fx[idx], m1[idx], m2[idx]
    return dict(n_times=len(idx), f_ref=float(a.mean()), f_M1=float(b.mean()), f_M2=float(c.mean()),
                d1=float(np.abs(b - a).mean()), b1=float((b - a).mean()), d2=float(np.abs(c - a).mean()), b2=float((c - a).mean()), nb=float((b - c).mean()))


def base_table(rs, mock: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, curves, chk = [], [], dict(h=0.0, h_land=0.0, f_stored=0.0, trace=0.0, herm=0.0, eig=0.0, n=0)
    lat = Lattice(4)
    for eta in ETAS:
        acc = {k: [] for k in SEQ}
        for r in rs:
            X, M = load_exact4(eta, r), load_model(4, eta, r)
            chk["n"] += 1
            chk["h"] = max(chk["h"], float(np.abs(X["h"] - M["h"]).max()))
            chk["h_land"] = max(chk["h_land"], float(np.abs(M["h"] - eta * landscape(lat, MASTER_SEED, r)).max()))
            if X["f_stored"] is not None:
                chk["f_stored"] = max(chk["f_stored"], float(np.abs(X["f_stored"] - X["f"]["N"]).max()))
            for m in ("M1_rho", "M2_rho"):
                for k in SEQ:
                    rho = M[m][k]
                    chk["trace"] = max(chk["trace"], float(np.abs(np.trace(rho, axis1=1, axis2=2) - 1).max()))
                    chk["herm"] = max(chk["herm"], float(np.abs(rho - np.conj(np.swapaxes(rho, 1, 2))).max()))
                    chk["eig"] = max(chk["eig"], float(-np.linalg.eigvalsh(rho).min()))
            s_pair, s_nb = scores(4, M["h"])
            for k in SEQ:
                row = dict(eta=eta, r=r, seq=k, **run_row(X["f"][k], M["M1"][k], M["M2"][k], I46))
                row.update(e1_pi2=float(M["M1"][k][IPI2] - X["f"][k][IPI2]), e2_pi2=float(M["M2"][k][IPI2] - X["f"][k][IPI2]), f_ref_pi2=float(X["f"][k][IPI2]), S_pair=s_pair, S_nb=s_nb)
                rows.append(row)
                acc[k].append((X["f"][k], M["M1"][k], M["M2"][k]))
        for k in SEQ:
            a = np.array(acc[k])                                    # (n_r, 3, 56)
            for j, t in enumerate(T56):
                curves.append(dict(set="base", L=4, eta=eta, seq=k, t=float(t), n=a.shape[0], f_ref=float(a[:, 0, j].mean()), f_M1=float(a[:, 1, j].mean()), f_M2=float(a[:, 2, j].mean())))
    return pd.DataFrame(rows), pd.DataFrame(curves), chk


def cells(P: pd.DataFrame) -> pd.DataFrame:
    out = []
    for eta in ETAS:
        for k in SEQ:
            g = P[(P.eta == eta) & (P.seq == k)]
            m1, se1, lo1, hi1 = tci(g.d1)
            m2, se2, lo2, hi2 = tci(g.d2)
            mb, seb, lob, hib = tci(g.b1)
            out.append(dict(eta=eta, seq=k, main=(eta, k) in MAIN, n=len(g), f_ref=g.f_ref.mean(), f_M1=g.f_M1.mean(), f_M2=g.f_M2.mean(),
                            D1=m1, D1_se=se1, D1_lo=lo1, D1_hi=hi1, label_M1=label_fit(lo1, hi1), n_d1_le_thr=int((g.d1 <= THR).sum()),
                            b1=mb, b1_se=seb, b1_lo=lob, b1_hi=hib, label_dir=label_high(lob, hib),
                            D2=m2, D2_se=se2, D2_lo=lo2, D2_hi=hi2, label_M2=label_fit(lo2, hi2), label_M2_tight=label_tight(hi2),
                            n_d2_gt_thr=int((g.d2 > THR).sum()), d2_max=g.d2.max(), b2=g.b2.mean(),
                            e1_pi2=g.e1_pi2.mean() if "e1_pi2" in g else np.nan, e2_pi2=g.e2_pi2.mean() if "e2_pi2" in g else np.nan))
    return pd.DataFrame(out)


def split(P: pd.DataFrame) -> pd.DataFrame:
    out = []
    for eta in ETAS:
        for k in SEQ:
            g = P[(P.eta == eta) & (P.seq == k)]
            own, nbp, bey = 1 - g.f_M1, g.f_M1 - g.f_M2, g.f_M2 - g.f_ref
            out.append(dict(eta=eta, seq=k, n=len(g), loss=float((1 - g.f_ref).mean()), own=float(own.mean()), own_se=tci(own)[1], neighbours=float(nbp.mean()), neighbours_se=tci(nbp)[1],
                            beyond=float(bey.mean()), beyond_se=tci(bey)[1]))
    return pd.DataFrame(out)


def mech_table(P: pd.DataFrame) -> pd.DataFrame:
    out = []
    for i, eta in enumerate(ETAS):
        for j, k in enumerate(SEQ):
            g = P[(P.eta == eta) & (P.seq == k)]
            out.append(dict(eta=eta, seq=k, main=(eta, k) in MAIN, **mechanism(g.nb, g.S_nb, g.S_pair, [BOOT_SEED, i, j])))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------- option A: exact 5x5
def option_A(mock: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, curves, chk = [], [], dict(h=0.0, n=0)
    for eta in ETAS:
        acc = {k: [] for k in SEQ}
        for r in RS_SMALL:
            X, M = load_exact5(eta, r), load_model(5, eta, r, mock)
            chk["n"] += 1
            if not mock:
                chk["h"] = max(chk["h"], float(np.abs(X["h"] - M["h"]).max()))
            for k in SEQ:
                t = X["t"][k]
                im = subset(t)                                             # the exact times on the model grid
                fx = np.full(len(T56), np.nan)
                fx[im] = X["f"][k]
                idx = np.array([i for i in im if ON_GRID[i] and T56[i] > 1.0 - 1e-9])
                row = dict(eta=eta, r=r, seq=k, t_last=float(T56[idx].max()), **run_row(fx, M["M1"][k], M["M2"][k], idx))
                if IPI2 in im:
                    row.update(e1_pi2=float(M["M1"][k][IPI2] - fx[IPI2]), e2_pi2=float(M["M2"][k][IPI2] - fx[IPI2]))
                rows.append(row)
                acc[k].append((fx, M["M1"][k], M["M2"][k]))
        for k in SEQ:
            a = np.array(acc[k])
            for j, t in enumerate(T56):
                if np.isfinite(a[:, 0, j]).all():
                    curves.append(dict(set="A", L=5, eta=eta, seq=k, t=float(t), n=a.shape[0], f_ref=float(a[:, 0, j].mean()), f_M1=float(a[:, 1, j].mean()), f_M2=float(a[:, 2, j].mean())))
    return pd.DataFrame(rows), pd.DataFrame(curves), chk


# ---------------------------------------------------------------------------------------------- option B: PEPS on 6x6 and larger
def tcmp_table() -> dict:
    t = pd.read_csv(DATA / "peps_etapulse" / "analysis" / "tcmp.csv")
    return {(int(round(e)), p): float(v) for e, p, v in zip(t.eta, t.protocol, t.t_cmp)}


def option_B(mock: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    TC = tcmp_table()
    rows, perrun, curves, chk = [], [], [], dict(h=0.0, n=0, undefined=0)
    jobs = [(eta, L, False) for eta in ETAS for L in (B_SIZES + ((20,) if eta == 8 else ()))] + [(16, L, True) for L in B_SIZES]
    for eta, L, long in jobs:
        acc = {k: [] for k in SEQ}
        tt = None
        for r in RS_SMALL:
            X, M = load_peps(L, eta, r, long), load_model(6, eta, r, mock)
            chk["n"] += 1
            if not mock:
                chk["h"] = max(chk["h"], float(np.abs(cluster_field(L, X["h"]) - cluster_field(6, M["h"])).max()))
            im = subset(X["t"])
            tt = T56[im]
            for k in SEQ:
                acc[k].append((X["f"][k], M["M1"][k][im], M["M2"][k][im], X["defined"][k]))
        for k in SEQ:
            a = np.array([x[:3] for x in acc[k]])                           # (n_r, 3, n_t)
            dfn = np.array([x[3] for x in acc[k]])
            tend = 10.0 if long else TC[(eta, k)]
            sel = np.flatnonzero(tt <= tend + 1e-9)
            chk["undefined"] += int((~dfn[:, sel]).sum())
            assert dfn[:, sel].all(), f"undefined PEPS read-out inside the range: eta {eta}, L {L}, {k}"
            d2, d1 = a[:, 2, sel] - a[:, 0, sel], a[:, 1, sel] - a[:, 0, sel]
            m2, m1 = np.abs(d2.mean(axis=0)), np.abs(d1.mean(axis=0))
            j2 = int(np.argmax(m2))
            dr2 = np.abs(d2).mean(axis=1)
            rows.append(dict(eta=eta, L=L, window="long" if long else "cmp", seq=k, t_end=tend, n_times=len(sel), n=a.shape[0],
                             M_M2=float(m2.max()), t_at_M=float(tt[sel][j2]), signed_at_M=float(d2.mean(axis=0)[j2]), se_at_M=float(d2[:, j2].std(ddof=1) / np.sqrt(a.shape[0])),
                             label=label_B(float(m2.max())), D2=float(dr2.mean()), D2_se=float(dr2.std(ddof=1) / np.sqrt(len(dr2))), d2_max=float(dr2.max()), single_max=float(np.abs(d2).max()),
                             M_M1=float(m1.max()), label_M1=label_B(float(m1.max())), D1=float(np.abs(d1).mean(axis=1).mean())))
            for i, r in enumerate(RS_SMALL):
                perrun.append(dict(eta=eta, L=L, window="long" if long else "cmp", seq=k, r=r, d2=float(dr2[i]), d1=float(np.abs(d1[i]).mean()), b2=float(d2[i].mean())))
            if L == 16:
                for j, t in enumerate(tt):
                    curves.append(dict(set="Blong" if long else "B", L=L, eta=eta, seq=k, t=float(t), n=a.shape[0], f_ref=float(a[:, 0, j].mean()), f_M1=float(a[:, 1, j].mean()), f_M2=float(a[:, 2, j].mean())))
    return pd.DataFrame(rows), pd.DataFrame(perrun), pd.DataFrame(curves), chk


# ---------------------------------------------------------------------------------------------- parts
def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def selfcheck() -> float:
    """The analysis functions applied to r 0..9 must reproduce the design table (scratch/frozen/design.py)."""
    P, _, chk = base_table(RS_DESIGN)
    D = pd.read_csv(MROOT / "design" / "perrun_r0-9.csv")
    m = P.merge(D, on=["eta", "r", "seq"], suffixes=("", "_des"))
    assert len(m) == 150
    pairs = [("f_ref", "f_exact"), ("f_M1", "f_frozen"), ("f_M2", "f_cluster"), ("d1", "d_frozen"), ("b1", "b_frozen"), ("d2", "d_cluster"), ("b2", "b_cluster"),
             ("e1_pi2", "e_frozen_pi2"), ("e2_pi2", "e_cluster_pi2"), ("S_pair", "S_pair_des"), ("S_nb", "S_nb_des")]
    dev = max(float(np.abs(m[a] - m[b]).max()) for a, b in pairs)
    print(f"selfcheck: design table reproduced, max difference {dev:.1e}; field {chk['h']:.1e}, trace {chk['trace']:.1e}, min eigenvalue {-chk['eig']:.1e}")
    assert dev < 1e-9
    return dev


def stage_c_scores(P: pd.DataFrame) -> float:
    """S_pair + S_nb must equal the stage-C resonance score of the same landscape."""
    C = pd.read_csv(DATA / "exact" / "perreal" / "L4_Phi+.csv")
    C = C[C.eta.isin([float(e) for e in ETAS])].copy()
    C["eta"] = C.eta.round().astype(int)
    q = P[P.seq == "N"][["eta", "r", "S_pair", "S_nb"]].merge(C[["eta", "r", "soft_pair_plus_ext_sum"]], on=["eta", "r"])
    assert len(q) == len(P[P.seq == "N"])
    return float(np.abs(q.S_pair + q.S_nb - q.soft_pair_plus_ext_sum).max())


def frozen_library_check(rs) -> float:
    """Model 1 of the files against tnent.pulse.frozen_neighbours (a few runs and times)."""
    lat = Lattice(4)
    dev = 0.0
    for eta, r in ((1, rs[0]), (8, rs[1]), (16, rs[-1])):
        M = load_model(4, eta, r)
        for j in (4, IPI2, 30, 55):
            ref = pulse.frozen_neighbours(lat, 1.0, HX, M["h"], float(T56[j]))
            dev = max(dev, max(float(np.abs(ref[k] - M["M1_rho"][k][j]).max()) for k in SEQ))
    return dev


def test(mock: bool) -> None:
    out = (ROOT / "scratch" / "frozen" / "mock_analysis") if mock else (MROOT / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    if not mock:
        fr = MROOT / "logs" / "freeze.txt"
        assert fr.exists(), "freeze the plan and this script first"
        assert md5(Path(__file__)) in fr.read_text(), "this script differs from the frozen copy"
    rs = list(RS_DESIGN if mock else RS_TEST)
    checks = []
    add = lambda name, value, limit: checks.append(dict(check=name, value=value, limit=limit, passed=bool(value <= limit)))

    # ---- base
    P, curves, chk = base_table(rs)
    add("base: runs read (exact and model)", abs(chk["n"] - 5 * len(rs)), 0)
    add("base: field of the exact file vs model file", chk["h"], 1e-12)
    add("base: field of the model file vs landscape generator", chk["h_land"], 1e-12)
    add("base: stored f_phi vs recomputed (N)", chk["f_stored"], 1e-12)
    add("models: |trace - 1|", chk["trace"], 1e-10)
    add("models: hermiticity", chk["herm"], 1e-10)
    add("models: most negative eigenvalue", chk["eig"], 1e-10)
    add("model 1 of the files vs pulse.frozen_neighbours", frozen_library_check(rs), 1e-10)
    add("S_pair + S_nb vs stage-C score", stage_c_scores(P), 1e-9)
    add("design table reproduced (r 0..9)", selfcheck(), 1e-9)
    Cb, Sb, Mb = cells(P), split(P), mech_table(P)
    P.to_csv(out / "perrun.csv", index=False)
    Cb.to_csv(out / "cells.csv", index=False)
    Sb.to_csv(out / "split.csv", index=False)
    Mb.to_csv(out / "mech.csv", index=False)

    # ---- option A
    PA, curvesA, chkA = option_A(mock)
    add("A: runs read", abs(chkA["n"] - 50), 0)
    add("A: field of the exact 5x5 file vs model file", chkA["h"], 1e-12)
    CA, SA = cells(PA), split(PA)
    PA.to_csv(out / "A_perrun.csv", index=False)
    CA.to_csv(out / "A_cells.csv", index=False)
    SA.to_csv(out / "A_split.csv", index=False)

    # ---- option B
    RB, PB, curvesB, chkB = option_B(mock)
    add("B: runs read", abs(chkB["n"] - 10 * (5 * 4 + 1 + 4)), 0)
    add("B: field on the cluster sites, PEPS file vs model file", chkB["h"], 1e-12)
    add("B: undefined PEPS read-outs inside the range", chkB["undefined"], 0)
    RB.to_csv(out / "B_cells.csv", index=False)
    PB.to_csv(out / "B_perrun.csv", index=False)
    pd.concat([curves, curvesA, curvesB]).to_csv(out / "curves.csv", index=False)
    K = pd.DataFrame(checks)
    K.to_csv(out / "checks.csv", index=False)

    # ---- sentences and expectations
    cb = Cb.set_index(["eta", "seq"])
    mb = Mb.set_index(["eta", "seq"])
    ca = CA.set_index(["eta", "seq"])
    rb16 = RB[(RB.L == 16) & (RB.window == "cmp")].set_index(["eta", "seq"])
    base = lambda s: s.replace(" (경계)", "")
    n_main_fail = sum(base(cb.loc[c, "label_M1"]) == "맞지 않는다" for c in MAIN)
    n_M2_ok = int(sum(base(x) == "맞는다" for x in cb.label_M2))
    n_high = int(sum(x == "높게 잡는다" for x in cb.label_dir))
    n_tight = sum(base(cb.loc[c, "label_M2_tight"]) == "0.02 안에서 맞는다" for c in [(8, "N"), (8, "R"), (16, "N"), (16, "R")])
    n_mech = sum(base(mb.loc[c, "label"]) == "이웃의 공명을 따른다" for c in MAIN)
    n_A = sum(base(ca.loc[c, "label_M2"]) == "맞는다" for c in MAIN)
    n_B = int(sum(base(x) in ("0.02 안에서 같다", "0.05 안") for x in rb16.label))
    S = [dict(sentence="센 무작위 장(η = 8, 16)에서도 이웃을 얼린 모형은 펄스 뒤의 값을 맞히지 못했다.", condition="주 칸 넷이 모두 '맞지 않는다'", count=f"{n_main_fail}/4", applies=n_main_fail == 4),
         dict(sentence="쌍과 이웃 여섯의 여덟 스핀 모형은 다섯 세기와 세 순서 모두에서 쌍의 값을 평균 절대차 0.05 안에서 냈다(4×4, Jt ≤ 10).", condition="15칸이 모두 '맞는다'", count=f"{n_M2_ok}/15", applies=n_M2_ok == 15),
         dict(sentence="센 무작위 장에서 이웃이 뒤집혀 잃는 몫은 이웃 여섯이 공명에 가까운 지형에 몰려 있었다.", condition="주 칸 넷 가운데 셋 이상이 '이웃의 공명을 따른다'", count=f"{n_mech}/4", applies=n_mech >= 3),
         dict(sentence="6×6 이상에서 여덟 스핀 모형의 값은 16×16 PEPS 값과 비교 범위 안에서 평균으로 0.05 이하로 달랐다.", condition="16×16의 15칸이 모두 '0.05 안' 또는 '0.02 안에서 같다'", count=f"{n_B}/15", applies=n_B == 15)]
    pd.DataFrame(S).to_csv(out / "sentences.csv", index=False)
    E = [dict(id="FZ1", text="모형 1은 주 칸 넷에서 '맞지 않는다'", observed=f"{n_main_fail}/4", met=n_main_fail == 4),
         dict(id="FZ2", text="모형 1은 15칸 모두에서 '높게 잡는다'", observed=f"{n_high}/15", met=n_high == 15),
         dict(id="FZ3", text="모형 2는 15칸 모두에서 '맞는다'(0.05)", observed=f"{n_M2_ok}/15", met=n_M2_ok == 15),
         dict(id="FZ4", text="모형 2는 η = 8, 16의 그대로·역진화 네 칸에서 '0.02 안에서 맞는다'", observed=f"{n_tight}/4", met=n_tight == 4),
         dict(id="FZ5", text="(라)는 주 칸 넷 가운데 셋 이상에서 '이웃의 공명을 따른다'", observed=f"{n_mech}/4", met=n_mech >= 3),
         dict(id="FZ6", text="(A) 5×5에서 모형 2는 주 칸 넷에서 '맞는다'", observed=f"{n_A}/4", met=n_A == 4),
         dict(id="FZ7", text="(B) 16×16 PEPS와 모형 2는 비교 범위의 15칸 모두에서 0.05 안", observed=f"{n_B}/15", met=n_B == 15)]
    pd.DataFrame(E).to_csv(out / "expectations.csv", index=False)

    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write(f"# frozen_test summary ({'MOCK - not a result' if mock else 'test'})\n\n")
        fh.write(f"checks passed: {int(K.passed.sum())}/{len(K)}\n\n")
        fh.write("## base (4x4)\n\n" + Cb.round(4).to_csv(index=False) + "\n## mechanism\n\n" + Mb.round(3).to_csv(index=False) + "\n## split\n\n" + Sb.round(4).to_csv(index=False))
        fh.write("\n## A (exact 5x5)\n\n" + CA.round(4).to_csv(index=False) + "\n## B (PEPS)\n\n" + RB.round(4).to_csv(index=False))
        fh.write("\n## sentences\n\n" + pd.DataFrame(S).to_csv(index=False) + "\n## expectations\n\n" + pd.DataFrame(E).to_csv(index=False))
    print(f"checks passed: {int(K.passed.sum())}/{len(K)}")
    print(K[~K.passed].to_string() if (~K.passed).any() else "all checks passed")
    print(f"written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("selfcheck", "test"), required=True)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    if a.part == "selfcheck":
        selfcheck()
    else:
        test(a.mock)

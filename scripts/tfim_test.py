#!/usr/bin/env python
"""Readings for the transverse-field Ising benchmark (report/D_tfim_plan.md).  Frozen before the runs.

Quantity: m(t) = <X> on the central site a (first site of the pair region) after the quench of the x-polarised
product state.  PEPS: from the loop-corrected reduced density matrix of the pair region (and from the BP one);
exact: state vector on 4x4 and 5x5.

    python scripts/tfim_test.py --part selfcheck      # definitions on synthetic arrays
    python scripts/tfim_test.py --part test           # the readings -> data/peps_tfim/analysis/
env (rehearsal only): TF_XROOT, TF_PROOT, TF_OUT, TF_HW, TF_HC
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from tnent.lattice import Lattice

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
XROOT = os.environ.get("TF_XROOT", os.path.join(ROOT, "data", "exact_tfim"))
PROOT = os.environ.get("TF_PROOT", os.path.join(ROOT, "data", "peps_tfim"))
OUT = os.environ.get("TF_OUT", os.path.join(PROOT, "analysis"))
HW = float(os.environ.get("TF_HW", "0.304438"))
HC = float(os.environ.get("TF_HC", "3.04438"))
EPS = 0.005        # tolerance on m(t) against the exact value and between settings
EPS_SIZE = 0.002   # tolerance between lattice sizes
EPS_REF = 0.01     # tolerance against a published value
BASE_DT = {HW: 0.025, HC: 0.01}
XI = np.kron(np.array([[0, 1], [1, 0]], dtype=complex), np.eye(2))
ZZ = np.kron(np.diag([1.0, -1.0]), np.diag([1.0, -1.0])).astype(complex)


def mx_from_pair(rho):
    """<X_a> from a (T, 4, 4) array of pair density matrices (site order a, b); NaN where rho is not finite."""
    rho = np.asarray(rho)
    out = np.einsum("tij,ji->t", rho, XI).real
    out[~np.isfinite(rho).all(axis=(1, 2))] = np.nan
    return out


def zz_from_pair(rho):
    rho = np.asarray(rho)
    out = np.einsum("tij,ji->t", rho, ZZ).real
    out[~np.isfinite(rho).all(axis=(1, 2))] = np.nan
    return out


def last_within(t, d, eps):
    """Last output time before |d| first exceeds eps (NaN counts as exceeding); t[0] - 0 if the first value exceeds;
    returns (time, reached_end)."""
    bad = ~(np.abs(d) <= eps)
    if not bad.any():
        return float(t[-1]), True
    i = int(np.argmax(bad))
    return (float(t[i - 1]) if i > 0 else float("nan")), False


def common(ta, a, tb, b):
    """Values of two curves on their common output times (matched to 1e-9)."""
    ia = {round(float(x), 9): k for k, x in enumerate(ta)}
    keep = [(ia[round(float(x), 9)], k) for k, x in enumerate(tb) if round(float(x), 9) in ia]
    ka, kb = np.array([p[0] for p in keep]), np.array([p[1] for p in keep])
    return np.asarray(ta)[ka], np.asarray(a)[ka], np.asarray(b)[kb]


def tag_h(h):
    return f"{h:g}"


def load_exact(L, h):
    f = os.path.join(XROOT, f"L{L}_hx{tag_h(h)}_J1_none", "eta0_r0000.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    a, b = Lattice(L).pair()
    out = dict(t=z["times"], m=z["X"][:, a].real, m_mean=z["X"].real.mean(axis=1), file=f)
    if "rho_pair" in z.files:
        out["zz"] = zz_from_pair(z["rho_pair"])
        assert np.allclose(mx_from_pair(z["rho_pair"]), out["m"], atol=1e-9), "site order of rho_pair"
    return out


def load_peps(L, h, D, dt, g):
    f = os.path.join(PROOT, f"L{L}_hx{tag_h(h)}_J1_none_D{D}_dt{dt:g}_g{g}", "eta0_r0000.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    meta = json.load(open(f.replace(".npz", ".json")))
    out = dict(t=z["times"], m=mx_from_pair(z["loop_rho_pair"]), m_bp=mx_from_pair(z["bp_rho_pair"]),
               zz=zz_from_pair(z["loop_rho_pair"]), trunc=np.cumsum(np.clip(z["trunc_sum"], 0, None)),
               bp_conv=z["bp_converged"], norm=z["norm"], wall=float(meta.get("wall_seconds", np.nan)), file=f)
    if "X" in z.files and np.isfinite(z["X"]).any():
        a, _ = Lattice(L).pair()
        out["m_dense"] = z["X"][:, a].real
    return out


def configs(h):
    """(L, D, dt, g) of every planned PEPS run at field h."""
    dt = BASE_DT[h]
    c = [(4, 8, dt, 8), (4, 8, dt, 6), (4, 12, dt, 6), (5, 8, dt, 8), (5, 8, dt, 6), (5, 12, dt, 6),
         (11, 8, dt, 8), (11, 8, dt, 6), (11, 8, dt / 2, 8), (11, 12, dt, 6), (16, 8, dt, 8)]
    if h == HC:
        c += [(4, 16, dt, 6), (5, 16, dt, 6), (11, 16, dt, 6), (16, 12, dt, 6)]
    return c


def selfcheck():
    t = np.arange(0, 1.01, 0.05)
    d = np.zeros_like(t); d[7] = 0.006
    assert last_within(t, d, 0.005) == (float(t[6]), False)
    assert last_within(t, np.zeros_like(t), 0.005) == (float(t[-1]), True)
    d2 = np.zeros_like(t); d2[3] = np.nan
    assert last_within(t, d2, 0.005)[0] == float(t[2])
    plus = np.full((2, 4, 4), 0.25, dtype=complex)                      # |++><++|
    assert np.allclose(mx_from_pair(plus), 1.0) and np.allclose(zz_from_pair(plus), 0.0)
    up = np.zeros((1, 4, 4), dtype=complex); up[0, 0, 0] = 1            # |00><00|
    assert np.allclose(mx_from_pair(up), 0.0) and np.allclose(zz_from_pair(up), 1.0)
    xm = np.zeros((1, 4, 4), dtype=complex)                             # |-+><-+| : X_a = -1
    v = np.kron([1, -1], [1, 1]) / 2.0; xm[0] = np.outer(v, v)
    assert np.allclose(mx_from_pair(xm), -1.0)
    ta, a, b = common(np.array([0, 0.05, 0.1]), np.array([1, 2, 3]), np.array([0.05, 0.1, 0.15]), np.array([5, 6, 7]))
    assert list(ta) == [0.05, 0.1] and list(a) == [2, 3] and list(b) == [5, 6]
    print("selfcheck ok")


def test():
    os.makedirs(OUT, exist_ok=True)
    curves, acc, size, internal, checks, cost = [], [], [], [], [], []
    for h in (HW, HC):
        name = "hc/10" if h == HW else "hc"
        P = {c: load_peps(c[0], h, *c[1:]) for c in configs(h)}
        missing = [c for c, v in P.items() if v is None]
        checks.append(dict(field=name, check="planned PEPS runs present", value=len(P) - len(missing), passed=not missing, note=str(missing)))
        X = {L: load_exact(L, h) for L in (4, 5)}
        checks.append(dict(field=name, check="exact runs present", value=sum(v is not None for v in X.values()), passed=all(v is not None for v in X.values()), note=""))
        for c, p in P.items():
            if p is None:
                continue
            L, D, dt, g = c
            checks.append(dict(field=name, check=f"m(0) = 1, L={L} D={D} dt={dt:g} g={g}", value=float(abs(p["m"][0] - 1)), passed=bool(abs(p["m"][0] - 1) < 1e-8), note=""))
            checks.append(dict(field=name, check=f"BP converged, L={L} D={D} dt={dt:g} g={g}", value=float(np.mean(~p["bp_conv"].astype(bool))), passed=bool(np.mean(~p["bp_conv"].astype(bool)) <= 0.01), note="fraction of output times not converged"))
            cost.append(dict(field=name, L=L, D=D, dt=dt, g=g, wall_min=p["wall"] / 60, n_times=len(p["t"]), undefined=int(np.isnan(p["m"]).sum())))
            for k, tt in enumerate(p["t"]):
                curves.append(dict(field=name, h=h, kind="peps", L=L, D=D, dt=dt, g=g, t=float(tt), m=float(p["m"][k]), m_bp=float(p["m_bp"][k]), zz=float(p["zz"][k]), trunc=float(p["trunc"][k])))
        for L, x in X.items():
            if x is None:
                continue
            for k, tt in enumerate(x["t"]):
                curves.append(dict(field=name, h=h, kind="exact", L=L, D=0, dt=0.0, g=0, t=float(tt), m=float(x["m"][k]), m_bp=np.nan, zz=float(x.get("zz", np.full(len(x["t"]), np.nan))[k]), trunc=np.nan))
        # (a) accuracy against the exact value on 4x4 and 5x5
        for c, p in P.items():
            L, D, dt, g = c
            if p is None or L not in X or X[L] is None:
                continue
            x = X[L]
            t, mp, mx = common(p["t"], p["m"], x["t"], x["m"])
            _, mb, _ = common(p["t"], p["m_bp"], x["t"], x["m"])
            T, end = last_within(t, mp - mx, EPS)
            Tb, endb = last_within(t, mb - mx, EPS)
            row = dict(field=name, L=L, D=D, dt=dt, g=g, T_acc=T, to_end=end, max_err=float(np.nanmax(np.abs(mp - mx))), T_acc_bp=Tb, to_end_bp=endb,
                       max_err_bp=float(np.nanmax(np.abs(mb - mx))), t_end=float(t[-1]), base=bool(D == 8 and g == 8 and dt == BASE_DT[h]))
            if "m_dense" in p:
                _, md, _ = common(p["t"], p["m_dense"], x["t"], x["m"])
                row["max_err_evolution"] = float(np.nanmax(np.abs(md - mx)))
                row["max_err_readout"] = float(np.nanmax(np.abs(mp - md)))
            acc.append(row)
        # (b) lattice size: 11x11 against 16x16 at the same settings
        for D, g in ((8, 8), (12, 6)):
            a, b = P.get((11, D, BASE_DT[h], g)), P.get((16, D, BASE_DT[h], g))
            if a is None or b is None:
                continue
            t, ma, mb = common(a["t"], a["m"], b["t"], b["m"])
            T, end = last_within(t, ma - mb, EPS_SIZE)
            size.append(dict(field=name, D=D, g=g, T_size=T, to_end=end, max_diff=float(np.nanmax(np.abs(ma - mb))), t_end=float(t[-1])))
        # (c) internal differences on 11x11 (and the same on 4x4, 5x5 where the exact value tells whether they warn in time)
        dt = BASE_DT[h]
        pairs = [("bond 8 -> 12", (8, dt, 6), (12, dt, 6)), ("step halved", (8, dt, 8), (8, dt / 2, 8)), ("loop 8 -> 6", (8, dt, 8), (8, dt, 6))]
        if h == HC:
            pairs.append(("bond 12 -> 16", (12, dt, 6), (16, dt, 6)))
        for L in (4, 5, 11, 16):
            for label, ca, cb in pairs:
                a, b = P.get((L,) + ca), P.get((L,) + cb)
                if a is None or b is None:
                    continue
                t, ma, mb = common(a["t"], a["m"], b["t"], b["m"])
                T, end = last_within(t, ma - mb, EPS)
                internal.append(dict(field=name, L=L, pair=label, T_int=T, to_end=end, max_diff=float(np.nanmax(np.abs(ma - mb))), t_end=float(t[-1])))
    C, A, S, I, K, Q = (pd.DataFrame(x) for x in (curves, acc, size, internal, checks, cost))
    # does the bond-dimension difference warn in time?  (4x4, 5x5: bond 8 read with loop 6 against the exact value)
    cal = []
    for _, r in I[(I["pair"] == "bond 8 -> 12") & (I["L"] <= 5)].iterrows():
        aa = A[(A.field == r.field) & (A.L == r.L) & (A.D == 8) & (A.g == 6)]
        if len(aa) == 1:
            ta, ea, ti, ei = float(aa.T_acc.iloc[0]), bool(aa.to_end.iloc[0]), float(r.T_int), bool(r.to_end)
            late = (not ea) and (ei or ti > ta + 0.05 + 1e-9)
            cal.append(dict(field=r.field, L=int(r.L), T_acc_bond8=ta, exact_to_end=ea, T_int_bond=ti, internal_to_end=ei, late=bool(late)))
    pd.DataFrame(cal).to_csv(os.path.join(OUT, "calibration.csv"), index=False)
    C.to_csv(os.path.join(OUT, "curves.csv"), index=False); A.to_csv(os.path.join(OUT, "accuracy.csv"), index=False)
    S.to_csv(os.path.join(OUT, "size.csv"), index=False); I.to_csv(os.path.join(OUT, "internal.csv"), index=False)
    K.to_csv(os.path.join(OUT, "checks.csv"), index=False); Q.to_csv(os.path.join(OUT, "cost.csv"), index=False)
    # (d) published values, if a table of them exists: columns source, method, lattice, field (hc/10 | hc), t, mx
    ref_file = os.path.join(PROOT, "reference", "published.csv")
    R = []
    if os.path.exists(ref_file):
        ref = pd.read_csv(ref_file)
        for (fld, L, D, g), cc in C[C.kind == "peps"].groupby(["field", "L", "D", "g"]):
            cc = cc[np.isclose(cc["dt"], BASE_DT[HW if fld == "hc/10" else HC])].sort_values("t")
            if L < 11 or cc.empty:
                continue
            for (src, meth), rr in ref[ref.field == fld].groupby(["source", "method"]):
                rr = rr[(rr.t >= cc.t.min()) & (rr.t <= cc.t.max())].sort_values("t")
                if rr.empty:
                    continue
                ours = np.interp(rr.t.values, cc.t.values, cc.m.values)
                d = ours - rr.mx.values
                T, end = last_within(rr.t.values, d, EPS_REF)
                R.append(dict(field=fld, L=L, D=D, g=g, source=src, method=meth, n=len(rr), T_agree=T, to_end=end, max_diff=float(np.nanmax(np.abs(d))), t_last=float(rr.t.max())))
    pd.DataFrame(R).to_csv(os.path.join(OUT, "reference.csv"), index=False)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("# Transverse-field Ising benchmark: readings\n\n")
        f.write(f"checks passed: {int(K.passed.sum())}/{len(K)}\n\n")
        for nm, df in (("accuracy (4x4, 5x5 against exact)", A), ("size (11x11 against 16x16)", S), ("internal differences", I), ("calibration of the bond-dimension difference", pd.DataFrame(cal)), ("published values", pd.DataFrame(R)), ("cost", Q)):
            f.write(f"## {nm}\n\n" + (df.round(4).to_string(index=False) if len(df) else "(none)") + "\n\n")
    print(open(os.path.join(OUT, "summary.md")).read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["selfcheck", "test"], required=True)
    a = ap.parse_args()
    selfcheck() if a.part == "selfcheck" else test()

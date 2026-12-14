#!/usr/bin/env python
"""Analysis of the test of the stricter internal criteria (plan: report/D_convpred_plan.md).  Frozen before the runs; not edited afterwards.

    ~/miniconda3/envs/tn-ent/bin/python scripts/convpred_test.py --part selfcheck      (before the runs)
    ~/miniconda3/envs/tn-ent/bin/python scripts/convpred_test.py --part mock --out DIR (before the runs; NOT results)
    ~/miniconda3/envs/tn-ent/bin/python scripts/convpred_test.py --part test           (after the runs)

Settings of a run: A = bond dimension 8, step 0.025, loops <= 8 (base); B = the same read with loops <= 6; bond12 = bond dimension 12
(loops <= 6); step = step 0.0125 (loops <= 6).  Per read-out and output time, with the normalised difference
max(trace distance / 0.02, |difference of f_phi| / 0.01):
    dD = B vs bond12,  dh = B vs step,  dl = A vs B,  e = A vs the exact value (only at the output times that have an exact value).
Criteria ("the criterion holds while ..."):   P: max(dD, dh, dl) <= 1   M: max(dD, dh, dl) <= 0.7   S: dD + dh + dl <= 1
All times are taken on the output times that have an exact value.  T = last such time before e first exceeds 1; T_rule likewise.
late  = at the output time after e first exceeds 1 the criterion still holds (definition of scripts/conv_test.py)
early = the criterion ends more than two output steps before T (before the end of the window if e never exceeds 1)

Sets:  base = 4x4, 5x5; eta = 2, 8; r = 0..9  (disorder realisations of the runs on which M and S were chosen, other strengths)
       new  = 4x4, 5x5; eta = 4;    r = 10..19 (new disorder realisations)
--part mock applies the whole analysis to the runs of the convergence check (eta = 1, 4 as "base", eta = 16 as "new"); it exists only to
test the scripts that come after the analysis.

env (rehearsal only): CVP_REH=1, CVP_PROOT, CVP_XROOT, CVP_J, CVP_SETS, CVP_BASE_ETAS, CVP_BASE_RS, CVP_NEW_ETAS, CVP_NEW_RS, CVP_TMAX
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import conv_test as C  # noqa: E402   frozen analysis of the convergence check: fphi, enorm, first_bad, tlast, t90, common, is_late, is_early, run_dir, exact

REH = os.environ.get("CVP_REH", "0") == "1"
PROOT = Path(os.environ.get("CVP_PROOT", ROOT / "data/peps_convpred")); XROOT = Path(os.environ.get("CVP_XROOT", ROOT / "data/exact_convpred"))
JU = os.environ.get("CVP_J", "1"); TMAX = float(os.environ.get("CVP_TMAX", "10"))
SETS = os.environ.get("CVP_SETS", "base new").split()
flt = lambda s: [float(x) for x in s.split()]; itg = lambda s: [int(x) for x in s.split()]
BASE_ETAS = flt(os.environ.get("CVP_BASE_ETAS", "2 8")); BASE_RS = itg(os.environ.get("CVP_BASE_RS", "0 1 2 3 4 5 6 7 8 9"))
NEW_ETAS = flt(os.environ.get("CVP_NEW_ETAS", "4")); NEW_RS = itg(os.environ.get("CVP_NEW_RS", "10 11 12 13 14 15 16 17 18 19"))
AN = PROOT / "analysis"; DESIGN = ROOT / "data/peps_convpred/design"
LAT = (4, 5); PROT = "NRE"; PN = {"N": "펄스 없음", "R": "역진화", "E": "Hahn echo"}; EPS = 1e-9
CFG = {"A": (8, 0.025, 8), "B": (8, 0.025, 6), "bond12": (12, 0.025, 6), "step": (8, 0.0125, 6)}; NEWCFG = ("B", "bond12", "step")
STORED_A = {(4, 2.0): "peps_etapulse", (5, 2.0): "peps_etapulse", (4, 8.0): "peps_pulse", (5, 8.0): "peps_l5pulse"}       # base runs that exist already
STORED_X = {(4, 2.0): "exact_etapulse", (4, 8.0): "exact_pulse", (5, 2.0): "exact_etapulse", (5, 8.0): "exact_etapulse"}  # exact values that exist already
RULES = {"P": ("max", 1.0), "M": ("max", 0.7), "S": ("sum", 1.0)}
RULE_TEXT = {"P": "P: 가장 큰 차이 ≤ 1", "M": "M: 가장 큰 차이 ≤ 0.7", "S": "S: 세 차이의 합 ≤ 1"}
OK_A, BAD_A = "늦지 않다", "늦는 실행이 있다"
MOVED, MOSTLY, NOT_MOVED = "옮겨졌다", "대체로 옮겨졌다", "옮겨지지 않았다"
USE, TOO_EARLY, LATE_CELL = "쓸 만하다", "지나치게 이르다", "늦는 칸"
UP, FLAT, MIXED, ATEND = "는다", "늘지 않는다", "가려지지 않는다", "창의 끝"
WEAK_BELOW = 3                      # a cell in which fewer than three runs leave the tolerance is a weak test
RATIO_MIN, EDGE_LO, EDGE_HI = 0.6, 0.55, 0.65
LIM_U, LIM_T0, LIM_BP, LIM_LANCZOS, LIM_TRACE = 0.0, 1e-12, 0.01, 1e-9, 1e-8
TH_SUM = (0.8, 0.9, 1.0, 1.1, 1.2); TH_MAX = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
PHI = np.zeros((4, 4)); PHI[0, 0] = PHI[0, 3] = PHI[3, 0] = PHI[3, 3] = 0.5


def set_list(mock=False):
    if mock:
        return [dict(name="base", kind="calib", etas=[1.0, 4.0], rs=list(range(10))), dict(name="new", kind="calib", etas=[16.0], rs=list(range(10)))]
    out = []
    if "base" in SETS:
        out.append(dict(name="base", kind="base", etas=BASE_ETAS, rs=BASE_RS))
    if "new" in SETS:
        out.append(dict(name="new", kind="new", etas=NEW_ETAS, rs=NEW_RS))
    return out


# ----------------------------------------------------------------------------- loading
def run_path(kind, cfg, L, eta, r) -> Path:
    name = f"eta{eta:g}_r{r:04d}.npz"
    if kind == "calib":                                       # the runs of the convergence check, with the mapping of that analysis
        return C.run_dir(cfg, L, eta) / name
    if kind == "base" and cfg == "A" and not REH:
        return ROOT / "data" / STORED_A[(L, eta)] / f"L{L}_hx0.5_J1_Phi+_D8" / name
    return PROOT / cfg / f"L{L}_hx0.5_J{JU}_Phi+_D{CFG[cfg][0]}" / name


def load(kind, cfg, L, eta, r) -> dict:
    p = run_path(kind, cfg, L, eta, r); z = np.load(p, allow_pickle=True)
    return {"t": np.asarray(z["times"], float), "rho": {P: np.asarray(z[f"rho_loop_{P}"]) for P in PROT}, "conv": {P: np.asarray(z[f"bp_conv_{P}"], bool) for P in PROT},
            "u": np.asarray(z["u_field"], float), "t0": np.asarray(z["rho_bp_t0"]), "meta": json.loads(p.with_suffix(".json").read_text()), "path": p}


def exact_path(kind, L, eta, r) -> Path:
    name = f"eta{eta:g}_r{r:04d}.npz"
    if kind == "base" and not REH:
        return ROOT / "data" / STORED_X[(L, eta)] / f"L{L}_hx0.5_J1_Phi+" / name
    return XROOT / f"L{L}_hx0.5_J{JU}_Phi+" / name


def exact(kind, L, eta, r) -> dict:
    """P -> (times, pair states) of the exact calculation; "u", "meta" in addition (not for the runs of the convergence check)"""
    if kind == "calib":
        return C.exact(L, eta, r)
    p = exact_path(kind, L, eta, r); z = np.load(p, allow_pickle=True); extra = {"u": np.asarray(z["u_field"], float), "meta": json.loads(p.with_suffix(".json").read_text())}
    if "times_NR" in z.files:
        return {"N": (z["times_NR"], z["rho_N"]), "R": (z["times_NR"], z["rho_R"]), "E": (z["times_E"], z["rho_E"]), **extra}
    assert np.allclose(z["variants"][0], 0)
    return {"N": (z["times"], z["rho_N"]), "R": (z["times"], z["rho_R"][:, 0]), "E": (z["times_echo"], z["rho_E"]), **extra}


# ----------------------------------------------------------------------------- quantities
def first_above(x, th):
    k = np.flatnonzero(np.asarray(x) > th)
    return int(k[0]) if k.size else None


def t_before(t, i) -> float:
    """last time before index i (the last time if i is None, 0 if i is 0)"""
    return float(t[-1]) if i is None else (float(t[i - 1]) if i > 0 else 0.0)


def rule_series(kind, dD, dh, dl):
    return dD + dh + dl if kind == "sum" else np.maximum.reduce([dD, dh, dl])


def late_allowance(n_cells) -> int:
    """number of cells with late runs that still gives 'mostly' (2 of 12 cells, 1 of 6)"""
    return n_cells // 6


def label_moved(n_bad, n_cells) -> str:
    return MOVED if n_bad == 0 else (MOSTLY if n_bad <= late_allowance(n_cells) else NOT_MOVED)


def label_bond(T8, T12, wend) -> str:
    if T12 >= wend - EPS or T8 >= wend - EPS:
        return ATEND
    if T12 >= T8 + 0.4 - EPS:
        return UP
    if abs(T12 - T8) <= 0.2 + EPS:
        return FLAT
    return MIXED


def measured(kind, L, eta, r) -> dict:
    """P -> (T, to_end, window, n_times) from the base run and the exact values alone"""
    a = load(kind, "A", L, eta, r); ex = exact(kind, L, eta, r); out = {}
    for P in PROT:
        ip, ix = C.common(a["t"], ex[P][0]); tx = a["t"][ip]; e = C.enorm(a["rho"][P][ip], np.asarray(ex[P][1])[ix]); T = C.tlast(tx, e)
        out[P] = (T[0], T[1], float(tx[-1]), len(ip))
    return out


def run_record(kind, L, eta, r, keep=None):
    S = {c: load(kind, c, L, eta, r) for c in ("A",) + NEWCFG}; t = S["A"]["t"]
    for c in NEWCFG:
        assert S[c]["t"].shape == t.shape and np.abs(S[c]["t"] - t).max() < 1e-9, (c, L, eta, r)
    ex = exact(kind, L, eta, r); rows = []
    for P in PROT:
        a, b, d12, st = (S[c]["rho"][P] for c in ("A", "B", "bond12", "step"))
        dD, dh, dl = C.enorm(b, d12), C.enorm(b, st), C.enorm(a, b)
        ip, ix = C.common(t, ex[P][0]); tx = t[ip]; X = np.asarray(ex[P][1])[ix]; n = len(ip)
        e = C.enorm(a[ip], X); i_f = C.first_bad(e)
        rec = dict(L=L, eta=eta, r=r, protocol=P, n_exact=n, window=float(tx[-1]), T=t_before(tx, i_f), left=i_f is not None,
                   Tx_D8=C.tlast(tx, C.enorm(b[ip], X))[0], Tx_D12=C.tlast(tx, C.enorm(d12[ip], X))[0],
                   undefined=int(sum((~np.isfinite(S[c]["rho"][P]).all((1, 2))).sum() for c in ("A",) + NEWCFG)), e_max=float(np.where(np.isfinite(e), e, np.inf).max()))
        for name, (rk, th) in RULES.items():
            q = rule_series(rk, dD, dh, dl)[ip]; j = first_above(q, th)
            rec.update({f"T_{name}": t_before(tx, j), f"late_{name}": C.is_late(i_f, j, n), f"early_{name}": C.is_early(i_f, j, n), f"ends_{name}": j is not None})
        j = first_above((dD + dh + dl)[ip], 1.0)                                    # shares of the three differences where S first fails
        if j is not None and np.isfinite(dD[ip][j] + dh[ip][j] + dl[ip][j]):
            tot = dD[ip][j] + dh[ip][j] + dl[ip][j]; rec.update(share_D=float(dD[ip][j] / tot), share_h=float(dh[ip][j] / tot), share_l=float(dl[ip][j] / tot))
        rows.append(rec)
        if keep is not None:
            keep[(L, eta, r, P)] = dict(t=tx, e=e, dD=dD[ip], dh=dh[ip], dl=dl[ip], f={c: C.fphi(S[c]["rho"][P]) for c in ("A",) + NEWCFG}, t_all=t,
                                        fx=(tx, C.fphi(X)))
    return rows, S, ex


def cell_tables(R, sets):
    """readings A (late) and B (useful) per cell and criterion; reading D (bond dimension) per cell"""
    cells, bond = [], []
    for s in sets:
        g0 = R[R.set == s["name"]]
        for L in LAT:
            for eta in s["etas"]:
                for P in PROT:
                    g = g0[(g0.L == L) & (g0.eta == eta) & (g0.protocol == P)]; n = len(g); assert n == len(s["rs"]) and n >= 2, (s["name"], L, eta, P, n)
                    n_left = int(g.left.sum()); T90 = C.t90(g["T"]); w = float(g.window.iloc[0])
                    for name in RULES:
                        nl = int(g[f"late_{name}"].sum()); T90r = C.t90(g[f"T_{name}"]); ratio = T90r / T90 if T90 > 0 else np.nan; ok = nl <= 1
                        use = LATE_CELL if not ok else (USE if ratio >= RATIO_MIN - EPS else TOO_EARLY)
                        cells.append(dict(set=s["name"], L=L, eta=eta, protocol=P, rule=name, n=n, n_left=n_left, weak=n_left < WEAK_BELOW, n_late=nl, label_late=OK_A if ok else BAD_A,
                                          n_early=int(g[f"early_{name}"].sum()), T90=T90, T90_rule=T90r, ratio=ratio, label_use=use, edge=bool(ok and EDGE_LO - EPS <= ratio < EDGE_HI - EPS),
                                          median_rule_minus_T=float((g[f"T_{name}"] - g["T"]).median()), min_rule_minus_T=float((g[f"T_{name}"] - g["T"]).min()), max_rule_minus_T=float((g[f"T_{name}"] - g["T"]).max())))
                    T8, T12 = C.t90(g.Tx_D8), C.t90(g.Tx_D12)
                    bond.append(dict(set=s["name"], L=L, eta=eta, protocol=P, window=w, T90_D8=T8, T90_D12=T12, label=label_bond(T8, T12, w), T90_A=T90,
                                     n_longer=int((g.Tx_D12 > g.Tx_D8 + EPS).sum()), n_shorter=int((g.Tx_D12 < g.Tx_D8 - EPS).sum()), median_gain=float((g.Tx_D12 - g.Tx_D8).median())))
    return pd.DataFrame(cells), pd.DataFrame(bond)


def rule_table(CE):
    rows = []
    for (sname, name), g in CE.groupby(["set", "rule"], sort=False):
        n = len(g); bad = int((g.label_late == BAD_A).sum()); st = g[~g.weak]; bad_s = int((st.label_late == BAD_A).sum()); use = int((g.label_use == USE).sum()); need = n - late_allowance(n)
        rows.append(dict(set=sname, rule=name, cells=n, cells_not_late=n - bad, label=label_moved(bad, n), strong_cells=len(st), strong_not_late=len(st) - bad_s,
                         label_strong=(MOVED if bad_s == 0 else (MOSTLY if bad_s <= late_allowance(n) else NOT_MOVED)) if len(st) else "",
                         late_runs=int(g.n_late.sum()), left_runs=int(g.n_left.sum()), early_runs=int(g.n_early.sum()), runs=int(g.n.sum()),
                         useful_cells=use, useful_needed=need, label_use=USE if use >= need else TOO_EARLY, edge_cells=int(g.edge.sum()),
                         ratio_min=float(g[g.label_late == OK_A].ratio.min()) if (g.label_late == OK_A).any() else np.nan, ratio_median=float(g[g.label_late == OK_A].ratio.median()) if (g.label_late == OK_A).any() else np.nan))
    return pd.DataFrame(rows)


def threshold_table(keep, sets):
    rows = []
    for s in sets:
        keys = [k for k in keep if (k[1] in s["etas"]) and (k[2] in s["rs"])]
        for rk, ths in (("sum", TH_SUM), ("max", TH_MAX)):
            for th in ths:
                late = early = 0; per = {}
                for (L, eta, r, P) in keys:
                    k = keep[(L, eta, r, P)]; i_f = C.first_bad(k["e"]); j = first_above(rule_series(rk, k["dD"], k["dh"], k["dl"]), th); n = len(k["t"])
                    lt = C.is_late(i_f, j, n); late += lt; early += C.is_early(i_f, j, n); per[(L, eta, P)] = per.get((L, eta, P), 0) + lt
                rows.append(dict(set=s["name"], kind=rk, threshold=th, late_runs=late, early_runs=early, cells=len(per), cells_not_late=sum(v <= 1 for v in per.values())))
    return pd.DataFrame(rows)


def checks(sets, runs, exacts, R, mock):
    chk = []; du = 0.0; d0 = 0.0; bad_meta = 0; bp = {c: [0, 0] for c in CFG}
    for (sname, kind, L, eta, r), S in runs.items():
        for c, v in S.items():
            du = max(du, float(np.abs(v["u"] - S["A"]["u"]).max())); d0 = max(d0, float(np.abs(v["t0"] - PHI).max())); m = v["meta"]; D, dt, g = CFG[c]
            tm = float(m["tmax"]); good = (m["L"], float(m["eta"]), m["r"], m["bell"], m["D"], float(m["dt"]), m["gloops"]) == (L, eta, r, "Phi+", D, dt, g) and abs(float(m["J"]) - float(JU if kind != "calib" else 1)) < 1e-12
            good = good and (kind == "calib" or abs(tm - TMAX) < 1e-9)
            bad_meta += not good
            for P in PROT:
                bp[c][0] += int((~v["conv"][P]).sum()); bp[c][1] += len(v["t"])
        ex = exacts[(sname, kind, L, eta, r)]
        if "u" in ex:
            du = max(du, float(np.abs(ex["u"] - S["A"]["u"]).max()))
    chk.append(dict(check="1 same disorder in all settings and in the exact run (largest difference of u)", value=du, limit=LIM_U, passed=du <= LIM_U))
    chk.append(dict(check="2 pair state at t = 0 (largest deviation from the Bell state)", value=d0, limit=LIM_T0, passed=d0 <= LIM_T0))
    for c in CFG:
        if bp[c][1]:
            fr = bp[c][0] / bp[c][1]; chk.append(dict(check=f"3 BP not converged, setting {c} (fraction of {bp[c][1]} read-outs)", value=fr, limit=LIM_BP, passed=fr <= LIM_BP))
    chk.append(dict(check="4 records of the files as planned (files that differ)", value=float(bad_meta), limit=0.0, passed=bad_meta == 0))
    if not mock and not REH and any(s["kind"] == "base" for s in sets) and (BASE_ETAS, BASE_RS) == ([2.0, 8.0], list(range(10))):
        K = pd.read_csv(DESIGN / "known_new.csv"); g = R[R.set == "base"].groupby(["L", "eta", "protocol"]).agg(T90=("T", C.t90), n_left=("left", "sum")).reset_index().merge(K, on=["L", "eta", "protocol"], suffixes=("", "_k"))
        d = max(float((g.T90 - g.T90_k).abs().max()), float((g.n_left - g.n_left_k).abs().max())) if len(g) == len(K) else np.inf
        chk.append(dict(check="5 measured nine-of-ten times and runs leaving the tolerance equal to the design table (stored base runs)", value=d, limit=0.0, passed=d == 0))
    new = [(k, v) for k, v in exacts.items() if k[1] == "new"]
    if new and not mock:
        le = max(float(v["meta"]["krylov"]["max_err"]) for _, v in new); le = max([le] + [float(v["meta"]["krylov_echo"]["max_err"]) for _, v in new if "krylov_echo" in v["meta"]])
        tr = max(float(v["meta"].get("trace_dev_max", v["meta"].get("norm_dev_max", np.nan))) for _, v in new)
        chk.append(dict(check="6 new exact runs: largest Lanczos error estimate of a step", value=le, limit=LIM_LANCZOS, passed=le < LIM_LANCZOS))
        chk.append(dict(check="6 new exact runs: largest deviation of the trace or the norm", value=tr, limit=LIM_TRACE, passed=tr < LIM_TRACE))
        nest = 0.0
        for (sname, kind, L, eta, r), S in runs.items():
            if kind == "new" and L == 5 and (sname, kind, 4, eta, r) in runs:
                nest = max(nest, float(np.abs(S["A"]["u"].reshape(5, 5)[1:5, 1:5] - runs[(sname, kind, 4, eta, r)]["A"]["u"].reshape(4, 4)).max()))
        chk.append(dict(check="6 new realisations: the 4x4 fields are the central block of the 5x5 fields (largest difference of u)", value=nest, limit=LIM_U, passed=nest <= LIM_U))
    return pd.DataFrame(chk)


def build(sets, out: Path, mock=False):
    out.mkdir(parents=True, exist_ok=True)
    rows, keep, runs, exacts = [], {}, {}, {}
    for s in sets:
        for L in LAT:
            for eta in s["etas"]:
                for r in s["rs"]:
                    rec, S, ex = run_record(s["kind"], L, eta, r, keep)
                    for x in rec:
                        x["set"] = s["name"]
                    rows += rec; runs[(s["name"], s["kind"], L, eta, r)] = S; exacts[(s["name"], s["kind"], L, eta, r)] = ex
    R = pd.DataFrame(rows); R = R[["set"] + [c for c in R.columns if c != "set"]]
    CE, BD = cell_tables(R, sets); RT = rule_table(CE); TH = threshold_table(keep, sets); CK = checks(sets, runs, exacts, R, mock)
    # reading C: the planned criterion P per strength
    RC = CE[CE.rule == "P"].groupby(["set", "eta"], sort=False).agg(cells=("n_late", "size"), cells_not_late=("label_late", lambda v: int((v == OK_A).sum())), late_runs=("n_late", "sum"), left_runs=("n_left", "sum")).reset_index()
    # verdicts and expectations
    rt = RT.set_index(["set", "rule"]); V, X = [], []
    for s in sets:
        nm = s["name"]
        for name in ("S", "M"):
            q = rt.loc[(nm, name)]
            V.append(dict(set=nm, reading="가", what=f"{RULE_TEXT[name]} — 늦지 않은 칸", value=f"{int(q.cells_not_late)}/{int(q.cells)}", label=q.label))
            V.append(dict(set=nm, reading="가", what=f"{RULE_TEXT[name]} — 약한 시험을 뺀 칸", value=f"{int(q.strong_not_late)}/{int(q.strong_cells)}", label=q.label_strong))
            V.append(dict(set=nm, reading="나", what=f"{RULE_TEXT[name]} — 쓸 만한 칸 (필요 {int(q.useful_needed)})", value=f"{int(q.useful_cells)}/{int(q.cells)}", label=q.label_use))
        q = rt.loc[(nm, "P")]; V.append(dict(set=nm, reading="다", what=f"{RULE_TEXT['P']} — 늦지 않은 칸", value=f"{int(q.cells_not_late)}/{int(q.cells)}", label=""))
        b = BD[BD.set == nm]; V.append(dict(set=nm, reading="라", what="bond 차원 12: 는다 / 늘지 않는다 / 가려지지 않는다 / 창의 끝", value=" / ".join(str(int((b.label == x).sum())) for x in (UP, FLAT, MIXED, ATEND)), label=""))
    if any(s["name"] == "base" for s in sets):
        s = next(s for s in sets if s["name"] == "base"); ce = CE[CE.set == "base"]; n = int(rt.loc[("base", "S"), "cells"]); e_lo = min(s["etas"])
        okS = int(rt.loc[("base", "S"), "cells_not_late"]); okM = int(rt.loc[("base", "M"), "cells_not_late"]); pl = ce[(ce.rule == "P") & (ce.eta == e_lo)]; okP = int((pl.label_late == OK_A).sum())
        useS = int(rt.loc[("base", "S"), "useful_cells"]); b5 = BD[(BD.set == "base") & (BD.L == 5) & (BD.eta == e_lo)]
        X.append(dict(id="CP1", expectation="(가) S는 기본 묶음의 모든 칸에서 '늦지 않다'", observed=f"{okS}/{n}", held=okS == n))
        X.append(dict(id="CP2", expectation="(가) M은 한 칸을 뺀 나머지 이상에서 '늦지 않다'", observed=f"{okM}/{n}", held=okM >= n - 1))
        X.append(dict(id="CP3", expectation=f"(다) P는 η = {e_lo:g}의 칸 가운데 '늦지 않다'가 2칸 이하", observed=f"{okP}/{len(pl)}", held=okP <= 2))
        X.append(dict(id="CP4", expectation="(나) S는 '쓸 만하다'인 칸이 필요한 수 이상", observed=f"{useS}/{n}", held=useS >= n - late_allowance(n)))
        X.append(dict(id="CP5", expectation=f"(라) η = {e_lo:g}의 5×5 세 칸 모두 '는다'", observed=f"{int((b5.label == UP).sum())}/{len(b5)}", held=bool((b5.label == UP).all())))
    if any(s["name"] == "new" for s in sets):
        n = int(rt.loc[("new", "S"), "cells"]); okS = int(rt.loc[("new", "S"), "cells_not_late"]); okP = int(rt.loc[("new", "P"), "cells_not_late"])
        X.append(dict(id="CP6a", expectation="(새 지형) S는 모든 칸에서 '늦지 않다'", observed=f"{okS}/{n}", held=okS == n))
        X.append(dict(id="CP6b", expectation="(새 지형) P는 '늦지 않다'가 1칸 이하", observed=f"{okP}/{n}", held=okP <= 1))
    V, X = pd.DataFrame(V), pd.DataFrame(X)
    # curves for the figure: per cell and time, medians of e and of the three criteria
    cur = []
    for s in sets:
        for L in LAT:
            for eta in s["etas"]:
                for P in PROT:
                    ks = [keep[(L, eta, r, P)] for r in s["rs"]]; t = ks[0]["t"]
                    arr = lambda f: np.array([np.where(np.isfinite(f(k)), f(k), 1e3) for k in ks])
                    e, sm, mx = arr(lambda k: k["e"]), arr(lambda k: k["dD"] + k["dh"] + k["dl"]), arr(lambda k: np.maximum.reduce([k["dD"], k["dh"], k["dl"]]))
                    for i, tt in enumerate(t):
                        cur.append(dict(set=s["name"], L=L, eta=eta, protocol=P, t=float(tt), e_median=float(np.median(e[:, i])), sum_median=float(np.median(sm[:, i])), max_median=float(np.median(mx[:, i])),
                                        n_e_above=int((e[:, i] > 1).sum()), n_sum_above=int((sm[:, i] > 1).sum()), n_max_above=int((mx[:, i] > 1).sum())))
    CU = pd.DataFrame(cur)
    R.to_csv(out / "perrun.csv", index=False); CE.to_csv(out / "cells.csv", index=False); RT.to_csv(out / "rules.csv", index=False); RC.to_csv(out / "readC.csv", index=False); BD.to_csv(out / "readD.csv", index=False)
    TH.to_csv(out / "thresholds.csv", index=False); CK.to_csv(out / "checks.csv", index=False); V.to_csv(out / "verdicts.csv", index=False); X.to_csv(out / "expectations.csv", index=False); CU.to_csv(out / "curves.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    txt = ["# 내부 기준의 시험 — 분석 요약" + (" (MOCK: 수렴 확인의 실행에 적용한 것 — 결과가 아니다)" if mock else ""), "", "## checks", "", CK.to_string(index=False), "", "## verdicts", "", V.to_string(index=False), "",
           "## rules", "", RT.to_string(index=False, float_format=lambda x: f"{x:.3f}"), "", "## cells", "", CE.to_string(index=False, float_format=lambda x: f"{x:.3f}"), "",
           "## reading C (criterion P per strength)", "", RC.to_string(index=False), "", "## reading D (bond dimension)", "", BD.to_string(index=False, float_format=lambda x: f"{x:.3f}"), "",
           "## expectations", "", X.to_string(index=False), "", "## thresholds (no verdict)", "", TH.to_string(index=False), "",
           f"undefined read-outs (all settings, all runs): {int(R.undefined.sum())}", f"all checks passed: {bool(CK.passed.all())}"]
    (out / "summary.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))
    return dict(R=R, CE=CE, RT=RT, CK=CK, V=V, X=X)


# ----------------------------------------------------------------------------- parts
def selfcheck():
    # hand-made arrays
    t = np.round(np.arange(0.2, 2.01, 0.2), 10)
    assert first_above([0, 0.5, 0.71, 2], 0.7) == 2 and first_above([0, 0.5], 0.7) is None and first_above([1.0, 1.0], 1.0) is None
    assert t_before(t, None) == 2.0 and t_before(t, 0) == 0.0 and t_before(t, 3) == 0.6
    a, b, c = np.array([0.2, 0.5, 0.9]), np.array([0.1, 0.3, 0.2]), np.array([0.1, 0.3, 0.1])
    assert np.allclose(rule_series("sum", a, b, c), [0.4, 1.1, 1.2]) and np.allclose(rule_series("max", a, b, c), [0.2, 0.5, 0.9])
    assert first_above(rule_series("sum", a, b, c), 1.0) == 1 and first_above(rule_series("max", a, b, c), 0.7) == 2 and first_above(rule_series("max", a, b, c), 1.0) is None
    assert label_moved(0, 12) == MOVED and label_moved(2, 12) == MOSTLY and label_moved(3, 12) == NOT_MOVED and label_moved(1, 6) == MOSTLY and label_moved(2, 6) == NOT_MOVED and late_allowance(12) == 2
    assert label_bond(3.0, 3.4, 10) == UP and label_bond(3.0, 3.2, 10) == FLAT and label_bond(3.0, 2.6, 10) == MIXED and label_bond(3.0, 10.0, 10) == ATEND and label_bond(6.0, 5.0, 6.0) == ATEND
    # a hand-made cell: ten runs, two late under one criterion
    R = pd.DataFrame([dict(set="x", L=4, eta=2.0, r=r, protocol=P, window=10.0, T=2.0 + 0.2 * r, left=True, Tx_D8=2.0, Tx_D12=2.6,
                           T_P=3.0 + 0.2 * r, late_P=r < 2, early_P=False, T_M=1.2 + 0.2 * r, late_M=False, early_M=r > 6, T_S=1.0, late_S=False, early_S=True) for r in range(10) for P in PROT for L in (4,)])
    R5 = R.copy(); R5["L"] = 5; CE, BD = cell_tables(pd.concat([R, R5]), [dict(name="x", kind="x", etas=[2.0], rs=list(range(10)))])
    q = CE.set_index(["L", "protocol", "rule"])
    assert q.loc[(4, "N", "P"), "label_late"] == BAD_A and q.loc[(4, "N", "P"), "label_use"] == LATE_CELL and q.loc[(4, "N", "M"), "label_late"] == OK_A
    assert abs(q.loc[(4, "N", "M"), "ratio"] - 1.4 / 2.2) < 1e-12 and q.loc[(4, "N", "M"), "label_use"] == USE and bool(q.loc[(4, "N", "M"), "edge"]) and q.loc[(4, "N", "S"), "label_use"] == TOO_EARLY
    assert bool((BD.label == UP).all()) and int(BD.n_longer.iloc[0]) == 10
    RT = rule_table(CE).set_index("rule"); assert RT.loc["P", "label"] == NOT_MOVED and RT.loc["M", "label"] == MOVED and RT.loc["M", "label_use"] == USE and RT.loc["S", "label_use"] == TOO_EARLY and int(RT.loc["M", "early_runs"]) == 18
    print("hand-made arrays: ok")
    # the runs on which the criteria were chosen reproduce the design table and the late runs of the convergence check
    sets = [dict(name="calib", kind="calib", etas=[1.0, 4.0, 16.0], rs=list(range(10)))]; rows, keep = [], {}
    for L in LAT:
        for eta in sets[0]["etas"]:
            for r in sets[0]["rs"]:
                rec, _, _ = run_record("calib", L, eta, r, keep)
                for x in rec:
                    x["set"] = "calib"
                rows += rec
    R = pd.DataFrame(rows); CE, BD = cell_tables(R, sets); E = pd.read_csv(DESIGN / "existing_rules_cells.csv")
    m = CE.merge(E, on=["L", "eta", "protocol", "rule"], suffixes=("", "_d")); assert len(m) == len(E) == len(CE) == 54
    dev = max(float((m[c] - m[c + "_d"]).abs().max()) for c in ("n_left", "n_late", "n_early", "T90", "T90_rule", "ratio", "median_rule_minus_T"))
    A = pd.read_csv(ROOT / "data/peps_conv/analysis/readA.csv").merge(CE[CE.rule == "P"], on=["L", "eta", "protocol"], suffixes=("_c", ""))
    devA = max(float((A.n_late_c - A.n_late).abs().max()), float((A.T90_c - A.T90).abs().max()), float((A.T90_int - A.T90_rule).abs().max()))
    PR = pd.read_csv(ROOT / "data/peps_conv/analysis/perrun.csv").merge(R, on=["L", "eta", "r", "protocol"], suffixes=("_c", "")); assert len(PR) == len(R) == 180
    devR = max(float((PR.T_c - PR["T"]).abs().max()), float((PR.T_int_same - PR.T_P).abs().max()), float((PR.late.astype(int) - PR.late_P.astype(int)).abs().max()), float((PR.Tx_D8_c - PR.Tx_D8).abs().max()), float((PR.Tx_D12_c - PR.Tx_D12).abs().max()))
    TH = threshold_table(keep, sets).set_index(["kind", "threshold"]); PT = pd.read_csv(ROOT / "data/peps_conv/analysis/posthoc_threshold.csv").set_index("rule")
    devT = max(abs(int(TH.loc[("sum", 1.0), "late_runs"]) - int(PT.loc["sum, theta = 1", "late_runs"])), abs(int(TH.loc[("max", 0.7), "late_runs"]) - int(PT.loc["max, theta = 0.7", "late_runs"])),
               abs(int(TH.loc[("max", 0.5), "early_runs"]) - int(PT.loc["max, theta = 0.5", "early_runs"])), abs(int(TH.loc[("max", 1.0), "late_runs"]) - int(PT.loc["max, theta = 1", "late_runs"])))
    print(f"runs of the convergence check: design table {dev:.1e}, reading A of that check {devA:.1e}, per-run table {devR:.1e}, threshold table {devT}")
    assert dev == 0 and devA == 0 and devR == 0 and devT == 0
    # the stored base runs reproduce what is known at the new strengths
    if not REH:
        K = pd.read_csv(DESIGN / "known_new.csv"); d = 0.0
        for (L, eta, P), g in K.groupby(["L", "eta", "protocol"]):
            T = [measured("base", int(L), float(eta), r)[P] for r in range(10)]
            d = max(d, abs(C.t90([x[0] for x in T]) - float(g.T90.iloc[0])), abs(sum(not x[1] for x in T) - int(g.n_left.iloc[0])), abs(T[0][2] - float(g.window.iloc[0])))
        print(f"stored base runs at the new strengths against the design table: {d:.1e}"); assert d == 0
    print("selfcheck passed")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "mock", "test"]); ap.add_argument("--out", default=None); a = ap.parse_args()
    if a.part == "selfcheck":
        selfcheck()
    elif a.part == "mock":
        assert a.out, "--out DIR"; build(set_list(mock=True), Path(a.out), mock=True)
    else:
        build(set_list(), AN)


if __name__ == "__main__":
    main()

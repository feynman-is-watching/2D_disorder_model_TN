#!/usr/bin/env python
"""Readings of the pulse-version study (report/D_pulse_plan.md, section 5).  FROZEN before the run: do not edit afterwards.

  ~/miniconda3/envs/tn-ent/bin/python scripts/pulse_test.py --part selfcheck|test

Three ways of reading the Bell pair alone are compared at equal driven time t:  N no pulse,  R reversal (pi on the pair, wait with the drive
off, pi on the pair),  E ordinary echo (pi on the pair at t/2, the drive stays on).  f = (P00 + P11)/2 + |rho_00,11| (phase tracked),
F_fix = <Phi+|rho|Phi+> (no phase).  Time points: Jt = 0.80, Jt = pi/2, and the mean over Jt = 1.0, 1.2, .., 10.0 (46 times).

Readings (labels fixed before the run):
  (ga)   Delta_P = f_P - F_fix,P (P = R, E) at pi/2 and as a time mean:  <= 0.02 '세 설정으로 충분하다', >= 0.05 '위상을 맞춰야 한다', else '작은 차이'
  (na)   protocol R: loss of f at a mismatch delta = 0.01 of the two periods (mean of the two signs) and at a pulse-angle error eps = 0.01,
         at Jt = pi/2 and 5.0;  all conditions and both times <= 0.02 -> '1 %의 어긋남을 견딘다'
  (da-1) control (no Bell pair): mean of f_E at 0.80, pi/2 and the time mean; any of the three > 0.5 -> 'echo의 대조군이 ½를 넘는다' (same for R)
  (da-2) Bell pair: d = f_E - f_R of the same realisation at pi/2 and as a time mean; 2 SE rule (single runs: |d| >= 0.03)
  (ra)   coupling disorder + uniform field: mean f_E(pi/2) > 0.5, at least 9 of 10 realisations > 0.5, control mean < 0.5
         -> 'echo 하나로 되살아난다' (the same criteria are evaluated for R and N)
  checks (i) f_R(ideal) = f_loc, (ii) h_x = 0 closed forms, (iii) f_loc and f_phi against the stored neighbour read-out runs (data/exact_meas)
Expectations PV1-PV6 of the plan are evaluated at the end.

Environment (rehearsal only): PT_ROOT (data root), PT_J (coupling), PT_RS (realisations), PT_MEAS (root of the stored runs; 'none' skips check iii).
Outputs in <root>/analysis: perrun.csv, readA.csv, readB.csv, readC1.csv, readC2.csv, readD.csv, checks.csv, verdicts.csv, expectations.csv,
curves.csv, extras.csv, e4.csv, summary.md
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tnent import Lattice, measures, pulse  # noqa: E402

DATA = Path(os.environ.get("PT_ROOT", ROOT / "data/exact_pulse")); AN = DATA / "analysis"; JT = float(os.environ.get("PT_J", 1.0))
RS = [int(x) for x in os.environ.get("PT_RS", "0 1 2 3 4 5 6 7 8 9").split()]; MEAS = os.environ.get("PT_MEAS", str(ROOT / "data/exact_meas"))
HX = 0.5; HZS = (0.0, 1.15, 2.31, 3.46, 4.62); ETAS = (4.0, 8.0); WS = (0.5, 2.0); HZC = 4.62
T_A = 0.8; T_B = float(np.round(np.pi / 2, 10)); T_LATE = 5.0; T46 = np.round(np.arange(1.0, 10.0 + 1e-9, 0.2), 10)
TOL_A = (0.02, 0.05); TOL_B = 0.02; D_SINGLE = 0.03; ID_TOL = 1e-10; MEAS_TOL = 1e-8
lat = Lattice(4); A, B = lat.pair()

fphi = lambda R: (R[..., 0, 0].real + R[..., 3, 3].real) / 2 + np.abs(R[..., 0, 3])
ffix = lambda R: (R[..., 0, 0].real + R[..., 3, 3].real) / 2 + R[..., 0, 3].real


def conditions():
    c = [dict(key=f"uni{h:g}", name=("무질서 없음, 장 없음" if h == 0 else f"무질서 없음, 균일한 장 {h:g}"), W=0.0, hz=h, eta=0.0, rs=[0], group="U") for h in HZS]
    c += [dict(key=f"rand{e:g}", name=f"무작위 장 η = {e:g}", W=0.0, hz=0.0, eta=e, rs=RS, group="RF") for e in ETAS]
    c += [dict(key=f"bond{w:g}", name=f"결합 무질서 W = {w:g}", W=w, hz=0.0, eta=0.0, rs=RS, group="CD") for w in WS]
    c += [dict(key=f"bondhz{w:g}", name=f"결합 무질서 W = {w:g} + 균일한 장 {HZC:g}", W=w, hz=HZC, eta=0.0, rs=RS, group="CDF") for w in WS]
    return c


def path(bell, hx, W, hz, eta, r, root=None):
    d = f"L4_hx{hx:g}_J{JT:g}_{bell}" + (f"_W{W:g}" if W else "") + (f"_hz{hz:g}" if hz else "")
    return Path(root or DATA) / d / f"eta{eta:g}_r{r:04d}.npz"


def at(grid, x):
    k = np.flatnonzero(np.abs(np.asarray(grid) - x) < 1e-9)
    assert len(k) == 1, (x, len(k))
    return int(k[0])


def lab_A(x):
    return "세 설정으로 충분하다" if x <= TOL_A[0] else ("위상을 맞춰야 한다" if x >= TOL_A[1] else "작은 차이")


def lab_C2(mean, se, n):
    if n == 1:
        return "구별되지 않는다" if abs(mean) < D_SINGLE else ("echo가 높다" if mean > 0 else "역진화 판이 높다")
    if mean == 0 or abs(mean) < 2 * se:
        return "구별되지 않는다"
    return "echo가 높다" if mean > 0 else "역진화 판이 높다"


def need(n):
    """How many of n realisations must exceed 1/2 in reading (ra): 9 of 10."""
    return math.ceil(0.9 * n - 1e-9)


def sem(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def ent(R):
    return np.array([measures.concurrence(r) for r in R]), np.array([measures.fully_entangled_fraction(r) for r in R])


def record(z):
    """Scalars of one run."""
    t, te = z["times"], z["times_echo"]; fN, FN = fphi(z["rho_N"]), ffix(z["rho_N"]); fR, FR = fphi(z["rho_R"]), ffix(z["rho_R"]); fE, FE = fphi(z["rho_E"]), ffix(z["rho_E"])
    ia, ib, il = at(t, T_A), at(t, T_B), at(t, T_LATE); ea, eb = at(te, T_A), at(te, T_B); mt = [at(t, x) for x in T46]; me = [at(te, x) for x in T46]
    v = [tuple(x) for x in np.round(z["variants"], 6)]; assert v == [tuple(x) for x in pulse.VARIANTS]
    o = {"id_dev": float(np.abs(fR[:, 0] - z["f_loc"]).max()), "idN_dev": float(np.abs(fN - z["f_phi"]).max()), "norm_dev": float(np.abs(z["norm"] - 1).max()),
         "trace_dev": float(max(np.abs(np.einsum("tii->t", z["rho_N"]) - 1).max(), np.abs(np.einsum("tvii->tv", z["rho_R"]) - 1).max(), np.abs(np.einsum("eii->e", z["rho_E"]) - 1).max()))}
    for P, f, F, ka, kb, km in (("N", fN, FN, ia, ib, mt), ("R", fR[:, 0], FR[:, 0], ia, ib, mt), ("E", fE, FE, ea, eb, me)):
        o.update({f"f{P}_080": f[ka], f"f{P}_pi2": f[kb], f"f{P}_mean": f[km].mean(), f"F{P}_080": F[ka], f"F{P}_pi2": F[kb], f"F{P}_mean": F[km].mean(),
                  f"dA_{P}_pi2": f[kb] - F[kb], f"dA_{P}_mean": (f[km] - F[km]).mean()})
    for tag, k in (("pi2", ib), ("t5", il)):
        o[f"loss_d1_{tag}"] = fR[k, 0] - (fR[k, 1] + fR[k, 2]) / 2; o[f"loss_d5_{tag}"] = fR[k, 0] - (fR[k, 3] + fR[k, 4]) / 2
        o[f"loss_e1_{tag}"] = fR[k, 0] - fR[k, 5]; o[f"loss_e5_{tag}"] = fR[k, 0] - fR[k, 6]
        o[f"lossF_d1_{tag}"] = FR[k, 0] - min(FR[k, 1], FR[k, 2]); o[f"lossF_d5_{tag}"] = FR[k, 0] - min(FR[k, 3], FR[k, 4])
    o["d_pi2"] = fE[eb] - fR[ib, 0]; o["d_mean"] = fE[me].mean() - fR[mt, 0].mean()
    for P, R, ka, kb, km in (("N", z["rho_N"], ia, ib, mt), ("R", z["rho_R"][:, 0], ia, ib, mt), ("E", z["rho_E"], ea, eb, me)):
        c, fe = ent(R[[ka, kb] + list(km)]); o.update({f"C{P}_080": c[0], f"C{P}_pi2": c[1], f"C{P}_mean": c[2:].mean(), f"FEF{P}_080": fe[0], f"FEF{P}_pi2": fe[1], f"FEF{P}_mean": fe[2:].mean()})
    if "rho_E4" in z.files:
        f4 = fphi(z["rho_E4"]); o.update({"fE4_080": f4[ea], "fE4_pi2": f4[eb], "fE4_mean": f4[me].mean()})
    return {k: float(x) for k, x in o.items()}


def curves(z, bell, hx):
    """Curves on the echo grid: the three protocols, F_fix, and the two references (isolated pair, frozen neighbours)."""
    t, te = z["times"], z["times_echo"]; k = [at(t, x) for x in te]; start = pulse.PHI_PLUS if bell == "Phi+" else pulse.PLUS_PLUS
    h, Jb = z["h_field"], z["J_bond"]; Jab = float(z["J_ab"]); iso = np.zeros(len(te)); frz = np.zeros((len(te), 3))
    for j, x in enumerate(te):
        iso[j] = fphi(pulse.isolated_pair(Jab, hx, float(h[A]), float(h[B]), float(x), start)); fr = pulse.frozen_neighbours(lat, Jb, hx, h, float(x), start)
        frz[j] = [fphi(fr["N"]), fphi(fr["R"]), fphi(fr["E"])]
    d = {"t": te, "fN": fphi(z["rho_N"])[k], "fR": fphi(z["rho_R"][:, 0])[k], "fE": fphi(z["rho_E"]), "FR": ffix(z["rho_R"][:, 0])[k], "FE": ffix(z["rho_E"]), "iso": iso, "frzN": frz[:, 0], "frzR": frz[:, 1], "frzE": frz[:, 2]}
    if "rho_E4" in z.files:
        d["fE4"] = fphi(z["rho_E4"])
    return pd.DataFrame(d)


def md(df, floatfmt=".3f"):
    cols = list(df.columns); rows = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False, name=None):
        rows.append("| " + " | ".join((format(v, floatfmt) if isinstance(v, (float, np.floating)) and not (isinstance(v, float) and math.isnan(v)) else ("" if isinstance(v, float) and math.isnan(v) else str(v))) for v in r) + " |")
    return "\n".join(rows)


def part_test():
    AN.mkdir(parents=True, exist_ok=True); C = conditions(); out = []; say = out.append
    runs, crv = [], []
    for c in C:
        for bell in ("Phi+", "none"):
            for r in c["rs"]:
                z = np.load(path(bell, HX, c["W"], c["hz"], c["eta"], r), allow_pickle=True)
                runs.append({"key": c["key"], "group": c["group"], "bell": bell, "r": r, **record(z)}); cv = curves(z, bell, HX); cv.insert(0, "r", r); cv.insert(0, "bell", bell); cv.insert(0, "key", c["key"]); crv.append(cv)
    P = pd.DataFrame(runs); P.to_csv(AN / "perrun.csv", index=False); CV = pd.concat(crv, ignore_index=True)
    CV.groupby(["key", "bell", "t"], sort=False).mean(numeric_only=True).drop(columns="r").reset_index().to_csv(AN / "curves.csv", index=False)
    Bq = lambda k: P[(P.key == k) & (P.bell == "Phi+")].sort_values("r"); Kq = lambda k: P[(P.key == k) & (P.bell == "none")].sort_values("r")
    name = {c["key"]: c["name"] for c in C}; keys = [c["key"] for c in C]; verd = []

    # ---- checks
    chk = [{"check": "(i) max |f_R(ideal) - f_loc| over the runs at h_x = 0.5", "value": float(P.id_dev.max()), "tol": ID_TOL}]
    h0 = [("Phi+", 0.0, 0.0, 0.0), ("Phi+", 0.0, 0.0, 4.0), ("Phi+", 2.0, HZC, 0.0), ("none", 0.0, 0.0, 0.0)]; dv = {"R": 0.0, "E": 0.0, "N": 0.0, "id": 0.0}
    for bell, W, hz, eta in h0:
        z = np.load(path(bell, 0.0, W, hz, eta, 0), allow_pickle=True); t, te = z["times"], z["times_echo"]; prod = lambda x: np.prod(np.abs(np.cos(2 * np.outer(x, z["nb_J"]))), axis=1)
        fN, fR, fE = fphi(z["rho_N"]), fphi(z["rho_R"][:, 0]), fphi(z["rho_E"]); dv["id"] = max(dv["id"], float(np.abs(fR - z["f_loc"]).max()))
        if bell == "Phi+":
            dv["R"] = max(dv["R"], float(np.abs(1 - ffix(z["rho_R"][:, 0])).max())); dv["E"] = max(dv["E"], float(np.abs(1 - ffix(z["rho_E"])).max())); dv["N"] = max(dv["N"], float(np.abs(fN - (0.5 + 0.5 * prod(t))).max()))
        else:
            dv["R"] = max(dv["R"], float(np.abs(fR - 0.5).max())); dv["E"] = max(dv["E"], float(np.abs(fE - 0.5).max())); dv["N"] = max(dv["N"], float(np.abs(fN - (0.25 + 0.25 * prod(t))).max()))
    chk += [{"check": "(ii) h_x = 0: R returns Phi+ (1 - F_fix; Bell pair) and gives 1/2 (control)", "value": dv["R"], "tol": ID_TOL},
            {"check": "(ii) h_x = 0: E returns Phi+ (1 - F_fix; Bell pair) and gives 1/2 (control)", "value": dv["E"], "tol": ID_TOL},
            {"check": "(ii) h_x = 0: N equals (1 + prod|cos 2 J_k t|)/2 (Bell pair) and (1 + prod|cos 2 J_k t|)/4 (control)", "value": dv["N"], "tol": ID_TOL},
            {"check": "(i) max |f_R(ideal) - f_loc| over the runs at h_x = 0", "value": dv["id"], "tol": ID_TOL}]
    if MEAS.lower() != "none":
        worst, n = 0.0, 0
        for c in C:
            for bell in ("Phi+", "none"):
                for r in c["rs"]:
                    z = np.load(path(bell, HX, c["W"], c["hz"], c["eta"], r), allow_pickle=True); s = np.load(path(bell, HX, c["W"], c["hz"], c["eta"], r, MEAS), allow_pickle=True)
                    assert np.abs(z["times"] - s["times"]).max() < 1e-9; worst = max(worst, float(np.abs(z["f_loc"] - s["nb_f_loc"]).max()), float(np.abs(z["f_phi"] - s["nb_f_phi"]).max())); n += 1
        chk.append({"check": f"(iii) f_loc and f_phi against the stored neighbour read-out runs ({n} runs)", "value": worst, "tol": MEAS_TOL})
    else:
        chk.append({"check": "(iii) stored neighbour read-out runs: skipped (no counterpart for this coupling)", "value": float("nan"), "tol": MEAS_TOL})
    CK = pd.DataFrame(chk); CK["ok"] = [(True if (isinstance(v, float) and math.isnan(v)) else v <= t) for v, t in zip(CK.value, CK.tol)]; CK.to_csv(AN / "checks.csv", index=False)
    ok = bool(CK.ok.all()); say("# 펄스 판: 미리 정한 읽기\n"); say("## 점검\n"); say(md(CK, ".1e")); say("")
    say("점검 통과.\n" if ok else "**점검 실패 — 아래 읽기는 쓰지 않는다.**\n")

    # ---- (ga) phase tracking
    rows = []
    for k in keys:
        b = Bq(k)
        for Pn in ("R", "E"):
            x, y = b[f"dA_{Pn}_pi2"], b[f"dA_{Pn}_mean"]
            rows.append({"key": k, "condition": name[k], "protocol": Pn, "n": len(b), "delta_pi2": x.mean(), "se_pi2": sem(x), "label_pi2": lab_A(x.mean()), "delta_mean": y.mean(), "se_mean": sem(y), "label_mean": lab_A(y.mean())})
    RA = pd.DataFrame(rows); RA.to_csv(AN / "readA.csv", index=False)
    say("## (가) 위상을 맞춰야 하는가\n"); say(md(RA.drop(columns="key"))); say("")
    for r in RA.itertuples():
        verd += [{"reading": f"ga_{r.protocol}_pi2", "key": r.key, "value": r.delta_pi2, "label": r.label_pi2}, {"reading": f"ga_{r.protocol}_mean", "key": r.key, "value": r.delta_mean, "label": r.label_mean}]

    # ---- (na) robustness of R
    rows = []
    for k in keys:
        b = Bq(k); rows.append({"key": k, "condition": name[k], "n": len(b), **{c: b[c].mean() for c in ("loss_d1_pi2", "loss_d1_t5", "loss_e1_pi2", "loss_e1_t5", "loss_d5_pi2", "loss_d5_t5", "loss_e5_pi2", "loss_e5_t5",
                                                                                                    "lossF_d1_pi2", "lossF_d1_t5", "lossF_d5_pi2", "lossF_d5_t5")}})
    RB = pd.DataFrame(rows); RB.to_csv(AN / "readB.csv", index=False)
    say("## (나) 어긋남을 견디는가 (R)\n"); say(md(RB.drop(columns="key"))); say("")
    for tag, cols, txt in (("delta", ["loss_d1_pi2", "loss_d1_t5"], "두 구간의 어긋남 1 %"), ("eps", ["loss_e1_pi2", "loss_e1_t5"], "펄스 각도의 오차 1 %")):
        mx = float(RB[cols].max().max()); over = [name[r.key] for r in RB.itertuples() if max(getattr(r, cols[0]), getattr(r, cols[1])) > TOL_B]
        lab = "1 %의 어긋남을 견딘다" if not over else "견디지 못하는 조건이 있다"
        verd.append({"reading": f"na_{tag}", "key": "all", "value": mx, "label": lab}); say(f"- {txt}: 가장 큰 손실 {mx:.4f} → **{lab}**" + ("" if not over else " (" + "; ".join(over) + ")"))
    say("")

    # ---- (da-1) controls
    rows = []
    for k in keys:
        kq = Kq(k)
        for Pn in ("E", "R", "N"):
            v = [kq[f"f{Pn}_080"].mean(), kq[f"f{Pn}_pi2"].mean(), kq[f"f{Pn}_mean"].mean()]
            lab = ("대조군이 ½를 넘는다" if max(v) > 0.5 else "½ 아래")
            rows.append({"key": k, "condition": name[k], "protocol": Pn, "n": len(kq), "ctl_080": v[0], "ctl_pi2": v[1], "ctl_mean": v[2], "label": lab})
    C1 = pd.DataFrame(rows); C1.to_csv(AN / "readC1.csv", index=False)
    say("## (다-1) 대조군(Bell 쌍 없음)\n"); say(md(C1.drop(columns="key"))); say(""); say("N의 줄은 판정 없이 함께 적은 것이다.\n")
    for r in C1[C1.protocol.isin(["E", "R"])].itertuples():
        verd.append({"reading": f"da1_{r.protocol}", "key": r.key, "value": max(r.ctl_080, r.ctl_pi2, r.ctl_mean), "label": r.label})

    # ---- (da-2) echo against reversal, Bell pair
    rows = []
    for k in keys:
        b = Bq(k); n = len(b)
        rows.append({"key": k, "condition": name[k], "n": n, "d_pi2": b.d_pi2.mean(), "se_pi2": sem(b.d_pi2), "label_pi2": lab_C2(b.d_pi2.mean(), sem(b.d_pi2), n),
                     "d_mean": b.d_mean.mean(), "se_mean": sem(b.d_mean), "label_mean": lab_C2(b.d_mean.mean(), sem(b.d_mean), n), "fE_mean": b.fE_mean.mean(), "fR_mean": b.fR_mean.mean(), "fN_mean": b.fN_mean.mean()})
    C2 = pd.DataFrame(rows); C2.to_csv(AN / "readC2.csv", index=False)
    say("## (다-2) 보통의 echo 대 역진화 판 (Bell 쌍; d = f_E − f_R)\n"); say(md(C2.drop(columns="key"))); say("")
    for r in C2.itertuples():
        verd += [{"reading": "da2_pi2", "key": r.key, "value": r.d_pi2, "label": r.label_pi2}, {"reading": "da2_mean", "key": r.key, "value": r.d_mean, "label": r.label_mean}]

    # ---- (ra) coupling disorder + field: one echo
    rows = []
    for k in [c["key"] for c in C if c["group"] == "CDF"]:
        b, kq = Bq(k), Kq(k); n = len(b)
        for Pn in ("E", "R", "N"):
            x = b[f"f{Pn}_pi2"]; met = bool(x.mean() > 0.5 and (x > 0.5).sum() >= need(n) and kq[f"f{Pn}_pi2"].mean() < 0.5)
            lab = ("echo 하나로 되살아난다" if met else "기준을 채우지 못한다") if Pn == "E" else ("기준을 채운다" if met else "기준을 채우지 못한다")
            rows.append({"key": k, "condition": name[k], "protocol": Pn, "n": n, "bell_pi2": x.mean(), "se": sem(x), "n_above_half": int((x > 0.5).sum()), "needed": need(n), "ctl_pi2": kq[f"f{Pn}_pi2"].mean(), "met": met, "label": lab})
    RD = pd.DataFrame(rows); RD.to_csv(AN / "readD.csv", index=False)
    say("## (라) 결합이 고르지 않을 때의 echo (Jt = π/2)\n"); say(md(RD.drop(columns="key"))); say("")
    for r in RD.itertuples():
        verd.append({"reading": f"ra_{r.protocol}", "key": r.key, "value": r.bell_pi2, "label": r.label})
    V = pd.DataFrame(verd); V.to_csv(AN / "verdicts.csv", index=False)

    # ---- expectations
    g = lambda reading, key: V[(V.reading == reading) & (V.key == key)].label.iloc[0]
    ex = [("PV1", "(가) Jt = π/2에서 R은 열한 조건 가운데 아홉 이상이 '세 설정으로 충분하다'", int((V[V.reading == "ga_R_pi2"].label == "세 설정으로 충분하다").sum()) >= 9),
          ("PV2a", "(가) 시간 평균에서 R은 균일한 장 4.62에서 '위상을 맞춰야 한다'", g("ga_R_mean", "uni4.62") == "위상을 맞춰야 한다"),
          ("PV2b", "(가) 시간 평균에서 E는 균일한 장 4.62에서 '세 설정으로 충분하다'", g("ga_E_mean", "uni4.62") == "세 설정으로 충분하다"),
          ("PV3a", "(나) 두 구간의 어긋남 1 %를 견딘다", g("na_delta", "all") == "1 %의 어긋남을 견딘다"), ("PV3b", "(나) 펄스 각도의 오차 1 %를 견딘다", g("na_eps", "all") == "1 %의 어긋남을 견딘다"),
          ("PV4a", "(다-1) 무질서 없고 장이 없는 조건에서 echo의 대조군이 ½를 넘는다", g("da1_E", "uni0") == "대조군이 ½를 넘는다"),
          ("PV4b", "(다-1) R의 대조군은 열한 조건 가운데 아홉 이상이 ½ 아래", int((V[V.reading == "da1_R"].label == "½ 아래").sum()) >= 9),
          ("PV5a", "(다-2) 시간 평균: 무질서 없고 장이 없는 조건은 '역진화 판이 높다'", g("da2_mean", "uni0") == "역진화 판이 높다"),
          ("PV5b", "(다-2) 시간 평균: 결합 무질서 W = 2 + 장 4.62는 'echo가 높다'", g("da2_mean", "bondhz2") == "echo가 높다"),
          ("PV6a", "(라) 두 W 모두 E에서 'echo 하나로 되살아난다'", all(g("ra_E", k) == "echo 하나로 되살아난다" for k in ("bondhz0.5", "bondhz2"))),
          ("PV6b", "(라) N은 두 W 모두 기준을 채우지 못한다", all(g("ra_N", k) == "기준을 채우지 못한다" for k in ("bondhz0.5", "bondhz2")))]
    EX = pd.DataFrame(ex, columns=["id", "expectation", "hit"]); EX.to_csv(AN / "expectations.csv", index=False)
    say("## 사전 예상\n"); say(md(EX)); say(""); say(f"{len(EX)}개 가운데 {int(EX.hit.sum())}개가 맞았다.\n")

    # ---- tables without verdicts
    rows = []
    for k in keys:
        b, kq = Bq(k), Kq(k); row = {"key": k, "condition": name[k], "n": len(b)}
        for Pn in ("N", "R", "E"):
            for tg in ("080", "pi2", "mean"):
                row[f"f{Pn}_{tg}"] = b[f"f{Pn}_{tg}"].mean(); row[f"ctl_f{Pn}_{tg}"] = kq[f"f{Pn}_{tg}"].mean()
                df = b[f"f{Pn}_{tg}"].to_numpy() - kq[f"f{Pn}_{tg}"].to_numpy(); row[f"diff_f{Pn}_{tg}"] = df.mean(); row[f"diff_f{Pn}_{tg}_se"] = sem(df)
                row[f"C{Pn}_{tg}"] = b[f"C{Pn}_{tg}"].mean(); row[f"FEF{Pn}_{tg}"] = b[f"FEF{Pn}_{tg}"].mean(); row[f"ctl_C{Pn}_{tg}"] = kq[f"C{Pn}_{tg}"].mean(); row[f"ctl_FEF{Pn}_{tg}"] = kq[f"FEF{Pn}_{tg}"].mean()
        rows.append(row)
    pd.DataFrame(rows).to_csv(AN / "extras.csv", index=False)
    e4 = P[P.group == "U"][["key", "bell"] + [c for c in P.columns if c.startswith("fE4_")] + ["fE_080", "fE_pi2", "fE_mean", "fR_080", "fR_pi2", "fR_mean"]]; e4.to_csv(AN / "e4.csv", index=False)
    say("## 판정 없이 보고하는 표\n"); say("실행별 값 `perrun.csv`; 곡선과 기준선(고립된 쌍, 이웃을 얼린 경우) `curves.csv`; 대조군과의 차이·concurrence·fully entangled fraction `extras.csv`; 펄스 넷 `e4.csv`; 어긋남 5 %와 F_fix의 손실은 `readB.csv`의 뒤 열.\n")
    (AN / "summary.md").write_text("\n".join(out) + "\n"); print("\n".join(out)); return ok


def part_selfcheck():
    sys.path.insert(0, str(ROOT / "scripts")); import run_pulse
    times, te = run_pulse.time_grids(10.0); assert len(times) == 207 and len(te) == 56 and len(T46) == 46
    assert all(len(np.flatnonzero(np.abs(times - x) < 1e-9)) == 1 for x in list(T46) + [T_A, T_B, T_LATE]) and all(len(np.flatnonzero(np.abs(te - x) < 1e-9)) == 1 for x in list(T46) + [T_A, T_B])
    assert lab_A(0.02) == "세 설정으로 충분하다" and lab_A(0.021) == "작은 차이" and lab_A(0.05) == "위상을 맞춰야 한다" and lab_A(-0.0) == "세 설정으로 충분하다"
    assert lab_C2(0.029, float("nan"), 1) == "구별되지 않는다" and lab_C2(0.03, float("nan"), 1) == "echo가 높다" and lab_C2(-0.04, float("nan"), 1) == "역진화 판이 높다"
    assert lab_C2(0.05, 0.02, 10) == "echo가 높다" and lab_C2(-0.05, 0.02, 10) == "역진화 판이 높다" and lab_C2(0.03, 0.02, 10) == "구별되지 않는다" and lab_C2(0.0, 0.0, 10) == "구별되지 않는다" and lab_C2(0.01, 0.0, 10) == "echo가 높다"
    assert need(10) == 9 and need(2) == 2 and need(5) == 5 and need(1) == 1
    # a synthetic run: the pair stays in Phi+ in every protocol -> all fidelities 1, no differences, no losses
    T, ne = len(times), len(te); phi = np.outer(pulse.PHI_PLUS, pulse.PHI_PLUS.conj())

    class Z(dict):
        files = ["rho_E4"]

    z = Z(times=times, times_echo=te, rho_N=np.tile(phi, (T, 1, 1)), rho_R=np.tile(phi, (T, len(pulse.VARIANTS), 1, 1)), rho_E=np.tile(phi, (ne, 1, 1)), rho_E4=np.tile(phi, (ne, 1, 1)),
          f_loc=np.ones(T), f_phi=np.ones(T), norm=np.ones(T), variants=np.array(pulse.VARIANTS))
    o = record(z); assert all(abs(o[k] - 1) < 1e-12 for k in ("fN_080", "fR_pi2", "fE_mean", "FR_mean", "fE4_mean", "FEFR_mean")) and all(abs(o[k]) < 1e-12 for k in ("dA_R_mean", "dA_E_pi2", "loss_d1_pi2", "loss_e5_t5", "lossF_d5_t5", "d_mean", "id_dev"))
    assert abs(o["CN_mean"] - 1) < 1e-6
    # a phase on the coherence: f_phi unchanged, F_fix reduced by (1 - cos)/2
    rot = phi.copy(); rot[0, 3] *= np.exp(0.3j); rot[3, 0] *= np.exp(-0.3j); z["rho_R"] = np.tile(rot, (T, len(pulse.VARIANTS), 1, 1)); o = record(z)
    assert abs(o["fR_mean"] - 1) < 1e-12 and abs(o["dA_R_mean"] - (1 - np.cos(0.3)) / 2) < 1e-12 and abs(o["d_mean"]) < 1e-12
    assert len(conditions()) == 11 and sum(len(c["rs"]) for c in conditions()) == 5 + 6 * len(RS)
    print("selfcheck passed: time grids, labels, a synthetic run; conditions", len(conditions()), "realisations", RS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "test"]); a = ap.parse_args()
    if a.part == "selfcheck":
        part_selfcheck()
    else:
        sys.exit(0 if part_test() else 1)

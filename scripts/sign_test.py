"""Sign (frustration) control: coupling disorder with the signs removed (N), with only the signs kept (G), and the uniform
coupling (U), against the existing coupling-only runs (S).  Plan and expectations: report/D_sign_plan.md.
4x4, D = 8, h_x = 0.5, no on-site disorder, bond landscapes r 0..9, W = 2 and 4, Trotter step 0.025.

  python scripts/sign_test.py --part selfcheck   # the per-run code reproduces the stored values of the 20 existing S runs; design numbers
  python scripts/sign_test.py --part seen        # values known before the new runs          -> data/peps_sign/analysis/seen.csv
  python scripts/sign_test.py --part dry         # the evaluation code on stand-in numbers   -> data/peps_sign/analysis/dry/ (not results)
  python scripts/sign_test.py --part test        # the new runs                              -> perrun, groups, readings, share, uniform, verdicts, noverdict, summary
  python scripts/sign_test.py --part recheck     # trusted times of the new runs recomputed from the comparison tables with separate code

Families (plan, 2.2):  S = 1 + W u (existing);  N = |1 + W u|, Bell state Psi+ on the landscapes whose pair bond is negative in S
(frustration removed, everything else kept);  A = |1 + W u| with Phi+ on those landscapes (side check, no verdict);
G = c sign(1 + W u), c = 1.48 (W = 2), 2.45 (W = 4) (frustration kept, one size);  U = uniform c (Phi+ existing, Psi+ new).
Two quantities are read side by side: T = pair trusted time, M = mean of log10(pair error / tolerance) over 2 <= t <= 6.
Per-run quantities come from the functions of the earlier analyses (strength_test.record, curves_test.run_record; both scripts
are imported and not edited). The reading rule (4.1) and the expectations F1-F7 (4.2) are those of the plan, fixed before the runs;
they are comparisons with numbers written in advance, not statistical tests."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import curves_test as cv  # noqa: E402
import strength_test as st  # noqa: E402
from jscale_test import mse, paired  # noqa: E402
from tnent.lattice import Lattice  # noqa: E402

L, D = 4, 8
XS, PS = ROOT / "data/exact_sign", ROOT / "data/peps_sign"
OUT = PS / "analysis"
WS = (2.0, 4.0); RS = tuple(range(10)); NEG = (0, 2, 4, 5)          # NEG: landscapes whose pair bond is negative in S (checked against the stored couplings)
CU = {2.0: 1.48, 4.0: 2.45}; ETA = {2.0: 4.0, 4.0: 8.0}; CMP = {2.0: "L4a", 4.0: "L4b"}
HALF_PLAN = {("T", 2.0): 1.04, ("T", 4.0): 2.39, ("M", 2.0): 0.097, ("M", 4.0): 0.31}      # half of the matched-strength gap as printed in the plan (4.1)
NBOOT, BOOT_SEED = 10000, 2026111403
QT = ("t_tot_loop_pair", "t_evo_pair", "t_con_loop_pair", "t_tot_loop_all"); QM = ("M", "M_evo", "M_con", "M_all", "Tbar")
FAM_LABEL = {"S": "S: 1 + W u (existing)", "N": "N: |1 + W u|, frustration removed", "A": "A: |1 + W u| with Phi+ kept (side check)", "G": "G: c sign(1 + W u)",
             "Uphi": "U: uniform c, Phi+ (existing)", "Upsi": "U: uniform c, Psi+"}


# ---------------------------------------------------------------- files of the new runs
def tag(mode, W):
    return {"abs": f"_W{W:g}abs", "sign": f"_W{W:g}sgn{CU[W]:g}", "uniform": ""}[mode]


def paths(mode, W, r, bell):
    J = CU[W] if mode == "uniform" else 1.0; name = f"eta0_r{r:04d}"
    xd = f"L{L}_hx{{}}_J{J:g}_{bell}{tag(mode, W)}"; pdir = f"L{L}_hx0.5_J{J:g}_{bell}{tag(mode, W)}_D{D}_dt0.025_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": XS / xd.format("0.5") / f"{name}.npz", "exact0": XS / xd.format("0") / f"{name}.npz"}


def new_runs():
    out = []
    for W in WS:
        out += [{"fam": "N", "W": W, "r": r, "mode": "abs", "bell": "Psi+" if r in NEG else "Phi+"} for r in RS]
        out += [{"fam": "A", "W": W, "r": r, "mode": "abs", "bell": "Phi+"} for r in NEG]
        out += [{"fam": "G", "W": W, "r": r, "mode": "sign", "bell": "Phi+"} for r in RS]
        out.append({"fam": "Upsi", "W": W, "r": 0, "mode": "uniform", "bell": "Psi+"})
    return out


def couplings_S(W, r):
    z = np.load(st.paths_new(W, r)["peps"]); return np.asarray(z["J_bond"], float)


def expected_couplings(run):
    if run["mode"] == "uniform":
        return np.full(24, CU[run["W"]])
    J = couplings_S(run["W"], run["r"])
    return np.abs(J) if run["mode"] == "abs" else CU[run["W"]] * np.where(J < 0, -1.0, 1.0)


def curve_metrics(csv):
    rec = cv.run_record(csv)[0]
    return {k: float(rec[k]) for k in QM} | {"T_scale1": float(rec["T_scale1"]), "n_undef_window": int(rec["n_undef_window"])}


def record_new(run, lat):
    """One new run -> the quantities of the earlier analyses plus the curve summaries; the couplings and the Bell state are checked."""
    p = paths(run["mode"], run["W"], run["r"], run["bell"])
    Pz, E = np.load(p["peps"]), np.load(p["exact"]); Jx = expected_couplings(run)
    assert np.allclose(Pz["J_bond"], Jx) and np.allclose(E["J_bond"], Jx), run
    import json
    meta = json.loads(str(Pz["meta"])); assert meta["bell"] == run["bell"] and float(meta["eta"]) == 0.0 and int(meta["D"]) == D, run
    rec = st.record(p, run["W"], run["r"], lat)
    rec.update(fam=run["fam"], mode=run["mode"], bell=run["bell"], **curve_metrics(p["csv"]))
    assert abs(rec["T_scale1"] - rec["t_tot_loop_pair"]) < 1e-9, run        # two implementations of the pair trusted time agree
    return rec


# ---------------------------------------------------------------- values that exist before the new runs
def known():
    sp = pd.read_csv(ROOT / "data/peps_strength/analysis/perrun.csv"); K = {}
    S = sp[sp.W.isin(WS)].copy(); S["fam"] = "S"
    cm = pd.DataFrame([{"W": W, "r": r, **curve_metrics(cv.f4_c(W, r))} for W in WS for r in RS])
    S = S.merge(cm, on=["W", "r"], validate="one_to_one"); assert len(S) == 20 and np.allclose(S.T_scale1, S.t_tot_loop_pair)
    K["S"] = S.sort_values(["W", "r"]).reset_index(drop=True)
    C = pd.read_csv(ROOT / "data/review_20261114/curves_perrun.csv")
    for W in WS:                                               # the curve table of the earlier analysis holds the same M for S
        a = C[(C.comparison == CMP[W]) & (C.role == "Tc")].sort_values("r").M.values; b = K["S"][np.isclose(K["S"].W, W)].M.values
        assert np.abs(a - b).max() < 1e-12
    T1 = C[(C.role == "T1") & C.comparison.isin(list(CMP.values()))].copy(); T1["W"] = T1.comparison.map({v: k for k, v in CMP.items()})
    K["T1"] = T1[["W", "r", "T_scale1", "M"]].rename(columns={"T_scale1": "t_tot_loop_pair"}).sort_values(["W", "r"]).reset_index(drop=True)      # detuning of the same strength, J = 1
    assert len(K["T1"]) == 20
    jp = pd.read_csv(ROOT / "data/peps_jscale/analysis/perrun.csv"); rows = []
    for W in WS:                                               # no disorder at the uniform coupling c, Phi+
        x = jp[(jp.bundle == "c0") & np.isclose(jp.J, CU[W])]; assert len(x) == 1
        rows.append({"W": W, "r": 0, "fam": "Uphi", **{q: float(x[q].iloc[0]) for q in QT}, **curve_metrics(cv.f4_u(CU[W], 0.0, 0))})
    K["Uphi"] = pd.DataFrame(rows); assert np.allclose(K["Uphi"].T_scale1, K["Uphi"].t_tot_loop_pair)
    K["design"] = pd.read_csv(PS / "design/landscapes.csv")
    return K


def half_gap(K, W):
    s, o = K["S"][np.isclose(K["S"].W, W)], K["T1"][np.isclose(K["T1"].W, W)]
    hT = float(o.t_tot_loop_pair.mean() - s.t_tot_loop_pair.mean()) / 2; hM = float(s.M.mean() - o.M.mean()) / 2
    assert abs(hT - HALF_PLAN[("T", W)]) < 0.006 and abs(hM - HALF_PLAN[("M", W)]) < 0.006, (W, hT, hM)      # the thresholds printed in the plan
    return hT, hM


# ---------------------------------------------------------------- the reading rule of the plan (4.1)
def read1(d, half):
    """(1): d = same-landscape differences, positive when removing the frustration helps; half = half of the matched-strength gap."""
    m, s, lo, hi = paired(d); shortens = bool(m > 0 and m >= 2 * s); notexp = bool(hi < half)
    lab = ("frustration shortens, below half the gap" if (shortens and notexp) else "frustration shortens" if shortens
           else "not explained by frustration" if notexp else "undecided")
    return {"mean": m, "se": s, "ci_lo": lo, "ci_hi": hi, "half_gap": half, "shortens": shortens, "below_half_gap": notexp, "label": lab, "d_min": float(np.min(d)), "d_max": float(np.max(d))}


def share_boot(xn, xs, x1, rng):
    """s = (mean x_N - mean x_S) / (mean x_1 - mean x_S) for 'longer is better' x; bond landscapes (N and S together) and
    on-site landscapes (x_1) are resampled separately; resamples with a non-positive denominator are left out and counted."""
    xn, xs, x1 = (np.asarray(v, float) for v in (xn, xs, x1)); n, m = len(xs), len(x1)
    s0 = float((xn.mean() - xs.mean()) / (x1.mean() - xs.mean()))
    i = rng.integers(0, n, (NBOOT, n)); j = rng.integers(0, m, (NBOOT, m))
    num = xn[i].mean(1) - xs[i].mean(1); den = x1[j].mean(1) - xs[i].mean(1); ok = den > 0
    return {"s": s0, "s_ci_lo": float(np.quantile(num[ok] / den[ok], 0.025)), "s_ci_hi": float(np.quantile(num[ok] / den[ok], 0.975)), "boot_nonpositive_denominator": int((~ok).sum())}


def one_sample(d):
    m, s, lo, hi = paired(d)
    return {"mean": m, "se": s, "ci_lo": lo, "ci_hi": hi, "differs": bool(abs(m) >= 2 * s), "d_min": float(np.min(d)), "d_max": float(np.max(d))}


def evaluate(K, new, out, title):
    """K: known tables; new: per-run table of the new runs (families N, A, G, Upsi). Writes the tables and the summary."""
    out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(BOOT_SEED)
    fam = lambda f, W: (K[f] if f in K else new[new.fam == f]).pipe(lambda x: x[np.isclose(x.W, W)]).sort_values("r")
    allr = pd.concat([K["S"], new, K["Uphi"]], ignore_index=True)
    rows = []
    for f in ("S", "N", "A", "G", "Uphi", "Upsi"):
        for W in WS:
            g = allr[(allr.fam == f) & np.isclose(allr.W, W)]; row = {"family": f, "label": FAM_LABEL[f], "W": W, "n": len(g)}
            if "cens_tot_loop_pair" in g and g.cens_tot_loop_pair.notna().all():
                row["never_fail"] = int(g.cens_tot_loop_pair.astype(str).str.lower().eq("true").sum())
            for q in QT + QM:
                row[q], row[q + "_se"] = mse(g[q])
            for nm in ("R0", "primary"):
                if f"late_{nm}" in g and g[f"late_{nm}"].notna().all():
                    row[f"late_{nm}"] = int(g[f"late_{nm}"].astype(str).str.lower().eq("true").sum())
            rows.append(row)
    G = pd.DataFrame(rows); G.to_csv(out / "groups.csv", index=False)
    R, SH, UN, NV = [], [], [], []
    for W in WS:
        s, n, g, o = fam("S", W), fam("N", W), fam("G", W), fam("T1", W)
        assert list(s.r) == list(RS) and list(n.r) == list(RS) and list(g.r) == list(RS) and len(o) == 10, W
        hT, hM = half_gap(K, W)
        rT = read1(n.t_tot_loop_pair.values - s.t_tot_loop_pair.values, hT); rM = read1(s.M.values - n.M.values, hM)
        both = rT["label"] if rT["label"] == rM["label"] else "T and M differ"
        R.append({"W": W, "quantity": "T", **rT, "combined": both}); R.append({"W": W, "quantity": "M", **rM, "combined": both})
        SH.append({"W": W, "quantity": "T", **share_boot(n.t_tot_loop_pair.values, s.t_tot_loop_pair.values, o.t_tot_loop_pair.values, rng)})
        SH.append({"W": W, "quantity": "M", **share_boot(-n.M.values, -s.M.values, -o.M.values, rng)})
        up, uf = fam("Upsi", W), fam("Uphi", W); assert len(up) == 1 and len(uf) == 1
        ref = lambda q: np.array([float(up[q].iloc[0]) if r in NEG else float(uf[q].iloc[0]) for r in RS])
        UN.append({"W": W, "c": CU[W], "quantity": "T", "U_phi": float(uf.t_tot_loop_pair.iloc[0]), "U_psi": float(up.t_tot_loop_pair.iloc[0]), **one_sample(ref("t_tot_loop_pair") - g.t_tot_loop_pair.values)})
        UN.append({"W": W, "c": CU[W], "quantity": "M", "U_phi": float(uf.M.iloc[0]), "U_psi": float(up.M.iloc[0]), **one_sample(g.M.values - ref("M"))})
        # reported without a verdict
        for q in QT[1:] + ("Tbar",):
            m, se, lo, hi = paired(n[q].values - s[q].values); NV.append({"W": W, "comparison": "N minus S (same bond landscape)", "quantity": q, "mean": m, "se": se, "ci_lo": lo, "ci_hi": hi})
        for q in ("M_evo", "M_con", "M_all"):
            m, se, lo, hi = paired(s[q].values - n[q].values); NV.append({"W": W, "comparison": "S minus N (same bond landscape; positive: larger error with frustration)", "quantity": q, "mean": m, "se": se, "ci_lo": lo, "ci_hi": hi})
        for q in ("t_tot_loop_pair", "M"):
            m, se, lo, hi = paired(s[q].values - g[q].values); NV.append({"W": W, "comparison": "S minus G (same signs: spread sizes minus one size)", "quantity": q, "mean": m, "se": se, "ci_lo": lo, "ci_hi": hi})
            m, se, lo, hi = paired(n[q].values - ref(q)); NV.append({"W": W, "comparison": "N minus U (no frustration: spread sizes minus one size)", "quantity": q, "mean": m, "se": se, "ci_lo": lo, "ci_hi": hi})
        a = fam("A", W); nn = n[n.r.isin(NEG)]; assert list(a.r) == list(NEG) and list(nn.r) == list(NEG)
        for q in ("t_tot_loop_pair", "M"):
            m, se, lo, hi = paired(a[q].values - nn[q].values); NV.append({"W": W, "comparison": "A minus N on the four landscapes with a negative pair bond (Phi+ kept minus Psi+)", "quantity": q, "mean": m, "se": se, "ci_lo": lo, "ci_hi": hi})
            NV.append({"W": W, "comparison": "U with Psi+ minus U with Phi+ (single runs)", "quantity": q, "mean": float(up[q].iloc[0] - uf[q].iloc[0])})
        fr = K["design"][np.isclose(K["design"].W, W)].sort_values("r").frustrated_plaquettes.values
        for q, d in (("t_tot_loop_pair", n.t_tot_loop_pair.values - s.t_tot_loop_pair.values), ("M", s.M.values - n.M.values)):
            rho = float(stats.spearmanr(fr, d)[0]) if np.std(d) > 0 else float("nan")
            NV.append({"W": W, "comparison": "rank correlation: frustrated plaquettes of S against the gain from removing them", "quantity": q, "mean": rho})
    R, SH, UN, NV = (pd.DataFrame(x) for x in (R, SH, UN, NV))
    R.to_csv(out / "readings.csv", index=False); SH.to_csv(out / "share.csv", index=False); UN.to_csv(out / "uniform.csv", index=False); NV.to_csv(out / "noverdict.csv", index=False)
    new.to_csv(out / "perrun.csv", index=False)
    # expectations of the plan (4.2)
    rd = lambda W, q: R[np.isclose(R.W, W) & (R.quantity == q)].iloc[0]; sh = lambda W, q: SH[np.isclose(SH.W, W) & (SH.quantity == q)].iloc[0]
    un = lambda W, q: UN[np.isclose(UN.W, W) & (UN.quantity == q)].iloc[0]; gr = lambda f, W: G[(G.family == f) & np.isclose(G.W, W)].iloc[0]
    fmt = lambda v: f"{v:+.2f}"
    f1 = [float(rd(W, "T")["mean"]) < float(rd(W, "T")["half_gap"]) for W in WS]
    f2 = [bool(rd(W, "M")["below_half_gap"]) and not bool(rd(W, "M")["shortens"]) for W in WS]
    f3 = [float(sh(W, "T")["s"]) < 0.3 for W in WS]
    nf = [int(gr("N", W)["never_fail"]) for W in WS]
    f5 = [abs(float(un(W, "T")["mean"])) < 1.0 for W in WS]
    side = pd.concat([fam("A", W).t_tot_loop_pair.reset_index(drop=True) - fam("N", W)[fam("N", W).r.isin(NEG)].t_tot_loop_pair.reset_index(drop=True) for W in WS]); assert len(side) == 2 * len(NEG)
    late_p = int(new.late_primary.astype(str).str.lower().eq("true").sum()); late_0 = int(new.late_R0.astype(str).str.lower().eq("true").sum())
    V = [("F1", "T: the mean of T_N - T_S is below half of the matched-strength gap at both W (point estimates)",
          "; ".join(f"W = {W:g}: {fmt(rd(W, 'T')['mean'])} against {rd(W, 'T')['half_gap']:.2f}" for W in WS), all(f1)),
         ("F2", "M: the reading is 'not explained by frustration' at both W", "; ".join(f"W = {W:g}: {rd(W, 'M')['label']} ({fmt(rd(W, 'M')['mean'])} ± {rd(W, 'M')['se']:.3f}, upper end {fmt(rd(W, 'M')['ci_hi'])} against {rd(W, 'M')['half_gap']:.3f})" for W in WS), all(f2)),
         ("F3", "share s (T) below 0.3 at both W (point estimates)", "; ".join(f"W = {W:g}: {sh(W, 'T')['s']:.2f} [{sh(W, 'T')['s_ci_lo']:.2f}, {sh(W, 'T')['s_ci_hi']:.2f}]" for W in WS), all(f3)),
         ("F4", "runs of N that never fail: none at W = 2, at most one at W = 4", f"W = 2: {nf[0]}, W = 4: {nf[1]}", nf[0] == 0 and nf[1] <= 1),
         ("F5", "(3): the mean of T_U - T_G is below 1.0 in absolute value at both sizes", "; ".join(f"c = {CU[W]:g}: {fmt(un(W, 'T')['mean'])} ± {un(W, 'T')['se']:.2f}" for W in WS), all(f5)),
         ("F6", "side check: the mean difference of the pair trusted time, Phi+ kept minus Psi+, over the eight runs is below 1.0 in absolute value", f"{fmt(float(side.mean()))} (from {fmt(float(side.min()))} to {fmt(float(side.max()))})", abs(float(side.mean())) < 1.0),
         ("F7", f"the three-indicator rule is late in at most 3 of the {len(new)} new runs", f"three-indicator rule {late_p}, rule of Result 5 {late_0}", late_p <= 3)]
    V = pd.DataFrame(V, columns=["id", "expectation", "observed", "holds"]); V.to_csv(out / "verdicts.csv", index=False)
    both_ne = all(rd(W, "T")["combined"] == "not explained by frustration" for W in WS)
    both_sh = all(rd(W, "T")["combined"] in ("frustration shortens", "frustration shortens, below half the gap") for W in WS) and all(float(sh(W, "T")["s"]) >= 0.5 for W in WS)
    sentence = ("'not explained by frustration' at both W in T and M: the first sentence of the plan is allowed" if both_ne
                else "'frustration shortens' at both W with s >= 0.5: the second sentence of the plan is allowed" if both_sh else "neither sentence of the plan applies: itemised verdicts only")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 120)
    txt = [f"# {title}", "", "Reading (1), frustration: " + "; ".join(f"W = {W:g}: T '{rd(W, 'T')['label']}', M '{rd(W, 'M')['label']}' -> **{rd(W, 'T')['combined']}**" for W in WS) + ".", sentence + ".", "",
           "## (1) Same-landscape differences (positive: removing the frustration helps)", "", "```", R.round(4).to_string(index=False), "```", "",
           "## (2) Share of the matched-strength gap explained by the frustration", "", "```", SH.round(3).to_string(index=False), "```", "",
           "## (3) Frustration at one coupling size: U minus G for T, G minus U for M (positive: frustration hurts)", "", "```", UN.round(4).to_string(index=False), "```", "",
           "## Expectations", "", "```", V.to_string(index=False), "```", "",
           "## Group means", "", "```", G.round(3).to_string(index=False), "```", "",
           "## Reported without a verdict", "", "```", NV.round(3).to_string(index=False), "```", ""]
    (out / "summary.md").write_text("\n".join(txt)); print("\n".join(txt))
    return R, SH, UN, V, G


# ---------------------------------------------------------------- parts
def part_selfcheck():
    lat = Lattice(L); K = known(); sp = pd.read_csv(ROOT / "data/peps_strength/analysis/perrun.csv"); worst = 0.0
    for W in WS:
        for r in RS:
            rec = st.record(st.paths_new(W, r), W, r, lat); x = sp[np.isclose(sp.W, W) & (sp.r == r)].iloc[0]
            for q in QT + ("A", "t_primary", "t_R0"):
                worst = max(worst, abs(float(rec[q]) - float(x[q])))
    des = K["design"]; neg = {W: tuple(int(r) for r in des[np.isclose(des.W, W) & des.pair_bond_negative].r) for W in WS}
    assert neg[2.0] == NEG and neg[4.0] == NEG, neg
    for W in WS:                                               # the stored couplings give the same signs as the design table
        for r in RS:
            J = couplings_S(W, r); d = des[np.isclose(des.W, W) & (des.r == r)].iloc[0]; assert int((J < 0).sum()) == int(d.n_negative)
    for W in WS:
        half_gap(K, W)
    print(f"selfcheck: 20 existing coupling-only runs recomputed with the per-run code, largest difference from the stored values {worst:.2e}; "
          f"pair bond negative on landscapes {NEG} at both W; half gaps of the plan reproduced; {len(new_runs())} new runs planned")
    assert worst < 1e-9


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True); K = known(); rows = []
    for W in WS:
        s, o, u = K["S"][np.isclose(K["S"].W, W)], K["T1"][np.isclose(K["T1"].W, W)], K["Uphi"][np.isclose(K["Uphi"].W, W)]
        hT, hM = half_gap(K, W)
        rows.append({"W": W, "T_S": s.t_tot_loop_pair.mean(), "T_S_se": mse(s.t_tot_loop_pair)[1], "M_S": s.M.mean(), "M_S_se": mse(s.M)[1], "T_1": o.t_tot_loop_pair.mean(), "M_1": o.M.mean(),
                     "T_U_phi": float(u.t_tot_loop_pair.iloc[0]), "M_U_phi": float(u.M.iloc[0]), "half_gap_T": hT, "half_gap_M": hM})
    T = pd.DataFrame(rows); T.to_csv(OUT / "seen.csv", index=False); print(T.round(4).to_string(index=False))


def part_dry():
    """Stand-in numbers for the new runs (S shifted by fixed amounts plus fixed noise): only to exercise the evaluation code and to
    inspect the values of the verdict lines. Not results."""
    K = known(); rng = np.random.default_rng(5); rows = []
    for run in new_runs():
        W, r = run["W"], run["r"]
        if run["fam"] == "Upsi":
            base = K["Uphi"][np.isclose(K["Uphi"].W, W)].iloc[0]; shift_T, shift_M = 0.10, -0.01
        else:
            base = K["S"][np.isclose(K["S"].W, W) & (K["S"].r == r)].iloc[0]
            shift_T, shift_M = {"N": (0.30, -0.020), "A": (0.50, -0.030), "G": (0.20, 0.010)}[run["fam"]]
        rec = {"fam": run["fam"], "W": W, "r": r, "mode": run["mode"], "bell": run["bell"]}
        for q in QT + ("Tbar",):
            rec[q] = float(base[q]) + shift_T + 0.05 * rng.standard_normal()
        for q in ("M", "M_evo", "M_con", "M_all"):
            rec[q] = float(base[q]) + shift_M + 0.005 * rng.standard_normal()
        rec.update(cens_tot_loop_pair=False, late_primary=(run["fam"] == "G" and r == 3 and W == 4.0), late_R0=(run["fam"] == "G" and r in (3, 7)))
        rows.append(rec)
    new = pd.DataFrame(rows)
    evaluate(K, new, OUT / "dry", "DRY RUN on stand-in numbers (not results)")
    n2 = new[(new.fam == "N") & np.isclose(new.W, 2.0)].sort_values("r"); s2 = K["S"][np.isclose(K["S"].W, 2.0)].sort_values("r")
    print("\ncheck by hand, W = 2: mean of T_N - T_S", round(float((n2.t_tot_loop_pair.values - s2.t_tot_loop_pair.values).mean()), 4), "| mean of M_S - M_N", round(float((s2.M.values - n2.M.values).mean()), 4),
          "| late_primary in the stand-in table", int(new.late_primary.sum()), "| late_R0", int(new.late_R0.sum()))


def part_test():
    lat = Lattice(L); K = known()
    new = pd.DataFrame([record_new(run, lat) for run in new_runs()])
    des = K["design"][["W", "r", "frustrated_plaquettes", "n_negative"]].rename(columns={"n_negative": "n_negative_in_S", "frustrated_plaquettes": "frustrated_plaquettes_in_S"})
    new = new.merge(des, on=["W", "r"], how="left")
    evaluate(K, new, OUT, "Sign (frustration) control: results (scripts/sign_test.py --part test)")


def part_recheck():
    """Pair trusted time and trusted time with the 3- and 4-site regions of every new run from the comparison table, with the
    first-passage code of curves_test.py (independent of the code path of the per-run records)."""
    per = pd.read_csv(OUT / "perrun.csv"); worst = 0.0
    for x in per.itertuples():
        fr = pd.read_csv(paths(x.mode, float(x.W), int(x.r), x.bell)["csv"]).sort_values("t")
        worst = max(worst, abs(cv.first_passage(fr, cv.PAIR, 1.0)[0] - x.t_tot_loop_pair), abs(cv.first_passage(fr, cv.ALL, 1.0)[0] - x.t_tot_loop_all))
    pd.DataFrame([{"n_runs": len(per), "max_abs_difference": worst}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(per)} runs, two trusted times each, largest difference from perrun.csv {worst:.2e}"); assert worst < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["selfcheck", "seen", "dry", "test", "recheck"]); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[a.part]()

#!/usr/bin/env python
"""Does the abrupt failure episode occur on the 5x5 lattice at small bond dimension? 5x5, no disorder, uniform coupling 1, uniform field
3.46, 4, 4.5, 4.62 at bond dimension 4, 5, 6, 7 (Trotter step 0.025; no dense state). On 4x4 it occurs at bond dimension 4 (fields 4.5, 4.62)
and not at 5 to 8. (plan: report/D_hzl5_plan.md; results: report/D_hzl5.md)

  python scripts/hzl5_test.py --part selfcheck   # the 5x5 loader on existing tables reproduces stored values; planned runs; exact references
  python scripts/hzl5_test.py --part seen        # what is known before the runs -> data/peps_hzl5/analysis/seen_L5.csv, seen_L4.csv
  python scripts/hzl5_test.py --part dry         # stand-in classifications through the sentence and the expectations (not results)
  python scripts/hzl5_test.py --part test        # the new runs -> data/peps_hzl5/analysis/{perrun,sentence,verdicts,intervals}.csv, summary.md
  python scripts/hzl5_test.py --part recheck     # trusted times of the new runs recomputed with the helper of the earlier analyses -> recheck.csv

The per-run criterion is the one of the previous calculations (scripts/hzbd_test.classify, imported, not edited): e(t) = normalised pair error of
the loop-corrected state against the exact state; J = the largest e at an output time that directly follows a passing output time (0 if the run
never fails; an undefined loop-corrected state counts as e = 50);
  abrupt episode present : J >= 10        absent : J < 3        unclear : otherwise
The 5x5 runs carry no dense state, so the contraction error and the evolution error are not separated; the comparison tables are read with a
loader that needs only the loop-corrected columns. A run of the plan that did not finish is labelled 'missing'. The sentence and the expectations
LB1-LB7 are those of the plan; this script is frozen with it."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import hzbd_test as hb  # noqa: E402  (classify, intervals; the 4x4 runs; frozen)

cv, js, load_run, RULE_NAMES = hb.cv, hb.js, hb.load_run, hb.RULE_NAMES
XS_OLD, XS, PS = ROOT / "data/exact_hzrob", ROOT / "data/exact_hzl5", ROOT / "data/peps_hzl5"; OUT = PS / "analysis"
DS = (4, 5, 6, 7); D_HIGH = (5, 6, 7)
HZ = hb.HZ; HZ_NEW_EXACT = (4.0, 4.5)                          # 5x5 exact references: 3.46 and 4.62 exist (data/exact_hzrob), 4 and 4.5 are new
HZ_OLD5 = (0.58, 2.31, 3.46, 4.62)                             # the existing 5x5 runs at bond dimension 8
N_NEW = len(DS) * len(HZ)
PI2 = np.pi / 2; NEAR = 0.30
LB6_MIN, LB7_MAX = 9, 1


# ---------------------------------------------------------------- files
def exact5(hz):
    root = XS if any(np.isclose(hz, v) for v in HZ_NEW_EXACT) else XS_OLD
    return root / f"L5_hx0.5_J1_Phi+_hz{hz:g}" / "eta0_r0000.npz"


def paths_new(D, hz):
    name = "eta0_r0000"; pdir = f"L5_hx0.5_J1_Phi+_hz{hz:g}_D{D}_dt0.025_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": exact5(hz)}


def csv_old5(hz):
    return ROOT / "data/peps_hzrob/compare" / f"L5_hx0.5_J1_Phi+_hz{hz:g}_D8_dt0.025_g8_eta0_r0000.csv"


def all_new_files():
    return [paths_new(D, hz)["peps"] for D in DS for hz in HZ]


def check_run(p, D, hz):
    """The files are the intended run: 5x5, bond dimension, Trotter step 0.025, transverse field, Bell state, coupling 1, no disorder, the field h_z on every site, output times."""
    Pz, E = np.load(p["peps"]), np.load(p["exact"]); meta = json.loads(str(Pz["meta"])); mE = json.loads(str(E["meta"])); what = (D, hz)
    assert int(meta["L"]) == 5 and int(mE["L"]) == 5 and int(meta["D"]) == D and abs(float(meta["dt"]) - 0.025) < 1e-12 and float(meta["hx"]) == 0.5 and meta["bell"] == "Phi+" and mE["bell"] == "Phi+", what
    assert float(meta["eta"]) == 0.0 and int(meta["r"]) == 0 and abs(float(meta.get("hz", 0.0)) - hz) < 1e-12 and abs(float(mE.get("hz", 0.0)) - hz) < 1e-12 and float(meta.get("bond_W", 0.0)) == 0.0, what
    assert np.allclose(Pz["J_bond"], 1.0) and (("J_bond" not in E.files) or np.allclose(E["J_bond"], 1.0)), what
    assert len(E["eta_field"]) == 25 and np.allclose(E["eta_field"], hz) and np.allclose(Pz["eta_field"], hz) and np.allclose(Pz["times"], E["times"]), what


# ---------------------------------------------------------------- per-run values (tables with or without a dense state)
def load5(csv):
    g = pd.read_csv(csv).sort_values("t").reset_index(drop=True); t = g.t.values.astype(float)
    assert len(t) == 201 and abs(t[0]) < 1e-12 and abs(t[-1] - 10.0) < 1e-9 and np.allclose(np.diff(t), 0.05), csv
    with np.errstate(invalid="ignore"):
        e = np.maximum(np.abs(g.td_looptot_pair.values.astype(float)) / cv.TD_TOL, np.abs(g.loop_dfef_ab.values.astype(float)) / cv.F_TOL)     # NaN if the loop-corrected state is undefined
    return g, t, e


def curve5(csv):
    g, t, e = load5(csv); L, u, _fl = cv.logerr(e); w = cv.window(t, 2.0, 6.0); x = np.where(u, cv.E_UNDEF, e)
    T, never = cv.first_passage(g, cv.PAIR, 1.0); Ta, nall = cv.first_passage(g, cv.ALL, 1.0); Ts = [cv.first_passage(g, cv.PAIR, s)[0] for s in cv.LEVELS]
    return {"T": float(T), "never": bool(never), "T_all": float(Ta), "never_all": bool(nall), "Tbar": float(np.mean(Ts)), "M": float(L[w].mean()), "e_max": float(x.max()), "t_e_max": float(t[int(x.argmax())]), "n_undef": int(u.sum())}


def episode5(csv):
    """The criterion for one run, its abrupt episodes and all the times at which the pair criterion fails; internal indicators at the start of the first episode."""
    g, t, e = load5(csv); label, J, k, fl, x, ok = hb.classify(e)
    rec = {"label": label, "jump_after": J, "t_jump": float(t[k]) if k >= 0 else np.nan, "e_before_jump": float(x[k - 1]) if k >= 0 else np.nan, "n_fail_intervals": len(fl), "n_pass": int(ok.sum()), "n_times": len(t)}
    ep = [(a, b) for a, b in fl if a > 0 and x[a] >= hb.TH_PRESENT]; rec["n_episodes"] = len(ep)
    if ep:
        inside = np.zeros(len(t), bool); offs = []
        for a, b in ep:
            inside[a:b + 1] = True; offs.append(float(t[a] - np.round(t[a] / PI2) * PI2))
        i, j = ep[0]; m = int(np.round(t[i] / PI2)); col = lambda c_, q: float(g[c_].values[q]) if c_ in g.columns else np.nan
        rec.update(ep_start=float(t[i]), ep_end=float(t[j]), ep_len=int(j - i + 1), recovers=bool(j < len(t) - 1), e_before=float(x[i - 1]), e_start=float(x[i]), e_max_in=float(x[inside].max()),
                   start_offset_from_half_pi=offs[0], start_multiple_of_half_pi=m, largest_abs_offset=float(max(abs(o) for o in offs)), starts_near_revival=bool(all(abs(o) <= NEAR for o in offs)),
                   fails_outside_episodes=bool((~ok & ~inside).any()), n_fail_outside=int((~ok & ~inside).sum()), bploop_before=abs(col("td_bploop_pair", i - 1)), bploop_start=abs(col("td_bploop_pair", i)),
                   bp_iter_before=col("bp_iterations", i - 1), bp_iter_start=col("bp_iterations", i), trunc_cum_before=col("trunc_cum", i - 1))
    return rec, [(float(t[a]), float(t[b]), float(x[a:b + 1].max())) for a, b in ep], [(float(t[a]), float(t[b]), float(x[a:b + 1].max())) for a, b in fl]


def record_ref4(D, hz):
    """The 4x4 run of the same cell at Trotter step 0.025 (previous calculations)."""
    csv = hb.csv_of(D, hz); rec = {"L": 4, "D": D, "hz": hz, "status": "existing", **curve5(csv)}; ep, _, _ = episode5(csv); rec.update(ep)
    return rec


def record_old5(hz):
    csv = csv_old5(hz); rec = {"L": 5, "D": 8, "hz": hz, "status": "existing", **curve5(csv)}; ep, epi, fli = episode5(csv); rec.update(ep)
    return rec, epi, fli


def record_new(D, hz):
    p = paths_new(D, hz); ref = record_ref4(D, hz)
    base = {"L": 5, "D": D, "hz": hz, "status": "new", "label_L4": ref["label"], "T_L4": ref["T"], "never_L4": ref["never"], "jump_L4": ref["jump_after"], "Tbar_L4": ref["Tbar"], "T_all_L4": ref["T_all"]}
    if not (p["peps"].exists() and p["csv"].exists()):
        return {**base, "label": "missing"}, [], []
    rec = {**base, **curve5(p["csv"])}; ep, epi, fli = episode5(p["csv"]); rec.update(ep); check_run(p, D, hz); run, _ = load_run(p["peps"], 5, D, 0.0, 0)
    for nm, _lab in RULE_NAMES:
        tr = float(run[f"t_{nm}"]); rec[f"t_{nm}"] = tr; rec[f"late_{nm}"] = bool(tr > rec["T"] + 1e-9); rec[f"margin_{nm}"] = rec["T"] - tr
    rec.update(wall_hours=float(run["wall_hours"]), n_loop_failed_any=int(run["n_loop_failed_any"]), n_bp_unconverged=int(run["n_bp_unconverged"]), max_bond=int(run["max_bond"]))
    return rec, epi, fli


def table_new():
    rows, iv = [], []
    for D in DS:
        for hz in HZ:
            rec, epi, fli = record_new(D, hz); rows.append(rec)
            iv += [{"L": 5, "D": D, "hz": hz, "kind": "abrupt episode (entered from a passing output time with an error >= 10)", "from": a, "to": b, "largest_normalised_error": m} for a, b, m in epi]
            iv += [{"L": 5, "D": D, "hz": hz, "kind": "pair criterion violated", "from": a, "to": b, "largest_normalised_error": m} for a, b, m in fli]
    return pd.DataFrame(rows), pd.DataFrame(iv, columns=["L", "D", "hz", "kind", "from", "to", "largest_normalised_error"])


# ---------------------------------------------------------------- the reading of the plan
def sentence(cls):
    """cls: {(D, hz): label} of the sixteen 5x5 runs. Returns (key, text)."""
    bad = sorted(k for k, v in cls.items() if v not in ("present", "absent"))
    if bad:
        return "per cell", "per cell: " + ", ".join(f"D = {D}, field {hz:g} {cls[(D, hz)]}" for D, hz in bad)
    has = {D: any(cls[(D, hz)] == "present" for hz in HZ) for D in DS}; hi = [D for D in D_HIGH if has[D]]
    if not hi:
        if has[4]:
            return "like4x4", "S4: on 5x5 too the abrupt failure episode occurs at bond dimension 4 and in none of the twelve runs at bond dimension 5 to 7"
        return "none", "S0: on 5x5 none of the sixteen runs at bond dimension 4 to 7 has an abrupt failure episode (on 4x4 it occurs at bond dimension 4)"
    d = max(hi)
    if all(has[D] for D in DS if D <= d):
        return f"upto{d}", f"S{d}: on 5x5 an abrupt failure episode occurs at every bond dimension from 4 to {d}" + (" and at none above (6, 7)" if d == 5 else (" and not at 7" if d == 6 else "")) + "; on 4x4 it occurs at bond dimension 4 only"
    return "not monotone", "not monotone in the bond dimension: per cell"


def verdicts(N):
    g = lambda D, hz: N[(N.D == D) & np.isclose(N.hz, hz)].iloc[0]; lab = lambda D, hz: g(D, hz).label
    nev = lambda D, hz: bool(lab(D, hz) in ("present", "absent", "unclear") and bool(g(D, hz).never))
    n_never = sum(nev(D, hz) for D in D_HIGH for hz in HZ); ab = N[N.label == "absent"]; n_late = int(ab.late_primary.astype(bool).sum()) if len(ab) else 0; ep = N[N.label == "present"]
    rows = [("LB1", "bond dimension 4, field 4.62: an episode is present", f"{lab(4, 4.62)}", lab(4, 4.62) == "present"),
            ("LB2", "bond dimension 4, field 4.5: an episode is present", f"{lab(4, 4.5)}", lab(4, 4.5) == "present"),
            ("LB3", "bond dimension 5, 6, 7: no run has an episode (all twelve 'absent')", ", ".join(f"D{D}: " + "/".join(lab(D, hz) for hz in HZ) for D in D_HIGH), all(lab(D, hz) == "absent" for D in D_HIGH for hz in HZ)),
            ("LB4", "bond dimension 4, fields 3.46 and 4: no episode (both 'absent')", f"3.46: {lab(4, 3.46)}, 4: {lab(4, 4.0)}", lab(4, 3.46) == "absent" and lab(4, 4.0) == "absent"),
            ("LB5", f"every episode of the new runs starts within {NEAR:g} of a multiple of pi/2 (either side)",
             ("no episode in the new runs: not applicable" if not len(ep) else ", ".join(f"D{int(x.D)} hz{x.hz:g}: first start {x.ep_start:.2f} ({x.start_offset_from_half_pi:+.2f} from {int(x.start_multiple_of_half_pi)} pi/2), largest |offset| {x.largest_abs_offset:.2f}" for x in ep.itertuples())),
             (None if len(ep) == 0 else bool(ep.starts_near_revival.astype(bool).all()))),
            ("LB6", f"at least {LB6_MIN} of the 12 runs at bond dimension 5 to 7 never fail", f"{n_never} of 12 never fail", n_never >= LB6_MIN),
            ("LB7", f"among the runs without an episode the three-indicator rule is late in at most {LB7_MAX}", f"late in {n_late} of {len(ab)} runs labelled 'absent'", n_late <= LB7_MAX)]
    return pd.DataFrame([{"id": a, "expectation": b, "observed": c_, "applicable": d_ is not None, "holds": bool(d_) if d_ is not None else False} for a, b, c_, d_ in rows])


def evaluate(N, out, title, with_csv=True):
    cls = {(int(x.D), float(x.hz)): x.label for x in N.itertuples()}; key, text = sentence(cls); V = verdicts(N)
    out.mkdir(parents=True, exist_ok=True)
    if with_csv:
        pd.DataFrame([{"key": key, "sentence": text}]).to_csv(out / "sentence.csv", index=False); V.to_csv(out / "verdicts.csv", index=False)
    Tn = lambda lab, T, never: "missing" if lab == "missing" else (f"{T:.2f}" + (" (never fails)" if bool(never) else ""))
    md = [f"# {title}", "", "| bond dimension | field | 4x4: episode | T | 5x5: episode | J (at t) | episode from - to | T | passing output times |", "|---|---|---|---|---|---|---|---|---|"]
    for _, x in N.sort_values(["D", "hz"]).iterrows():
        miss = x.label == "missing"; jmp = "-" if miss else (f"{x.jump_after:.2f} ({x.t_jump:.2f})" if np.isfinite(x.t_jump) else "- (never fails)")
        epi = f"{x.ep_start:.2f} - {x.ep_end:.2f}" if x.label == "present" else "-"
        md.append(f"| {int(x.D)} | {x.hz:g} | {x.label_L4} | {Tn(x.label_L4, x.T_L4, x.never_L4)} | {x.label} | {jmp} | {epi} | {Tn(x.label, x.get('T', np.nan), x.get('never', False))} | {'-' if miss else f'{int(x.n_pass)} of {int(x.n_times)}'} |")
    md += ["", f"Sentence of the plan: {text}", "", "## Expectations", "", "| id | expectation | observed | holds |", "|---|---|---|---|"]
    md += [f"| {x.id} | {x.expectation} | {x.observed} | {('yes' if x.holds else 'NO') if x.applicable else 'not applicable'} |" for x in V.itertuples()]
    md += ["", f"{int((V.holds & V.applicable).sum())} of {int(V.applicable.sum())} applicable expectations hold" + (f" ({int((~V.applicable).sum())} not applicable)." if not V.applicable.all() else "."), ""]
    (out / "summary.md").write_text("\n".join(md)); print("\n".join(md))
    return key, text, V


# ---------------------------------------------------------------- parts
def part_selfcheck():
    # (i) the loader that needs no dense state against the stored 5x5 values of the robustness check (bond dimension 8)
    S = pd.read_csv(ROOT / "data/peps_hzrob/analysis/curve_B.csv"); d = 0.0
    for hz in HZ_OLD5:
        r, _, _ = record_old5(hz); s = S[np.isclose(S.hz, hz)].iloc[0]; d = max(d, abs(r["T"] - s["T"]), abs(r["Tbar"] - s.Tbar), abs(r["T_all"] - s.T_all), abs(r["M"] - s.M))
    print(f"selfcheck (i): the four 5x5 runs at bond dimension 8 through the loader of this script against the stored table of the robustness check: largest difference of T, Tbar, T_all, M {d:.1e}"); assert d < 1e-9
    # (ii) the same loader on the twenty 4x4 runs (step 0.025) against the stored grid of the bond-dimension check
    G = pd.read_csv(ROOT / "data/peps_hzbd/analysis/grid.csv"); d = 0.0; pres = []
    for D in (4, 5, 6, 7, 8):
        for hz in HZ:
            r = record_ref4(D, hz); s = G[(G.D == D) & np.isclose(G.hz, hz)].iloc[0]; assert r["label"] == s.label, (D, hz)
            d = max(d, abs(r["T"] - s["T"]), abs(r["Tbar"] - s.Tbar), abs(r["T_all"] - s.T_all), abs(r["jump_after"] - s.jump_after), abs(r["M"] - s.M))
            if r["label"] == "present":
                pres.append((D, hz)); assert np.isclose(r["ep_start"], s.ep_start) and np.isclose(r["ep_end"], s.ep_end)
    print(f"selfcheck (ii): the twenty 4x4 runs through the same loader: labels equal to the stored grid, episodes at {pres} only; largest difference of T, Tbar, T_all, J, M {d:.1e}"); assert d < 1e-9 and pres == [(4, 4.5), (4, 4.62)]
    f = all_new_files(); ex = {hz: exact5(hz) for hz in HZ}
    print(f"selfcheck (iii): planned new PEPS runs: {len(f)} (5x5; bond dimension 4, 5, 6, 7 x field 3.46, 4, 4.5, 4.62); already present: {sum(x.exists() for x in f)}; "
          f"5x5 exact references: present {[f'{hz:g}' for hz in HZ if ex[hz].exists()]}, to be computed {[f'{hz:g}' for hz in HZ if not ex[hz].exists()]}")
    assert len(f) == N_NEW == 16 and len(set(f)) == 16 and all(ex[hz].exists() for hz in HZ if not any(np.isclose(hz, v) for v in HZ_NEW_EXACT))


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True); rows = [record_old5(hz)[0] for hz in HZ_OLD5]; S5 = pd.DataFrame(rows); S5.to_csv(OUT / "seen_L5.csv", index=False)
    S4 = pd.DataFrame([record_ref4(D, hz) for D in (4, 5, 6, 7, 8) for hz in HZ]); S4.to_csv(OUT / "seen_L4.csv", index=False)
    cols = ["L", "D", "hz", "label", "jump_after", "t_jump", "T", "never", "Tbar", "T_all", "M", "e_max", "n_pass"]
    print(S5[cols].round(4).to_string(index=False)); print(S4[cols + ["ep_start", "ep_end"]].round(4).to_string(index=False))


def part_dry():
    """The sentence for hand-worked classification patterns, and both outcomes of every expectation on stand-in tables."""
    mk = lambda pres, other=None: {(D, hz): ((other or {}).get((D, hz)) or ("present" if (D, hz) in pres else "absent")) for D in DS for hz in HZ}
    assert sentence(mk({(4, 4.62)}))[0] == "like4x4" and sentence(mk({(4, 4.5), (4, 4.62)}))[0] == "like4x4" and sentence(mk(()))[0] == "none" and sentence(mk({(4, 4.62), (5, 4.62)}))[0] == "upto5"
    assert sentence(mk({(4, 4.5), (5, 4.62), (6, 4.0)}))[0] == "upto6" and sentence(mk({(D, 4.62) for D in DS}))[0] == "upto7" and sentence(mk({(5, 4.62)}))[0] == "not monotone" and sentence(mk({(4, 4.62), (6, 4.62)}))[0] == "not monotone"
    assert sentence(mk({(4, 4.62)}, {(7, 4.5): "unclear"}))[0] == "per cell" and sentence(mk({(4, 4.62)}, {(6, 4.0): "missing"}))[0] == "per cell"

    def tab(pres, never, late, start=3.20, missing=()):
        rows = []
        for D in DS:
            for hz in HZ:
                base = {"L": 5, "D": D, "hz": hz, "status": "new", "label_L4": "absent", "T_L4": 10.0, "never_L4": True}
                if (D, hz) in missing:
                    rows.append({**base, "label": "missing"}); continue
                p = (D, hz) in pres; off = start - round(start / PI2) * PI2
                rows.append({**base, "label": "present" if p else "absent", "jump_after": 40.0 if p else 0.0, "t_jump": start if p else np.nan, "ep_start": start if p else np.nan, "ep_end": start + 0.4 if p else np.nan,
                             "start_offset_from_half_pi": off if p else np.nan, "start_multiple_of_half_pi": round(start / PI2) if p else np.nan, "largest_abs_offset": abs(off) if p else np.nan,
                             "starts_near_revival": bool(abs(off) <= NEAR) if p else np.nan, "T": start - 0.05 if p else (10.0 if (D, hz) in never else 7.0), "never": bool((D, hz) in never and not p),
                             "n_pass": 190, "n_times": 201, "late_primary": bool((D, hz) in late)})
        return pd.DataFrame(rows)
    hi = [(D, hz) for D in D_HIGH for hz in HZ]
    k, s, V = evaluate(tab({(4, 4.5), (4, 4.62)}, set(hi[:9]), {(4, 4.5), (4, 3.46)}), OUT / "dry", "stand-in numbers, set 1 (not results)", with_csv=False)
    assert k == "like4x4" and V.applicable.all() and V.holds.tolist() == [True] * 7, (k, V.holds.tolist())
    k, s, V = evaluate(tab({(4, 4.0), (5, 4.62)}, set(hi[:9]), {(4, 3.46), (6, 3.46)}, start=4.0), OUT / "dry2", "stand-in numbers, set 2 (not results)", with_csv=False)
    assert k == "upto5" and V.applicable.all() and V.holds.tolist() == [False] * 7, (k, V.holds.tolist())
    k, s, V = evaluate(tab((), set(hi), set(), missing={(7, 4.62)}), OUT / "dry3", "stand-in numbers, set 3: no episode, one run missing (not results)", with_csv=False)
    assert k == "per cell" and V.applicable.tolist() == [True, True, True, True, False, True, True] and V.holds.tolist() == [False, False, False, True, False, True, True], (k, V.applicable.tolist(), V.holds.tolist())
    e = np.array([0.2, 0.9, 12.0, 30.0, 0.5, 0.4, 1.2, 0.8]); g_ = pd.DataFrame({"t": np.arange(201) * 0.05}); lab = hb.classify(e)[:3]; assert lab == ("present", 12.0, 2), lab
    print("dry runs: the sentence takes the hand-worked value for ten classification patterns; the seven verdict lines come out all true on one stand-in table and all false on another; "
          "without an episode LB5 is not applicable; a missing run gives 'per cell', fails the expectation that names its bond dimension and does not count as never failing")


def part_test():
    N, IV = table_new(); OUT.mkdir(parents=True, exist_ok=True); N.to_csv(OUT / "perrun.csv", index=False); IV.to_csv(OUT / "intervals.csv", index=False)
    evaluate(N, OUT, "Uniform field 3.46 to 4.62 without disorder on 5x5 at bond dimension 4 to 7: results (scripts/hzl5_test.py --part test)")
    miss = N[N.label == "missing"]
    if len(miss):
        print(f"WARNING: {len(miss)} runs of the plan are missing: " + ", ".join(f"D{int(x.D)} hz{x.hz:g}" for x in miss.itertuples()))


def part_recheck():
    """Trusted times straight from the comparison tables with a separately written first-passage loop (the helper of the earlier analyses needs dense columns)."""
    N = pd.read_csv(OUT / "perrun.csv"); N = N[N.label != "missing"]; rows = []
    for x in N.itertuples():
        g = pd.read_csv(paths_new(int(x.D), float(x.hz))["csv"]).sort_values("t"); t = g.t.values
        badp = ~((g.td_looptot_pair.abs().values <= 0.02 + 1e-12) & (g.loop_dfef_ab.abs().values <= 0.01 + 1e-12))
        bada = badp | ~((g.loop_dC_ab.abs().values <= 0.01 + 1e-12) & (g.td_looptot_tri.abs().values <= 0.02 + 1e-12) & (g.td_looptot_plaq.abs().values <= 0.02 + 1e-12) & (g.td_looptot_line4.abs().values <= 0.02 + 1e-12))
        last = lambda bad: float(t[-1]) if not bad.any() else (float(t[int(np.argmax(bad)) - 1]) if int(np.argmax(bad)) > 0 else 0.0)
        rows.append({"run": f"D{int(x.D)} hz{x.hz:g}", "d_T": last(badp) - x.T, "d_T_all": last(bada) - x.T_all})
    Rc = pd.DataFrame(rows); d = float(Rc[["d_T", "d_T_all"]].abs().values.max())
    pd.DataFrame([{"n_runs": len(Rc), "max_abs_difference": d}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(Rc)} runs, largest difference from the tables {d:.2e}"); assert d < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=("selfcheck", "seen", "dry", "test", "recheck")); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[a.part]()

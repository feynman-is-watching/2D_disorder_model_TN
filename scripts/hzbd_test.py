#!/usr/bin/env python
"""Where does the abrupt failure episode of the strongest uniform fields disappear? 4x4, no disorder, uniform coupling 1, uniform field
3.46, 4, 4.5, 4.62 at bond dimension 5, 6, 7 (bond dimension 4 and 8 exist). (plan: report/D_hzbd_plan.md; results: report/D_hzbd.md)

  python scripts/hzbd_test.py --part selfcheck   # the criterion applied to the eight existing runs (D = 4 and 8); stored values reproduced; planned runs
  python scripts/hzbd_test.py --part seen        # the existing runs -> data/peps_hzbd/analysis/seen.csv
  python scripts/hzbd_test.py --part dry         # stand-in classifications through the sentence and the expectations (not results)
  python scripts/hzbd_test.py --part test        # the new runs -> data/peps_hzbd/analysis/{perrun,grid,sentence,verdicts,intervals}.csv, summary.md
  python scripts/hzbd_test.py --part recheck     # trusted times of the new runs recomputed from the comparison tables -> recheck.csv

Criterion (plan, section 3), per run, from the comparison table (dense state at every output time). e(t) = normalised pair error of the
loop-corrected state against the exact state, max(trace distance / 0.02, |dF| / 0.01) - the quantity that defines the pair trusted time; an output
time passes if e <= 1; an undefined loop-corrected state counts as e = 50 (the cap of scripts/curves_test.py). J = the largest e at an output time
that directly follows a passing output time (0 if the run never fails).
  abrupt episode present : J >= 10   (a passing output time is followed by an error of at least ten times the tolerance)
  absent                 : J < 3
  unclear                : otherwise
An episode is a maximal run of consecutive failing output times that is entered with e >= 10. The two thresholds were set on existing runs (the two
episodes at bond dimension 4: 43.4 and 43.9; every other of the 830 existing 4x4 runs: at most 3.7; scratch/hzbd/calibrate.py) and are fixed before the
new runs. The contraction error (loop-corrected against the PEPS state itself) and the evolution error are reported without verdict. The per-run curve
summaries come from scripts/curves_test.py (imported, not edited). The sentence and the expectations BD1-BD6 are those of the plan; this script is
frozen with it."""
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
import curves_test as cv  # noqa: E402
import hzrob_test as hr  # noqa: E402  (exact references and the D = 4 runs of the previous calculation; check_run)
import hzscan_test as hs  # noqa: E402  (the D = 8 runs)
import jscale_test as js  # noqa: E402  (trust_all, for the recheck)
from analyze_pilot_bond import load_run  # noqa: E402
from mechanism_mix import RULE_NAMES  # noqa: E402

PS = ROOT / "data/peps_hzbd"; OUT = PS / "analysis"
D_NEW, D_OLD = (5, 6, 7), (4, 8)
HZ = (3.46, 4.0, 4.5, 4.62)
TH_PRESENT, TH_ABSENT = 10.0, 3.0                             # normalised pair error right after a passing output time
PI2 = np.pi / 2; NEAR = 0.30                                   # an episode 'starts near a revival time' if it starts within 0.30 after a multiple of pi/2
BD6_MAX = 2
N_NEW = len(D_NEW) * len(HZ)
QC = ("M", "M_1_3", "M_3_5", "M_5_8", "M_all", "Tbar", "M_evo", "M_con")


# ---------------------------------------------------------------- files
def paths_new(D, hz):
    name = "eta0_r0000"; tag = f"L4_hx0.5_J1_Phi+_hz{hz:g}"; pdir = f"{tag}_D{D}_dt0.025_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": hr.exact_uni4(hz)}


def csv_of(D, hz):
    """Comparison table of the run at bond dimension D and field hz (new: 5, 6, 7; existing: 4 from the previous calculation, 8 from the field scan)."""
    if D in D_NEW:
        return paths_new(D, hz)["csv"]
    if D == 4:
        return hr.paths_uni("A", hz)["csv"]
    return hs.csv_old_uniform(1.0, hz) if hz == 4.62 else hs.paths_uni(1.0, hz)["csv"]


def all_new_files():
    return [paths_new(D, hz)["peps"] for D in D_NEW for hz in HZ]


# ---------------------------------------------------------------- per-run values
def intervals(mask):
    """Maximal runs of consecutive output times with mask true -> list of (first index, last index)."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j)); i = j + 1
        else:
            i += 1
    return out


def classify(e):
    """The criterion of the plan from the normalised pair error at the output times (NaN = loop-corrected state undefined -> cv.E_UNDEF).
    Returns (label, J, index of the output time of J or -1, failing intervals, capped error, passing mask)."""
    x = np.where(np.isfinite(e), e, cv.E_UNDEF); ok = x <= 1.0 + 1e-12
    fl = intervals(~ok); ent = [a for a, _ in fl if a > 0]                      # entries: a failing output time directly after a passing one
    k = max(ent, key=lambda a: x[a]) if ent else -1; J = float(x[k]) if k >= 0 else 0.0
    return ("present" if J >= TH_PRESENT else ("absent" if J < TH_ABSENT else "unclear")), J, k, fl, x, ok


def episode(csv):
    """The criterion of the plan for one run, the description of its abrupt episodes and of all the times at which the pair criterion fails."""
    d = cv.load(csv); g = d["frame"].reset_index(drop=True); t = d["t"]; assert bool(g.dense.astype(bool).all()), csv        # 4x4: a dense state at every output time
    label, J, k, fl, x, ok = classify(d["e_pair"])
    c = np.abs(g.td_loop_pair.values.astype(float)); ev = np.abs(g.td_evo_pair.values.astype(float)); assert np.all(np.isfinite(ev)), csv     # c is NaN where the loop-corrected state is undefined
    cf = np.isfinite(c)
    rec = {"label": label, "jump_after": J, "t_jump": float(t[k]) if k >= 0 else np.nan, "e_before_jump": float(x[k - 1]) if k >= 0 else np.nan, "n_fail_intervals": len(fl), "n_pass": int(ok.sum()), "n_times": len(t),
           "n_undef": int((~np.isfinite(d["e_pair"])).sum()), "c_max": float(c[cf].max()) if cf.any() else np.nan, "t_c_max": float(t[cf][int(c[cf].argmax())]) if cf.any() else np.nan, "evo_max": float(ev.max())}
    ep = [(a, b) for a, b in fl if a > 0 and x[a] >= TH_PRESENT]; rec["n_episodes"] = len(ep)
    if ep:
        inside = np.zeros(len(t), bool); near = []
        for a, b in ep:
            inside[a:b + 1] = True; near.append(bool(0.0 <= t[a] - np.round(t[a] / PI2) * PI2 <= NEAR))
        i, j = ep[0]; m = int(np.round(t[i] / PI2)); off = float(t[i] - m * PI2)
        rec.update(ep_start=float(t[i]), ep_end=float(t[j]), ep_len=int(j - i + 1), recovers=bool(j < len(t) - 1), e_before=float(x[i - 1]), e_start=float(x[i]), e_max_in=float(x[inside].max()),
                   c_before=float(c[i - 1]), c_start=float(c[i]), evo_before=float(ev[i - 1]), evo_start=float(ev[i]), evo_max_in=float(ev[inside].max()),
                   start_offset_from_half_pi=off, start_multiple_of_half_pi=m, starts_near_revival=bool(all(near)), fails_outside_episodes=bool((~ok & ~inside).any()), n_fail_outside=int((~ok & ~inside).sum()))
    return rec, [(float(t[a]), float(t[b]), float(x[a:b + 1].max())) for a, b in ep], [(float(t[a]), float(t[b]), float(x[a:b + 1].max())) for a, b in fl]


def curve(csv):
    r = cv.run_record(csv)[0]
    return {"T": float(r["T_scale1"]), "never": bool(r["never_scale1"]), "T_all": float(r["T_all_scale1"]), "never_all": bool(r["never_all_scale1"]), **{q: float(r[q]) for q in QC}, "undef_any": int(r["n_undef_pair"])}


def record(D, hz, new):
    csv = csv_of(D, hz); rec = {"D": D, "hz": hz, "status": "new" if new else "existing", **curve(csv)}; ep, epi, fli = episode(csv); rec.update(ep)
    if new:
        p = paths_new(D, hz); hr.check_run(p, 4, D, hz, 0.0, 0); run, _ = load_run(p["peps"], 4, D, 0.0, 0)
        for nm, _lab in RULE_NAMES:
            tr = float(run[f"t_{nm}"]); rec[f"t_{nm}"] = tr; rec[f"late_{nm}"] = bool(tr > rec["T"] + 1e-9); rec[f"margin_{nm}"] = rec["T"] - tr
        rec.update(wall_hours=float(run["wall_hours"]), n_loop_failed_any=int(run["n_loop_failed_any"]), n_bp_unconverged=int(run["n_bp_unconverged"]), max_bond=int(run["max_bond"]))
    return rec, epi, fli


def table(Ds, new):
    rows, iv = [], []
    for D in Ds:
        for hz in HZ:
            rec, epi, fli = record(D, hz, new); rows.append(rec)
            iv += [{"D": D, "hz": hz, "kind": "abrupt episode (entered from a passing output time with an error >= 10)", "from": a, "to": b, "largest_normalised_error": m} for a, b, m in epi]
            iv += [{"D": D, "hz": hz, "kind": "pair criterion violated", "from": a, "to": b, "largest_normalised_error": m} for a, b, m in fli]
    return pd.DataFrame(rows), pd.DataFrame(iv, columns=["D", "hz", "kind", "from", "to", "largest_normalised_error"])


# ---------------------------------------------------------------- the reading of the plan
def sentence(cls):
    """cls: {(D, hz): label} for D = 5, 6, 7. Returns (key, text)."""
    if any(v == "unclear" for v in cls.values()):
        return "per cell", "per cell: " + ", ".join(f"D = {D}, field {hz:g}" for (D, hz), v in sorted(cls.items()) if v == "unclear") + " unclear"
    has = {D: any(cls[(D, hz)] == "present" for hz in HZ) for D in D_NEW}
    if not any(has.values()):
        return "only4", "S0: no run at bond dimension 5, 6 or 7 has an episode - the abrupt failure episode was seen at bond dimension 4 only (4x4, uniform field 3.46 to 4.62; absent at bond dimension 5 to 8)"
    d = max(D for D in D_NEW if has[D])
    if all(has[D] for D in D_NEW if D <= d):
        return f"upto{d}", f"S{d}: an episode occurs at every bond dimension from 4 to {d} and at none above (up to 8)" if d < 7 else f"S7: an episode occurs at every bond dimension from 4 to 7; it is absent only at bond dimension 8"
    return "not monotone", "not monotone in the bond dimension: per cell"


def verdicts(G, late):
    g = lambda D, hz: G[(G.D == D) & np.isclose(G.hz, hz)].iloc[0]; ep = G[(G.label == "present") & (G.status == "new")]
    t7 = [float(g(D, 4.62)["T"]) for D in D_NEW]; t5 = [float(g(D, 4.5)["T"]) for D in D_NEW]
    rows = [("BD1", "bond dimension 5, field 4.62: an episode is present", f"label '{g(5, 4.62).label}', largest error right after a passing output time {g(5, 4.62).jump_after:.2f}", g(5, 4.62).label == "present"),
            ("BD2", "bond dimension 7: no run has an episode (all four 'absent')", ", ".join(f"{hz:g}: {g(7, hz).label}" for hz in HZ), all(g(7, hz).label == "absent" for hz in HZ)),
            ("BD3", f"every episode of the new runs starts within {NEAR:g} after a multiple of pi/2", ("no episode in the new runs: not applicable" if not len(ep) else ", ".join(f"D{int(x.D)} hz{x.hz:g}: start {x.ep_start:.2f} ({x.start_offset_from_half_pi:+.2f} from {int(x.start_multiple_of_half_pi)} pi/2)" for x in ep.itertuples())),
             (None if len(ep) == 0 else bool(ep.starts_near_revival.astype(bool).all()))),
            ("BD4", "fields 3.46 and 4: no episode at bond dimension 5, 6, 7 (all six 'absent')", ", ".join(f"D{D} hz{hz:g}: {g(D, hz).label}" for D in D_NEW for hz in (3.46, 4.0)), all(g(D, hz).label == "absent" for D in D_NEW for hz in (3.46, 4.0))),
            ("BD5", "fields 4.5 and 4.62: the pair trusted time does not fall from bond dimension 5 to 6 to 7, and both runs at bond dimension 7 never fail",
             "4.5: " + " / ".join(f"{v:.2f}" for v in t5) + "; 4.62: " + " / ".join(f"{v:.2f}" for v in t7) + f"; never fail at D = 7: {bool(g(7, 4.5).never)}, {bool(g(7, 4.62).never)}",
             t5[0] <= t5[1] + 1e-9 and t5[1] <= t5[2] + 1e-9 and t7[0] <= t7[1] + 1e-9 and t7[1] <= t7[2] + 1e-9 and bool(g(7, 4.5).never) and bool(g(7, 4.62).never)),
            ("BD6", f"the three-indicator rule is late in at most {BD6_MAX} of the {N_NEW} new runs", f"three-indicator rule {late['primary']}, rule of Result 5 {late['R0']} (of {N_NEW})", late["primary"] <= BD6_MAX)]
    return pd.DataFrame([{"id": a, "expectation": b, "observed": c_, "applicable": d_ is not None, "holds": bool(d_) if d_ is not None else False} for a, b, c_, d_ in rows])


def evaluate(G, late, out, title, with_csv=True):
    new = G[G.status == "new"]; cls = {(int(x.D), float(x.hz)): x.label for x in new.itertuples()}; key, text = sentence(cls); V = verdicts(G, late)
    out.mkdir(parents=True, exist_ok=True)
    if with_csv:
        G.to_csv(out / "grid.csv", index=False); pd.DataFrame([{"key": key, "sentence": text}]).to_csv(out / "sentence.csv", index=False); V.to_csv(out / "verdicts.csv", index=False)
    md = [f"# {title}", "", "| bond dimension | field | status | abrupt episode | largest error right after a passing output time (at t) | episode from - to | T | never fails | passing output times |", "|---|---|---|---|---|---|---|---|---|"]
    for x in G.sort_values(["D", "hz"]).itertuples():
        epi = f"{x.ep_start:.2f} - {x.ep_end:.2f}" if x.label == "present" and np.isfinite(getattr(x, "ep_start", np.nan)) else "-"
        jmp = f"{x.jump_after:.2f} ({x.t_jump:.2f})" if np.isfinite(x.t_jump) else "- (never fails)"
        md.append(f"| {int(x.D)} | {x.hz:g} | {x.status} | {x.label} | {jmp} | {epi} | {x.T:.2f} | {'yes' if x.never else 'no'} | {int(x.n_pass)} of {int(x.n_times)} |")
    md += ["", f"Sentence of the plan: {text}", "", "## Expectations", "", "| id | expectation | observed | holds |", "|---|---|---|---|"] + [f"| {x.id} | {x.expectation} | {x.observed} | {('yes' if x.holds else 'NO') if x.applicable else 'not applicable'} |" for x in V.itertuples()]
    md += ["", f"{int((V.holds & V.applicable).sum())} of {int(V.applicable.sum())} applicable expectations hold" + (f" ({int((~V.applicable).sum())} not applicable)." if not V.applicable.all() else "."), ""]
    (out / "summary.md").write_text("\n".join(md)); print("\n".join(md))
    return key, text, V


# ---------------------------------------------------------------- parts
def part_selfcheck():
    G, IV = table(D_OLD, new=False)
    lab = {(int(x.D), float(x.hz)): x.label for x in G.itertuples()}
    assert [lab[(4, hz)] for hz in HZ] == ["absent", "absent", "present", "present"] and [lab[(8, hz)] for hz in HZ] == ["absent"] * 4, lab
    e = G[G.label == "present"]; assert all(np.isclose(e.ep_start, 3.20)) and all(np.isclose(e.ep_end, 3.60)) and e.jump_after.min() > 40 and not e.fails_outside_episodes.any() and e.starts_near_revival.all() and e.recovers.all()
    assert (e.n_episodes == 1).all() and G[G.label == "absent"].jump_after.max() < 1.5 and (G.n_undef == 0).all()
    print(f"selfcheck (i): the criterion on the eight existing runs: abrupt episode at D = 4, field 4.5 and 4.62 (3.20-3.60; error {e.e_before.min():.2f} and {e.e_before.max():.2f} times the tolerance at the last passing output time, "
          f"{e.jump_after.min():.1f} and {e.jump_after.max():.1f} at the next; contraction error {e.c_before.min():.4f}-{e.c_before.max():.4f} -> {e.c_start.min():.2f}-{e.c_start.max():.2f}); absent in the other six "
          f"(largest error right after a passing output time {G[G.label == 'absent'].jump_after.max():.2f})")
    A = pd.read_csv(ROOT / "data/peps_hzrob/analysis/curve_A.csv"); C8 = pd.read_csv(ROOT / "data/peps_hzscan/analysis/curve.csv"); C8 = C8[np.isclose(C8.J_u, 1.0)]; d = 0.0
    for x in G.itertuples():
        s = (A if x.D == 4 else C8); s = s[np.isclose(s.hz, x.hz)].iloc[0]; d = max(d, abs(x.T - s["T"]), abs(x.Tbar - s.Tbar), abs(x.M_1_3 - s.M_1_3), abs(x.T_all - s.T_all))
    print(f"selfcheck (ii): curve summaries of the eight existing runs against the stored tables: largest difference {d:.1e}"); assert d < 1e-9
    f = all_new_files(); ex = [paths_new(D, hz)["exact"] for D in D_NEW for hz in HZ]
    print(f"selfcheck (iii): planned new PEPS runs: {len(f)} (bond dimension 5, 6, 7 x field 3.46, 4, 4.5, 4.62); already present: {sum(x.exists() for x in f)}; exact references present: {sum(x.exists() for x in ex)} of {len(ex)}")
    assert len(f) == N_NEW == 12 and len(set(f)) == 12 and all(x.exists() for x in ex)


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True); G, IV = table(D_OLD, new=False); G.to_csv(OUT / "seen.csv", index=False); IV.to_csv(OUT / "seen_intervals.csv", index=False)
    print(G[["D", "hz", "label", "jump_after", "t_jump", "e_before_jump", "ep_start", "ep_end", "c_before", "c_start", "c_max", "evo_max", "T", "never", "Tbar", "n_pass"]].round(4).to_string(index=False))


def part_dry():
    """The sentence for hand-worked classification patterns, and both outcomes of every expectation on stand-in grids."""
    mk = lambda pres, unclear=(): {(D, hz): ("unclear" if (D, hz) in unclear else ("present" if (D, hz) in pres else "absent")) for D in D_NEW for hz in HZ}
    assert sentence(mk(()))[0] == "only4" and sentence(mk({(5, 4.62)}))[0] == "upto5" and sentence(mk({(5, 4.5), (6, 4.62)}))[0] == "upto6" and sentence(mk({(5, 4.5), (6, 4.62), (7, 4.0)}))[0] == "upto7"
    assert sentence(mk({(6, 4.62)}))[0] == "not monotone" and sentence(mk({(5, 4.62), (7, 4.62)}))[0] == "not monotone" and sentence(mk({(5, 4.62)}, unclear={(6, 4.5)}))[0] == "per cell"
    old, _ = table(D_OLD, new=False)

    def grid(pres, T, never7, start=3.20):
        rows = []
        for D in D_NEW:
            for hz in HZ:
                p = (D, hz) in pres; rows.append({"D": D, "hz": hz, "status": "new", "label": "present" if p else "absent", "jump_after": 40.0 if p else 1.1, "t_jump": start if p else 6.0, "c_max": 0.5 if p else 0.005, "t_c_max": start if p else 9.0, "T": T[(D, hz)], "never": bool(D == 7 and never7 and hz >= 4.5),
                                                  "n_pass": 190, "n_times": 201, "ep_start": start if p else np.nan, "ep_end": start + 0.4 if p else np.nan, "start_offset_from_half_pi": start - round(start / PI2) * PI2 if p else np.nan,
                                                  "start_multiple_of_half_pi": round(start / PI2) if p else np.nan, "starts_near_revival": bool(0 <= start - round(start / PI2) * PI2 <= NEAR) if p else np.nan})
        return pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    T1 = {(D, hz): (3.15 if (D, hz) == (5, 4.62) else {5: 7.0, 6: 9.0, 7: 10.0}[D]) for D in D_NEW for hz in HZ}; T1[(5, 4.5)] = 7.0
    k, s, V = evaluate(grid({(5, 4.62)}, T1, True), {"primary": 1, "R0": 2}, OUT / "dry", "stand-in numbers, set 1 (not results)", with_csv=False)
    assert k == "upto5" and V.holds.tolist() == [True] * 6, (k, V.holds.tolist())
    T2 = {(D, hz): {5: 9.0, 6: 5.0, 7: 6.0}[D] for D in D_NEW for hz in HZ}
    k, s, V = evaluate(grid({(7, 4.0), (6, 4.5)}, T2, False, start=4.0), {"primary": 3, "R0": 3}, OUT / "dry2", "stand-in numbers, set 2 (not results)", with_csv=False)
    assert k == "not monotone" and V.holds.tolist() == [False] * 6, (k, V.holds.tolist())
    k, s, V = evaluate(grid((), {(D, hz): 10.0 for D in D_NEW for hz in HZ}, True), {"primary": 0, "R0": 0}, OUT / "dry3", "stand-in numbers, set 3: no new episode (not results)", with_csv=False)
    assert k == "only4" and V.applicable.tolist() == [True, True, False, True, True, True] and V.holds.tolist() == [False, True, False, True, True, True], (k, V.applicable.tolist(), V.holds.tolist())
    e = np.array([0.2, 0.9, 1.2, 0.8, 2.0, np.nan, 0.5, 9.9, 0.1, 10.0, 12.0, 0.3]); lab = [classify(e[:n])[:3] for n in (2, 3, 5, 6, 8, 10)]
    assert [x[0] for x in lab] == ["absent", "absent", "absent", "absent", "unclear", "present"] and [x[1] for x in lab] == [0.0, 1.2, 2.0, 2.0, 9.9, 10.0] and [x[2] for x in lab] == [-1, 2, 4, 4, 7, 9], lab
    assert classify(np.array([0.5, np.nan, 0.5]))[:3] == ("present", 50.0, 1) and classify(np.array([0.5, 1.5, np.nan, 0.5]))[:3] == ("absent", 1.5, 1)      # undefined counts as 50; only entries from a passing time count
    print("dry runs: the sentence takes the hand-worked value for seven classification patterns; the six verdict lines come out all true on one stand-in grid and all false on another; "
          "without a new episode BD3 is not applicable; the per-run criterion takes the hand-worked label on eight short error sequences")


def part_test():
    f = all_new_files(); missing = [x for x in f if not x.exists()]; assert not missing, f"{len(missing)} runs missing, e.g. {missing[0]}"
    N, IVn = table(D_NEW, new=True); O, IVo = table(D_OLD, new=False); G = pd.concat([O, N], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True); N.to_csv(OUT / "perrun.csv", index=False); pd.concat([IVo, IVn], ignore_index=True).to_csv(OUT / "intervals.csv", index=False)
    late = {k: int(N[f"late_{k}"].astype(bool).sum()) for k in ("primary", "R0")}
    evaluate(G, late, OUT, "Uniform field 3.46 to 4.62 without disorder at bond dimension 5, 6, 7 (4x4): results (scripts/hzbd_test.py --part test)")


def part_recheck():
    rows = [{"run": f"D{D} hz{hz:g}", **{k: float(v) for k, v in js.trust_all(paths_new(D, hz)["csv"]).items()}} for D in D_NEW for hz in HZ]
    Rc = pd.DataFrame(rows); N = pd.read_csv(OUT / "perrun.csv"); d = float(np.abs(Rc[["t_tot_loop_pair", "t_tot_loop_all"]].values - N[["T", "T_all"]].values).max())
    pd.DataFrame([{"n_runs": len(Rc), "max_abs_difference": d}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(Rc)} runs, largest difference from the tables {d:.2e}"); assert d < 1e-9 and len(Rc) == N_NEW


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=("selfcheck", "seen", "dry", "test", "recheck")); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[a.part]()

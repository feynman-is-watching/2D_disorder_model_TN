#!/usr/bin/env python
"""Does the abrupt failure episode appear at bond dimension 5 to 8 when the Trotter step is halved? 4x4, no disorder, uniform coupling 1,
uniform field 3.46, 4, 4.5, 4.62 at bond dimension 4, 5, 6, 7, 8 with Trotter step 0.0125 (the same twenty cells exist at step 0.025).
(plan: report/D_hzdt_plan.md; results: report/D_hzdt.md)

  python scripts/hzdt_test.py --part selfcheck   # the twenty existing runs at step 0.025 through this script reproduce the stored grid; planned runs
  python scripts/hzdt_test.py --part seen        # the grid at step 0.025 -> data/peps_hzdt/analysis/seen.csv
  python scripts/hzdt_test.py --part dry         # stand-in classifications through the sentence and the expectations (not results)
  python scripts/hzdt_test.py --part test        # the new runs -> data/peps_hzdt/analysis/{perrun,grid,sentence,verdicts,intervals}.csv, summary.md
  python scripts/hzdt_test.py --part recheck     # trusted times of the new runs recomputed from the comparison tables -> recheck.csv

The per-run criterion is the one of the previous calculation (scripts/hzbd_test.py, imported, not edited): e(t) = normalised pair error of the
loop-corrected state against the exact state; J = the largest e at an output time that directly follows a passing output time (0 if the run never
fails; an undefined loop-corrected state counts as e = 50);
  abrupt episode present : J >= 10        absent : J < 3        unclear : otherwise
A run of the plan that did not finish is labelled 'missing'. The sentence and the expectations TB1-TB6 are those of the plan; this script is frozen
with it."""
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
import hzbd_test as hb  # noqa: E402  (classify, episode, curve; the runs at step 0.025; frozen)

hr, js, load_run, RULE_NAMES = hb.hr, hb.js, hb.load_run, hb.RULE_NAMES
PS = ROOT / "data/peps_hzdt"; OUT = PS / "analysis"
DT = 0.0125
DS = (4, 5, 6, 7, 8); D_HIGH = (5, 6, 7, 8)
HZ = hb.HZ
N_NEW = len(DS) * len(HZ)
TB5_MIN, TB6_MAX = 12, 2


# ---------------------------------------------------------------- files
def paths_new(D, hz):
    name = "eta0_r0000"; pdir = f"L4_hx0.5_J1_Phi+_hz{hz:g}_D{D}_dt{DT:g}_g8"
    return {"csv": PS / "compare" / f"{pdir}_{name}.csv", "peps": PS / pdir / f"{name}.npz", "exact": hr.exact_uni4(hz)}


def all_new_files():
    return [paths_new(D, hz)["peps"] for D in DS for hz in HZ]


def check_run(p, D, hz):
    """The files are the intended run: lattice, bond dimension, Trotter step 0.0125, transverse field, Bell state, coupling 1, no disorder, the field h_z on every site, output times."""
    Pz, E = np.load(p["peps"]), np.load(p["exact"]); meta = json.loads(str(Pz["meta"])); what = (D, hz)
    assert int(meta["L"]) == 4 and int(meta["D"]) == D and abs(float(meta["dt"]) - DT) < 1e-12 and float(meta["hx"]) == 0.5 and meta["bell"] == "Phi+", what
    assert float(meta["eta"]) == 0.0 and int(meta["r"]) == 0 and abs(float(meta.get("hz", 0.0)) - hz) < 1e-12 and float(meta.get("bond_W", 0.0)) == 0.0, what
    assert np.allclose(Pz["J_bond"], 1.0) and (("J_bond" not in E.files) or np.allclose(E["J_bond"], 1.0)), what
    assert np.allclose(Pz["eta_field"], E["eta_field"]) and len(E["eta_field"]) == 16 and np.allclose(E["eta_field"], hz) and np.allclose(Pz["times"], E["times"]), what


# ---------------------------------------------------------------- per-run values
def record_old(D, hz):
    csv = hb.csv_of(D, hz); rec = {"D": D, "hz": hz, "dt": 0.025, "status": "existing", **hb.curve(csv)}; ep, epi, fli = hb.episode(csv); rec.update(ep)
    return rec, epi, fli


def record_new(D, hz):
    p = paths_new(D, hz); ref, _, _ = record_old(D, hz)
    base = {"D": D, "hz": hz, "dt": DT, "status": "new", "label_ref": ref["label"], "T_ref": ref["T"], "never_ref": ref["never"], "jump_ref": ref["jump_after"], "Tbar_ref": ref["Tbar"], "T_all_ref": ref["T_all"], "M_ref": ref["M"]}
    if not (p["peps"].exists() and p["csv"].exists()):
        return {**base, "label": "missing"}, [], []
    rec = {**base, **hb.curve(p["csv"])}; ep, epi, fli = hb.episode(p["csv"]); rec.update(ep); check_run(p, D, hz); run, _ = load_run(p["peps"], 4, D, 0.0, 0)
    for nm, _lab in RULE_NAMES:
        tr = float(run[f"t_{nm}"]); rec[f"t_{nm}"] = tr; rec[f"late_{nm}"] = bool(tr > rec["T"] + 1e-9); rec[f"margin_{nm}"] = rec["T"] - tr
    rec.update(wall_hours=float(run["wall_hours"]), n_loop_failed_any=int(run["n_loop_failed_any"]), n_bp_unconverged=int(run["n_bp_unconverged"]), max_bond=int(run["max_bond"]))
    return rec, epi, fli


def table(new):
    rows, iv = [], []
    for D in DS:
        for hz in HZ:
            rec, epi, fli = record_new(D, hz) if new else record_old(D, hz); rows.append(rec); dt = DT if new else 0.025
            iv += [{"D": D, "hz": hz, "dt": dt, "kind": "abrupt episode (entered from a passing output time with an error >= 10)", "from": a, "to": b, "largest_normalised_error": m} for a, b, m in epi]
            iv += [{"D": D, "hz": hz, "dt": dt, "kind": "pair criterion violated", "from": a, "to": b, "largest_normalised_error": m} for a, b, m in fli]
    return pd.DataFrame(rows), pd.DataFrame(iv, columns=["D", "hz", "dt", "kind", "from", "to", "largest_normalised_error"])


# ---------------------------------------------------------------- the reading of the plan
def sentence(cls):
    """cls: {(D, hz): label} of the twenty runs at step 0.0125. Returns (key, text)."""
    bad = sorted(k for k, v in cls.items() if v not in ("present", "absent"))
    if bad:
        return "per cell", "per cell: " + ", ".join(f"D = {D}, field {hz:g} {cls[(D, hz)]}" for D, hz in bad)
    has = {D: any(cls[(D, hz)] == "present" for hz in HZ) for D in DS}; hi = [D for D in D_HIGH if has[D]]
    if not hi:
        if has[4]:
            return "none5to8", "S0: with half the Trotter step no run at bond dimension 5 to 8 has an abrupt failure episode (sixteen runs); it occurs at bond dimension 4"
        return "none4to8", "S0': with half the Trotter step none of the twenty runs (bond dimension 4 to 8) has an abrupt failure episode"
    d = max(hi)
    if all(has[D] for D in DS if D <= d):
        return f"upto{d}", f"S{d}: with half the Trotter step an abrupt failure episode occurs at every bond dimension from 4 to {d}" + (" and at none above (up to 8)" if d < 8 else " (all five bond dimensions)") + "; with step 0.025 it occurred at bond dimension 4 only"
    return "not monotone", "not monotone in the bond dimension: per cell"


def verdicts(N):
    g = lambda D, hz: N[(N.D == D) & np.isclose(N.hz, hz)].iloc[0]; lab = lambda D, hz: g(D, hz).label
    nev = lambda D, hz: bool(lab(D, hz) in ("present", "absent", "unclear") and bool(g(D, hz).never))
    n_never = sum(nev(D, hz) for D in D_HIGH for hz in HZ); ab = N[N.label == "absent"]; n_late = int(ab.late_primary.astype(bool).sum()) if len(ab) else 0
    rows = [("TB1", "bond dimension 4, fields 4.5 and 4.62: an episode is present in both", f"4.5: {lab(4, 4.5)}, 4.62: {lab(4, 4.62)}", lab(4, 4.5) == "present" and lab(4, 4.62) == "present"),
            ("TB2", "bond dimension 6, 7, 8: no run has an episode (all twelve 'absent')", ", ".join(f"D{D}: " + "/".join(lab(D, hz) for hz in HZ) for D in (6, 7, 8)), all(lab(D, hz) == "absent" for D in (6, 7, 8) for hz in HZ)),
            ("TB3", "bond dimension 5: no run has an episode (all four 'absent')", "/".join(lab(5, hz) for hz in HZ), all(lab(5, hz) == "absent" for hz in HZ)),
            ("TB4", "bond dimension 4, fields 3.46 and 4: no episode (both 'absent')", f"3.46: {lab(4, 3.46)}, 4: {lab(4, 4.0)}", lab(4, 3.46) == "absent" and lab(4, 4.0) == "absent"),
            ("TB5", f"at least {TB5_MIN} of the 16 runs at bond dimension 5 to 8 never fail", f"{n_never} of 16 never fail", n_never >= TB5_MIN),
            ("TB6", f"among the runs without an episode the three-indicator rule is late in at most {TB6_MAX}", f"late in {n_late} of {len(ab)} runs labelled 'absent'", n_late <= TB6_MAX)]
    return pd.DataFrame([{"id": a, "expectation": b, "observed": c_, "holds": bool(d_)} for a, b, c_, d_ in rows])


def evaluate(N, O, out, title, with_csv=True):
    cls = {(int(x.D), float(x.hz)): x.label for x in N.itertuples()}; key, text = sentence(cls); V = verdicts(N)
    out.mkdir(parents=True, exist_ok=True)
    if with_csv:
        pd.concat([O, N], ignore_index=True).to_csv(out / "grid.csv", index=False); pd.DataFrame([{"key": key, "sentence": text}]).to_csv(out / "sentence.csv", index=False); V.to_csv(out / "verdicts.csv", index=False)
    o = lambda D, hz: O[(O.D == D) & np.isclose(O.hz, hz)].iloc[0]
    Tn = lambda x: "missing" if x.label == "missing" else (f"{x['T']:.2f}" + (" (never fails)" if bool(x.never) else ""))
    md = [f"# {title}", "", "| bond dimension | field | step 0.025: episode | T | step 0.0125: episode | J (at t) | episode from - to | T | passing output times |", "|---|---|---|---|---|---|---|---|---|"]
    for _, x in N.sort_values(["D", "hz"]).iterrows():
        r = o(int(x.D), float(x.hz)); miss = x.label == "missing"
        jmp = "-" if miss else (f"{x.jump_after:.2f} ({x.t_jump:.2f})" if np.isfinite(x.t_jump) else "- (never fails)")
        epi = f"{x.ep_start:.2f} - {x.ep_end:.2f}" if x.label == "present" else "-"
        md.append(f"| {int(x.D)} | {x.hz:g} | {r.label} | {Tn(r)} | {x.label} | {jmp} | {epi} | {Tn(x)} | {'-' if miss else f'{int(x.n_pass)} of {int(x.n_times)}'} |")
    md += ["", f"Sentence of the plan: {text}", "", "## Expectations", "", "| id | expectation | observed | holds |", "|---|---|---|---|"] + [f"| {x.id} | {x.expectation} | {x.observed} | {'yes' if x.holds else 'NO'} |" for x in V.itertuples()]
    md += ["", f"{int(V.holds.sum())} of {len(V)} expectations hold.", ""]
    (out / "summary.md").write_text("\n".join(md)); print("\n".join(md))
    return key, text, V


# ---------------------------------------------------------------- parts
def part_selfcheck():
    O, IV = table(new=False); S = pd.read_csv(ROOT / "data/peps_hzbd/analysis/grid.csv"); d = 0.0
    for x in O.itertuples():
        s = S[(S.D == x.D) & np.isclose(S.hz, x.hz)].iloc[0]; assert s.label == x.label, (x.D, x.hz)
        d = max(d, abs(x.T - s["T"]), abs(x.Tbar - s.Tbar), abs(x.T_all - s.T_all), abs(x.jump_after - s.jump_after), abs(x.M - s.M))
    lab = {(int(x.D), float(x.hz)): x.label for x in O.itertuples()}; pres = sorted(k for k, v in lab.items() if v == "present")
    assert pres == [(4, 4.5), (4, 4.62)] and all(v in ("present", "absent") for v in lab.values()) and d < 1e-9
    print(f"selfcheck (i): the twenty runs at step 0.025 through this script: labels equal to the stored grid of the previous calculation, episodes at {pres} only; largest difference of T, Tbar, T_all, J, M {d:.1e}")
    k, _ = sentence(lab); assert k == "none5to8"; print(f"selfcheck (ii): the sentence function on the step-0.025 labels gives '{k}' (as the previous calculation read them)")
    f = all_new_files(); ex = [paths_new(D, hz)["exact"] for D in DS for hz in HZ]
    print(f"selfcheck (iii): planned new PEPS runs: {len(f)} (bond dimension 4 to 8 x field 3.46, 4, 4.5, 4.62; Trotter step {DT:g}); already present: {sum(x.exists() for x in f)}; exact references present: {sum(x.exists() for x in ex)} of {len(ex)}")
    assert len(f) == N_NEW == 20 and len(set(f)) == 20 and all(x.exists() for x in ex) and all(f"_dt{DT:g}_" in str(x) for x in f)


def part_seen():
    OUT.mkdir(parents=True, exist_ok=True); O, IV = table(new=False); O.to_csv(OUT / "seen.csv", index=False); IV.to_csv(OUT / "seen_intervals.csv", index=False)
    print(O[["D", "hz", "dt", "label", "jump_after", "t_jump", "ep_start", "ep_end", "T", "never", "Tbar", "T_all", "M", "n_pass", "c_max", "evo_max"]].round(4).to_string(index=False))


def part_dry():
    """The sentence for hand-worked classification patterns, and both outcomes of every expectation on stand-in tables."""
    mk = lambda pres, other=None: {(D, hz): ((other or {}).get((D, hz)) or ("present" if (D, hz) in pres else "absent")) for D in DS for hz in HZ}
    assert sentence(mk({(4, 4.5), (4, 4.62)}))[0] == "none5to8" and sentence(mk(()))[0] == "none4to8" and sentence(mk({(4, 4.62), (5, 4.62)}))[0] == "upto5"
    assert sentence(mk({(4, 4.5), (5, 4.62), (6, 4.0), (7, 3.46)}))[0] == "upto7" and sentence(mk({(D, 4.62) for D in DS}))[0] == "upto8"
    assert sentence(mk({(5, 4.62)}))[0] == "not monotone" and sentence(mk({(4, 4.62), (6, 4.62)}))[0] == "not monotone"
    assert sentence(mk({(4, 4.62)}, {(7, 4.5): "unclear"}))[0] == "per cell" and sentence(mk({(4, 4.62)}, {(8, 4.0): "missing"}))[0] == "per cell"
    O, _ = table(new=False)

    def tab(pres, never, late, missing=()):
        rows = []
        for D in DS:
            for hz in HZ:
                if (D, hz) in missing:
                    rows.append({"D": D, "hz": hz, "dt": DT, "status": "new", "label": "missing"}); continue
                p = (D, hz) in pres
                rows.append({"D": D, "hz": hz, "dt": DT, "status": "new", "label": "present" if p else "absent", "jump_after": 40.0 if p else 0.0, "t_jump": 3.1 if p else np.nan, "ep_start": 3.1 if p else np.nan, "ep_end": 3.5 if p else np.nan,
                             "T": 3.05 if p else (10.0 if (D, hz) in never else 7.0), "never": bool((D, hz) in never and not p), "n_pass": 190, "n_times": 201, "late_primary": bool((D, hz) in late)})
        return pd.DataFrame(rows)
    hi = [(D, hz) for D in D_HIGH for hz in HZ]
    k, s, V = evaluate(tab({(4, 4.5), (4, 4.62)}, set(hi[:12]), {(4, 4.5), (4, 3.46), (5, 3.46)}), O, OUT / "dry", "stand-in numbers, set 1 (not results)", with_csv=False)
    assert k == "none5to8" and V.holds.tolist() == [True] * 6, (k, V.holds.tolist())
    k, s, V = evaluate(tab({(4, 4.62), (4, 4.0), (5, 4.62), (6, 4.5)}, set(hi[:11]), {(4, 3.46), (5, 3.46), (7, 3.46)}), O, OUT / "dry2", "stand-in numbers, set 2 (not results)", with_csv=False)
    assert k == "upto6" and V.holds.tolist() == [False] * 6, (k, V.holds.tolist())
    k, s, V = evaluate(tab({(4, 4.5), (4, 4.62)}, set(hi), set(), missing={(8, 4.62)}), O, OUT / "dry3", "stand-in numbers, set 3: one run missing (not results)", with_csv=False)
    assert k == "per cell" and V.holds.tolist() == [True, False, True, True, True, True], (k, V.holds.tolist())
    print("dry runs: the sentence takes the hand-worked value for nine classification patterns; the six verdict lines come out all true on one stand-in table and all false on another; "
          "a missing run gives 'per cell', fails the expectation that names its bond dimension and does not count as never failing")


def part_test():
    N, IVn = table(new=True); O, IVo = table(new=False)
    OUT.mkdir(parents=True, exist_ok=True); N.to_csv(OUT / "perrun.csv", index=False); pd.concat([IVo, IVn], ignore_index=True).to_csv(OUT / "intervals.csv", index=False)
    evaluate(N, O, OUT, "Uniform field 3.46 to 4.62 without disorder at bond dimension 4 to 8 with Trotter step 0.0125 (4x4): results (scripts/hzdt_test.py --part test)")
    miss = N[N.label == "missing"]
    if len(miss):
        print(f"WARNING: {len(miss)} runs of the plan are missing: " + ", ".join(f"D{int(x.D)} hz{x.hz:g}" for x in miss.itertuples()))


def part_recheck():
    N = pd.read_csv(OUT / "perrun.csv"); N = N[N.label != "missing"]; rows = []
    for x in N.itertuples():
        r = js.trust_all(paths_new(int(x.D), float(x.hz))["csv"]); rows.append({"run": f"D{int(x.D)} hz{x.hz:g}", "d_T": float(r["t_tot_loop_pair"]) - x.T, "d_T_all": float(r["t_tot_loop_all"]) - x.T_all})
    Rc = pd.DataFrame(rows); d = float(Rc[["d_T", "d_T_all"]].abs().values.max())
    pd.DataFrame([{"n_runs": len(Rc), "max_abs_difference": d}]).to_csv(OUT / "recheck.csv", index=False)
    print(f"recheck: {len(Rc)} runs, largest difference from the tables {d:.2e}"); assert d < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=("selfcheck", "seen", "dry", "test", "recheck")); a = ap.parse_args()
    {"selfcheck": part_selfcheck, "seen": part_seen, "dry": part_dry, "test": part_test, "recheck": part_recheck}[a.part]()

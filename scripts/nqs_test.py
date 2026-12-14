"""Readings of the pilot: neural-network TDVP (NetKet) on our 4x4 problem against exact values.  Frozen before the main run.

    ~/miniconda3/envs/tn-ent/bin/python scripts/nqs_test.py --part selfcheck
    ~/miniconda3/envs/tn-ent/bin/python scripts/nqs_test.py --part tune                       # settings tried on the two tuning conditions
    ~/miniconda3/envs/tn-ent/bin/python scripts/nqs_test.py --part test --tag-fullsum main --tag-mc main

Quantities (the same as for the PEPS runs): normalised error
    e(t) = max( trace distance(rho, rho_exact) / 0.02 , |f_phi - f_phi,exact| / 0.01 )
of the two-site state of the pair, read by full summation over all configurations from the variational state.
Trusted time T = last output time before e first exceeds 1; t = 0 is left out; the window is Jt <= 4 (output step 0.05).
The integrator may pass an output time by one of its steps; the run script records the time actually reached and the
exact state there (same sparse Hamiltonian, checked against the reference files), and e is taken against that state.
T is quoted on the nominal output grid.

How a run ends ("kind"):
    outside  the error exceeded the tolerance at the output time after T (a run that was stopped by the early-stop rule,
             error above 5 tolerances at two consecutive output times, is of this kind: T was fixed before the stop)
    end      within the tolerance at every output time of the window
    budget   stopped by its wall-clock budget while still within the tolerance: T is a lower bound
    failed   broke off for another reason (exception, non-finite value) while within the tolerance: counted as outside
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NQ = os.environ.get("NQ_ROOT", os.path.join(ROOT, "data", "nqs_pilot"))
OUT = os.environ.get("NQ_OUT", os.path.join(NQ, "analysis"))
EX = os.path.join(ROOT, "data", "exact_pulse")
PILOT = os.path.join(ROOT, "data", "nqs_pilot")       # design table and the 3x3 check live here also when NQ_ROOT points elsewhere
JSTR = os.environ.get("NQ_J", "1")                    # rehearsal only: runs at an off-plan coupling (no reference files then)
TD_TOL, F_TOL, TMAX, STEP = 0.02, 0.01, 4.0, 0.2
ALPHAS_FS = (1, 2, 4)        # runs without sampling
ALPHAS_MC = (1, 2)           # runs with Monte Carlo samples
SEEDS = (0, 1, 2)
T_REVIVAL = 1.55             # last output time before pi/2 on the 0.05 grid
# condition: (label, bell, hz, eta, r, exact file).  C0 and C0f are used only to choose settings.
COND = {"C0": ("no pair, no field", "none", 0.0, 0.0, 0, "L4_hx0.5_J1_none/eta0_r0000.npz"),
        "C0f": ("no pair, uniform field 4.62 (control of C2)", "none", 4.62, 0.0, 0, "L4_hx0.5_J1_none_hz4.62/eta0_r0000.npz"),
        "C1": ("pair, no field", "Phi+", 0.0, 0.0, 0, "L4_hx0.5_J1_Phi+/eta0_r0000.npz"),
        "C2": ("pair, uniform field 4.62", "Phi+", 4.62, 0.0, 0, "L4_hx0.5_J1_Phi+_hz4.62/eta0_r0000.npz"),
        "C3": ("pair, random field eta = 8 (r = 3)", "Phi+", 0.0, 8.0, 3, "L4_hx0.5_J1_Phi+/eta8_r0003.npz")}
MAIN = ("C1", "C2", "C3")
BUDGET = "undetermined (time budget)"


def f_phi(rho):
    rho = np.asarray(rho).reshape(4, 4)
    return float((rho[0, 0].real + rho[3, 3].real) / 2 + abs(rho[0, 3]))


def trace_distance(r1, r2):
    d = np.asarray(r1) - np.asarray(r2)
    return float(0.5 * np.abs(np.linalg.eigvalsh((d + d.conj().T) / 2)).sum())


def norm_error(rho, rho_ex):
    """e(t) for arrays of 4x4 matrices; non-finite entries give inf."""
    out = np.full(len(rho), np.inf)
    for k in range(len(rho)):
        if np.isfinite(rho[k]).all():
            out[k] = max(trace_distance(rho[k], rho_ex[k]) / TD_TOL, abs(f_phi(rho[k]) - f_phi(rho_ex[k])) / F_TOL)
    return out


def classify(t, e, done, status):
    """(T, kind) as described in the module docstring; t = 0 is left out."""
    for k in range(1, len(t)):
        if not done[k]:
            return float(t[k - 1]), ("budget" if str(status).startswith("stopped by --max-seconds") else "failed")
        if not (e[k] <= 1.0):
            return float(t[k - 1]), "outside"
    return float(t[-1]), "end"


def exact_on(cond, times):
    z = np.load(os.path.join(EX, COND[cond][5]), allow_pickle=True)
    te = z["times"]
    idx = [int(np.argmin(np.abs(te - t))) for t in times]
    assert max(abs(te[i] - t) for i, t in zip(idx, times)) < 1e-9, "exact reference lacks an output time"
    return z["rho_N"][idx]


def cond_dir(cond, kind, alpha=0, method="", tag=""):
    """kind: 'rbm' | 'statevector' | 'exactcheck'."""
    _, bell, hz, eta, r, _ = COND[cond]
    name = f"L4_hx0.5_J{JSTR}_{bell}" + (f"_hz{hz:g}" if hz else "") + f"_{kind}" + (f"{alpha}" if kind == "rbm" else "") + (f"_{method}" if method else "") + (f"_{tag}" if tag else "")
    return os.path.join(NQ, name), f"eta{eta:g}_r{r:04d}"


def load(cond, alpha, method, seed=0, tag=""):
    d, stem = cond_dir(cond, "rbm", alpha, method, tag)
    f = os.path.join(d, f"{stem}_s{seed}.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    meta = json.load(open(f.replace(".npz", ".json")))
    t = z["times"]
    keep = t <= TMAX + 1e-9
    t = t[keep]
    exf = exact_on(cond, t)                                  # reference files, nominal grid
    done = np.isfinite(z["wall"][keep])
    on_grid = np.abs(z["t_actual"][keep] - t) <= 1e-9
    if "rho_exact" in z.files:
        ex = z["rho_exact"][keep].copy()                     # exact state at the time actually reached
        ex[~done] = exf[~done]
        both = done & on_grid
        ref_gap = float(np.max(norm_error(ex[both], exf[both]))) if (both.any() and JSTR == "1") else np.nan
    else:                                                    # early tuning runs: file reference, on-grid outputs only
        ex, ref_gap = exf, np.nan
        done = done & on_grid
    rho = z["rho_fullsum"][keep].copy()
    rho[~done] = np.nan
    e = norm_error(rho, ex)
    out = dict(t=t, e=e, done=done, meta=meta, ref_gap=ref_gap, offset=float(np.max(np.abs(z["t_actual"][keep] - t)[done])) if done.any() else np.nan, f=np.array([f_phi(x) if np.isfinite(x).all() else np.nan for x in rho]), f_ex=np.array([f_phi(x) for x in ex]),
               wall=float(meta["wall_seconds"]), steps=int(np.nanmax(z["nsteps"])), energy=z["energy"][keep])
    out["T"], out["kind"] = classify(t, e, done, meta["status"])
    if method == "mc":
        rest = z["rho_estimator"][keep].copy()
        rest[~done] = np.nan
        out["e_est"] = norm_error(rest, ex)
        out["f_est"] = np.array([f_phi(x) if np.isfinite(x).all() else np.nan for x in rest])
        out["T_est"], out["kind_est"] = classify(t, out["e_est"], done, meta["status"])
    return out


def compare_label(T, kind, T_ref):
    """Against a reference trusted time: 'longer' / 'same' (within one output step of the reference, 0.2) / 'shorter'.
    A lower bound (kind 'budget') that does not exceed the reference by more than one step decides nothing."""
    if T > T_ref + STEP + 1e-9:
        return "longer"
    if kind == "budget":
        return BUDGET
    if T < T_ref - STEP - 1e-9:
        return "shorter"
    return "same"


def grows_label(Ts, kinds):
    """T does not fall from one size to the next and the largest exceeds the smallest by at least one step."""
    if "budget" in kinds[:-1]:
        return BUDGET
    grows = all(Ts[i + 1] >= Ts[i] - 1e-9 for i in range(len(Ts) - 1)) and Ts[-1] >= Ts[0] + STEP - 1e-9
    if grows:
        return "grows with the size"
    return BUDGET if kinds[-1] == "budget" else "does not grow"


def sampling_label(T_fs, kind_fs, Ts_mc, kinds_mc):
    """Median over the seeds against the run without sampling at the same size."""
    med = float(np.median(Ts_mc))
    if "budget" in kinds_mc:
        return BUDGET
    if med < T_fs - STEP - 1e-9:
        return "sampling limits first"
    return BUDGET if kind_fs == "budget" else "no earlier than without sampling"


def selfcheck():
    t = np.round(np.arange(0, 1.01, 0.05), 10)
    done = np.ones(len(t), bool)
    e = np.zeros(len(t)); e[7] = 1.5
    assert classify(t, e, done, "ok") == (0.30, "outside")
    e = np.zeros(len(t)); e[0] = 9.0
    assert classify(t, e, done, "ok") == (1.0, "end")                       # t = 0 is left out
    e = np.zeros(len(t)); e[5] = np.inf
    assert classify(t, e, done, "ok") == (0.20, "outside")
    e = np.zeros(len(t)); e[1] = 2.0
    assert classify(t, e, done, "ok") == (0.0, "outside")
    e = np.zeros(len(t)); d2 = done.copy(); d2[9:] = False; e[9:] = np.inf
    assert classify(t, e, d2, "stopped by --max-seconds before t=0.45") == (0.40, "budget")
    assert classify(t, e, d2, "exception at t=0.45: X") == (0.40, "failed")
    e = np.zeros(len(t)); e[6] = 7.0; e[7] = 8.0; d3 = done.copy(); d3[8:] = False; e[8:] = np.inf      # early stop after two output times above 5
    assert classify(t, e, d3, "stopped: error above 5 tolerances at two consecutive output times (t=0.35)") == (0.25, "outside")
    bell = np.zeros((4, 4), complex); bell[0, 0] = bell[3, 3] = bell[0, 3] = bell[3, 0] = 0.5
    assert abs(f_phi(bell) - 1) < 1e-12 and abs(f_phi(np.eye(4) / 4) - 0.25) < 1e-12
    assert abs(trace_distance(bell, np.eye(4) / 4) - 0.75) < 1e-12
    assert norm_error(np.array([np.full((4, 4), np.nan)]), np.array([bell]))[0] == np.inf
    assert compare_label(2.6, "outside", 2.2) == "longer" and compare_label(2.4, "outside", 2.2) == "same" and compare_label(1.9, "outside", 2.2) == "shorter"
    assert compare_label(1.9, "budget", 2.2) == BUDGET and compare_label(2.3, "budget", 2.2) == BUDGET and compare_label(2.6, "budget", 2.2) == "longer"
    assert compare_label(4.0, "end", 4.0) == "same" and compare_label(3.8, "outside", 4.0) == "same" and compare_label(3.7, "outside", 4.0) == "shorter"
    assert grows_label([1.0, 1.0, 1.3], ["outside"] * 3) == "grows with the size" and grows_label([1.0, 0.9, 1.3], ["outside"] * 3) == "does not grow"
    assert grows_label([1.0, 1.0, 1.1], ["outside"] * 3) == "does not grow" and grows_label([1.0, 1.0, 1.1], ["outside", "outside", "budget"]) == BUDGET
    assert grows_label([1.0, 1.2, 1.3], ["outside", "outside", "budget"]) == "grows with the size" and grows_label([1.0, 1.2, 1.3], ["outside", "budget", "outside"]) == BUDGET
    assert sampling_label(2.0, "outside", [1.0, 1.7, 2.0], ["outside"] * 3) == "sampling limits first"
    assert sampling_label(2.0, "outside", [1.0, 1.8, 2.0], ["outside"] * 3) == "no earlier than without sampling"
    assert sampling_label(2.0, "budget", [1.0, 1.9, 2.0], ["outside"] * 3) == BUDGET and sampling_label(2.0, "budget", [1.0, 1.5, 2.0], ["outside"] * 3) == "sampling limits first"
    assert sampling_label(2.0, "outside", [1.0, 1.5, 2.0], ["outside", "budget", "outside"]) == BUDGET
    for c in COND:                                                     # exact references exist on the 0.05 grid of the window
        ex = exact_on(c, np.round(np.arange(0, TMAX + 1e-9, 0.05), 10))
        assert ex.shape == (81, 4, 4) and abs(np.trace(ex[0]) - 1) < 1e-10
    assert abs(f_phi(exact_on("C1", [0.0])[0]) - 1) < 1e-10 and abs(f_phi(exact_on("C0", [0.0])[0]) - 0.5) < 1e-10
    assert abs(np.round(np.arange(0, TMAX + 1e-9, 0.05), 10)[31] - T_REVIVAL) < 1e-12 and T_REVIVAL < np.pi / 2 < T_REVIVAL + 0.05
    print("selfcheck ok")


def tune():
    """The two tuning conditions only (no pair): every setting tried, one sub-folder per tag."""
    rows = []
    for c in ("C0", "C0f"):
        base, stem = cond_dir(c, "rbm", 0, "", "")
        base = base[:-len("_rbm0")]
        for d in sorted(glob.glob(base + "_rbm*")):
            for f in sorted(glob.glob(os.path.join(d, stem + "_s*.npz"))):
                meta = json.load(open(f.replace(".npz", ".json")))
                if abs(float(meta["hz"]) - COND[c][2]) > 1e-12 or float(meta["J"]) != float(JSTR):
                    continue
                r = load(c, meta["alpha"], meta["method"], meta["seed"], meta["tag"])
                k = r["done"] & np.isfinite(r["e"])
                k[0] = False
                fixed = meta["integrator"] in ("rk4", "heun") or meta["fixed_step"]
                rows.append(dict(condition=c, alpha=meta["alpha"], method=meta["method"], seed=meta["seed"], tag=meta["tag"], integrator=meta["integrator"], dt=meta["dt"] if fixed else np.nan,
                                 rtol=np.nan if fixed else meta["rtol"], svd_rtol=meta["svd_rtol"], n_samples=meta["n_samples"] if meta["method"] == "mc" else np.nan,
                                 device=meta["device"], T=r["T"], kind=r["kind"], t_last=float(r["t"][r["done"]][-1]) if r["done"].any() else np.nan,
                                 mean_e=float(np.mean(r["e"][k])) if k.any() else np.nan, max_e=float(np.max(r["e"][k])) if k.any() else np.nan,
                                 steps=r["steps"], seconds_loop=meta["seconds_loop"], seconds_per_step=meta["seconds_loop"] / max(meta["steps_total"], 1), status=meta["status"]))
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "tune.csv"), index=False)
    pd.set_option("display.width", 280)
    print(df.drop(columns=["status", "device"]).sort_values(["condition", "method", "alpha", "tag"]).round(4).to_string(index=False))


def test(tag_fs, tag_mc):
    ref = pd.read_csv(os.path.join(PILOT, "design", "reference_conditions.csv")).set_index("condition")
    os.makedirs(OUT, exist_ok=True)
    checks, perrun, curves = [], [], []
    tgrid = np.round(np.arange(0, TMAX + 1e-9, 0.05), 10)
    # check (i): exact evolution with the working-frame Hamiltonian reproduces the reference (Hamiltonian, frame, initial state, observables)
    for c in ("C0", "C1", "C2", "C3"):
        d, stem = cond_dir(c, "exactcheck")
        f = os.path.join(d, stem + "_s0.npz")
        val = None
        if os.path.exists(f):
            z = np.load(f, allow_pickle=True)
            if len(z["times"]) == len(tgrid) and np.allclose(z["times"], tgrid):
                val = float(np.max(norm_error(z["rho_exactcheck"], exact_on(c, tgrid))))
        checks.append(dict(check="(i) exact evolution in the working frame reproduces the reference (max e <= 0.01)", condition=c, value=val, passed=bool(val is not None and val <= 0.01), note=""))
    # check (ii): the variational machinery on 3x3 (state-vector parametrisation against a dense reference)
    f = os.path.join(PILOT, "logs", "test_small.json")
    ts = json.load(open(f)) if os.path.exists(f) else None
    checks.append(dict(check="(ii) 3x3: TDVP with the state-vector parametrisation reproduces a dense reference, all cases", condition="3x3",
                       value=None if ts is None else float(max(x["max_trace_distance"] for x in ts["cases"] if x["pipeline"])), passed=bool(ts is not None and ts["all_passed"]), note=""))
    plan = [(c, al, "fullsum", 0, tag_fs) for c in MAIN for al in ALPHAS_FS] + [(c, al, "mc", s, tag_mc) for c in MAIN for al in ALPHAS_MC for s in SEEDS]
    for c, al, method, s, tag in plan:
        note = f"alpha={al} {method} seed={s}"
        r = load(c, al, method, s, tag)
        if r is None:
            checks.append(dict(check="(iii) planned run present", condition=c, value=None, passed=False, note=note))
            continue
        m = r["meta"]
        checks.append(dict(check="(iv) initial infidelity <= 1e-8", condition=c, value=float(m["fit"]["infidelity"]), passed=bool(m["fit"]["infidelity"] <= 1e-8), note=note))
        checks.append(dict(check="(v) output times within one output step (0.05) of the grid, and the exact state computed alongside agrees with the reference file on the grid (e <= 0.01)",
                           condition=c, value=float(r["offset"]), passed=bool(r["offset"] < 0.05 and (np.isnan(r["ref_gap"]) or r["ref_gap"] <= 0.01) and "rho_exact_missing" not in m), note=note + f" | gap {r['ref_gap']:.2g}"))
        checks.append(dict(check="(vi) the run did not break off outside the two stop rules", condition=c, value=None, passed=bool(r["kind"] != "failed"), note=note + " | " + str(m["status"])[:60]))
        k = r["done"] & np.isfinite(r["e"])
        k[0] = False
        row = dict(condition=c, alpha=al, method=method, seed=s, n_par=m["n_parameters"], T=r["T"], kind=r["kind"], t_last=float(r["t"][r["done"]][-1]) if r["done"].any() else np.nan,
                   max_e=float(np.max(r["e"][k])) if k.any() else np.nan, reaches_first_revival=bool(r["T"] >= T_REVIVAL - 1e-9), status=m["status"], steps=r["steps"], wall_min=r["wall"] / 60,
                   energy_drift=float(np.nanmax(np.abs(r["energy"][r["done"]] - r["energy"][0]))) if r["done"].any() else np.nan, time_offset=r["offset"], device=m["device"])
        if method == "mc":
            row["T_estimator"], row["kind_estimator"] = r["T_est"], r["kind_est"]
        perrun.append(row)
        for i in range(len(r["t"])):
            if r["done"][i]:
                curves.append(dict(condition=c, alpha=al, method=method, seed=s, t=r["t"][i], e=r["e"][i], f=r["f"][i], f_exact=r["f_ex"][i],
                                   e_est=r["e_est"][i] if method == "mc" else np.nan, f_est=r["f_est"][i] if method == "mc" else np.nan))
    P = pd.DataFrame(perrun)
    K = pd.DataFrame(checks)
    A, B, C = [], [], []
    for c in MAIN:
        Tp = float(ref.loc[c, "peps_T_window4"])
        fs = P[(P.condition == c) & (P.method == "fullsum")].set_index("alpha") if len(P) else pd.DataFrame()
        for al in ALPHAS_FS:
            if al in fs.index:
                A.append(dict(condition=c, alpha=al, n_par=int(fs.loc[al, "n_par"]), T=float(fs.loc[al, "T"]), kind=fs.loc[al, "kind"], reaches_first_revival=bool(fs.loc[al, "reaches_first_revival"]),
                              T_peps=Tp, against_peps=compare_label(float(fs.loc[al, "T"]), fs.loc[al, "kind"], Tp)))
        if all(al in fs.index for al in ALPHAS_FS):
            Ts = [float(fs.loc[al, "T"]) for al in ALPHAS_FS]
            kinds = [fs.loc[al, "kind"] for al in ALPHAS_FS]
            B.append(dict(condition=c, **{f"T_alpha{al}": T for al, T in zip(ALPHAS_FS, Ts)}, **{f"kind_alpha{al}": k for al, k in zip(ALPHAS_FS, kinds)}, label=grows_label(Ts, kinds)))
        for al in ALPHAS_MC:
            mc = P[(P.condition == c) & (P.method == "mc") & (P.alpha == al)] if len(P) else pd.DataFrame()
            if len(mc) == len(SEEDS) and al in fs.index:
                Ts, kinds = list(mc["T"].astype(float)), list(mc["kind"])
                med = float(np.median(Ts))
                kind_med = "budget" if "budget" in kinds else "outside"
                C.append(dict(condition=c, alpha=al, T_fullsum=float(fs.loc[al, "T"]), kind_fullsum=fs.loc[al, "kind"], T_mc_min=float(min(Ts)), T_mc_median=med, T_mc_max=float(max(Ts)),
                              kinds_mc="/".join(kinds), T_mc_estimator_median=float(np.median(mc["T_estimator"])), label=sampling_label(float(fs.loc[al, "T"]), fs.loc[al, "kind"], Ts, kinds),
                              T_peps=Tp, against_peps=compare_label(med, kind_med, Tp)))
    A, B, C = pd.DataFrame(A), pd.DataFrame(B), pd.DataFrame(C)
    # expectations written before the run (plan, section 12)
    E = []

    def expect(name, text, ok):
        E.append(dict(expectation=name, text=text, outcome="not evaluated" if ok is None else ("as expected" if ok else "not as expected")))

    expect("Q1", "all checks pass", bool(K.passed.all()))
    big = ALPHAS_FS[-1]
    a2 = A[(A.condition == "C2") & (A.alpha == big)] if len(A) else A
    a1 = A[(A.condition == "C1") & (A.alpha == big)] if len(A) else A
    expect("Q2", f"C2 (strong uniform field): without sampling, alpha = {big} stays within the tolerance up to Jt = 4", None if not len(a2) or a2.kind.iloc[0] == "budget" else bool(a2.kind.iloc[0] == "end"))
    expect("Q3", f"C1 (no field): without sampling, alpha = {big} leaves the tolerance before Jt = 4", None if not len(a1) or a1.kind.iloc[0] == "budget" else bool(a1.kind.iloc[0] in ("outside", "failed")))
    q4 = "with sampling the trusted time (median of three seeds) is nowhere longer than without sampling by more than one step"
    if len(C) == len(MAIN) * len(ALPHAS_MC) and "budget" not in set(C.kind_fullsum) and not C.kinds_mc.str.contains("budget").any():
        expect("Q4", q4, bool((C.T_mc_median <= C.T_fullsum + STEP + 1e-9).all()))
    else:
        expect("Q4", q4, None)
    E = pd.DataFrame(E)
    for nm, df in (("perrun", P), ("checks", K), ("readA", A), ("readB", B), ("readC", C), ("curves", pd.DataFrame(curves)), ("expectations", E)):
        df.to_csv(os.path.join(OUT, nm + ".csv"), index=False)
    pd.set_option("display.width", 280)
    lines = [f"checks passed: {int(K.passed.sum())}/{len(K)}"]
    bad = K[~K.passed]
    if len(bad):
        lines += ["checks not passed:", bad.to_string(index=False)]
    for nm, df in (("(a) without sampling: trusted time against PEPS", A), ("(b) size of the network", B), ("(c) Monte Carlo sampling", C), ("expectations", E),
                   ("runs", P.drop(columns=["status", "device"]) if len(P) else P)):
        lines += ["", "## " + nm, df.round(4).to_string(index=False) if len(df) else "(none)"]
    txt = "\n".join(lines)
    open(os.path.join(OUT, "summary.md"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["selfcheck", "tune", "test"])
    ap.add_argument("--tag-fullsum", default="main", help="tag of the runs without sampling")
    ap.add_argument("--tag-mc", default="main", help="tag of the runs with sampling")
    a = ap.parse_args()
    if a.part == "selfcheck":
        selfcheck()
    elif a.part == "tune":
        tune()
    else:
        test(a.tag_fullsum, a.tag_mc)

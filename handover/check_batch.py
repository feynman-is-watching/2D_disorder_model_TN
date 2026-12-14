"""Technical check of a finished (or partly finished) batch, and the list of files to send back.

    python handover/check_batch.py JOBFILE OUTDIR

For every job of JOBFILE: is the result there, was it made with the right options, versions and seed, do the stored arrays have
the expected sizes, is the state at time 0 the one that was prepared.  Nothing here judges the physics: values are not
interpreted and no run is ever dropped.  Writes OUTDIR/MANIFEST.csv (one line per job: file, md5, run time, peak memory,
counts of undefined read-outs) and prints a summary, including the median run time and memory per kind of run.
Exit code 1 when a job is missing or a check fails.
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

if len(sys.argv) != 3:
    print(__doc__); sys.exit(2)
JOBS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
H = Path(__file__).resolve().parent
want = {l.split("==")[0].lower(): l.strip().split("==")[1] for l in (H / "requirements.txt").read_text().splitlines() if "==" in l and not l.startswith("#")}
FIXED = {"J": 1.0, "hx": 0.5, "hz": 0.0, "bond_W": 0.0, "D": 8, "dt": 0.025, "gloops": 8, "bp_tol": 1e-10, "cutoff": 1e-10, "master_seed": 20261106}


def expected_times(tmax):
    """Output times of the run script: multiples of 0.2 and multiples of pi/2, up to tmax."""
    t = [0.2 * k for k in range(1, int(round(tmax / 0.2)) + 1)] + [n * np.pi / 2 for n in range(1, int(tmax / (np.pi / 2) + 1e-9) + 1)]
    return np.array(sorted(x for x in t if x <= tmax + 1e-9))


def peak_gib(log):
    if not log.exists():
        return ""
    txt = log.read_text(errors="replace")
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt)          # GNU time
    if m:
        return f"{int(m.group(1)) / 2 ** 20:.2f}"
    m = re.search(r"(\d+)\s+maximum resident set size", txt)                    # BSD time (bytes)
    return f"{int(m.group(1)) / 2 ** 30:.2f}" if m else ""


plus = np.full((4, 4), 0.25, complex)                                           # |++><++|
bell = np.zeros((4, 4), complex); bell[0, 0] = bell[0, 3] = bell[3, 0] = bell[3, 3] = 0.5   # Phi+
rows, problems = [], []
jobs = [l.split() for l in JOBS.read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
for L, bl, eta, r, tmax, dense in jobs:
    L, r, tmax, dense = int(L), int(r), float(tmax), dense == "1"
    tag = f"L{L}_{bl}_eta{eta}_r{r}"
    npz = OUT / f"L{L}_hx0.5_J1_{bl}_D8" / f"eta{eta}_r{r:04d}.npz"
    row = {"job": tag, "file": str(npz.relative_to(OUT)), "status": "ok", "md5": "", "wall_min": "", "peak_gib": peak_gib(OUT / "logs/runs" / f"{tag}.log"),
           "undefined_N": "", "undefined_R": "", "undefined_E": "", "bp_unconverged": "", "earlier_attempts": len(list((OUT / "logs/runs").glob(f"{tag}.attempt.*.log")))}
    if not npz.exists() or not npz.with_suffix(".json").exists():
        row["status"] = "missing"; rows.append(row); problems.append(f"{tag}: missing"); continue
    err = []
    try:
        j = json.loads(npz.with_suffix(".json").read_text())
    except Exception as e:   # noqa: BLE001
        row["status"] = f"cannot read the run record: {e!r}"; rows.append(row); problems.append(f"{tag}: cannot read the run record"); continue
    for k, v in {**FIXED, "L": L, "bell": bl, "eta": float(eta), "r": r, "tmax": tmax, "dense": dense}.items():
        if j.get(k) != v:
            err.append(f"{k} = {j.get(k)!r} instead of {v!r}")
    for k in ("numpy", "scipy", "quimb"):
        if j["versions"].get(k) != want[k]:
            err.append(f"{k} {j['versions'].get(k)} instead of {want[k]}")
    try:
        z = np.load(npz)
        t = expected_times(tmax)
        if z["times"].shape != t.shape or np.abs(z["times"] - t).max() > 1e-9:
            err.append("output times differ from the expected ones")
        for s in "NRE":
            if z[f"rho_loop_{s}"].shape != (len(t), 4, 4):
                err.append(f"rho_loop_{s} has the wrong shape")
            if dense and f"rho_dense_{s}" not in z.files:
                err.append(f"rho_dense_{s} is missing")
        d0 = float(np.abs(z["rho_bp_t0"] - (bell if bl == "Phi+" else plus)).max())
        if d0 > 1e-9:
            err.append(f"state at time 0 differs from the prepared one by {d0:.1e}")
        if z["h_field"].shape != (L * L,) or (eta != "0" and not np.any(z["h_field"] != 0)):
            err.append("field landscape missing")
    except Exception as e:   # noqa: BLE001
        err.append(f"cannot read the result file: {e!r}")
    row.update({"md5": hashlib.md5(npz.read_bytes()).hexdigest(), "wall_min": f"{j['wall_seconds'] / 60:.2f}",
                "undefined_N": j["undefined_loop_states"]["N"], "undefined_R": j["undefined_loop_states"]["R"], "undefined_E": j["undefined_loop_states"]["E"],
                "bp_unconverged": sum(j["bp_unconverged"].values())})
    if err:
        row["status"] = "; ".join(err); problems.append(f"{tag}: " + "; ".join(err))
    rows.append(row)

with open(OUT / "MANIFEST.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
ok = [r for r in rows if r["status"] == "ok"]
print(f"jobs {len(rows)}: ok {len(ok)}, missing {sum(r['status'] == 'missing' for r in rows)}, with a failed check {len(rows) - len(ok) - sum(r['status'] == 'missing' for r in rows)}")
print(f"logs of earlier attempts kept in logs/runs: {sum(r['earlier_attempts'] for r in rows)}")
und = sum(int(r[f'undefined_{s}']) for r in ok for s in 'NRE')
print(f"undefined read-outs (stored as NaN; expected now and then, do not re-run for them): {und} in {sum(any(int(r[f'undefined_{s}']) for s in 'NRE') for r in ok)} runs;  runs with unconverged BP: {sum(int(r['bp_unconverged']) > 0 for r in ok)}")
kinds = {}
for r in ok:
    kinds.setdefault(r["job"].split("_eta")[0], []).append(r)
print("run time and peak memory per kind of run (median; minutes, GiB):")
for k, rs in sorted(kinds.items()):
    wm = np.median([float(r["wall_min"]) for r in rs]); pk = [float(r["peak_gib"]) for r in rs if r["peak_gib"]]
    print(f"  {k:12s} n = {len(rs):4d}   {wm:6.1f} min   " + (f"{np.median(pk):.2f} GiB (largest {max(pk):.2f})" if pk else "memory not recorded"))
print(f"wrote {OUT / 'MANIFEST.csv'}")
if problems:
    print("PROBLEMS:"); [print("  - " + p) for p in problems[:40]]; sys.exit(1)
print("ALL JOBS PRESENT AND CHECKED")

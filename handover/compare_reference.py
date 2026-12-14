"""Compare re-runs of the reference jobs with the stored reference results.

    python handover/compare_reference.py OUTDIR

OUTDIR is the folder given to run_batch.sh for handover/reference_jobs.txt.  For every reference run found there, every stored
array is compared with the reference (handover/reference/...).  Timings are not compared.  Writes OUTDIR/reference_compare.csv
and prints PASS or FAIL.  On two machines with different processors the largest difference seen so far was 1e-13; the limit
here is 1e-9.  FAIL means: stop, do not start the batch, send reference_compare.csv and logs/env.txt.
"""
import csv
import sys
from pathlib import Path

import numpy as np

LIMIT = 1e-9
H = Path(__file__).resolve().parent
if len(sys.argv) != 2:
    print(__doc__); sys.exit(2)
OUT = Path(sys.argv[1])
SKIP = ("sec_", "meta")                                    # timings and the run record differ by construction
INFO = ("bp_iter_", "bp_mdiff_", "bp_conv_")               # bookkeeping of the iteration: reported, does not decide PASS/FAIL


def fphi(r):
    return (r[..., 0, 0] + r[..., 3, 3]).real / 2 + np.abs(r[..., 0, 3])


rows, missing, failed = [], [], []
for ref in sorted((H / "reference").glob("*/*.npz")):
    new = OUT / ref.parent.name / ref.name
    tag = f"{ref.parent.name}/{ref.stem}"
    if not new.exists():
        missing.append(tag); rows.append({"run": tag, "status": "not run"}); continue
    a, b = np.load(ref), np.load(new)
    row = {"run": tag, "status": "ok", "worst_array": "", "max_abs_diff": 0.0, "bookkeeping_that_differs": ""}
    if sorted(a.files) != sorted(b.files):
        row["status"] = "different arrays: " + ",".join(sorted(set(a.files) ^ set(b.files)))
    for k in a.files:
        if k.startswith(SKIP) or k not in b.files:
            continue
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape and not k.startswith(INFO):
            row["status"] = f"shape of {k} differs"; continue
        x, y = x.astype(complex), y.astype(complex)
        if k.startswith(INFO):
            if x.shape != y.shape or not np.allclose(x, y, rtol=0, atol=LIMIT, equal_nan=True):
                row["bookkeeping_that_differs"] += k + " "
            continue
        if not (np.isnan(x) == np.isnan(y)).all():
            row["status"] = f"undefined values of {k} at different places"; continue
        d = np.abs(x - y); d = d[np.isfinite(d)]
        m = float(d.max()) if d.size else 0.0
        if m > row["max_abs_diff"]:
            row["max_abs_diff"], row["worst_array"] = m, k
    for s in "NRE":
        df = np.abs(fphi(a[f"rho_loop_{s}"]) - fphi(b[f"rho_loop_{s}"]))
        row[f"max_diff_f_{s}"] = float(np.nanmax(df)) if np.isfinite(df).any() else 0.0
    if row["status"] == "ok" and row["max_abs_diff"] > LIMIT:
        row["status"] = f"difference above {LIMIT:g}"
    if row["status"] != "ok":
        failed.append(tag)
    rows.append(row)

cols = ["run", "status", "max_abs_diff", "worst_array", "max_diff_f_N", "max_diff_f_R", "max_diff_f_E", "bookkeeping_that_differs"]
with open(OUT / "reference_compare.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow({c: r.get(c, "") for c in cols}) for r in rows]
for r in rows:
    print(f"{r['run']:42s} {r['status']:28s} " + (f"largest difference {r['max_abs_diff']:.1e} ({r['worst_array']})" + (f"   bookkeeping differs: {r['bookkeeping_that_differs']}" if r["bookkeeping_that_differs"] else "") if "max_abs_diff" in r else ""))
done = len(rows) - len(missing)
print(f"\ncompared {done} of {len(rows)} reference runs; not run: {len(missing)}; failed: {len(failed)}   (limit {LIMIT:g})")
if failed or done == 0:
    print("FAIL" if failed else "nothing to compare"); sys.exit(1)
print("PASS" + ("" if not missing else "  (for the runs that were made; run the rest before starting a batch)"))

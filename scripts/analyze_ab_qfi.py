#!/usr/bin/env python3
"""Method 1: post-evolution AB phase QFI from one PEPS output directory.

No PEPS imports, checkpoint writes, or time evolution. Each input NPZ is one
realization from run_magnetization_entanglement.py. Only NumPy is required.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

G = np.diag([1., 0., 0., -1.])  # (Z_A + Z_B)/2 in 00,01,10,11 order
QFI_TOL = 1e-12
CONVENTION = "SLD QFI, pure-state 4 Var(G), no division by 2 or 4"
VARYING = {"eta", "r", "wall_seconds", "x_only_exact_by_symmetry"}


def physical(matrix, tol):
    """Reject failed contractions. Repair only tolerance-scale roundoff."""
    if not np.isfinite(matrix).all():
        return None, "nonfinite"
    if np.max(np.abs(matrix - matrix.conj().T)) > tol:
        return None, "nonhermitian"
    if abs(np.trace(matrix) - 1) > tol:
        return None, "bad_trace"
    h = (matrix + matrix.conj().T) / 2
    h /= np.trace(h).real
    vals, vecs = np.linalg.eigh(h)
    if vals[0] < -tol:
        return None, "negative_eigenvalue"
    vals = vals.clip(min=0)
    return (vecs * (vals / vals.sum())) @ vecs.conj().T, "ok"


def qfi(rho):
    """SLD QFI for a normalized two-spin state, matching tnent.measures.qfi."""
    p, u = np.linalg.eigh(rho)
    p = p.clip(min=0)
    den = p[:, None] + p[None, :]
    num = (p[:, None] - p[None, :])**2
    w = np.divide(num, den, out=np.zeros_like(num), where=den > QFI_TOL)
    return float(2 * np.sum(w * np.abs(u.conj().T @ G @ u)**2))


class Accumulator:
    """One (eta, readout) group. O(T) memory, independent of lattice size."""
    def __init__(self, ntime):
        self.nfiles = 0
        self.n = np.zeros(ntime, dtype=np.int64)
        self.sum_rho = np.zeros((ntime, 4, 4), dtype=np.complex128)
        self.mean = np.zeros(ntime)
        self.m2 = np.zeros(ntime)

    def add(self, k, rho):
        value = qfi(rho)
        self.sum_rho[k] += rho
        self.n[k] += 1
        delta = value - self.mean[k]
        self.mean[k] += delta / self.n[k]
        self.m2[k] += delta * (value - self.mean[k])
        return value

    def finish(self):
        avg = np.full(self.sum_rho.shape, np.nan + 1j*np.nan, complex)
        ok = self.n > 0
        avg[ok] = self.sum_rho[ok] / self.n[ok, None, None]
        avg[ok] = (avg[ok] + avg[ok].conj().swapaxes(-1, -2)) / 2
        avg[ok] /= np.trace(avg[ok], axis1=-2, axis2=-1).real[:, None, None]
        first = np.where(ok, self.mean, np.nan)
        second = np.full_like(first, np.nan)
        sem = np.full_like(first, np.nan)
        multi = self.n > 1
        sem[multi] = np.sqrt(np.maximum(0., self.m2[multi]) /
                             (self.n[multi] * (self.n[multi] - 1)))
        for k in np.flatnonzero(ok):
            second[k] = qfi(avg[k])
        if np.any(second > first + 1e-9) or np.any(first > 4 + 1e-9):
            raise ArithmeticError("QFI bounds failed. Check inputs and normalization.")
        return avg, first, second, sem


def inspect_inputs(folder, requested, expected):
    paths = sorted(folder.glob("eta*_r*.npz"))
    if not paths:
        raise ValueError("Select one L..._<digest> directory containing eta*_r*.npz")
    manifest, common, methods = {}, None, None
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            data = json.loads(str(f["meta"].item()))
            if data["engine"] != "peps":
                raise ValueError(f"{path.name}: expected PEPS metadata")
            eta, r = float(data["eta"]), data["r"]
            if not math.isfinite(eta) or type(r) is not int or r < 0:
                raise ValueError(f"{path.name}: invalid eta or r")
            if (eta, r) in manifest:
                raise ValueError(f"duplicate realization eta={eta} r={r}")
            config = {k:v for k,v in data.items() if k not in VARYING}
            if common is None:
                common = config
                times = np.asarray(common["times"], dtype=float)
                if (times.ndim != 1 or not times.size or not np.isfinite(times).all()
                        or not np.all(np.diff(times) > 0)):
                    raise ValueError("invalid time grid")
                methods = tuple(requested or (["bp", "loop"] if common["gloops"] else ["bp"]))
                if len(set(methods)) != len(methods):
                    raise ValueError("duplicate readout method")
            if (config != common or not np.array_equal(f["times"], times)
                    or not np.array_equal(f["pair"], common["pair"])):
                raise ValueError(f"{path.name}: mixed configuration, pair or time grid")
            for key in ["bp_converged", *(m + "_rho_AB" for m in methods)]:
                if key not in f.files:
                    raise ValueError(f"{path.name}: missing {key}")
            manifest[eta, r] = path
    if expected is not None:
        for eta in {eta for eta, _ in manifest}:
            if sum(x == eta for x, _ in manifest) != expected:
                raise ValueError(f"unexpected realization count for eta={eta}, expected {expected}")
    return manifest, common, times, methods


def analyze(folder, out, methods=None, expected=None):
    manifest, config, times, methods = inspect_inputs(folder, methods, expected)
    tol = float(config["rdm_tol"])
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("invalid rdm_tol")
    out.mkdir(parents=True, exist_ok=False)
    groups = {}
    with (out / "by_realization.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["eta","method","r","t","qfi_AB","status","source"])
        for (eta, r), path in sorted(manifest.items()):
            with np.load(path, allow_pickle=False) as z:
                flags = z["bp_converged"]
                if flags.shape != times.shape or flags.dtype.kind != "b":
                    raise ValueError(f"{path.name}: expected boolean bp_converged[T]")
                for method in methods:
                    matrices = z[method + "_rho_AB"]
                    if matrices.shape != (len(times), 4, 4) or matrices.dtype.kind != "c":
                        raise ValueError(f"{path.name}: expected complex {method}_rho_AB[T,4,4]")
                    if (eta, method) not in groups:
                        groups[eta, method] = Accumulator(len(times))
                    acc = groups[eta, method]
                    acc.nfiles += 1
                    for k, t in enumerate(times):
                        if not flags[k]:
                            rho, status = None, "bp_not_converged"
                        else:
                            rho, status = physical(matrices[k], tol)
                        value = acc.add(k, rho) if rho is not None else np.nan
                        writer.writerow([eta,method,r,t,value,status,path.name])

    reports = {}
    skipped = 0
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["eta","method","t","n_total","n_valid","n_excluded",
                         "mean_qfi","qfi_of_mean_rho","gap","mean_qfi_sem"])
        for (eta, method), acc in sorted(groups.items()):
            avg, first, second, sem = acc.finish()
            reports[eta, method] = (first, second)
            np.savez_compressed(out / f"eta{eta!r}_{method}_mean.npz",
                                times=times, eta=eta, method=method, n_total=acc.nfiles,
                                pair=config["pair"], generator=G, n_valid=acc.n,
                                mean_rho_AB=avg, mean_qfi=first, qfi_of_mean_rho=second,
                                gap=first-second, mean_qfi_sem=sem)
            for k,t in enumerate(times):
                omitted = int(acc.nfiles - acc.n[k])
                skipped += omitted
                writer.writerow([eta,method,t,acc.nfiles,acc.n[k],omitted,
                                 first[k],second[k],first[k]-second[k],sem[k]])
    details = dict(config, generator_AB="(Z_A+Z_B)/2", encoding="after_evolution",
                   qfi_tol=QFI_TOL, convention=CONVENTION,
                   methods=methods, samples=len(manifest), excluded_readouts=skipped,
                   realizations={str(e):sorted(r for eta,r in manifest if eta==e)
                                 for e in sorted({eta for eta,_ in manifest})})
    (out / "analysis.json").write_text(json.dumps(details,indent=2), encoding="utf-8")
    print(f"{len(manifest)} files, {skipped} excluded (method, r, eta, t) entries. See {out}")
    return times, reports


def plot(out, times, reports):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for method in sorted({m for _,m in reports}):
        fig, axes = plt.subplots(1,2,figsize=(10,4),sharey=True,layout="constrained")
        for (eta, m), curves in sorted(reports.items()):
            if m == method:
                for ax, curve in zip(axes, curves):
                    ax.plot(times, curve, label=f"η = {eta:g}", marker="." if len(times)<12 else None)
        for ax, title in zip(axes, ["Mean of realization QFIs", "QFI of mean AB state"]):
            ax.set(title=title, xlabel="Time", ylim=(-.08,4.1))
            ax.axhline(2, color="0.5", ls="--", lw=1)
            ax.grid(alpha=.18)
        axes[0].set_ylabel("AB phase QFI")
        axes[1].legend(ncol=2, fontsize=8)
        fig.suptitle(f"Post-evolution common Z rotation  ·  {method.upper()}")
        fig.savefig(out / f"ab_qfi_{method}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="one PEPS config folder containing eta*_r*.npz")
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument("--methods", nargs="+", choices=["bp","loop"], help="default: all configured PEPS readouts")
    p.add_argument("--expect-count", type=int, help="require this many files for each observed eta")
    p.add_argument("--plot", action="store_true", help="also save a PNG per method (requires matplotlib)")
    args = p.parse_args()
    try:
        times, reports = analyze(args.folder, args.out, args.methods, args.expect_count)
        if args.plot:
            plot(args.out, times, reports)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        p.error(str(exc))

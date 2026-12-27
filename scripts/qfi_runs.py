#!/usr/bin/env python3
"""AB phase sensitivity in the unpulsed N trajectory. Reads run1 OR run2.
Use one input per output to avoid double-counting shared realizations.
Requires NumPy only. No quimb import, checkout, fetch or PEPS evolution.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from analyze_ab_qfi import Accumulator, CONVENTION, G, QFI_TOL, physical, qfi
from qfi_resample import BOOTSTRAP_DEFAULT, BOOTSTRAP_SEED, COLUMNS as RESAMPLE, resample_columns

TIME_TOL = 1e-8
PEPS_METHODS = ("loop", "bp", "dense")
PHYS = ("L", "bell", "J", "hx", "hz", "bond_W", "master_seed", "pair", "tmax")
NUM = ("D", "dt", "cutoff", "gloops", "bp_tol")
RUN1_FILE = re.compile(r"out/run1/(?:ed|peps)/L[^/]+/eta[^/]+_r\d+\.npz$")


def from_git(commit):
    """Read only selected NPZ blobs, even in a sparse checkout."""
    listing = subprocess.check_output(["git", "ls-tree", "-r", "-z", commit, "--",
                                       "out/run1/peps", "out/run1/ed"])
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        try:
            for entry in listing.split(b"\0"):
                if not entry:
                    continue
                attrs, raw_name = entry.split(b"\t", 1)
                name = raw_name.decode("utf-8", errors="replace")
                if not RUN1_FILE.fullmatch(name):
                    continue
                oid = attrs.split()[2]
                proc.stdin.write(oid+b"\n")
                proc.stdin.flush()
                fields = proc.stdout.readline().split()
                if len(fields)!=3 or fields[:2] != [oid,b"blob"]:
                    raise ValueError(f"{name}: missing Git blob")
                payload = proc.stdout.read(int(fields[2]))
                if proc.stdout.read(1) != b"\n" or not payload.startswith(b"PK"):
                    raise ValueError(f"{name}: corrupt NPZ or unresolved LFS pointer")
                yield name, io.BytesIO(payload)
        finally:
            proc.stdin.close()
            proc.stdout.close()
        if proc.wait():
            raise RuntimeError("git cat-file failed, check results/run1 and local Git objects")


def from_disk(root, run):
    dirs = [root / "peps", root / "ed"] if run == "run1" else [root]
    for folder in dirs:
        for path in sorted(folder.glob("L*/eta*_r*.npz")):
            yield path.relative_to(root).as_posix(), path


def indices(source, target):
    """Time alignment with no extrapolation or positional joins."""
    idx = np.array([np.argmin(abs(source-t)) for t in target])
    if np.any(abs(source[idx]-target) >= TIME_TOL) or len(set(idx)) != len(idx):
        raise ValueError("mismatched or ambiguous time grid")
    return idx


def unpack(z, run):
    meta = json.loads(str(z["meta"].item()))
    L, eta, r = meta["L"], float(meta["eta"]), meta["r"]
    if type(r) is not int or r < 0 or not np.isfinite(eta) or L < 2:
        raise ValueError("invalid L, eta, or realization")
    times = np.asarray(z["times"], dtype=float)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("invalid time grid")
    if "pair" in z.files and not np.array_equal(z["pair"], meta["pair"]):
        raise ValueError("AB order disagrees with metadata")
    if run == "run1":
        peps = "rho_loop_N" in z.files
        keys = {m:f"rho_{m}_N" for m in PEPS_METHODS} if peps else {"exact":"rho_N"}
        flag = "bp_conv_N"
        if peps and times[0] == 0:
            raise ValueError("run1 N branch should not contain t=0")
    else:
        if meta["engine"] not in ("exact","peps") or not np.array_equal(meta["times"], times):
            raise ValueError("invalid run2 engine/time metadata")
        peps = meta["engine"] == "peps"
        keys = {m:f"{m}_rho_AB" for m in PEPS_METHODS} if peps else {"exact":"exact_rho_AB"}
        flag = "bp_converged"
    if peps and not meta["dense"]:
        keys.pop("dense")
    if peps and not meta["gloops"]:
        keys.pop("loop")
    flags = z[flag] if peps else np.ones(times.shape, bool)
    if flags.dtype.kind != "b" or flags.shape != times.shape:
        raise ValueError("invalid BP convergence array")
    tol = float(meta.get("rdm_tol", 1e-10))
    if not np.isfinite(tol) or not 0 <= tol < 1:
        raise ValueError("invalid RDM tolerance")
    params = {k:meta[k] for k in PHYS}
    setup = {k:meta[k] for k in NUM} if peps else {}
    setup.update(rdm_tol=tol, git=meta.get("git"), methods=sorted(keys))
    matrices = {m:z[key] for m,key in keys.items()}
    for m, mat in matrices.items():
        if mat.shape != (len(times),4,4) or mat.dtype.kind != "c":
            raise ValueError(f"expected complex {keys[m]} with shape (T,4,4)")
    bp0 = z["rho_bp_t0"] if peps and run=="run1" else None
    return L, eta, r, times, params, setup, matrices, flags, bp0


def collect(inputs, run):
    # Keys include the readout method. Never use host, file time or elapsed
    # seconds as grouping keys. Only the AB state and its validity are retained.
    states, grids, configs, setups = {}, {}, {}, {}
    initial, sources = [], {}
    for name, blob in inputs:
        try:
            with np.load(blob, allow_pickle=False) as z:
                L,e,r,ts,params,setup,mats,flags,bp0 = unpack(z,run)
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc
        kind = "peps" if "bp" in mats else "exact"
        key = (L,kind)
        if configs.setdefault(L,params) != params or setups.setdefault(key,setup) != setup:
            raise ValueError(f"{name}: mixed physical or numerical settings")
        if not np.array_equal(grids.setdefault(key,ts),ts):
            raise ValueError(f"{name}: inconsistent time grid within method")
        if (L,kind,e,r) in sources:
            raise ValueError(f"{name}: duplicate (L, engine, eta, r)")
        sources[L,kind,e,r] = name
        if bp0 is not None:
            rho, status = physical(bp0,setup["rdm_tol"])
            initial.append([L,e,r,status,qfi(rho) if rho is not None else np.nan])
        for m, matrices in mats.items():
            # BP convergence is irrelevant to dense and exact states.
            keep = flags if m in ("bp","loop") else np.ones(len(ts),bool)
            states[L,e,m,r] = [physical(mat,setup["rdm_tol"]) if good
                               else (None,"bp_not_converged") for mat,good in zip(matrices,keep)]
    if not states:
        raise ValueError("No AB inputs. Use the run1 root or run2/data, not a single NPZ.")
    # Report ED at the matching PEPS times. In particular, run1 has 207 ED
    # times and only 56 PEPS times on L4. No artificial t0 for PEPS loop.
    for L in configs:
        if (L,"peps") in grids and (L,"exact") in grids:
            idx = indices(grids[L,"exact"],grids[L,"peps"])
            for key, seq in states.items():
                if key[0]==L and key[2]=="exact":
                    states[key] = [seq[k] for k in idx]
    times = {L:grids.get((L,"peps"),grids.get((L,"exact"))) for L in configs}
    return states,times,configs,setups,initial,sources


def coverage(sources, run):
    expected = set()
    for L in ([4,5,6,8,10,16] if run=="run1" else [4,5,6,8,10]):
        stop = (40 if L==4 else 16) if run=="run1" else 15
        for kind in (["peps","exact"] if L==4 else ["peps"]):
            for eta in (1,2,4,8,16):
                expected.update((L,kind,eta,r) for r in range(10,stop))
    return sorted(expected-set(sources)), sorted(set(sources)-expected)


def writer(fp, header):
    w = csv.writer(fp)
    w.writerow(header.split())
    return w


def paired_ed(out, states, times, groups):
    """Use the exact same surviving sample IDs for both sides of each error."""
    with (out/"ed_check.csv").open("w",newline="",encoding="utf-8") as fp:
        w = writer(fp,"L eta method t n_common mean_qfi_err qfi_of_mean_rho_err mean_abs_sample_err")
        for (L,e,m), rs in sorted(groups.items()):
            if m=="exact" or (L,e,"exact") not in groups:
                continue
            common = sorted(set(rs).intersection(groups[L,e,"exact"]))
            for k,t in enumerate(times[L]):
                pairs = [(states[L,e,m,r][k][0],states[L,e,"exact",r][k][0]) for r in common]
                pairs = [(a,b) for a,b in pairs if a is not None and b is not None]
                err = [np.nan]*3
                if pairs:
                    diffs = np.array([qfi(a)-qfi(b) for a,b in pairs])
                    avg, ref = np.mean(np.array(pairs),axis=0)
                    err = [diffs.mean(), qfi(avg)-qfi(ref), abs(diffs).mean()]
                w.writerow([L,e,m,t,len(pairs),*err])


def analyze_runs(inputs, run, out, *, strict=False, commit=None, n_boot=BOOTSTRAP_DEFAULT):
    states,times,configs,setups,initial,sources = collect(inputs,run)
    missing,extra = coverage(sources,run)
    if strict and (missing or extra):
        raise ValueError(f"handover mismatch: missing {len(missing)}, unexpected {len(extra)} files")
    out.mkdir(parents=True,exist_ok=False)
    (out/"states").mkdir()
    groups = defaultdict(list)
    for L,e,m,r in states:
        groups[L,e,m].append(r)
    excluded = Counter()
    stats = {}
    with (out/"by_realization.csv").open("w",newline="",encoding="utf-8") as f1, \
         (out/"summary.csv").open("w",newline="",encoding="utf-8") as f2:
        samples = writer(f1,"L eta method r t qfi_AB status source")
        summary = writer(f2,"L eta method t n_total n_valid n_excluded mean_qfi qfi_of_mean_rho gap mean_qfi_sem "
                         + " ".join(RESAMPLE))
        for (L,e,m), rs in sorted(groups.items()):
            ts = times[L]
            acc = Accumulator(len(ts))
            rs = sorted(rs)
            acc.nfiles = len(rs)
            arr = np.full((len(rs),len(ts)),np.nan)
            for i,r in enumerate(rs):
                name = sources[L,"exact" if m=="exact" else "peps",e,r]
                for k,(rho,status) in enumerate(states[L,e,m,r]):
                    if rho is not None:
                        arr[i,k] = acc.add(k,rho)
                    else:
                        excluded[status] += 1
                    samples.writerow([L,e,m,r,ts[k],arr[i,k],status,name])
            avg, first, second, sem = acc.finish()
            resampled = resample_columns([states[L,e,m,r] for r in rs], len(ts), n_boot)
            for k,t in enumerate(ts):
                summary.writerow([L,e,m,t,len(rs),acc.n[k],len(rs)-acc.n[k],first[k],
                                  second[k],first[k]-second[k],sem[k],*(resampled[c][k] for c in RESAMPLE)])
            np.savez_compressed(out/"states"/f"L{L}_eta{e!r}_{m}.npz",
                L=L,eta=e,method=m,pair=configs[L]["pair"],times=ts,
                r=rs,qfi_AB=arr,n_valid=acc.n,mean_rho_AB=avg,mean_qfi=first,
                qfi_of_mean_rho=second,mean_qfi_sem=sem,gap=first-second,
                generator=G,qfi_tol=QFI_TOL,convention=CONVENTION,**resampled)
            stats[L,e,m] = (first,second)
    paired_ed(out,states,times,groups)
    if initial:
        with (out/"bp_initial.csv").open("w",newline="",encoding="utf-8") as fp:
            writer(fp,"L eta r status qfi_AB").writerows(sorted(initial))
    meta = dict(run=run,commit=commit,protocol="N",encoding="after_evolution",
                generator="(Z_A+Z_B)/2",qfi_tol=QFI_TOL,convention=CONVENTION,
                input_count=len(sources),excluded=dict(excluded),configs=configs,
                settings={f"L{L}_{kind}":cfg for (L,kind),cfg in setups.items()},
                time_match_tol=TIME_TOL,missing_from_handover=missing,extra_vs_handover=extra,
                bootstrap=dict(resamples=n_boot,seed=BOOTSTRAP_SEED,interval="2.5-97.5 percentile of naive F_B"),
                jackknife="leave-one-out bias correction of F_B")
    (out/"analysis.json").write_text(json.dumps(meta,indent=2,allow_nan=False),encoding="utf-8")
    print(f"{run}: {len(sources)} files, {len(groups)} groups, excluded {dict(excluded)}")
    print(f"vs handover: {len(missing)} missing, {len(extra)} extra. Output: {out}")
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--run1",type=Path,help="out/run1 directory with peps/ and ed/")
    group.add_argument("--run2",type=Path,help="out/run2/data directory")
    group.add_argument("--run1-ref",help="local Git ref containing out/run1 e.g. results/run1")
    p.add_argument("--out",type=Path,required=True,help="new directory")
    p.add_argument("--strict",action="store_true",help="require all handover (L, engine, eta, r) IDs")
    p.add_argument("--bootstrap",type=int,default=BOOTSTRAP_DEFAULT,help="bootstrap resamples for F_B (0: skip)")
    a = p.parse_args()
    run = "run2" if a.run2 else "run1"
    commit = None
    if a.run1_ref:
        commit = subprocess.check_output(["git","rev-parse","--verify","--end-of-options",
                                          a.run1_ref+"^{commit}"],text=True).strip()
        inputs = from_git(commit)
    else:
        root = a.run2 or a.run1
        mark = root.parent/"code_commit.txt" if a.run2 else root/"code_commit.txt"
        if mark.is_file():
            commit = mark.read_text(encoding="utf-8").strip()
        inputs = from_disk(root,run)
    if a.out.exists():
        p.error("output already exists, choose a new directory")
    analyze_runs(inputs,run,a.out,strict=a.strict,commit=commit,n_boot=a.bootstrap)


if __name__=="__main__":
    main()

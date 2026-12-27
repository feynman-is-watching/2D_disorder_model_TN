#!/usr/bin/env python3
"""Reproduce the rounded checks in handover 7.4 and compare matched samples.
Read actual run1 files (or the local Git ref) or the server's run2 data.
"""
import argparse
import csv
import subprocess
from pathlib import Path
import numpy as np
from qfi_runs import from_disk, from_git, collect, indices, writer
from analyze_ab_qfi import qfi

# Handover 7.4 (r=10..14). Its t=2 and t=5 labels disagree with the
# stored grid. Report both values and check the match across all 36 cells.
LABELED_TIMES = np.array([2.,5.,10.])
MATCHING_TIMES = np.array([1.8,4.6,10.])
CHECK = {
    (1,"loop"):  ([.127,.054,.041],[.046,.045,.039]),
    (1,"exact"): ([.126,.040,.034],[.045,.031,.032]),
    (4,"loop"):  ([.228,.119,.046],[.046,.035,.018]),
    (4,"exact"): ([.229,.116,.036],[.047,.034,.015]),
    (16,"loop"): ([.721,.891,.064],[.147,.076,.012]),
    (16,"exact"):([.721,.892,.064],[.147,.076,.012]),
}


def metrics(states, L, eta, method, rs, k):
    matrices = [states[L,eta,method,r][k][0] for r in rs]
    if any(m is None for m in matrices):
        raise ValueError(f"missing check state: {(L,eta,method,k)}")
    scores = np.array([qfi(m) for m in matrices])
    return scores.mean(),qfi(np.mean(matrices,axis=0)),scores.std(ddof=1)/np.sqrt(len(rs))


def bell_coherence(states, L, eta, rs, k):
    """Compare mean |<00|rho|11>| with |<00|mean rho|11>| for the same IDs."""
    c = np.array([states[L,eta,"loop",r][k][0][0,3] for r in rs])
    return np.abs(c).mean(), abs(c.mean())


def audit(inputs,run,out):
    states, ts, configs, _, initial, _ = collect(inputs,run)
    comparisons = []
    idx = indices(ts[4], MATCHING_TIMES)
    labeled = indices(ts[4], LABELED_TIMES)
    for (e,m), expected in CHECK.items():
        for j,k in enumerate(idx):
            values = metrics(states,4,e,m,range(10,15),k)
            at_label = metrics(states,4,e,m,range(10,15),labeled[j])
            for i,label in enumerate(("mean_qfi","qfi_of_mean_rho")):
                diff = abs(values[i]-expected[i][j])
                comparisons.append([e,m,label,expected[i][j],ts[4][labeled[j]],at_label[i],
                                    ts[4][k],values[i],diff,diff<.0005000001])
    if run=="run1":
        zero = [v for _,_,_,_,v in initial]
    else:
        zero = [qfi(seq[0][0]) for (L,_,_,_),seq in states.items()
                if ts[L][0]==0 and seq[0][0] is not None]
    if not zero or not np.allclose(zero,4,rtol=0,atol=1e-9):
        raise ValueError("Phi+ initial value failed")
    with (out/"handover_check.csv").open("w",newline="",encoding="utf-8") as fp:
        writer(fp,"eta method metric handover_rounded labeled_t value_at_labeled_t "
                  "matching_t value_at_matching_t abs_diff match").writerows(comparisons)
    if not all(row[-1] for row in comparisons):
        raise ValueError("Check handover_check.csv for rounding mismatches")
    print(f"{len(comparisons)} values at t=1.8,4.6,10 (labeled 2,5,10) "
          f"and {len(zero)} initial states verified")
    with (out/"matched_pi_half.csv").open("w",newline="",encoding="utf-8") as fp:
        w = writer(fp,"L eta t r_first r_last n mean_qfi qfi_of_mean_rho mean_qfi_sem "
                      "mean_abs_rho_00_11 abs_mean_rho_00_11")
        for L in sorted(configs):
            k = indices(ts[L],np.array([np.pi/2]))[0]
            groups = [range(10,15)] if run=="run2" else [range(10,16)]
            if run=="run1" and L==4:
                groups.extend([range(n,n+6) for n in (16,22,28,34)])
                groups.append(range(10,40))
            for e in (1,2,4,8,16):
                for rs in groups:
                    w.writerow([L,e,ts[L][k],rs[0],rs[-1],len(rs),
                                *metrics(states,L,e,"loop",rs,k),*bell_coherence(states,L,e,rs,k)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run1",type=Path)
    g.add_argument("--run1-ref")
    g.add_argument("--run2",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    run="run2" if a.run2 else "run1"
    if a.run1_ref:
        commit=subprocess.check_output(["git","rev-parse","--verify","--end-of-options",
                                        a.run1_ref+"^{commit}"],text=True).strip()
        inp=from_git(commit)
    else:
        inp=from_disk(a.run1 or a.run2,run)
    audit(inp,run,a.out)

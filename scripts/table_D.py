#!/usr/bin/env python
"""Summarise PEPS-vs-exact comparison CSVs (scripts/compare_peps_exact.py) into one table.

For every run (L, D, dt, eta, r): maxima over t <= 1, 2, 5, 10 of the time-evolution error (dense PEPS vs exact),
the contraction error (BP / loop RDM vs dense PEPS) and the total error (loop RDM vs exact); the trusted time
t_trust = largest t such that for all t' <= t the pair fidelity error <= 0.01 and the pair RDM trace distance <= 0.02
(separately for the dense state, "evo", and for the loop-corrected BP result, "loop"); and the loop decay rate c at
t = 0.5, 1, 2, 5. Then the mean over realisations per (L, D, dt, eta).

  python scripts/table_D.py "data/peps/compare/*.csv" --out data/peps/table_D.csv --md report/D_tables.md
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

# optional _W<W> after the Bell tag marks bond-disorder runs (2026-11-10); absent = W 0
PAT = re.compile(r"L(?P<L>\d+)_hx(?P<hx>[\d.]+)_J(?P<J>[\d.-]+)_(?P<bell>[^_]+)(?:_W(?P<W>[\d.]+))?_D(?P<D>\d+)_dt(?P<dt>[\d.]+)(?:_g(?P<g>\d+))?_eta(?P<eta>[\d.]+)_r(?P<r>\d+)")


REGIONS = ("pair", "tri", "plaq", "line4")


def t_trust(df, fcol, tdcol, f_tol=0.01, td_tol=0.02, only_dense=False, extra_f=(), extra_td=()):
    """Largest t such that every earlier time satisfies all tolerances; an undefined (NaN) error counts as a failure.
    With only_dense, times without a dense contraction are skipped (not failures). extra_f / extra_td add further
    columns with the same tolerances (the full pre-registered criterion: F and C_ab errors <= 0.01, all region RDM
    trace distances <= 0.02)."""
    if only_dense and "dense" in df:
        df = df[df.dense.astype(bool)]
    ok = (df[fcol] <= f_tol) & (df[tdcol] <= td_tol)
    for c in extra_f:
        ok &= df[c] <= f_tol
    for c in extra_td:
        ok &= df[c] <= td_tol
    ok = ok.fillna(False).values
    if ok.all():
        return float(df.t.iloc[-1])
    first_bad = int(np.argmin(ok))
    return float(df.t.iloc[first_bad - 1]) if first_bad > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(args.pattern)):
        m = PAT.search(Path(f).stem)
        if not m:
            continue
        df = pd.read_csv(f)
        row = {k: (float(v) if k in ("hx", "J", "dt", "eta") else (int(v) if k in ("L", "D", "r") else v)) for k, v in m.groupdict().items() if k not in ("g", "W")}
        row["gloops"] = int(m.group("g")) if m.group("g") else 6
        row["W"] = float(m.group("W")) if m.group("W") else 0.0
        dense = "td_evo_pair" in df and df.td_evo_pair.notna().any()
        for T in (1, 2, 5, 10):
            sub = df[df.t <= T + 1e-9]
            if dense:
                row[f"evo_td_pair_T{T}"] = sub.td_evo_pair.max(); row[f"evo_td_plaq_T{T}"] = sub.td_evo_plaq.max()
                row[f"evo_dF_T{T}"] = sub.dfef_ab.max(); row[f"evo_dS_T{T}"] = sub.dS_half.max()
                row[f"bp_td_pair_T{T}"] = sub.td_bp_pair.max(); row[f"loop_td_pair_T{T}"] = sub.td_loop_pair.max()
                row[f"bp_td_plaq_T{T}"] = sub.td_bp_plaq.max(); row[f"loop_td_plaq_T{T}"] = sub.td_loop_plaq.max()
            row[f"looptot_td_pair_T{T}"] = sub.td_looptot_pair.max(); row[f"bptot_td_pair_T{T}"] = sub.td_bptot_pair.max()
            row[f"looptot_dF_T{T}"] = sub.loop_dfef_ab.max(); row[f"bptot_dF_T{T}"] = sub.bp_dfef_ab.max()
        if dense:
            row["t_trust_evo"] = t_trust(df, "dfef_ab", "td_evo_pair", only_dense=True)
            row["t_trust_evo_all"] = t_trust(df, "dfef_ab", "td_evo_pair", only_dense=True, extra_f=("dC_ab",),
                                             extra_td=tuple(f"td_evo_{r}" for r in REGIONS[1:]))  # KeyError if a region is missing
        row["t_trust_loop"] = t_trust(df, "loop_dfef_ab", "td_looptot_pair")
        row["t_trust_bp"] = t_trust(df, "bp_dfef_ab", "td_bptot_pair")
        # full pre-registered criterion (report/D_plan.md section 3): pair F and C_ab errors <= 0.01 and all region RDM distances <= 0.02
        row["t_trust_loop_all"] = t_trust(df, "loop_dfef_ab", "td_looptot_pair", extra_f=("loop_dC_ab",),
                                          extra_td=tuple(f"td_looptot_{r}" for r in REGIONS[1:]))
        row["t_trust_bp_all"] = t_trust(df, "bp_dfef_ab", "td_bptot_pair", extra_f=("bp_dC_ab",),
                                        extra_td=tuple(f"td_bptot_{r}" for r in REGIONS[1:]))
        for T in (5, 10):
            sub = df[df.t <= T + 1e-9]
            row[f"looptot_dC_T{T}"] = sub.loop_dC_ab.max()
            for r in REGIONS[1:]:
                if f"td_looptot_{r}" in sub:
                    row[f"looptot_td_{r}_T{T}"] = sub[f"td_looptot_{r}"].max()
        for x in (0.5, 1.0, 2.0, 5.0):
            fin = df[np.isfinite(df.loop_c)]
            row[f"loop_c_t{x:g}"] = float(fin.loop_c.iloc[int(np.argmin(np.abs(fin.t.values - x)))]) if len(fin) else np.nan
        row["trunc_max"] = df.trunc_max.max(); row["max_bond"] = int(df.max_bond.max())
        row["bp_unconverged"] = int((~df.bp_converged.astype(bool)).sum())
        row["loop_nan"] = int(df.td_looptot_pair.isna().sum())
        rows.append(row)
    per = pd.DataFrame(rows)
    bond = bool((per.W != 0).any())  # bond-disorder files present: group by W as well; otherwise the column is dropped (old schema)
    if not bond:
        per = per.drop(columns="W")
    per.to_csv(args.out.replace(".csv", "_perrun.csv"), index=False)
    keys = ["L", "hx", "J", "bell", "D", "dt", "gloops", "eta"] + (["W"] if bond else [])
    num = [c for c in per.columns if c not in keys + ["r"]]
    agg = per.groupby(keys)[num].mean().reset_index()
    agg["n_r"] = per.groupby(keys).size().values
    agg.to_csv(args.out, index=False)
    if args.md:
        cols = ["t_trust_evo", "t_trust_loop", "t_trust_bp", "t_trust_evo_all", "t_trust_loop_all", "evo_dF_T2", "evo_dF_T5", "evo_dF_T10", "looptot_dF_T5", "looptot_dF_T10",
                "evo_td_pair_T5", "loop_td_pair_T5", "bp_td_pair_T5", "evo_dS_T5", "loop_c_t0.5", "loop_c_t1", "loop_c_t2", "loop_c_t5", "trunc_max", "n_r"]
        cols = [c for c in cols if c in agg]
        lines = ["# 단계 D 벤치마크 표 (scripts/table_D.py)\n",
                 "t_trust: |ΔF| ≤ 0.01 이고 pair RDM trace distance ≤ 0.02 를 모두 만족하는 최대 시각 (evo: PEPS dense 대 정확; loop: loop 보정 BP 대 정확; bp: BP 대 정확); "
                 "*_all: 사전 등록 전체 기준(|ΔF|, |ΔC_ab| ≤ 0.01, pair·tri·plaq·line4 RDM 거리 ≤ 0.02). "
                 "ΔF, td는 t ≤ T의 최댓값, 실현 평균. loop_c: |Z_l| ~ e^{−c|l|} 감쇠율 (크기 4–8 일반화 loop).\n",
                 "| L | D | dt | gloops | η | " + ("W | " if bond else "") + " | ".join(cols) + " |", "|" + "---|" * (5 + int(bond) + len(cols))]
        for _, r in agg.sort_values(["L", "eta"] + (["W"] if bond else []) + ["D", "dt", "gloops"]).iterrows():
            vals = []
            for c in cols:
                v = r[c]
                vals.append(f"{int(v)}" if c == "n_r" else (f"{v:.2f}" if c.startswith(("t_trust", "loop_c")) else f"{v:.1e}"))
            lines.append(f"| {int(r['L'])} | {int(r['D'])} | {r['dt']:g} | {int(r['gloops'])} | {r['eta']:g} | " + (f"{r['W']:g} | " if bond else "") + " | ".join(vals) + " |")
        Path(args.md).write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()

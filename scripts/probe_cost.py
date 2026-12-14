"""Timing probe for a 10x10 (or any L) bond-disorder PEPS run: cost of gates, BP, loop-series RDMs (4 regions,
gloops 8) and loop weights (size <= 8) at an early time (bonds still growing) and after saturation.
Usage: python scripts/probe_cost.py L W r > data/peps_bond/logs/probe_L<L>.log   (single thread to mimic the P = 30 production setting)"""
import resource, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
from tnent import Lattice, bond_landscape, bond_couplings
from tnent import peps

L, W, r = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
lat = Lattice(L); a, b = lat.pair()
Jb = bond_couplings(bond_landscape(lat, 20261106, r), 1.0, W)
regs = lat.regions()   # pair, tri, plaq, line4 (4 regions; the first log of 2026-11-10 printed "4 regions + pair" for the same four)
times = [0.0, 0.25, 0.5, 1.0, 1.05, 2.0]
last = [time.perf_counter()]

def cb(k, t, ev):
    t_gate = time.perf_counter() - last[0]
    psi = ev.state()
    t0 = time.perf_counter(); bp, info = peps.run_bp(psi); t_bp = time.perf_counter() - t0
    t0 = time.perf_counter()
    for name, sites in regs.items():
        peps.rdm_bp(bp, lat, sites)
    t_bprdm = time.perf_counter() - t0
    t0 = time.perf_counter(); fails = 0
    for name, sites in regs.items():
        rho = peps.rdm_bp(bp, lat, sites, gloops=8, method="loop"); fails += int(not np.all(np.isfinite(rho)))
    t_loop = time.perf_counter() - t0
    t0 = time.perf_counter(); lw = peps.loop_weights(bp, 8); t_lw = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"L={L} t={t:.2f} max_bond={psi.max_bond()} gates(since last)={t_gate:.1f}s bp={t_bp:.1f}s ({info.iterations} it, conv {info.converged}) bp_rdm={t_bprdm:.1f}s "
          f"loop_rdm(4 regions)={t_loop:.1f}s (failed {fails}) loop_weights={t_lw:.1f}s ({len(lw)} loops) maxRSS={rss:.2f} GB", flush=True)
    last[0] = time.perf_counter()

t00 = time.perf_counter()
peps.evolve_peps(lat, Jb, 0.5, np.zeros(lat.N), "Phi+", times, D=8, dt=0.025, callback=cb)
print(f"total {time.perf_counter() - t00:.0f}s", flush=True)

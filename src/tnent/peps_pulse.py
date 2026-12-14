"""Pair-only read-out protocols inside the PEPS simple-update evolution (report/D_pepspulse_plan.md).

The three protocols of report/D_pulse.md, compared at equal driven time t (H0 = H at h_x = 0, P = X_a X_b = pi pulses on the pair):

  N  no pulse        exp(-i H t) psi0
  R  reversal        P exp(-i H0 t) P exp(-i H t) psi0
  E  ordinary echo   P exp(-i H t/2) P exp(-i H t/2) psi0

In the PEPS a pulse is a single-site gate (exact, no bond growth). E is a copy of the forward evolution taken at t/2, pulsed and
evolved with the same Trotter steps up to t. For R only the terms of H0 that contain a pair spin change the pair's reduced state
(the other terms commute with them and act on the complement), so R is the pulses plus seven two-site gates - the pair bond and the
six pair-neighbour bonds - and two Z rotations, applied to a copy of the state at t; the gates are truncated to the bond dimension
of the evolution in the simple-update gauge, like the gates of the evolution.

The pair state is read as everywhere else in step D: belief propagation on the norm network plus the loop-series correction.
The cumulative truncation indicator of a protocol follows its path: the sum over Trotter steps of the positive part of the largest
gate indicator (the quantity of the section-5 rule, scripts/run_peps.py 'trunc_sum'), for R plus the largest indicator of the
reversal gates."""
from __future__ import annotations

import copy

import numpy as np
from scipy.linalg import expm

from . import measures, peps
from .lattice import Lattice
from .peps import SX, ZZ, PEPSEvolver, coo


def clone(ev: PEPSEvolver) -> PEPSEvolver:
    """Independent copy of an evolver: state, gauges and truncation history (the gate cache is shared; it is never modified in place)."""
    new = copy.copy(ev)
    new.psi = ev.psi.copy()
    new.gauges = {k: np.array(v) for k, v in ev.gauges.items()}
    new.stats = copy.deepcopy(ev.stats)
    return new


def cumulative_truncation(ev: PEPSEvolver, start: int = 0) -> float:
    """Sum over the Trotter steps (from step `start`) of the positive part of the largest gate indicator of the step."""
    return float(sum(max(h[1], 0.0) for h in ev.stats.history[start:]))


def pulse_pair(ev: PEPSEvolver) -> None:
    """pi pulse X on both pair spins (in place)."""
    for s in ev.lat.pair():
        ev.psi.gate_(SX, coo(ev.lat, s), contract=True)


def pair_bonds(lat: Lattice) -> list[int]:
    """Indices (order of lat.bonds()) of the bonds that contain a pair spin: the pair bond and the pair-neighbour bonds."""
    a, b = lat.pair()
    return [kb for kb, (i, j) in enumerate(lat.bonds()) if i in (a, b) or j in (a, b)]


def reverse_couplings(ev: PEPSEvolver, tau: float, max_bond: int | None = None) -> list[float]:
    """exp(-i tau H0') in place, H0' = the terms of H0 = sum J_ij Z_i Z_j + sum h_i Z_i that contain a pair spin.
    Returns the truncation indicators of the two-site gates (order of pair_bonds)."""
    lat = ev.lat
    disc = []
    for kb in pair_bonds(lat):
        info: dict = {}
        ev.psi.gate_simple_(expm(-1j * tau * float(ev.Jb[kb]) * ZZ), ev.bonds[kb], gauges=ev.gauges, max_bond=max_bond or ev.D,
                            cutoff=ev.cutoff, renorm=True, smudge=ev.smudge, info=info)
        disc.append(peps._discarded_fraction(info))
    for s in lat.pair():
        if ev.eta[s] != 0.0:
            ev.psi.gate_(np.diag(np.exp(-1j * tau * ev.eta[s] * np.array([1.0, -1.0]))), coo(lat, s), contract=True)
    return disc


def protocol_R(ev: PEPSEvolver, t: float, max_bond: int | None = None) -> tuple[PEPSEvolver, list[float]]:
    """Copy of the evolver (which is at driven time t) after pulse, reversal of duration t, pulse; and the gate indicators."""
    c = clone(ev)
    pulse_pair(c)
    disc = reverse_couplings(c, t, max_bond)
    pulse_pair(c)
    return c, disc


def protocol_E(ev_half: PEPSEvolver, t: float, dt: float) -> PEPSEvolver:
    """Copy of the evolver (which is at driven time t/2) after pulse, driven evolution up to t, pulse."""
    c = clone(ev_half)
    pulse_pair(c)
    c.advance(t, dt)
    pulse_pair(c)
    return c


def read_pair(ev: PEPSEvolver, gloops: int = 8, bp_tol: float = 1e-10) -> dict:
    """Pair state of the evolver's current PEPS from BP ('bp') and with the loop-series correction ('loop'), and the BP record."""
    lat = ev.lat
    sites = list(lat.pair())
    bp, info = peps.run_bp(ev.state(), tol=bp_tol)
    return {"bp": peps.rdm_bp(bp, lat, sites), "loop": peps.rdm_bp(bp, lat, sites, gloops=gloops, method="loop"),
            "converged": info.converged, "iterations": info.iterations, "mdiff": info.max_mdiff, "wall": info.wall}


def pair_dense(ev: PEPSEvolver) -> tuple[np.ndarray, float]:
    """(pair state, norm) from the PEPS contracted to a state vector (small lattices only): no contraction error."""
    lat = ev.lat
    v = ev.to_dense()
    nrm = float(np.linalg.norm(v))
    return measures.rdm(v / nrm, list(lat.pair()), lat.N), nrm

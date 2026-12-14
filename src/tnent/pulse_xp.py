"""Pair-only read-outs N, R, E from a state vector, on numpy or on the GPU (cupy)  -  report/D_l5pulse_plan.md.

The three protocols of tnent.pulse at equal driven time t (P = X_a X_b, H0 = H without the transverse field):
    N   exp(-i H t) psi0
    R   P exp(-i H0 t) P exp(-i H t) psi0           (reversal; the value of the neighbour read-out)
    E   P exp(-i H t/2) P exp(-i H t/2) psi0        (ordinary echo)
Everything here is exact up to the Lanczos tolerance: P is an index flip of the amplitudes, exp(-i H0 t) is a diagonal phase,
the echo is a branch started from the state at t/2.  tnent.pulse does the same on numpy only (and more: imperfect pulses, pair blocks);
this module exists so that a 5x5 lattice (2^25 amplitudes) can be done on the GPU with the Krylov stepper of tnent.exact.

Pair states are in the basis |00>, |01>, |10>, |11> with the first label = site a (measures.rdm).
"""
from __future__ import annotations

import time

import numpy as np

from . import exact, measures
from .lattice import Lattice

DT_GRID = 0.2          # spacing of the output grid of the pulse runs
DT_ECHO = 0.4          # spacing of the coarse echo grid inside the window of 4
T_DENSE_ECHO = 4.0     # beyond this the echo is computed at integer times only


def grid(tmax: float) -> np.ndarray:
    """Output grid of the pulse runs: 0.2, 0.4, .. and n pi/2 up to tmax, rounded to 1e-10 (the echo grid of scripts/run_pulse.py)."""
    rev = np.round(np.array([n * np.pi / 2 for n in range(1, int(2 * tmax / np.pi) + 1)]), 10)
    return np.unique(np.concatenate([np.round(np.arange(DT_GRID, tmax + 1e-9, DT_GRID), 10), rev]))


def echo_times(tmax: float) -> np.ndarray:
    """Echo times of the plan: 0.4, 0.8, .., 4.0 together with pi/2 and pi; beyond 4 the integer times up to tmax.  A subset of grid(tmax)."""
    g = grid(min(tmax, T_DENSE_ECHO))
    k = np.round(g / DT_ECHO)
    on_coarse = np.abs(g - DT_ECHO * k) < 1e-9
    special = (np.abs(g - np.round(np.pi / 2, 10)) < 1e-9) | (np.abs(g - np.round(np.pi, 10)) < 1e-9)
    base = g[on_coarse | special]
    if tmax > T_DENSE_ECHO:
        return np.concatenate([base, np.arange(T_DENSE_ECHO + 1.0, tmax + 1e-9, 1.0)])
    return base


class PairReadout:
    """State-vector evolution with the three pair-only read-outs.  J is a scalar or one coupling per bond (lat.bonds() order);
    h is the longitudinal field per site."""

    def __init__(self, lat: Lattice, J, hx: float, h, backend: str = "numpy", m_max: int = 40, tol: float = 1e-10, dt_max: float = 0.1):
        self.xp = xp = exact.get_xp(backend)
        self.lat, self.N = lat, lat.N
        self.a, self.b = lat.pair()
        self.hx, self.m_max, self.tol, self.dt_max = float(hx), int(m_max), float(tol), float(dt_max)
        self.diag = exact.diagonal(lat, J, np.asarray(h, dtype=float), xp)
        N = self.N
        self.flip = xp.arange(2 ** N, dtype=xp.int64) ^ ((1 << (N - 1 - self.a)) | (1 << (N - 1 - self.b)))
        self.stats = exact.KrylovStats()

    def initial(self, bell: str | None = "Phi+"):
        return exact.initial_state(self.lat, bell, self.xp)

    def advance(self, psi, dt: float):
        """exp(-i H dt) psi in Lanczos sub-steps of at most dt_max (exact phases without the transverse field)."""
        if dt <= 0.0:
            return psi
        if self.hx == 0.0:
            return psi * self.xp.exp(-1j * self.diag * float(dt))
        n = max(1, int(np.ceil(dt / self.dt_max - 1e-9)))
        for _ in range(n):
            psi = exact.krylov_step(lambda v: exact.apply_H(v, self.diag, self.hx, self.N, self.xp), psi, dt / n, self.xp, self.m_max, self.tol, self.stats, reorth=False)
        return psi

    def pulse(self, psi):
        """P psi with P = X_a X_b (the pi pulse on the pair up to a global phase)."""
        return psi[self.flip]

    def pair(self, psi) -> np.ndarray:
        """Reduced state of the pair as a numpy array."""
        return measures.rdm(psi, [self.a, self.b], self.N, self.xp)

    def reversal(self, psi, t: float):
        """P exp(-i H0 t) P psi: the state read in protocol R when psi = exp(-i H t) psi0."""
        v = self.pulse(psi)
        v = v * self.xp.exp(-1j * self.diag * float(t))
        return self.pulse(v)

    def echo(self, psi_half, t_half: float):
        """P exp(-i H t_half) P psi_half: the second half of the ordinary echo (psi_half = exp(-i H t_half) psi0)."""
        return self.pulse(self.advance(self.pulse(psi_half), t_half))

    def run(self, psi0, t_out, t_echo):
        """Pair states of N and R at the times t_out and of E at the times t_echo (driven times).
        Returns ({"N": (len(t_out), 4, 4), "R": .., "E": (len(t_echo), 4, 4)}, seconds by part)."""
        t_out, t_echo = np.asarray(t_out, dtype=float), np.asarray(t_echo, dtype=float)
        half = t_echo / 2
        stops = np.unique(np.concatenate([t_out, half]))
        res = {"N": np.zeros((len(t_out), 4, 4), complex), "R": np.zeros((len(t_out), 4, 4), complex), "E": np.zeros((len(t_echo), 4, 4), complex)}
        sec = {"forward": 0.0, "N": 0.0, "R": 0.0, "E": 0.0}
        psi, t_cur = psi0, 0.0
        for t in stops:
            t0 = time.perf_counter()
            psi = self.advance(psi, float(t - t_cur))
            t_cur = float(t)
            sec["forward"] += time.perf_counter() - t0
            for e in np.flatnonzero(half == t):
                t0 = time.perf_counter()
                res["E"][e] = self.pair(self.echo(psi, float(t)))
                sec["E"] += time.perf_counter() - t0
            for o in np.flatnonzero(t_out == t):
                t0 = time.perf_counter()
                res["N"][o] = self.pair(psi)
                sec["N"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                res["R"][o] = self.pair(self.reversal(psi, float(t)))
                sec["R"] += time.perf_counter() - t0
        return res, sec

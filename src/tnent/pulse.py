"""Reading the Bell pair alone, with pi pulses on the pair (report/D_pulse_plan.md).

Three protocols are compared at equal DRIVEN time t (the drive is the transverse-field term h_x sum_i X_i; H0 is H at h_x = 0):

  N  no pulse            psi(t) = exp(-i H t) psi0
  R  reversal            U_p exp(-i H0 tau) U_p psi(t),  tau = t (1 + delta);  U_p = rotation by pi (1 + eps) about x on both pair spins
  E  ordinary echo       P exp(-i H t/2) P exp(-i H t/2) psi0,  P = X_a X_b (the drive stays on)

With exact pulses P H0 P is H0 with the pair-neighbour couplings and the longitudinal fields of the pair reversed, so the waiting period
multiplies the coherence rho_00,11 of the pair, for every Z configuration z of the outer neighbours, by exp(2 i tau (h_a + h_b + A(z))),
A(z) = sum_k J_k z_k.  For tau = t this is the decoder of tnent.localize up to a phase common to all z:

  f_phi(rho_R(t)) = f_loc(t)                         (no read-out of the neighbours, no knowledge of the couplings)

and at h_x = 0 the pair returns to Phi+ exactly.  The echo E equals R only at h_x = 0.

Because the waiting period is diagonal, rho_R follows from the pair blocks G(z) of tnent.localize:  rho_R = sum_z M_z G(z) M_z^+,
M_z = U_p diag_s exp(-i tau d_z(s)) U_p,  d_z(s) = J_ab s_a s_b + (h_a + A_a(z)) s_a + (h_b + A_b(z)) s_b  (s_a, s_b = +-1 of the pair state).

References without a lattice run: the pair in isolation, and the pair with frozen neighbours (the outer neighbours never flip; all Z
configurations with equal weights, as for neighbours prepared in |+>).
Pair basis |00>, |01>, |10>, |11> (first label = site a; |0> has Z = +1).
"""
from __future__ import annotations

import numpy as np

from . import localize
from .exact import KrylovStats, apply_H, bond_J, diagonal, krylov_step, to_numpy
from .lattice import Lattice

PHI_PLUS = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
PLUS_PLUS = np.ones(4, dtype=complex) / 2
#: (delta, eps) of the stored variants of protocol R; the first one is the ideal sequence
VARIANTS = ((0.0, 0.0), (0.01, 0.0), (-0.01, 0.0), (0.05, 0.0), (-0.05, 0.0), (0.0, 0.01), (0.0, 0.05))
_ZA = np.array([1.0, 1.0, -1.0, -1.0])
_ZB = np.array([1.0, -1.0, 1.0, -1.0])
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_I2 = np.eye(2, dtype=complex)


def rotation(eps: float = 0.0) -> np.ndarray:
    """exp(-i pi (1 + eps) X / 2): the pulse on one spin (eps = 0: -i X)."""
    th = np.pi * (1.0 + eps)
    c, s = np.cos(th / 2), np.sin(th / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def flip_index(lat: Lattice) -> np.ndarray:
    """Index map of P = X_a X_b on a state vector: (P psi)[i] = psi[flip[i]]."""
    a, b = lat.pair()
    N = lat.N
    return np.arange(2 ** N) ^ ((1 << (N - 1 - a)) | (1 << (N - 1 - b)))


def pulse(psi, lat: Lattice, eps: float = 0.0) -> np.ndarray:
    """Rotation by pi (1 + eps) about x on both spins of the pair, applied to a state vector."""
    N = lat.N
    R = rotation(eps)
    T = np.asarray(to_numpy(psi)).reshape((2,) * N)
    for s in lat.pair():
        T = np.moveaxis(np.tensordot(R, T, axes=([1], [s])), 0, s)
    return T.reshape(2 ** N)


def pair_coupling(lat: Lattice, J) -> float:
    """J_ab: the coupling of the bond between the two spins of the pair."""
    a, b = lat.pair()
    Jb = np.asarray(to_numpy(bond_J(lat, J)), dtype=float)
    return float(Jb[[tuple(sorted(bd)) for bd in lat.bonds()].index(tuple(sorted((a, b))))])


def f_phi(rho: np.ndarray) -> float:
    """(P00 + P11)/2 + |rho_00,11|: Bell fidelity with the phase tracked (four settings)."""
    return localize.f_phi(rho)


def f_fix(rho: np.ndarray) -> float:
    """<Phi+|rho|Phi+> = (P00 + P11)/2 + Re rho_00,11: Bell fidelity without phase tracking (three settings)."""
    return float((rho[0, 0].real + rho[3, 3].real) / 2 + rho[0, 3].real)


class Reversal:
    """Protocol R from the pair blocks G(z) of a state psi(t) (see the module docstring)."""

    def __init__(self, lat: Lattice, J, h):
        a, b = lat.pair()
        self.sites, owner = localize.outer_neighbours(lat)
        self.Jk = localize.neighbour_couplings(lat, J, self.sites, owner)
        sg = localize.outcome_signs(len(self.sites))
        own_a = np.array([o == a for o in owner])
        self.Aa = sg[:, own_a] @ self.Jk[own_a]
        self.Ab = sg[:, ~own_a] @ self.Jk[~own_a]
        h = np.asarray(h, dtype=float)
        self.ha, self.hb, self.Jab = float(h[a]), float(h[b]), pair_coupling(lat, J)
        # d[z, s]: the terms of H0 that contain the pair, for the neighbour configuration z and the pair state s
        self.d = self.Jab * (_ZA * _ZB)[None, :] + np.outer(self.ha + self.Aa, _ZA) + np.outer(self.hb + self.Ab, _ZB)

    def rho(self, G: np.ndarray, t: float, delta: float = 0.0, eps: float = 0.0) -> np.ndarray:
        """Pair state after U_p exp(-i H0 t (1 + delta)) U_p applied to the state whose pair blocks are G."""
        U = np.kron(rotation(eps), rotation(eps))
        ph = np.exp(-1j * t * (1.0 + delta) * self.d)
        M = np.einsum("ij,zj,jk->zik", U, ph, U)
        return np.einsum("zij,zjk,zlk->il", M, G, M.conj())


def reversal_statevector(psi, t: float, lat: Lattice, J, h, delta: float = 0.0, eps: float = 0.0) -> np.ndarray:
    """The state U_p exp(-i H0 t (1 + delta)) U_p psi (reference route: pulses and the diagonal evolution applied to the state vector)."""
    d0 = np.asarray(to_numpy(diagonal(lat, J, np.asarray(h, dtype=float))), dtype=float)
    return pulse(np.exp(-1j * d0 * t * (1.0 + delta)) * pulse(psi, lat, eps), lat, eps)


class Stepper:
    """exp(-i H dt) on a state vector: plain Lanczos in sub-steps of at most dt_max; exact phases for h_x = 0."""

    def __init__(self, lat: Lattice, J, hx: float, h, m_max: int = 48, tol: float = 1e-11, dt_max: float = 0.05):
        self.N, self.hx, self.m_max, self.tol, self.dt_max = lat.N, float(hx), m_max, tol, dt_max
        self.diag = np.asarray(to_numpy(diagonal(lat, J, np.asarray(h, dtype=float))), dtype=float)
        self.stats = KrylovStats()

    def advance(self, psi, dt: float):
        if dt <= 0.0:
            return psi
        if self.hx == 0.0:
            return psi * np.exp(-1j * self.diag * dt)
        n = max(1, int(np.ceil(dt / self.dt_max - 1e-9)))
        for _ in range(n):
            psi = krylov_step(lambda v: apply_H(v, self.diag, self.hx, self.N), psi, dt / n, m_max=self.m_max, tol=self.tol, stats=self.stats, reorth=False)
        return psi


def echo(stepper: Stepper, psi_half, t_half: float, flip: np.ndarray):
    """P exp(-i H t_half) P psi_half: the second half of the ordinary echo (psi_half = exp(-i H t_half) psi0)."""
    return stepper.advance(psi_half[flip], t_half)[flip]


def cpmg(stepper: Stepper, psi0, t: float, n: int, flip: np.ndarray):
    """n equally spaced pi pulses on the pair during the driven evolution of length t (first and last interval t/2n); n = 1 is the echo.
    The frame is restored at the end (for odd n a final P)."""
    psi = stepper.advance(psi0, t / (2 * n))
    for k in range(n):
        psi = stepper.advance(psi[flip], t / n if k < n - 1 else t / (2 * n))
    return psi[flip] if n % 2 else psi


def _pair_h(Jab: float, hx: float, ha: float, hb: float):
    """Diagonal and full matrix of J_ab Z_a Z_b + h_x (X_a + X_b) + h_a Z_a + h_b Z_b."""
    d = Jab * _ZA * _ZB + ha * _ZA + hb * _ZB
    return d, np.diag(d).astype(complex) + hx * (np.kron(_X, _I2) + np.kron(_I2, _X))


def _expm_apply(H: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
    w, U = np.linalg.eigh(H)
    return U @ (np.exp(-1j * w * t) * (U.conj().T @ v))


def isolated_pair(Jab: float, hx: float, ha: float, hb: float, t: float, start: np.ndarray = PHI_PLUS) -> np.ndarray:
    """State (4x4) of the two spins evolving alone for the time t from `start`."""
    v = _expm_apply(_pair_h(Jab, hx, ha, hb)[1], np.asarray(start, dtype=complex), t)
    return np.outer(v, v.conj())


def frozen_neighbours(lat: Lattice, J, hx: float, h, t: float, start: np.ndarray = PHI_PLUS) -> dict:
    """Reference with frozen outer neighbours: for every Z configuration z (equal weights) the pair evolves under
    H_pair + A_a(z) Z_a + A_b(z) Z_b.  Returns the pair states of the protocols N, R (exact pulses, tau = t) and E, averaged over z."""
    rv = Reversal(lat, J, h)
    XX = np.kron(_X, _X)
    start = np.asarray(start, dtype=complex)
    out = {k: np.zeros((4, 4), dtype=complex) for k in ("N", "R", "E")}
    nz = len(rv.Aa)
    for Aa, Ab in zip(rv.Aa, rv.Ab):
        d, H = _pair_h(rv.Jab, hx, rv.ha + float(Aa), rv.hb + float(Ab))
        v = _expm_apply(H, start, t)
        vR = XX @ (np.exp(-1j * d * t) * (XX @ v))
        vE = XX @ _expm_apply(H, XX @ _expm_apply(H, start, t / 2), t / 2)
        for k, x in (("N", v), ("R", vR), ("E", vE)):
            out[k] += np.outer(x, x.conj()) / nz
    return out

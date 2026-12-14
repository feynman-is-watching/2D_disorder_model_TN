"""Entanglement of the Bell pair that is recovered by reading out the neighbours of the pair (report/D_meas_plan.md).

The pair sits on (a, b) = Lattice.pair().  Its outer neighbours are the neighbours of a other than b followed by the neighbours of b
other than a (six sites on the 4x4 and 5x5 lattices; no site is a neighbour of both on the square lattice).  For an outcome
z = (z_1, .., z_n), z_k = +-1, of Z measurements on these neighbours, G(z) is the unnormalised 4x4 block of the pair
(basis |00>, |01>, |10>, |11>; first label = site a; |0> has Z = +1), so that sum_z G(z) = rho_ab and tr G(z) = p(z).

  f_phi  = (P00 + P11)/2 + |rho_00,11|                                               pair alone; Bell fidelity optimised over the phase
  f_loc  = (P00 + P11)/2 + |sum_z exp(2 i t A(z)) G(z)_00,11|,  A(z) = sum_k J_k z_k   known phase applied per outcome (no post-selection)
  L_opt  = (P00 + P11)/2 + sum_z |G(z)_00,11|                                        phase fitted per outcome
  L_C    = sum_z p(z) C(G(z) / p(z))                                                 mean concurrence of the pair after the read-out

J_k is the coupling of neighbour k to the pair site it is bonded to.  With all terms commuting (h_x = 0) the pair conditioned on z is
(|00> + exp(2 i t (h_a + h_b + A(z))) |11>)/sqrt2, hence f_loc = 1 at all times for any couplings and longitudinal fields; without the
Bell pair (all spins |+>) the same expression gives f_loc = 1/2.  The same number is obtained by undoing the pair-neighbour couplings,
V = exp(+i t sum_k J_k Z_owner(k) Z_k), and taking f_phi of the pair alone.
Bounds: C_ab >= 2 f_phi - 1 and L_C >= 2 L_opt - 1 >= 2 f_loc - 1.
"""
from __future__ import annotations

import numpy as np

from . import measures
from .exact import bond_J, to_numpy
from .lattice import Lattice


def outer_neighbours(lat: Lattice) -> tuple[list[int], list[int]]:
    """(sites, owner): neighbours of the pair outside the pair (those of a first), and the pair site each one is bonded to."""
    a, b = lat.pair()
    na = [k for k in lat.neighbors(a) if k != b]
    nb = [k for k in lat.neighbors(b) if k != a]
    if set(na) & set(nb):
        raise ValueError("a site neighbours both spins of the pair")
    return na + nb, [a] * len(na) + [b] * len(nb)


def neighbour_couplings(lat: Lattice, J, sites=None, owner=None) -> np.ndarray:
    """J_k of every outer neighbour (J: one number, or one coupling per bond in the order of Lattice.bonds())."""
    if sites is None or owner is None:
        sites, owner = outer_neighbours(lat)
    Jb = np.asarray(to_numpy(bond_J(lat, J)), dtype=float)
    pos = {tuple(sorted(bd)): m for m, bd in enumerate(lat.bonds())}
    return np.array([Jb[pos[tuple(sorted((p, k)))]] for p, k in zip(owner, sites)])


def outcome_signs(n: int) -> np.ndarray:
    """z of every outcome index: array (2**n, n) of +-1; neighbour 0 is the most significant bit, bit 0 <-> z = +1."""
    idx = np.arange(2 ** n)
    return 1.0 - 2.0 * ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1)


def pair_blocks(psi, lat: Lattice, sites=None) -> np.ndarray:
    """G[z, s, s']: unnormalised block of the pair for outcome z of Z measurements on `sites` (default: the outer neighbours)."""
    if sites is None:
        sites, _ = outer_neighbours(lat)
    N = lat.N
    a, b = lat.pair()
    sites = list(sites)
    if len(set(sites)) != len(sites) or a in sites or b in sites:
        raise ValueError("measured sites must be distinct and outside the pair")
    rest = [i for i in range(N) if i not in (a, b) and i not in sites]
    T = np.asarray(to_numpy(psi)).reshape((2,) * N).transpose([a, b] + sites + rest).reshape(4, 2 ** len(sites), -1)
    return np.einsum("szr,tzr->zst", T, T.conj())


def f_phi(rho: np.ndarray) -> float:
    """(P00 + P11)/2 + |rho_00,11| of a two-spin density matrix."""
    return float((rho[0, 0].real + rho[3, 3].real) / 2 + abs(rho[0, 3]))


def decoder_phases(t: float, Jk) -> np.ndarray:
    """exp(2 i t A(z)), A(z) = sum_k J_k z_k, for every outcome index."""
    Jk = np.asarray(Jk, dtype=float)
    return np.exp(2j * t * (outcome_signs(len(Jk)) @ Jk))


def quantities(G: np.ndarray, t: float, Jk) -> dict:
    """f_phi, f_loc, L_opt, L_C (and the population part) from the blocks G(z) at time t."""
    rho = G.sum(0)
    pop = float((rho[0, 0].real + rho[3, 3].real) / 2)
    c = G[:, 0, 3]
    LC = 0.0
    for g in G:
        p = float(np.trace(g).real)
        if p > 1e-13:
            LC += p * measures.concurrence(g / p)
    return {"pop": pop, "f_phi": pop + float(abs(rho[0, 3])), "f_loc": pop + float(abs((decoder_phases(t, Jk) * c).sum())),
            "L_opt": pop + float(np.abs(c).sum()), "L_C": float(LC)}


def special_indices(times) -> list[int]:
    """Output indices nearest to (2m + 1) pi/4 (pair alone has no entanglement at h_x = 0) and to n pi/2 (revivals), up to the last time."""
    times = np.asarray(times, dtype=float)
    tmax = float(times[-1])
    want = [(2 * m + 1) * np.pi / 4 for m in range(int(tmax / np.pi * 2) + 1)] + [n * np.pi / 2 for n in range(1, int(2 * tmax / np.pi) + 1)]
    return sorted({int(np.argmin(np.abs(times - x))) for x in want if x <= tmax + 1e-9})

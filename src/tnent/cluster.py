"""Cluster model for the read-out of the planted pair (report/D_frozen_plan.md).

A cluster C of sites (default: the pair and its outer neighbours, eight spins on L >= 4) evolves under the full Hamiltonian
restricted to C.  The transverse field acts on the sites `driven` (default: all of C).  Every site outside C that touches C is
frozen in a Z eigenstate z_o = +-1 with equal weights (it starts in |+> and, in the model, is never flipped); it enters only as
the longitudinal field J z_o on its neighbours inside C.  The pair state is averaged over the frozen configurations.

- driven = the pair only: the "frozen neighbours" model, identical to `tnent.pulse.frozen_neighbours`.
- The model is exact for a lattice whose transverse field acts on `driven` only.

Sequences as in `tnent.pulse`: N (no pulse), R (pi pulse on the pair, evolution without the drive for the same time, pi pulse),
E (echo: pi pulses on the pair at t/2 and at t).  The pair state is returned in the convention of `tnent.pulse`
(index 2 bit_a + bit_b, bit 0 = Z eigenvalue +1).
"""
from __future__ import annotations

import itertools

import numpy as np

from .lattice import Lattice

SEQUENCES = ("N", "R", "E")


def pair_cluster(lat: Lattice) -> list[int]:
    """The pair (first) and its outer neighbours (sorted)."""
    a, b = lat.pair()
    nb = sorted((set(lat.neighbors(a)) | set(lat.neighbors(b))) - {a, b})
    return [a, b] + nb


def outside_sites(lat: Lattice, sites) -> list[int]:
    """Sites outside the cluster that touch it."""
    inside = set(sites)
    return sorted({o for s in sites for o in lat.neighbors(s) if o not in inside})


def _zdiag(n: int) -> np.ndarray:
    idx = np.arange(2 ** n)
    return np.array([1.0 - 2.0 * ((idx >> (n - 1 - k)) & 1) for k in range(n)])


def _drive(n: int, hx_sites) -> np.ndarray:
    dim = 2 ** n
    D = np.zeros((dim, dim))
    idx = np.arange(dim)
    for k, hx in enumerate(hx_sites):
        if hx != 0.0:
            D[idx, idx ^ (1 << (n - 1 - k))] += hx
    return D


def cluster_model(lat: Lattice, J, hx: float, h, times, sites=None, driven=None, bell: bool = True) -> tuple[dict, dict]:
    """Pair states of the sequences N, R, E in the cluster model.

    J: scalar or one value per bond in the order of lat.bonds().  h: longitudinal field per site.  times: 1D array.
    Returns ({"N": (nt, 4, 4), "R": ..., "E": ...}, info)."""
    C = pair_cluster(lat) if sites is None else list(sites)
    a, b = lat.pair()
    if C[0] != a or C[1] != b:
        raise ValueError("the cluster must start with the pair")
    n = len(C)
    pos = {s: k for k, s in enumerate(C)}
    driven = set(C) if driven is None else set(driven)
    if not driven <= set(C):
        raise ValueError("driven sites must belong to the cluster")
    bonds = lat.bonds()
    Jb = np.broadcast_to(np.asarray(J, dtype=float), (len(bonds),))
    h = np.asarray(h, dtype=float)
    out_sites = outside_sites(lat, C)
    z = _zdiag(n)
    d_in = np.zeros(2 ** n)
    for s in C:
        d_in += h[s] * z[pos[s]]
    cross = {o: np.zeros(2 ** n) for o in out_sites}            # field on the cluster per unit z_o
    for (i, j), Jij in zip(bonds, Jb):
        if i in pos and j in pos:
            d_in += Jij * z[pos[i]] * z[pos[j]]
        elif i in pos and j in cross:
            cross[j] += Jij * z[pos[i]]
        elif j in pos and i in cross:
            cross[i] += Jij * z[pos[j]]
    D = _drive(n, [hx if s in driven else 0.0 for s in C])
    dim = 2 ** n
    plus = np.ones(2) / np.sqrt(2)
    psi0 = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2) if bell else np.kron(plus, plus)
    for _ in range(n - 2):
        psi0 = np.kron(psi0, plus)
    flip = np.arange(dim) ^ (3 << (n - 2))                       # X_a X_b
    times = np.atleast_1d(np.asarray(times, dtype=float))
    res = {k: np.zeros((len(times), 4, 4), dtype=complex) for k in SEQUENCES}
    n_cfg = 2 ** len(out_sites)
    for zo in itertools.product((1.0, -1.0), repeat=len(out_sites)):
        d = d_in.copy()
        for o, s_o in zip(out_sites, zo):
            d += s_o * cross[o]
        w, V = np.linalg.eigh(np.diag(d) + D)
        c0 = V.T @ psi0
        psiN = V @ (np.exp(-1j * np.outer(w, times)) * c0[:, None])
        psiR = (np.exp(-1j * np.outer(d, times)) * psiN[flip])[flip]
        half = V @ (np.exp(-1j * np.outer(w, times / 2)) * c0[:, None])
        psiE = (V @ (np.exp(-1j * np.outer(w, times / 2)) * (V.T @ half[flip])))[flip]
        for k, p in (("N", psiN), ("R", psiR), ("E", psiE)):
            M = p.reshape(4, dim // 4, len(times))
            res[k] += np.einsum("ikt,jkt->tij", M, M.conj()) / n_cfg
    return res, {"sites": C, "outside": out_sites, "n_configs": n_cfg, "driven": sorted(driven)}


def resonance_weight(lat: Lattice, hx: float, h, site: int, J: float = 1.0) -> float:
    """Single-spin resonance weight of a site (the stage-C score, uniform coupling): the mean over the configurations
    z_j = +-1 of its neighbours of hx^2 / (hx^2 + (h_site + J sum_j z_j)^2)."""
    nb = lat.neighbors(site)
    h = np.asarray(h, dtype=float)
    return float(np.mean([hx ** 2 / (hx ** 2 + (h[site] + J * sum(zz)) ** 2) for zz in itertools.product((-1, 1), repeat=len(nb))]))

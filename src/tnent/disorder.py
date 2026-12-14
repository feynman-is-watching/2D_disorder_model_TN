"""Disorder landscapes with common random numbers.

For realisation r, u(dr, dc) ~ U[-1, 1] is drawn per relative coordinate (dr, dc)
with respect to the first Bell-pair site a, from SeedSequence([master_seed, r, dr+OFF, dc+OFF]).
A lattice of any size L reads u at its sites' offsets from a, so the 4x4 lattice
(a = (1,1)) shares its landscape with rows 1-4, cols 1-4 of the 5x5 lattice (a = (2,2)),
and larger lattices extend the same landscape. eta_i = eta * u_i for every eta.

Bond (coupling) disorder, J_ij = J (1 + W u_ij), uses the same construction on bonds: the bond that starts
at relative coordinate (dr, dc) and points right (o = 0) or down (o = 1) draws u(dr, dc, o) ~ U[-1, 1] from
SeedSequence([master_seed, r, dr+OFF, dc+OFF, 5000+o]), an entropy sequence of different length from the site
landscape, so the two landscapes of one realisation r are independent streams. Every lattice size and every W
shares the bond landscape of realisation r (report/D_bond_plan.md, 2026-11-10).
"""
import numpy as np

from .lattice import Lattice

_OFF = 1000


def landscape_value(master_seed: int, r: int, dr: int, dc: int) -> float:
    ss = np.random.SeedSequence([int(master_seed), int(r), dr + _OFF, dc + _OFF])
    return float(np.random.default_rng(ss).uniform(-1.0, 1.0))


def landscape(lat: Lattice, master_seed: int, r: int) -> np.ndarray:
    """u_i in [-1, 1] for every site of `lat`, anchored at the pair site a."""
    a, _ = lat.pair()
    ra, ca = lat.coords(a)
    u = np.empty(lat.N)
    for s in range(lat.N):
        row, col = lat.coords(s)
        u[s] = landscape_value(master_seed, r, row - ra, col - ca)
    return u


def eta_field(u: np.ndarray, eta: float) -> np.ndarray:
    return float(eta) * u


SIGN_PATTERNS = ("landscape", "only_b", "pair", "staggered")


def sign_field(u: np.ndarray, h: float, p: float = 0.5, pattern: str = "landscape", lat: Lattice | None = None) -> np.ndarray:
    """Longitudinal field of the same size |h_i| = h on every site, with the sign flipped on part of the sites:
    h_i = h s_i, s_i = +-1 (report/D_binary_plan.md, 2026-11-24).

    pattern
      "landscape"  s_i = -1 where u_i < 2p - 1, with u the site landscape of the realisation: every site is flipped independently with
                   probability p, the flipped sets are nested in p, and for p = 1/2 the signs are those of the random field eta * u of
                   the same landscape.  p = 0 is the uniform field.
      "only_b"     only the second pair site b is flipped
      "pair"       the two pair sites a and b are flipped
      "staggered"  the sublattice with odd row + col is flipped (it contains b, not a)
    The fixed patterns need `lat` and ignore u and p.
    """
    h = float(h)
    if pattern == "landscape":
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        return h * np.where(np.asarray(u, dtype=float) < 2.0 * float(p) - 1.0, -1.0, 1.0)
    if lat is None:
        raise ValueError(f"sign pattern {pattern!r} needs the lattice")
    a, b = lat.pair()
    s = np.ones(lat.N)
    if pattern == "only_b":
        s[b] = -1.0
    elif pattern == "pair":
        s[[a, b]] = -1.0
    elif pattern == "staggered":
        for i in range(lat.N):
            if sum(lat.coords(i)) % 2 == 1:
                s[i] = -1.0
    else:
        raise ValueError(f"unknown sign pattern {pattern!r}")
    return h * s


_BOND_TAG = 5000


def bond_landscape_value(master_seed: int, r: int, dr: int, dc: int, o: int) -> float:
    """u for the bond starting at relative coordinate (dr, dc) and pointing right (o = 0) or down (o = 1)."""
    ss = np.random.SeedSequence([int(master_seed), int(r), dr + _OFF, dc + _OFF, _BOND_TAG + int(o)])
    return float(np.random.default_rng(ss).uniform(-1.0, 1.0))


def bond_landscape(lat: Lattice, master_seed: int, r: int) -> np.ndarray:
    """u_k in [-1, 1] for every bond of `lat`, in the order of lat.bonds(), anchored at the pair site a."""
    a, _ = lat.pair()
    ra, ca = lat.coords(a)
    bonds = lat.bonds()
    u = np.empty(len(bonds))
    for k, (i, j) in enumerate(bonds):
        (ri, ci), (rj, cj) = lat.coords(i), lat.coords(j)
        if (rj, cj) == (ri, ci + 1):
            o = 0
        elif (rj, cj) == (ri + 1, ci):
            o = 1
        else:
            raise ValueError(f"bond {(i, j)} is not a right or down nearest-neighbour bond")
        u[k] = bond_landscape_value(master_seed, r, ri - ra, ci - ca, o)
    return u


def bond_couplings(u_bond: np.ndarray, J: float, W: float, mode: str = "signed", mag: float | None = None) -> np.ndarray:
    """J_k = J (1 + W u_k); exactly J for W = 0.

    mode (report/D_sign_plan.md, 2026-11-14; the default leaves every earlier run unchanged):
      "signed"  the couplings as drawn (default)
      "abs"     |J_k|: the size of every coupling is kept and all signs are removed (no frustrated plaquette)
      "sign"    mag * sign(J_k): the signs are kept and every coupling has the size `mag`
    """
    Jk = float(J) * (1.0 + float(W) * np.asarray(u_bond, dtype=float))
    if mode == "signed":
        return Jk
    if mode == "abs":
        return np.abs(Jk)
    if mode == "sign":
        if mag is None or not float(mag) > 0:
            raise ValueError("mode 'sign' needs a positive magnitude `mag`")
        return float(mag) * np.where(Jk < 0, -1.0, 1.0)
    raise ValueError(f"unknown bond mode {mode!r}")

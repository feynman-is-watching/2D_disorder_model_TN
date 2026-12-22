"""Single-cut entropies and radial connected correlators for the Bell-pair TFIM."""

from dataclasses import dataclass

import numpy as np

from . import measures


AXES = ("x", "y", "z")
PAIR_OPERATORS = tuple(np.kron(op, op) for op in measures.PAULIS)


@dataclass(frozen=True)
class RadialTarget:
    distance_squared: int
    site: int


def radial_targets(lat, anchor, partner, shells=None, max_shells=None, include_partner=False):
    """One site per Euclidean distance shell, with a size-independent directional rule.

    Prefer positive row offsets, then small absolute column offsets, then
    positive column offsets. If requested, the Bell partner takes its shell.
    """
    row, col = lat.coords(anchor)
    best = {}
    for site in range(lat.N):
        if site == anchor or (site == partner and not include_partner):
            continue
        rr, cc = lat.coords(site)
        dr, dc = rr - row, cc - col
        d2 = dr * dr + dc * dc
        rank = (site != partner, dr <= 0, abs(dc), dc < 0, dr, site)
        if d2 not in best or rank < best[d2][0]:
            best[d2] = (rank, site)

    if shells is not None:
        missing = sorted(set(shells) - best.keys())
        if missing:
            raise ValueError(f"no eligible site at squared distance(s) {missing}; available: {sorted(best)}")
        selected = sorted(set(shells))
    else:
        selected = sorted(best)[:max_shells]
    return tuple(RadialTarget(d2, best[d2][1]) for d2 in selected)


def corridor(lat, anchor, target, padding=0):
    """Sites for a connected BP cluster. Only the two endpoint legs stay open."""
    row, col = lat.coords(anchor)
    rr, cc = lat.coords(target)
    path = {lat.index(r, col) for r in range(min(row, rr), max(row, rr) + 1)}
    path.update(lat.index(rr, c) for c in range(min(col, cc), max(col, cc) + 1))
    for _ in range(padding):
        path.update({other for site in path for other in lat.neighbors(site)})
    return tuple(sorted(path))


def corridor_rdm(bp, lat, anchor, target, sites):
    """Contract the chosen connected cluster exactly with BP boundary messages."""
    tids = set()
    for site in sites:
        tag = bp.tn.site_tag(lat.coords(site))
        tids.update(bp.tn.tag_map[tag])
    return bp.partial_trace(
        [lat.coords(anchor), lat.coords(target)], tids_region=tids,
        normalized=True, get="matrix", optimize="greedy",
    )


def normalized_rdm(rho):
    matrix = np.asarray(rho, dtype=complex)
    if not np.all(np.isfinite(matrix)):
        return np.full_like(matrix, np.nan)
    matrix = (matrix + matrix.conj().T) / 2
    trace = np.trace(matrix).real
    if not np.isfinite(trace) or trace <= 0:
        return np.full_like(matrix, np.nan)
    return matrix / trace


def bloch(rho):
    return np.array([np.trace(rho @ op).real for op in measures.PAULIS])


def _spectrum(rho):
    if not np.all(np.isfinite(rho)):
        return np.full(rho.shape[0], np.nan)
    return np.linalg.eigvalsh(rho)


def _physical_probabilities(spectrum, tol):
    if not np.all(np.isfinite(spectrum)) or spectrum.min() < -tol:
        return None
    probs = np.clip(spectrum, 0, None)
    return probs / probs.sum()


def entropy_observables(rho_ab, anchor_index, tol=1e-10):
    """Pure-global-state cut entropies in bits from the local PEPS/ED readout.

    The single-site entropy uses the full Bloch length. The X-only value
    remains a separate diagnostic even in the symmetry-broken case.
    """
    rho_ab = normalized_rdm(rho_ab)
    blocks = rho_ab.reshape(2, 2, 2, 2)
    if anchor_index == 0:
        rho_j = np.trace(blocks, axis1=1, axis2=3)
    else:
        rho_j = np.trace(blocks, axis1=0, axis2=2)
    magnetization = bloch(rho_j)
    length = np.linalg.norm(magnetization)
    spectrum_ab = _spectrum(rho_ab)
    probs_ab = _physical_probabilities(spectrum_ab, tol)

    def binary_entropy(radius):
        if not np.isfinite(radius) or abs(radius) > 1 + 2 * tol:
            return np.nan
        p = (1 + np.clip(radius, -1, 1)) / 2
        return measures.entropy(np.array([p, 1 - p]), tol=0) / np.log(2)

    return {
        "rho_AB": rho_ab,
        "magnetization_j": magnetization,
        "bloch_length_j": length,
        "S_j_rest_bits": binary_entropy(length),
        "S_j_from_X_bits": binary_entropy(magnetization[0]),
        "S_AB_rest_bits": (measures.entropy(probs_ab, tol=0) / np.log(2)
                           if probs_ab is not None else np.nan),
        "min_eig_rho_j": (1 - length) / 2,
        "min_eig_rho_AB": spectrum_ab.min(),
    }


def correlation_observables(rho_ij):
    """Return raw and connected (XX, YY, ZZ) using the same pair readout."""
    rho = normalized_rdm(rho_ij)
    blocks = rho.reshape(2, 2, 2, 2)
    mi = bloch(np.trace(blocks, axis1=1, axis2=3))
    mj = bloch(np.trace(blocks, axis1=0, axis2=2))
    raw = np.array([np.trace(rho @ op).real for op in PAIR_OPERATORS])
    return raw, raw - mi * mj, mi, mj, _spectrum(rho).min()

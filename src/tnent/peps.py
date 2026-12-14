"""PEPS real-time evolution for the same model and initial state as exact.py (step D).

Splitting. H = H_D + H_X with H_D = sum_<ij> J_ij ZZ + sum eta_i Z_i (all terms commute; J_ij = J uniform, or
one coupling per bond in the order of Lattice.bonds() for bond disorder) and
H_X = h_x sum X_i. One second-order Trotter step of length dt is
    U(dt) ~= exp(-i dt H_X / 2) exp(-i dt H_D) exp(-i dt H_X / 2).
exp(-i dt H_D) is applied exactly as a product of commuting single-site Z rotations and
two-site ZZ gates; only the ZZ gates enlarge bonds. They are truncated to bond dimension D in
the simple-update (Vidal) gauge, which is the belief-propagation gauge of the norm network
(Tindall & Fishman, SciPost Phys. 15, 222 (2023)). At h_x = 0 there is no Trotter error.

Conventions. Lattice site (row, col) is PEPS site (i = row, j = col). PEPS.to_dense() orders
the sites row-major with site 0 most significant, i.e. the statevector convention of exact.py,
so dense PEPS states can be fed to measures.py directly. Reduced density matrices are returned
with the site order of the request, like measures.rdm.
"""
from __future__ import annotations

import math
import warnings
import time
from dataclasses import dataclass, field

import numpy as np
import quimb.tensor as qtn
from quimb.tensor import belief_propagation as qbp
from scipy.linalg import expm

from .exact import BELL, PLUS, bond_J
from .lattice import Lattice

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
ZZ = np.kron(SZ, SZ)


def coo(lat: Lattice, s: int) -> tuple[int, int]:
    return lat.coords(s)


# ----------------------------------------------------------------------------- initial state
def _unitary_with_first_column(v: np.ndarray) -> np.ndarray:
    """Unitary whose first column is exactly the unit vector v (completed by QR)."""
    n = v.size
    M = np.eye(n, dtype=complex)
    M[:, 0] = v
    Q, _ = np.linalg.qr(M)
    phase = np.vdot(Q[:, 0], v)  # Q[:,0] = v * conj(phase)... fix so that Q[:,0] == v exactly
    Q[:, 0] = Q[:, 0] * (phase / abs(phase))
    assert np.allclose(Q[:, 0], v)
    return Q


def bell_prep_gate(bell: str) -> np.ndarray:
    """Two-qubit unitary G with G |++> = |bell>."""
    plus2 = np.kron(PLUS, PLUS)
    return _unitary_with_first_column(BELL[bell]) @ _unitary_with_first_column(plus2).conj().T


def initial_peps(lat: Lattice, bell: str | None = "Phi+") -> qtn.PEPS:
    """|Phi+> (or another Bell state) on lat.pair(), |+> elsewhere, as a PEPS with bond dimension
    2 on the pair bond and 1 everywhere else. bell=None gives the control |+>^N."""
    site_map = {(i, j): PLUS.copy() for i in range(lat.L) for j in range(lat.L)}
    psi = qtn.PEPS.product_state(site_map)
    if bell is not None:
        a, b = lat.pair()
        psi.gate_(bell_prep_gate(bell), (coo(lat, a), coo(lat, b)), contract="reduce-split",
                  max_bond=4, cutoff=1e-14)
    return psi


# ----------------------------------------------------------------------------- evolution
@dataclass
class TruncStats:
    gates: int = 0
    max_bond: int = 0
    max_discarded: float = 0.0        # largest truncation indicator (1 - sum kept s^2) in a single gate
    sum_discarded: float = 0.0        # running sum of the positive part of the indicator
    wall_gates: float = 0.0
    history: list = field(default_factory=list)  # (t, max indicator in this step, sum of positive indicators in this step) per step


class PEPSEvolver:
    """Second-order Trotter simple-update evolution of a PEPS under H (see module docstring)."""

    def __init__(self, psi0: qtn.PEPS, lat: Lattice, J: float, hx: float, eta: np.ndarray, D: int,
                 cutoff: float = 1e-10, smudge: float = 1e-12, bond_order: str = "alternate"):
        self.lat, self.J, self.hx, self.eta, self.D, self.cutoff, self.smudge = lat, J, hx, np.asarray(eta, float), D, cutoff, smudge
        self.Jb = bond_J(lat, J)  # one coupling per bond, in the order of lat.bonds() (= self.bonds)
        self.psi = psi0.copy()
        self.gauges: dict = {}
        self.psi.gauge_all_simple_(max_iterations=1, gauges=self.gauges, fuse_multibonds=False)
        self.bonds = [(coo(lat, i), coo(lat, j)) for i, j in lat.bonds()]
        self.bond_order = bond_order
        self.t = 0.0
        self.nsteps = 0
        self.stats = TruncStats()
        self._cache: dict = {}

    # gates ---------------------------------------------------------------
    def _x_half(self, dt):
        key = ("x", dt)
        if key not in self._cache:
            self._cache[key] = expm(-1j * (dt / 2) * self.hx * SX)
        return self._cache[key]

    def _z(self, dt, s):
        key = ("z", dt, s)
        if key not in self._cache:
            self._cache[key] = np.diag(np.exp(-1j * dt * self.eta[s] * np.array([1.0, -1.0])))
        return self._cache[key]

    def _zz(self, dt, kb):
        Jk = float(self.Jb[kb])
        key = ("zz", dt, Jk)
        if key not in self._cache:
            self._cache[key] = expm(-1j * dt * Jk * ZZ)
        return self._cache[key]

    # one step ------------------------------------------------------------
    def step(self, dt: float):
        lat = self.lat
        if self.hx != 0.0:
            G = self._x_half(dt)
            for s in range(lat.N):
                self.psi.gate_(G, coo(lat, s), contract=True)
        for s in range(lat.N):
            if self.eta[s] != 0.0:
                self.psi.gate_(self._z(dt, s), coo(lat, s), contract=True)
        order = list(range(len(self.bonds)))
        if self.bond_order == "alternate" and self.nsteps % 2 == 1:
            order = order[::-1]
        step_max, step_sum = 0.0, 0.0
        t0 = time.perf_counter()
        for kb in order:
            info = {}
            self.psi.gate_simple_(self._zz(dt, kb), self.bonds[kb], gauges=self.gauges, max_bond=self.D, cutoff=self.cutoff,
                                  renorm=True, smudge=self.smudge, info=info)
            disc = _discarded_fraction(info)
            step_max = max(step_max, disc)
            step_sum += max(disc, 0.0)
            self.stats.gates += 1
            self.stats.sum_discarded += max(disc, 0.0)
        self.stats.wall_gates += time.perf_counter() - t0
        self.stats.max_discarded = max(self.stats.max_discarded, step_max)
        self.stats.max_bond = max(self.stats.max_bond, self.psi.max_bond())
        if self.hx != 0.0:
            G = self._x_half(dt)
            for s in range(lat.N):
                self.psi.gate_(G, coo(lat, s), contract=True)
        self.t += dt
        self.nsteps += 1
        self.stats.history.append((self.t, step_max, step_sum))

    def advance(self, t_target: float, dt: float):
        """Advance to t_target with sub-steps of size <= dt (equal sub-steps)."""
        span = t_target - self.t
        if span <= 1e-12:
            return
        n = max(1, int(math.ceil(span / dt - 1e-9)))
        h = span / n
        for _ in range(n):
            self.step(h)
        self.t = t_target  # remove round-off drift

    # output ----------------------------------------------------------------
    def state(self) -> qtn.PEPS:
        """Current PEPS with the gauges absorbed (sqrt on each side); normalised."""
        psi = self.psi.copy()
        psi.gauge_simple_insert(self.gauges)
        return psi

    def to_dense(self, pad: bool = False) -> np.ndarray:
        """Dense state vector in the site order of exact.py. With pad=True every bond is first zero-padded to the largest
        bond dimension present, so the contraction tree is that of a network with equal bonds: the default tree can be far
        larger when a few bonds lag behind the others (a nearly vanishing coupling). Padding with zeros leaves the state
        unchanged. The default (pad=False) is the conversion used by all runs before 2026-11-14."""
        psi = self.state()
        if pad:
            dmax = max(psi.ind_size(ix) for ix in psi.inner_inds())
            psi.expand_bond_dimension_(dmax)
        v = np.asarray(psi.to_dense()).reshape(-1)
        return v

    def bond_spectra(self, kmax: int | None = None) -> np.ndarray:
        """Normalised squared simple-update singular values of every bond: one row per bond in the order of
        lat.bonds(), descending, zero-padded to kmax (default D). In the simple-update gauge this is the Schmidt
        spectrum of the bond in the tree (BP) approximation, so it shows how full each bond is; it is not the
        exact Schmidt spectrum of any cut of the loopy lattice."""
        kmax = int(kmax or self.D)
        out = np.zeros((len(self.bonds), kmax))
        for kb, (ca, cb) in enumerate(self.bonds):
            (ix,) = qtn.bonds(self.psi[ca], self.psi[cb])
            p = np.sort(np.abs(np.asarray(self.gauges[ix])).astype(float) ** 2)[::-1]
            p = p / p.sum()
            out[kb, :min(kmax, p.size)] = p[:kmax]
        return out


def _discarded_fraction(info: dict) -> float:
    """Truncation indicator of one simple-update gate: 1 - sum of the kept squared singular values
    (gate_simple_ returns the kept, un-renormalised spectrum). In an exactly canonical gauge this is
    the discarded weight; in the approximate simple-update gauge it also contains the gauge error and
    can be slightly negative."""
    for key, s in info.items():
        if isinstance(key, tuple) and key[0] == "singular_values":
            s = np.asarray(s)
            return float(1.0 - np.sum(np.abs(s) ** 2))
    return 0.0


def evolve_peps(lat: Lattice, J, hx: float, eta: np.ndarray, bell: str | None, times, D: int,
                dt: float, callback, cutoff: float = 1e-10, bond_order: str = "alternate") -> PEPSEvolver:
    """Evolve the step-C initial state and call callback(k, t, evolver) at every output time.
    J is a scalar or one coupling per bond in the order of lat.bonds()."""
    ev = PEPSEvolver(initial_peps(lat, bell), lat, J, hx, eta, D, cutoff=cutoff, bond_order=bond_order)
    for k, t in enumerate(times):
        ev.advance(float(t), dt)
        callback(k, float(t), ev)
    return ev


# ----------------------------------------------------------------------------- contraction / RDMs

# contraction-path optimizers for the BP / loop-series contractions. 'auto-hq' (the production setting, validated
# against exact contraction on 4x4/5x5) uses cotengra's randomised hyperoptimizer; on rare paths a single pairwise step
# involves more than 52 indices and cotengra then hands numpy.einsum non-ASCII symbols (UnicodeEncodeError; seen first
# on 8x8 at t = 0, 2026-11-08). The result of a contraction is path-independent up to rounding, so such a failure is
# retried with the deterministic greedy path before giving up.
_OPTIMIZERS = ("auto-hq", "greedy")


def _try_optimizers(fn):
    last = None
    for opt in _OPTIMIZERS:
        try:
            return fn(opt)
        except UnicodeEncodeError as e:
            last = e
    raise last

@dataclass
class BPInfo:
    converged: bool
    iterations: int
    max_mdiff: float
    wall: float


def run_bp(psi: qtn.PEPS, tol: float = 1e-10, max_iterations: int = 500, damping: float = 0.0):
    """Dense 2-norm belief propagation on the (gauge-absorbed) PEPS. Returns (D2BP, BPInfo)."""
    t0 = time.perf_counter()
    bp = qbp.D2BP(psi, damping=damping, update="sequential")
    info = {}
    bp.run(max_iterations=max_iterations, tol=tol, info=info)
    return bp, BPInfo(bool(info.get("converged", False)), int(info.get("iterations", -1)),
                      float(info.get("max_mdiff", np.nan)), time.perf_counter() - t0)


def rdm_bp(bp, lat: Lattice, sites, gloops: int | None = None, method: str = "bp") -> np.ndarray:
    """Reduced density matrix of `sites` (in that order) from the BP fixed point.
    method: 'bp' (messages only), 'gloop' (generalised loop cluster expansion up to size `gloops`),
    'loop' (loop-series expansion up to size `gloops`)."""
    where = [coo(lat, s) for s in sites]
    nq = len(sites)
    try:
        if method == "bp":
            rho = _try_optimizers(lambda opt: bp.partial_trace(where, normalized=True, get="matrix", optimize=opt))
        elif method == "gloop":
            rho = _try_optimizers(lambda opt: bp.partial_trace_gloop_expand(where, gloops=gloops, normalized=True, optimize=opt))
        elif method == "loop":
            rho = _try_optimizers(lambda opt: bp.partial_trace_loop_series_expansion(where, gloops=gloops, normalized=True, optimize=opt))
        else:
            raise ValueError(method)
    except (OverflowError, FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError, UnicodeEncodeError):
        # the loop series diverges when the BP fixed point is poor (e.g. heavy truncation), or every contraction
        # path hit the einsum symbol limit: report an undefined matrix rather than aborting the run
        return np.full((2**nq, 2**nq), np.nan, dtype=complex)
    rho = np.asarray(rho)
    rho = (rho + rho.conj().T) / 2
    tr = np.trace(rho)
    if not np.isfinite(tr) or abs(tr) < 1e-300:
        return np.full((2**nq, 2**nq), np.nan, dtype=complex)
    rho = rho / tr
    if np.linalg.eigvalsh(rho).min() < -0.05:
        # grossly non-physical (approximate RDMs may be slightly non-positive; this is a failed expansion)
        return np.full((2**nq, 2**nq), np.nan, dtype=complex)
    return rho


def rdm_exact_contract(psi: qtn.PEPS, lat: Lattice, sites, optimize="auto-hq") -> np.ndarray:
    """Reduced density matrix by exact contraction of the doubled PEPS (reference for the contraction error)."""
    where = [coo(lat, s) for s in sites]
    rho = np.asarray(psi.partial_trace_exact(where, optimize=optimize, normalized=True, get="matrix"))
    rho = (rho + rho.conj().T) / 2
    return rho / np.trace(rho)


def loop_weights(bp, max_size: int) -> list[tuple[int, complex]]:
    """Loop-series excitation weights Z_l (arXiv:2409.03108) for all generalised loops with up to
    `max_size` tensors, after BP normalisation: returns [(|l| in tensors, Z_l)]. The decay rate c of
    |Z_l| ~ exp(-c |l|) is the quantity in hypothesis 3 (CLAUDE.md)."""
    bp.normalize_message_pairs()
    bp.normalize_tensors()
    out = []
    skipped = 0
    for gloop in qtn.networking.gen_gloops(bp.tn, max_size=max_size):
        tn_l = bp.get_cluster_excited(gloop)
        try:
            w = _try_optimizers(lambda opt: tn_l.contract(optimize=opt))
        except UnicodeEncodeError:
            skipped += 1  # visible downstream as a smaller loop_count at that size
            continue
        out.append((len(gloop), complex(w)))
    if skipped:
        warnings.warn(f"loop_weights: {skipped} loops skipped (einsum symbol limit on every contraction path)")
    return out

"""Two probe qubits outside the lattice: second-order signals from two-time correlators of Z (report/D_twoprobe_plan.md).

Probes A, B are spin-1/2 (S = sigma/2), not coupled to each other, each coupled to one lattice site: V = lam sum_a S_a^mu (x) Z_{i_a}.
To second order in lam the two-probe signals are Gram matrices of "filtered vectors"

    |A_a> = int_0^T y(t) e^{-i w t} dZ_a(t) dt |psi0>,        dZ_a(t) = e^{iHt} (Z_a - <Z_a(t)>) e^{-iHt},

with y(t) = +-1 the switching function of the pulse sequence and w a frequency:

    covariance protocol (dephasing coupling, mu = z; w = 0):   chi_ab(T) = 1/2 Re <A_a|A_b>
        Cov(S^y_A, S^y_B) = 1/4 exp[-lam^2 (chi_AA + chi_BB)] sinh(2 lam^2 chi_AB)          (arXiv:2611.17509, Eqs. 46-47)
    Bell-state relaxometry (exchange coupling, mu = x; y = 1, w = probe frequency):   W_ab(T) = 1/4 <A_a|A_b>
        half-difference of P_gg at phases phi, phi + pi = lam^2 Re[e^{-i phi} W_BA(T)]       (Eqs. 21, 29)

The vector xi_a(T) = e^{-iHT} |A_a> solves  d xi/dt = -i H xi + y(t) e^{-i w t} (Z_a - m_a(t)) psi(t),  xi(0) = 0,  and is integrated with an
exponential Simpson rule on fine steps (two Krylov steps per panel).  The state need not be stationary (quench states are the main use).
Conventions as in tnent.exact: site s <-> axis s of psi.reshape([2]*N), |0> has Z = +1.
"""
from __future__ import annotations

import numpy as np

from . import exact as E
from .lattice import Lattice


def switch_times(T: float, n_pulse: int) -> list[float]:
    """Times of n_pulse equally spaced pi pulses centred on [0, T] (first and last free interval T / 2n)."""
    return [(p + 0.5) * T / n_pulse for p in range(n_pulse)]


def gram(xa: np.ndarray, xb: np.ndarray | None = None) -> np.ndarray:
    """G[a, b] = <xa_a | xb_b> for arrays of row vectors."""
    xb = xa if xb is None else xb
    return xa.conj() @ xb.T


def r_coefficient(chi: np.ndarray) -> np.ndarray:
    """Correlation coefficient of the two accumulated phases, r_ab = chi_ab / sqrt(chi_aa chi_bb), for the last two axes of chi."""
    d = np.sqrt(np.einsum("...aa->...a", chi)); den = d[..., :, None] * d[..., None, :]
    return np.divide(chi, den, out=np.full(np.shape(chi), np.nan), where=den > 0)


def simpson_weights(n_intervals: int, dt: float) -> np.ndarray:
    assert n_intervals % 2 == 0 and n_intervals > 0
    w = np.ones(n_intervals + 1); w[1:-1:2] = 4; w[2:-1:2] = 2
    return w * dt / 3


class Evolver:
    """Krylov evolution under H = sum J_ij Z_i Z_j + hx sum X_i + sum h_i Z_i (numpy), with the two-probe quantities of the plan."""

    def __init__(self, lat: Lattice, J, hx: float, h, m_max: int = 40, tol: float = 1e-10):
        self.lat = lat; self.N = lat.N; self.hx = float(hx); self.h = np.asarray(h, float)
        self.diag = E.diagonal(lat, J, self.h); self.z = np.array([E.z_values(self.N, s).astype(np.float64) for s in range(self.N)])
        self.m_max = m_max; self.tol = tol; self.stats = E.KrylovStats()

    def step(self, v: np.ndarray, dt: float) -> np.ndarray:
        if self.hx == 0.0:
            return v * np.exp(-1j * self.diag * dt)
        return E.krylov_step(lambda x: E.apply_H(x, self.diag, self.hx, self.N), v, dt, np, self.m_max, self.tol, self.stats, False)

    # ------------------------------------------------------------------ trajectory and equal-time quantities
    def trajectory(self, psi0: np.ndarray, tmax: float, dtf: float):
        """psi on the fine grid 0, dtf, ..., tmax (array (K+1, D)) and m[k, s] = <Z_s(t_k)>."""
        K = int(round(tmax / dtf)); assert abs(K * dtf - tmax) < 1e-9
        P = np.empty((K + 1, psi0.shape[0]), complex); P[0] = psi0
        for k in range(K):
            P[k + 1] = self.step(P[k], dtf)
        return P, (np.abs(P) ** 2) @ self.z.T

    def equal_time_cov(self, P: np.ndarray, m: np.ndarray, stride: int = 1) -> np.ndarray:
        """cov[k, a, b] = <dZ_a dZ_b>(t_k) on every stride-th fine time."""
        ks = range(0, P.shape[0], stride); out = np.empty((len(ks), self.N, self.N))
        for q, k in enumerate(ks):
            out[q] = (self.z * (np.abs(P[k]) ** 2)) @ self.z.T - np.outer(m[k], m[k])
        return out

    def response_cut(self, P: np.ndarray, sites_b, dtf: float, stride: int = 1) -> np.ndarray:
        """cut[k, a, q] = <psi0| Z_a(t_k) Z_b(0) |psi0> for b = sites_b[q] and every site a, on every stride-th fine time
        (the real part: the two sites fluctuating together; the imaginary part: response of a to a kick of b at time 0)."""
        K = P.shape[0] - 1; ks = list(range(0, K + 1, stride)); out = np.empty((len(ks), self.N, len(sites_b)), complex)
        for q, b in enumerate(sites_b):
            chi = self.z[b] * P[0]
            for i, k in enumerate(ks):
                if i > 0:
                    chi = self.step(chi, dtf * stride)
                out[i, :, q] = self.z @ (P[k].conj() * chi)
        return out

    # ------------------------------------------------------------------ filtered vectors
    def filtered(self, P: np.ndarray, m: np.ndarray, sites, dtf: float, T: float, switch=(), w: float = 0.0, collect=None):
        """xi_a(T) for a in sites (array (len(sites), D)).
        switch: times at which y(t) changes sign (even multiples of dtf).  w: frequency of the factor e^{-i w t}.
        collect: optional times T' (even multiples of dtf); then the Gram matrices <xi_a(T')|xi_b(T')> are returned as a dict {T': G}
        in addition (meaningful when no sign switch lies before T': the running vector is then the filtered vector for the time T')."""
        K = int(round(T / dtf)); assert abs(K * dtf - T) < 1e-9 and K % 2 == 0, "T must be an even multiple of dtf"
        ks = [int(round(s / dtf)) for s in switch]
        assert all(abs(k * dtf - s) < 1e-9 and k % 2 == 0 for k, s in zip(ks, switch)), "switch times must be even multiples of dtf"
        want = {}
        if collect is not None:
            for c in collect:
                kc = int(round(c / dtf)); assert abs(kc * dtf - c) < 1e-9 and kc % 2 == 0 and 0 < kc <= K, c
                want[kc] = float(c)
        got = {}; xi = np.zeros((len(sites), P.shape[1]), complex); sign = 1.0; hh = dtf

        def src(k, a, sg):
            return (sg * np.exp(-1j * w * k * dtf)) * ((self.z[a] - m[k, a]) * P[k])

        for k in range(0, K, 2):
            if k in ks:
                sign = -sign
            for q, a in enumerate(sites):
                v = xi[q] + (hh / 3) * src(k, a, sign); v = self.step(v, hh); v += (4 * hh / 3) * src(k + 1, a, sign); v = self.step(v, hh); v += (hh / 3) * src(k + 2, a, sign)
                xi[q] = v
            if k + 2 in want:
                got[want[k + 2]] = gram(xi)
        return (xi, got) if collect is not None else xi

    # ------------------------------------------------------------------ stationary state (infinite temperature by random states)
    def stationary(self, r: np.ndarray, sites, tmax: float, dt: float) -> np.ndarray:
        """C[k, a, b] = <r| Z_a(t_k) Z_b(0) |r> for a, b in sites and t_k = k dt.  For a random state r this estimates Tr[Z_a(t) Z_b] / D."""
        K = int(round(tmax / dt)); assert abs(K * dt - tmax) < 1e-9
        ns = len(sites); out = np.empty((K + 1, ns, ns), complex); psi = np.array(r, complex); chis = [self.z[b] * psi for b in sites]; zs = self.z[list(sites)]
        for k in range(K + 1):
            if k > 0:
                psi = self.step(psi, dt); chis = [self.step(c, dt) for c in chis]
            for q in range(ns):
                out[k, :, q] = zs @ (psi.conj() * chis[q])
        return out


def chi_stationary(C: np.ndarray, dt: float, T: float, n_pulse: int = 0) -> np.ndarray:
    """chi_ab(T) = 1/2 int int y(t1) y(t2) N_ab(t1 - t2) for a stationary state, from C[k, a, b] = <Z_a(k dt) Z_b(0)> (k >= 0):
    N_ab(tau) = Re C_ab(tau) for tau >= 0 and Re C_ba(-tau) for tau < 0.  Simpson weights on every segment of constant sign."""
    K = int(round(T / dt)); assert abs(K * dt - T) < 1e-9
    edges = [0] + [int(round(s / dt)) for s in switch_times(T, n_pulse)] + [K]; wt = np.zeros(K + 1); sign = 1.0
    for a, b in zip(edges[:-1], edges[1:]):
        wt[a:b + 1] += sign * simpson_weights(b - a, dt); sign = -sign
    Nr = C[:K + 1].real; idx = np.arange(K + 1)[:, None] - np.arange(K + 1)[None, :]            # t1 - t2 in units of dt
    ns = C.shape[1]; out = np.empty((ns, ns))
    for a in range(ns):
        for b in range(ns):
            M = np.where(idx >= 0, Nr[np.abs(idx), a, b], Nr[np.abs(idx), b, a]); out[a, b] = 0.5 * wt @ M @ wt
    return out


def random_state(D: int, seed) -> np.ndarray:
    """Normalised complex Gaussian vector from a numpy SeedSequence (or anything default_rng accepts)."""
    rng = np.random.default_rng(seed); v = rng.standard_normal(D) + 1j * rng.standard_normal(D)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------- dense references (tests, N <= 9)
def exact_filtered(lat: Lattice, J, hx: float, h, psi0: np.ndarray, T: float, switch, w: float, sites) -> np.ndarray:
    """|A_a> exactly: eigenbasis and closed-form time integrals of the piecewise-constant filter (computational basis, one row per site)."""
    H = E.dense_hamiltonian(lat, J, hx, np.asarray(h, float)).real; ev, U = np.linalg.eigh(H); c = U.T @ psi0
    edges = [0.0] + list(switch) + [T]; d = ev[:, None] - ev[None, :] - w; small = np.abs(d) < 1e-12; dd = np.where(small, 1.0, d); I = np.zeros_like(d, dtype=complex); sign = 1.0
    for a, b in zip(edges[:-1], edges[1:]):
        I += sign * np.where(small, b - a, (np.exp(1j * dd * b) - np.exp(1j * dd * a)) / (1j * dd)); sign = -sign
    out = []
    for s in sites:
        Z = U.T @ (E.z_values(lat.N, s).astype(float)[:, None] * U)
        out.append(U @ ((Z * I) @ c - (c[:, None] * Z * c[None, :] * I).sum() * c))
    return np.array(out)


def direct_dephasing_cov(lat: Lattice, J, hx: float, h, psi0: np.ndarray, i: int, j: int, lam: float, T: float, n_pulse: int = 0):
    """Covariance of S^y_A, S^y_B and the two means for two probes attached with V = lam (S^z_A Z_i + S^z_B Z_j), started along +x, exactly
    (dense matrices): the probes' sigma^z are conserved, so the lattice evolves under H + (lam/2)(+-Z_i +- Z_j), with the signs flipped by every pulse."""
    import itertools

    def eig(hh):
        return np.linalg.eigh(E.dense_hamiltonian(lat, J, hx, hh).real)

    edges = [0.0] + switch_times(T, n_pulse) + [T]; dec = {}
    for cA, cB in itertools.product((1, -1), repeat=2):
        hh = np.array(h, float); hh[i] += cA * lam / 2; hh[j] += cB * lam / 2; dec[(cA, cB)] = eig(hh)
    out = {}
    for sA, sB in itertools.product((1, -1), repeat=2):
        psi = psi0.astype(complex); sign = 1
        for a, b in zip(edges[:-1], edges[1:]):
            wv, U = dec[(sign * sA, sign * sB)]; psi = U @ (np.exp(-1j * wv * (b - a)) * (U.T @ psi)); sign = -sign
        out[(sA, sB)] = psi
    rho = {(s, sp): 0.25 * np.vdot(out[sp], out[s]) for s in out for sp in out}
    yy = -sum(s[0] * s[1] * rho[(s, (-s[0], -s[1]))] for s in out).real
    yA = sum(1j * s[0] * rho[(s, (-s[0], s[1]))] for s in out).real; yB = sum(1j * s[1] * rho[(s, (s[0], -s[1]))] for s in out).real
    return 0.25 * (yy - yA * yB), 0.5 * yA, 0.5 * yB

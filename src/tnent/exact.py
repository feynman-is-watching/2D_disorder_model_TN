"""Exact statevector dynamics for H = sum_<ij> J_ij Z_i Z_j + h_x sum X + sum eta_i Z_i
(J_ij = J uniform by default; one coupling per bond for bond disorder).

The Hamiltonian is never stored. The diagonal part (ZZ and Z terms) is a real vector
`diag`; the X part is applied by flipping one site axis at a time. Time evolution uses a
Lanczos/Krylov approximation of exp(-i H dt) with an a posteriori error estimate and
automatic step halving. The array module `xp` may be numpy or cupy.

Statevector convention: site s <-> axis s of psi.reshape([2]*N); |0> (axis index 0) has Z=+1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .lattice import Lattice

BELL = {
    "Phi+": np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2),
    "Phi-": np.array([1, 0, 0, -1], dtype=complex) / math.sqrt(2),
    "Psi+": np.array([0, 1, 1, 0], dtype=complex) / math.sqrt(2),
    "Psi-": np.array([0, 1, -1, 0], dtype=complex) / math.sqrt(2),
}
PLUS = np.array([1, 1], dtype=complex) / math.sqrt(2)


def get_xp(backend: str = "numpy"):
    if backend == "numpy":
        return np
    if backend == "cupy":
        import cupy  # noqa: WPS433

        return cupy
    raise ValueError(backend)


def to_numpy(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


# ----------------------------------------------------------------------------- states
def initial_state(lat: Lattice, bell: str | None = "Phi+", xp=np):
    """|psi0> = Bell pair on lat.pair() (adjacent in index), |+> elsewhere.
    bell=None gives the Bell-less control |+>^N."""
    N = lat.N
    a, b = lat.pair()
    if b != a + 1:
        raise ValueError("pair sites must be adjacent in index order")
    psi = np.ones(1, dtype=complex)
    s = 0
    while s < N:
        if bell is not None and s == a:
            psi = np.kron(psi, BELL[bell])
            s += 2
        else:
            psi = np.kron(psi, PLUS)
            s += 1
    return xp.asarray(psi)


def z_values(N: int, s: int, xp=np):
    """z_s = +1/-1 for every basis state, as int8 array of length 2^N."""
    idx = xp.arange(2**N, dtype=xp.int64)
    return (1 - 2 * ((idx >> (N - 1 - s)) & 1)).astype(xp.int8)


def bond_J(lat: Lattice, J) -> np.ndarray:
    """Couplings per bond in the order of lat.bonds(): a scalar J is broadcast, an array must have one entry per bond."""
    nb = len(lat.bonds())
    Jb = np.asarray(J, dtype=float)
    if Jb.ndim == 0:
        return np.full(nb, float(Jb))
    if Jb.shape != (nb,):
        raise ValueError(f"J must be a scalar or one coupling per bond ({nb}), got shape {Jb.shape}")
    return Jb


def diagonal(lat: Lattice, J, eta: np.ndarray, xp=np):
    """diag[s] = sum_<ij> J_ij z_i z_j + sum_i eta_i z_i for each basis state.
    J is a scalar (uniform coupling) or one coupling per bond in the order of lat.bonds()."""
    N = lat.N
    d = xp.zeros(2**N, dtype=xp.float64)
    zs = [z_values(N, s, xp) for s in range(N)]
    for (i, j), Jk in zip(lat.bonds(), bond_J(lat, J)):
        d += float(Jk) * (zs[i] * zs[j]).astype(xp.float64)
    for i in range(N):
        if eta[i] != 0.0:
            d += float(eta[i]) * zs[i].astype(xp.float64)
    return d


_FUSED_KERNEL = None


def _fused_kernel():
    """cupy kernel: out[i] = d[i] psi[i] + hx * sum_s psi[i ^ (1<<s)]."""
    global _FUSED_KERNEL
    if _FUSED_KERNEL is None:
        import cupy

        _FUSED_KERNEL = cupy.ElementwiseKernel(
            "raw T psi, raw float64 d, float64 hx, int32 N",
            "T out",
            """
            T acc = d[i] * psi[i];
            for (int s = 0; s < N; ++s) { acc += hx * psi[i ^ (1LL << s)]; }
            out = acc;
            """,
            "tnent_apply_h",
        )
    return _FUSED_KERNEL


def apply_H(psi, diag, hx: float, N: int, xp=np):
    """(H psi) with H = diag + hx * sum_s X_s.
    numpy: X_s through the 3-D view (2^s, 2, 2^(N-1-s)); cupy: one fused elementwise kernel."""
    if xp is not np and hx != 0.0:
        return _fused_kernel()(psi, diag, float(hx), int(N), size=psi.shape[0])
    out = diag * psi
    if hx != 0.0:
        for s in range(N):
            T = psi.reshape(2**s, 2, -1)
            O = out.reshape(2**s, 2, -1)
            O[:, 0, :] += hx * T[:, 1, :]
            O[:, 1, :] += hx * T[:, 0, :]
    return out


def grouped_front(psi, front, N: int, xp=np):
    """Reshape psi so that the sites in `front` (any order) come first: returns a matrix of
    shape (2^len(front), 2^(N-len(front))) whose row index enumerates the `front` sites in the
    given order. Consecutive sites with the same membership are merged into one axis, so the
    transpose acts on a low-dimensional array."""
    front = list(front)
    fset = set(front)
    runs = []  # (is_front, start, length)
    for s in range(N):
        m = s in fset
        if runs and runs[-1][0] == m:
            runs[-1][2] += 1
        else:
            runs.append([m, s, 1])
    shape = [2 ** r[2] for r in runs]
    T = psi.reshape(shape)
    front_axes = [i for i, r in enumerate(runs) if r[0]]
    rest_axes = [i for i, r in enumerate(runs) if not r[0]]
    M = T.transpose(front_axes + rest_axes).reshape(2 ** len(front), -1)
    sorted_front = sorted(front)
    if front != sorted_front:
        # reorder the row index from sorted-site order to the requested order
        k = len(front)
        perm = [sorted_front.index(s) for s in front]
        M = M.reshape([2] * k + [-1]).transpose(perm + [k]).reshape(2**k, -1)
    return M


def energy(psi, diag, hx: float, N: int, xp=np) -> float:
    return float(to_numpy(xp.vdot(psi, apply_H(psi, diag, hx, N, xp))).real)


# ----------------------------------------------------------------------------- Krylov
@dataclass
class KrylovStats:
    steps: int = 0
    matvecs: int = 0
    max_dim: int = 0
    halvings: int = 0
    max_err: float = 0.0
    dims: list = field(default_factory=list)


def _expm_tridiag(alphas, betas, dt):
    """First column of exp(-i dt T) for the real symmetric tridiagonal T."""
    m = len(alphas)
    T = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1) if m > 1 else np.array([[alphas[0]]])
    w, U = np.linalg.eigh(T)
    return U @ (np.exp(-1j * dt * w) * U[0, :].conj())


def krylov_step(apply, psi, dt: float, xp=np, m_max: int = 48, tol: float = 1e-11, stats: KrylovStats | None = None,
                reorth: bool = True):
    """psi(t+dt) = exp(-i H dt) psi via Lanczos (full reorthogonalisation if reorth=True).
    The basis is kept as a (m_max, D) array so that reorthogonalisation is two GEMVs.
    Halves dt recursively if m_max is reached without convergence."""
    D = psi.shape[0]
    beta0 = float(to_numpy(xp.linalg.norm(psi)))
    V = xp.empty((m_max, D), dtype=psi.dtype)
    V[0] = psi / beta0
    alphas, betas = [], []
    err = np.inf
    e = None
    converged = False
    for j in range(m_max):
        w = apply(V[j])
        if stats is not None:
            stats.matvecs += 1
        alpha = float(to_numpy(xp.vdot(V[j], w)).real)
        alphas.append(alpha)
        if reorth:
            # full reorthogonalisation against V[0..j] (includes the alpha and beta projections)
            # c_k = <V_k | w> computed without copying the basis: c = conj(V @ conj(w))
            c = (V[: j + 1] @ w.conj()).conj()
            w = w - c @ V[: j + 1]
        else:
            w = w - alpha * V[j]
            if j > 0:
                w = w - betas[j - 1] * V[j - 1]
        beta = float(to_numpy(xp.linalg.norm(w)))
        e = _expm_tridiag(np.array(alphas), np.array(betas), dt)
        err = beta * abs(e[-1]) * beta0
        if err < tol or beta < 1e-14 * beta0:
            converged = True
            break
        if j + 1 < m_max:
            betas.append(beta)
            V[j + 1] = w / beta
    if not converged:
        if stats is not None:
            stats.halvings += 1
        del V
        half = krylov_step(apply, psi, dt / 2, xp, m_max, tol, stats, reorth)
        return krylov_step(apply, half, dt / 2, xp, m_max, tol, stats, reorth)
    m = len(alphas)
    coef = xp.asarray(beta0 * e[:m])
    out = coef @ V[:m]
    if stats is not None:
        stats.steps += 1
        stats.max_dim = max(stats.max_dim, m)
        stats.max_err = max(stats.max_err, err)
        stats.dims.append(m)
    return out


def evolve(psi0, lat: Lattice, J, hx: float, eta: np.ndarray, times, callback, xp=np,
           m_max: int = 48, tol: float = 1e-11, reorth: bool = True):
    """Evolve psi0 to each t in `times` (sorted, times[0] may be 0) and call callback(k, t, psi).
    Returns KrylovStats. For hx == 0 the diagonal evolution is applied exactly.
    J is a scalar or one coupling per bond (see diagonal)."""
    N = lat.N
    diag = diagonal(lat, J, eta, xp)
    stats = KrylovStats()
    times = np.asarray(times, dtype=float)
    psi = psi0
    t_cur = 0.0
    for k, t in enumerate(times):
        dt = float(t - t_cur)
        if dt < 0:
            raise ValueError("times must be sorted")
        if dt > 0:
            if hx == 0.0:
                psi = psi0 * xp.exp(-1j * diag * float(t))
            else:
                psi = krylov_step(lambda v: apply_H(v, diag, hx, N, xp), psi, dt, xp, m_max, tol, stats, reorth)
            t_cur = float(t)
        callback(k, float(t), psi)
    return stats


# ----------------------------------------------------------------------------- reference (small systems)
def dense_hamiltonian(lat: Lattice, J, hx: float, eta: np.ndarray) -> np.ndarray:
    """Dense H for tests (N <= ~12). J is a scalar or one coupling per bond (see diagonal)."""
    N = lat.N
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.diag([1.0, -1.0]).astype(complex)
    I2 = np.eye(2, dtype=complex)

    def op(single, site):
        mats = [I2] * N
        mats[site] = single
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    H = np.zeros((2**N, 2**N), dtype=complex)
    Zs = [op(Z, s) for s in range(N)]
    for (i, j), Jk in zip(lat.bonds(), bond_J(lat, J)):
        H += float(Jk) * Zs[i] @ Zs[j]
    for s in range(N):
        H += hx * op(X, s) + eta[s] * Zs[s]
    return H

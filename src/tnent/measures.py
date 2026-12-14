"""Entanglement measures from statevectors and small reduced density matrices.

Definitions follow report/B_sources/agent3_multipartite_measures.md:
  concurrence C (Wootters); tangle tau = C^2; one-tangle 4 det rho_a (pure global state);
  CKW residual tau_a - sum_j C_aj^2; negativity (||rho^{T_A}||_1 - 1)/2;
  Bell fidelity up to local unitaries = fully entangled fraction f = (1 + N(T))/4;
  genuine multipartite negativity (renormalised, Hofmann 2014 Eq. 8 / Friis 2018 B.2);
  QFI with spin-1/2 collective generators J_n = (1/2) sum n.sigma; k-producibility bound
  F_Q <= s k^2 + r^2 (Hyllus 2012 Eq. 9 / Toth 2012 Eq. 6).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .exact import to_numpy, grouped_front

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = (SX, SY, SZ)
_YY = np.kron(SY, SY)


# ----------------------------------------------------------------------------- reduced density matrices
def _gram_small(M, xp):
    """Hermitian Gram matrix M M^dag for a skinny M (few rows, huge columns).
    On the GPU the degenerate zgemm is slow, so the entries are formed from vdots."""
    k = M.shape[0]
    if xp is np or k > 8:
        return to_numpy(M @ M.conj().T)
    G = np.empty((k, k), dtype=complex)
    for i in range(k):
        for j in range(i, k):
            G[i, j] = complex(to_numpy(xp.vdot(M[j], M[i])))
            G[j, i] = np.conj(G[i, j])
    return G


def rdm(psi, keep, N: int, xp=np) -> np.ndarray:
    """Reduced density matrix of the sites in `keep` (in that order) as a numpy array."""
    M = grouped_front(psi, keep, N, xp)
    return _gram_small(M, xp)


def schmidt_spectrum(psi, left, right, xp=np) -> np.ndarray:
    """Squared Schmidt coefficients for the bipartition left|right (descending).
    Computed as the eigenvalues of the smaller Gram matrix (M M^dag or M^dag M), which is
    much cheaper than an SVD of the rectangular M on the GPU."""
    N = len(left) + len(right)
    M = grouped_front(psi, sorted(left), N, xp)
    G = M @ M.conj().T if M.shape[0] <= M.shape[1] else M.conj().T @ M
    p = to_numpy(xp.linalg.eigvalsh(G))
    p = np.sort(np.clip(p, 0.0, None))[::-1]
    return p


def entropy(p: np.ndarray, tol: float = 1e-15) -> float:
    p = p[p > tol]
    return float(-np.sum(p * np.log(p)))


def partial_transpose(rho: np.ndarray, dims, subsys) -> np.ndarray:
    n = len(dims)
    d = int(np.prod(dims))
    T = rho.reshape(list(dims) * 2)
    perm = list(range(2 * n))
    for k in subsys:
        perm[k], perm[n + k] = perm[n + k], perm[k]
    return T.transpose(perm).reshape(d, d)


# ----------------------------------------------------------------------------- two-qubit measures
def concurrence(rho: np.ndarray) -> float:
    R = rho @ _YY @ rho.conj() @ _YY
    lam = np.sqrt(np.abs(np.sort(np.linalg.eigvals(R).real)[::-1]))
    return float(max(0.0, lam[0] - lam[1] - lam[2] - lam[3]))


def negativity(rho: np.ndarray, dims=(2, 2), subsys=(0,)) -> float:
    ev = np.linalg.eigvalsh(partial_transpose(rho, dims, subsys))
    return float(-ev[ev < 0].sum())


def correlation_matrix(rho: np.ndarray) -> np.ndarray:
    """T_ij = Tr(rho sigma_i x sigma_j) for a two-qubit state."""
    return np.array([[np.trace(rho @ np.kron(si, sj)).real for sj in PAULIS] for si in PAULIS])


def fully_entangled_fraction(rho: np.ndarray) -> float:
    """max_{U_A x U_B} <Phi+| U rho U^dag |Phi+> = (1 + N(T))/4,
    N(T) = s1 + s2 + s3 if det T <= 0 else s1 + s2 - s3 (singular values of T)."""
    T = correlation_matrix(rho)
    s = np.linalg.svd(T, compute_uv=False)
    n = s[0] + s[1] + (s[2] if np.linalg.det(T) <= 0 else -s[2])
    return float((1.0 + n) / 4.0)


def one_tangle(rho1: np.ndarray) -> float:
    return float(4.0 * np.linalg.det(rho1).real)


def purity(rho: np.ndarray) -> float:
    return float(np.trace(rho @ rho).real)


# ----------------------------------------------------------------------------- monogamy ledger
def ckw_ledger(psi, a: int, N: int, xp=np) -> dict:
    """One-tangle of site a, pairwise concurrences C_aj for all j != a, and the CKW residual
    tau_a - sum_j C_aj^2 (valid for a globally pure state)."""
    tau = one_tangle(rdm(psi, [a], N, xp))
    C = np.full(N, np.nan)
    for j in range(N):
        if j == a:
            continue
        C[j] = concurrence(rdm(psi, [a, j], N, xp))
    C2 = np.nansum(C**2)
    return {"tau": tau, "C": C, "sumC2": float(C2), "residual": float(tau - C2)}


# ----------------------------------------------------------------------------- genuine multipartite negativity
def bipartitions(nq: int):
    """Each bipartition A|A^c once: subsets A containing qubit 0, excluding the full set."""
    others = list(range(1, nq))
    for k in range(0, nq - 1):
        for comb in itertools.combinations(others, k):
            yield (0,) + comb


def min_bipartite_negativity(rho: np.ndarray, nq: int) -> float:
    """min over bipartitions A|A^c of the negativity. The (renormalised) GMN is a convex roof of
    this quantity, so GMN(rho) <= min_A N_A(rho); if it is ~0 the state is a PPT mixture."""
    dims = (2,) * nq
    return min(negativity(rho, dims, A) for A in bipartitions(nq))


def gmn(rho: np.ndarray, nq: int, solver: str | None = None, renormalised: bool = True,
        prescreen: float | None = 1e-6, **kw) -> float:
    """Genuine multipartite negativity via the PPT-mixer SDP.
    renormalised=True : 0 <= P_M (unbounded), 0 <= Q_M <= 1  (Hofmann 2014 Eq. 8; Friis 2018)
    renormalised=False: 0 <= P_M <= 1, 0 <= Q_M <= 1          (Jungnitsch 2011 App. A)
    prescreen: if not None and min_A N_A(rho) <= prescreen, return 0 without solving the SDP
    (exact for the renormalised GMN, since GMN <= min_A N_A).
    Returns max(0, -min Tr(W rho))."""
    import cvxpy as cp

    if prescreen is not None and renormalised and min_bipartite_negativity(rho, nq) <= prescreen:
        return 0.0

    d = 2**nq
    dims = [2] * nq
    rho = 0.5 * (rho + rho.conj().T)
    W = cp.Variable((d, d), hermitian=True)
    cons = []
    I = np.eye(d)
    for A in bipartitions(nq):
        P = cp.Variable((d, d), hermitian=True)
        Q = cp.Variable((d, d), hermitian=True)
        cons += [P >> 0, Q >> 0, I - Q >> 0]
        if not renormalised:
            cons += [I - P >> 0]
        QT = Q
        for k in A:
            QT = cp.partial_transpose(QT, dims, axis=k)
        cons.append(W == P + QT)
    prob = cp.Problem(cp.Minimize(cp.real(cp.trace(W @ rho))), cons)
    if solver is None or solver == "auto":
        # CLARABEL is accurate and fast for <= 3 qubits (~0.2 s) but slow for 4 qubits (~10 s);
        # SCS is ~1 s for 4 qubits with ~1e-4 accuracy on hard (W-like) states.
        solver = "CLARABEL" if nq <= 3 else "SCS"
        if solver not in cp.installed_solvers():
            solver = "SCS" if "SCS" in cp.installed_solvers() else cp.installed_solvers()[0]
    if solver == "SCS":
        kw = {"eps": 1e-7, "max_iters": 20000, **kw}
    prob.solve(solver=solver, **kw)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"GMN SDP status {prob.status}")
    return float(max(0.0, -prob.value))


# ----------------------------------------------------------------------------- quantum Fisher information
def collective_spin(nq: int, n) -> np.ndarray:
    """J_n = (1/2) sum_k n.sigma_k on nq qubits (spin-1/2 normalisation)."""
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    single = 0.5 * (n[0] * SX + n[1] * SY + n[2] * SZ)
    d = 2**nq
    J = np.zeros((d, d), dtype=complex)
    for k in range(nq):
        mats = [np.eye(2, dtype=complex)] * nq
        mats[k] = single
        op = mats[0]
        for m in mats[1:]:
            op = np.kron(op, m)
        J += op
    return J


def qfi(rho: np.ndarray, G: np.ndarray, tol: float = 1e-12) -> float:
    """F_Q(rho, G) = 2 sum_{a,b} (p_a - p_b)^2 / (p_a + p_b) |<a|G|b>|^2."""
    p, U = np.linalg.eigh(rho)
    Gt = U.conj().T @ G @ U
    P = p[:, None] + p[None, :]
    D = (p[:, None] - p[None, :]) ** 2
    mask = P > tol
    w = np.zeros_like(P)
    w[mask] = D[mask] / P[mask]
    return float(2.0 * np.sum(w * np.abs(Gt) ** 2))


def qfi_gamma(rho: np.ndarray, nq: int, tol: float = 1e-12) -> np.ndarray:
    """Gamma_ij such that F_Q(rho, J_n) = n^T Gamma n (Toth 2012 Eq. 10)."""
    p, U = np.linalg.eigh(rho)
    Js = [U.conj().T @ collective_spin(nq, e) @ U for e in np.eye(3)]
    P = p[:, None] + p[None, :]
    D = (p[:, None] - p[None, :]) ** 2
    mask = P > tol
    w = np.zeros_like(P)
    w[mask] = D[mask] / P[mask]
    G = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            G[i, j] = 2.0 * np.sum(w * (Js[i] * Js[j].T)).real
    return 0.5 * (G + G.T)


def qfi_max(rho: np.ndarray, nq: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Maximal QFI over collective-spin directions: (F_max, n_opt, Gamma)."""
    G = qfi_gamma(rho, nq)
    w, V = np.linalg.eigh(G)
    return float(w[-1]), V[:, -1], G


def producibility_bound(k: int, N: int) -> float:
    s, r = divmod(N, k)
    return s * k * k + r * r


def depth_lower_bound(F: float, N: int, tol: float = 1e-9) -> int:
    """Smallest entanglement depth compatible with F_Q = F (spin-1/2 generator):
    1 + max{k : F > s k^2 + r^2}; 1 if nothing is witnessed."""
    k_max = 0
    for k in range(1, N):
        if F > producibility_bound(k, N) + tol:
            k_max = k
    return k_max + 1


# ----------------------------------------------------------------------------- convenience
def pair_metrics(rho2: np.ndarray) -> dict:
    return {
        "C": concurrence(rho2),
        "neg": negativity(rho2),
        "fef": fully_entangled_fraction(rho2),
        "purity": purity(rho2),
    }

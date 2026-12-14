import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.linalg import expm

from tnent.measures import (concurrence, negativity, fully_entangled_fraction, one_tangle, gmn,
                            collective_spin, qfi, qfi_max, depth_lower_bound, producibility_bound,
                            schmidt_spectrum, entropy, rdm)
from tnent.exact import BELL

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.diag([1.0, -1.0]).astype(complex)


def _su2(theta):
    return expm(-1j * (theta[0] * SX + theta[1] * SY + theta[2] * SZ) / 2)


def test_two_qubit_measures_on_bell_and_product():
    phi = BELL["Phi+"]
    rho = np.outer(phi, phi.conj())
    assert abs(concurrence(rho) - 1) < 1e-12
    assert abs(negativity(rho) - 0.5) < 1e-12
    assert abs(fully_entangled_fraction(rho) - 1) < 1e-12
    for name in ("Phi-", "Psi+", "Psi-"):
        v = BELL[name]
        assert abs(fully_entangled_fraction(np.outer(v, v.conj())) - 1) < 1e-12
    prod = np.kron([1, 0], [1 / np.sqrt(2), 1 / np.sqrt(2)]).astype(complex)
    rp = np.outer(prod, prod.conj())
    assert concurrence(rp) < 1e-12 and negativity(rp) < 1e-12
    assert fully_entangled_fraction(rp) <= 0.5 + 1e-12


def test_fef_invariant_under_local_unitaries_and_matches_bruteforce():
    rng = np.random.default_rng(0)
    phi = BELL["Phi+"]
    for _ in range(5):
        U = np.kron(_su2(rng.normal(size=3)), _su2(rng.normal(size=3)))
        v = U @ phi
        assert abs(fully_entangled_fraction(np.outer(v, v.conj())) - 1) < 1e-10
    # random mixed states: compare with numerical maximisation over U_A x U_B
    for _ in range(3):
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = A @ A.conj().T
        rho /= np.trace(rho).real
        f = fully_entangled_fraction(rho)

        def neg_fid(th):
            U = np.kron(_su2(th[:3]), _su2(th[3:]))
            w = U.conj().T @ phi
            return -np.real(w.conj() @ rho @ w)

        best = max(-minimize(neg_fid, rng.normal(size=6), method="Nelder-Mead",
                             options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 20000}).fun
                   for _ in range(12))
        assert abs(f - best) < 2e-4, (f, best)
        assert f >= best - 1e-6


def test_gmn_known_values():
    ghz = np.zeros(8, dtype=complex)
    ghz[0] = ghz[7] = 1 / np.sqrt(2)
    w = np.zeros(8, dtype=complex)
    w[1] = w[2] = w[4] = 1 / np.sqrt(3)
    rg = np.outer(ghz, ghz.conj())
    rw = np.outer(w, w.conj())
    assert abs(gmn(rg, 3) - 0.5) < 2e-4
    assert abs(gmn(rw, 3) - np.sqrt(2) / 3) < 2e-4
    # biseparable: Bell x |0>
    v = np.kron(BELL["Phi+"], [1, 0]).astype(complex)
    assert gmn(np.outer(v, v.conj()), 3) < 2e-4
    # 4-qubit GHZ
    g4 = np.zeros(16, dtype=complex)
    g4[0] = g4[15] = 1 / np.sqrt(2)
    assert abs(gmn(np.outer(g4, g4.conj()), 4) - 0.5) < 2e-4


def test_qfi_pure_state_equals_4var_and_bounds():
    rng = np.random.default_rng(1)
    nq = 3
    v = rng.normal(size=8) + 1j * rng.normal(size=8)
    v /= np.linalg.norm(v)
    rho = np.outer(v, v.conj())
    Jz = collective_spin(nq, [0, 0, 1])
    var = (v.conj() @ Jz @ Jz @ v - (v.conj() @ Jz @ v) ** 2).real
    assert abs(qfi(rho, Jz) - 4 * var) < 1e-9
    Fmax, n, G = qfi_max(rho, nq)
    assert abs(Fmax - qfi(rho, collective_spin(nq, n))) < 1e-8
    # GHZ_3 saturates F = N^2 along z
    ghz = np.zeros(8, dtype=complex)
    ghz[0] = ghz[7] = 1 / np.sqrt(2)
    assert abs(qfi(np.outer(ghz, ghz.conj()), Jz) - 9) < 1e-9
    assert depth_lower_bound(9.0, 3) == 3
    assert [producibility_bound(k, 3) for k in (1, 2, 3)] == [3, 5, 9]
    assert [producibility_bound(k, 4) for k in (1, 2, 3, 4)] == [4, 8, 10, 16]
    assert depth_lower_bound(3.0, 3) == 1 and depth_lower_bound(5.5, 3) == 3 and depth_lower_bound(4.0, 3) == 2


def test_schmidt_and_rdm_consistency():
    rng = np.random.default_rng(2)
    N = 6
    v = rng.normal(size=2**N) + 1j * rng.normal(size=2**N)
    v /= np.linalg.norm(v)
    left, right = [0, 2, 4], [1, 3, 5]
    p = schmidt_spectrum(v, left, right)
    rl = rdm(v, left, N)
    assert np.allclose(np.sort(np.linalg.eigvalsh(rl))[::-1], p, atol=1e-12)
    assert abs(entropy(p) - entropy(np.linalg.eigvalsh(rl))) < 1e-10
    assert abs(one_tangle(rdm(v, [0], N)) - (1 - np.linalg.norm([np.trace(rdm(v, [0], N) @ s).real for s in (SX, SY, SZ)]) ** 2)) < 1e-10


def test_rdm_grouped_matches_bruteforce_any_order():
    rng = np.random.default_rng(5)
    N = 7
    v = rng.normal(size=2**N) + 1j * rng.normal(size=2**N)
    v /= np.linalg.norm(v)
    for keep in ([3], [1, 4], [5, 0, 2], [6, 2, 3, 0], [0, 1], [2, 1]):
        rest = [s for s in range(N) if s not in keep]
        T = v.reshape([2] * N).transpose(keep + rest).reshape(2 ** len(keep), -1)
        ref = T @ T.conj().T
        assert np.allclose(rdm(v, keep, N), ref, atol=1e-12), keep


def test_gmn_prescreen_consistent():
    from tnent.measures import min_bipartite_negativity
    ghz = np.zeros(8, dtype=complex)
    ghz[0] = ghz[7] = 1 / np.sqrt(2)
    rg = np.outer(ghz, ghz.conj())
    assert min_bipartite_negativity(rg, 3) > 0.49
    assert abs(gmn(rg, 3) - gmn(rg, 3, prescreen=None)) < 1e-6
    v = np.kron(BELL["Phi+"], [1, 0]).astype(complex)
    rb = np.outer(v, v.conj())
    assert min_bipartite_negativity(rb, 3) < 1e-12
    assert gmn(rb, 3) == 0.0

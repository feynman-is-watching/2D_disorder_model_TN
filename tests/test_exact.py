import numpy as np
import pytest
from scipy.linalg import expm

from tnent import Lattice, landscape, eta_field
from tnent.exact import initial_state, diagonal, apply_H, evolve, dense_hamiltonian, energy
from tnent.measures import rdm, concurrence, ckw_ledger


def _small():
    # 2x3 rectangle is not square; use the Lattice class with L=3 (9 sites) for dense checks
    return Lattice(3)


def test_apply_H_matches_dense():
    lat = _small()
    rng = np.random.default_rng(0)
    eta = rng.uniform(-2, 2, lat.N)
    H = dense_hamiltonian(lat, 1.0, 0.5, eta)
    psi = rng.normal(size=2**lat.N) + 1j * rng.normal(size=2**lat.N)
    d = diagonal(lat, 1.0, eta)
    assert np.allclose(apply_H(psi, d, 0.5, lat.N), H @ psi)


def test_krylov_matches_dense_expm():
    lat = _small()
    rng = np.random.default_rng(1)
    eta = rng.uniform(-6, 6, lat.N)
    H = dense_hamiltonian(lat, 1.0, 0.5, eta)
    psi0 = initial_state(lat, "Phi+")
    times = [0.0, 0.05, 0.3, 1.0, 2.5]
    got = {}
    stats = evolve(psi0, lat, 1.0, 0.5, eta, times, lambda k, t, p: got.__setitem__(k, p.copy()), tol=1e-12)
    for k, t in enumerate(times):
        ref = expm(-1j * H * t) @ psi0
        assert np.linalg.norm(got[k] - ref) < 1e-9, (t, np.linalg.norm(got[k] - ref))
        assert abs(np.linalg.norm(got[k]) - 1) < 1e-12
    assert stats.steps >= len(times) - 1


def test_energy_matching_phi_plus_control():
    lat = Lattice(4)
    eta = np.zeros(lat.N)
    d = diagonal(lat, 1.0, eta)
    e_bg = energy(initial_state(lat, None), d, 0.5, lat.N)
    e_phi = energy(initial_state(lat, "Phi+"), d, 0.5, lat.N)
    e_psi = energy(initial_state(lat, "Psi+"), d, 0.5, lat.N)
    assert abs(e_bg - lat.N * 0.5) < 1e-12
    assert abs(e_phi - e_bg) < 1e-12
    assert abs(e_psi - (e_bg - 2.0)) < 1e-12


@pytest.mark.parametrize("eta_s", [0.0, 4.0, 16.0])
def test_hx0_closed_forms_4x4(eta_s):
    lat = Lattice(4)
    a, b = lat.pair()
    eta = eta_field(landscape(lat, 5, 0), eta_s)
    psi0 = initial_state(lat, "Phi+")
    out = {}
    evolve(psi0, lat, 1.0, 0.0, eta, [0.3, np.pi / 4, 1.0, np.pi / 2], lambda k, t, p: out.__setitem__(t, p))
    for t, psi in out.items():
        led = ckw_ledger(psi, a, lat.N)
        assert abs(led["tau"] - 1.0) < 1e-9
        assert abs(led["C"][b] - abs(np.cos(2 * t)) ** 6) < 1e-7
        others = np.nansum(np.delete(led["C"], [a, b]) ** 2)
        assert others < 1e-9
        assert abs(led["residual"] - (1 - np.cos(2 * t) ** 12)) < 1e-7


def test_sublattice_symmetry_phi_psi():
    """(Phi+, J, eta) and (Psi+, -J, eta with sublattice A flipped) have identical RDM spectra."""
    lat = _small()
    rng = np.random.default_rng(2)
    eta = rng.uniform(-3, 3, lat.N)
    etaA = eta.copy()
    for s in range(lat.N):
        if lat.sublattice(s) == 0:
            etaA[s] *= -1
    t = 1.7
    p1 = {}
    p2 = {}
    evolve(initial_state(lat, "Phi+"), lat, 1.0, 0.5, eta, [t], lambda k, tt, p: p1.__setitem__(0, p))
    evolve(initial_state(lat, "Psi+"), lat, -1.0, 0.5, etaA, [t], lambda k, tt, p: p2.__setitem__(0, p))
    a, b = lat.pair()
    for region in ([a, b], [a], [a, b, lat.neighbors(a)[0]]):
        s1 = np.linalg.eigvalsh(rdm(p1[0], region, lat.N))
        s2 = np.linalg.eigvalsh(rdm(p2[0], region, lat.N))
        assert np.allclose(s1, s2, atol=1e-10)


def test_quimb_reference_hamiltonian():
    """Cross-check the matrix-free H against a quimb-built sparse Hamiltonian."""
    import quimb as qu

    lat = _small()
    rng = np.random.default_rng(3)
    eta = rng.uniform(-1, 1, lat.N)
    dims = [2] * lat.N
    H = sum(qu.ikron(qu.pauli("Z"), dims, [i, j], sparse=True) for i, j in lat.bonds())
    H = H + 0.5 * sum(qu.ikron(qu.pauli("X"), dims, [s], sparse=True) for s in range(lat.N))
    H = H + sum(eta[s] * qu.ikron(qu.pauli("Z"), dims, [s], sparse=True) for s in range(lat.N))
    psi = rng.normal(size=2**lat.N) + 1j * rng.normal(size=2**lat.N)
    d = diagonal(lat, 1.0, eta)
    assert np.allclose(apply_H(psi, d, 0.5, lat.N), np.asarray(H @ psi).ravel())

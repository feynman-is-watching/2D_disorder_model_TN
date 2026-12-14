"""Two probes outside the lattice (src/tnent/twoprobe.py, scripts/run_twoprobe.py; report/D_twoprobe_plan.md)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from tnent import Lattice, landscape, twoprobe
from tnent.exact import dense_hamiltonian, initial_state, z_values

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
MS = 20261106


def _psi(lat, bell=None):
    return np.asarray(initial_state(lat, bell)).astype(complex)


def _dense(lat, hx, h):
    H = dense_hamiltonian(lat, 1.0, hx, np.asarray(h, float)); Z = [np.diag(z_values(lat.N, s).astype(float)) for s in range(lat.N)]
    return H, Z


@pytest.mark.parametrize("hz,eta,T,npulse,w", [(0.0, 0.0, 4.0, 0, 0.0), (4.62, 0.0, 4.0, 1, 0.0), (0.0, 8.0, 1.6, 8, 0.0), (2.31, 0.0, 3.2, 8, 0.0), (0.0, 0.0, 4.0, 0, 4.0), (6.0, 0.0, 2.0, 0, 8.0)])
def test_filtered_vectors_against_exact_integrals(hz, eta, T, npulse, w):
    """Gram matrices of the fine-step integration equal the exact time integrals (3x3, dense eigenbasis) to better than 1e-3 of the local value."""
    lat = Lattice(3); h = eta * landscape(lat, MS, 0) + hz; psi0 = _psi(lat); ev = twoprobe.Evolver(lat, 1.0, 0.5, h)
    P, m = ev.trajectory(psi0, T, 0.025); sw = twoprobe.switch_times(T, npulse)
    G = twoprobe.gram(ev.filtered(P, m, range(lat.N), 0.025, T, sw, w)); G0 = twoprobe.gram(twoprobe.exact_filtered(lat, 1.0, 0.5, h, psi0, T, sw, w, range(lat.N)))
    assert np.abs(G - G0).max() < 1e-3 * np.abs(np.diag(G0)).mean()
    assert np.allclose(G, G.conj().T) and np.linalg.eigvalsh(G).min() > -1e-9


def test_collect_gives_the_gram_matrix_of_every_shorter_window():
    lat = Lattice(3); h = np.full(9, 1.0); psi0 = _psi(lat, "Phi+"); ev = twoprobe.Evolver(lat, 1.0, 0.5, h); P, m = ev.trajectory(psi0, 3.0, 0.025)
    xi, got = ev.filtered(P, m, range(9), 0.025, 3.0, w=2.0, collect=[1.0, 2.0, 3.0])
    assert sorted(got) == [1.0, 2.0, 3.0] and np.allclose(got[3.0], twoprobe.gram(xi))
    for T in (1.0, 2.0):
        assert np.allclose(got[T], twoprobe.gram(ev.filtered(P, m, range(9), 0.025, T, w=2.0)), atol=1e-12)


@pytest.mark.parametrize("hz,eta", [(0.0, 0.0), (2.31, 0.0), (0.0, 4.0)])
def test_hx0_closed_forms(hz, eta):
    """Without the transverse field Z is conserved: |+> gives chi_ab = (T^2/2) delta_ab; the two sites of the Bell pair give r = 1, whatever the fields."""
    lat = Lattice(3); h = eta * landscape(lat, MS, 0) + hz; a, b = lat.pair(); T = 3.0
    for bell in (None, "Phi+"):
        ev = twoprobe.Evolver(lat, 1.0, 0.0, h); P, m = ev.trajectory(_psi(lat, bell), T, 0.025); assert np.abs(m).max() < 1e-12
        chi = 0.5 * twoprobe.gram(ev.filtered(P, m, range(9), 0.025, T)).real; r = twoprobe.r_coefficient(chi); expect = np.eye(9)
        if bell:
            expect[a, b] = expect[b, a] = 1.0
        assert np.allclose(chi, expect * T ** 2 / 2, atol=1e-10) and np.allclose(r, expect, atol=1e-10)
        cov = ev.equal_time_cov(P, m, 20); assert np.allclose(cov, expect[None], atol=1e-12)
        cut = ev.response_cut(P, [a, b], 0.025, 20); assert np.allclose(cut, expect[None][:, :, [a, b]], atol=1e-12)


def test_equal_time_covariance_and_response_cut_against_dense():
    lat = Lattice(3); h = 0.7 * landscape(lat, MS, 1) + 0.4; psi0 = _psi(lat, "Phi+"); H, Z = _dense(lat, 0.5, h); ev = twoprobe.Evolver(lat, 1.0, 0.5, h)
    P, m = ev.trajectory(psi0, 2.0, 0.025); cov = ev.equal_time_cov(P, m, 40); cut = ev.response_cut(P, [4, 0], 0.025, 40)
    for q, t in enumerate((0.0, 1.0, 2.0)):
        U = expm(-1j * H * t); psi = U @ psi0; mz = np.array([np.vdot(psi, z @ psi).real for z in Z])
        ref = np.array([[np.vdot(psi, Z[a] @ Z[b] @ psi).real - mz[a] * mz[b] for b in range(9)] for a in range(9)])
        assert np.allclose(cov[q], ref, atol=1e-8) and np.allclose(m[q * 40], mz, atol=1e-8)
        for c, b in enumerate((4, 0)):
            ref2 = np.array([np.vdot(psi0, U.conj().T @ Z[a] @ U @ Z[b] @ psi0) for a in range(9)]); assert np.allclose(cut[q, :, c], ref2, atol=1e-8)


def test_second_order_formula_against_attached_probes():
    """Covariance of the two read-outs with the probes really attached (3x3, quench state) against 1/4 exp(-chi_AA - chi_BB) sinh(2 chi_AB)."""
    lat = Lattice(3); h = np.zeros(9); lam = 0.05
    for bell, i, j, T, npulse in ((None, 4, 5, 2.0, 0), ("Phi+", 4, 5, 4.0, 1), (None, 3, 5, 4.0, 0)):
        psi0 = _psi(lat, bell); ev = twoprobe.Evolver(lat, 1.0, 0.5, h); P, m = ev.trajectory(psi0, T, 0.025)
        chi = 0.5 * twoprobe.gram(ev.filtered(P, m, [i, j], 0.025, T, twoprobe.switch_times(T, npulse))).real * lam ** 2
        pred = 0.25 * np.exp(-chi[0, 0] - chi[1, 1]) * np.sinh(2 * chi[0, 1]); cov, yA, yB = twoprobe.direct_dephasing_cov(lat, 1.0, 0.5, h, psi0, i, j, lam, T, npulse)
        assert abs(chi[0, 1]) > 0.05 * chi[0, 0] and abs(cov / pred - 1) < 0.05 and abs(yA) < 1e-9 and abs(yB) < 1e-9


def test_stationary_average_over_a_full_basis_is_the_trace_and_vanishes_between_sublattices():
    """2x2 lattice: averaging <r|Z_a(t) Z_b|r> over a complete basis gives Tr[Z_a(t) Z_b]/D exactly; without a longitudinal field it is zero
    between the two sublattices (H -> -H under X on sublattice A and Z on every site)."""
    lat = Lattice(2); D = 16; sites = [0, 1, 2, 3]; tmax, dt = 2.0, 0.05
    for hz in (0.0, 0.8):
        h = np.full(4, hz); ev = twoprobe.Evolver(lat, 1.0, 0.5, h); H, Z = _dense(lat, 0.5, h)
        C = np.mean([ev.stationary(np.eye(D, dtype=complex)[k], sites, tmax, dt) for k in range(D)], axis=0)
        for k, t in ((0, 0.0), (20, 1.0), (40, 2.0)):
            U = expm(-1j * H * t); ref = np.array([[np.trace(U.conj().T @ Z[a] @ U @ Z[b]) / D for b in sites] for a in sites]); assert np.allclose(C[k], ref, atol=1e-8)
        cross = np.abs(C[:, 0, 1]).max()                                                                  # sites 0 and 1 are neighbours (different sublattices)
        assert (cross < 1e-9) if hz == 0.0 else (cross > 1e-3)
        chi = twoprobe.chi_stationary(C, dt, 2.0); T = 2.0; ref = np.zeros((4, 4)); n = 2000; ts = (np.arange(n) + 0.5) * T / n; ev_, U_ = np.linalg.eigh(H.real)
        Zt = [np.array([(U_ * np.exp(1j * ev_ * t)) @ U_.T @ Z[a] @ (U_ * np.exp(-1j * ev_ * t)) @ U_.T for t in ts]) for a in sites]
        A = [z.sum(axis=0) * T / n for z in Zt]
        for a in sites:
            for b in sites:
                ref[a, b] = 0.5 * np.trace(A[a] @ A[b]).real / D
        assert np.allclose(chi, ref, atol=2e-4 * np.abs(np.diag(ref)).max())


def test_run_script_shapes_and_seeds(tmp_path):
    import run_twoprobe as R
    R.main(["--state", "Phi+", "--eta", "1", "--r", "1", "--tmax", "1.6", "--rich", "--out", str(tmp_path)])
    z = np.load(tmp_path / "L4_hx0.5_J1_Phi+" / "eta1_r0001.npz", allow_pickle=True)
    assert list(z["sites6"]) == [1, 2, 4, 5, 6, 7] and z["times"].shape == (33,) and z["mZ"].shape == (33, 16) and z["cov_eq"].shape == (33, 16, 16) and z["cut0"].shape == (33, 16, 16)
    assert np.allclose(z["T_ramsey"], [0.5, 1.0, 1.5]) and z["G_ramsey"].shape == (3, 16, 16) and np.allclose(z["T_xy8"], [1.6]) and z["G_xy8"].shape == (1, 6, 6) and len(z["T_echo"]) == 0
    assert z["G_relax"].shape == (6, 1, 6, 6) and np.allclose(z["h_field"], landscape(Lattice(4), MS, 1))
    assert abs(z["cov_eq"][0, 5, 6] - 1) < 1e-12 and abs(z["cov_eq"][0, 5, 4]) < 1e-12                    # Bell pair on sites 5, 6 at t = 0
    assert np.allclose(z["G_relax"][0, 0], z["G_ramsey"][1][np.ix_([1, 2, 4, 5, 6, 7], [1, 2, 4, 5, 6, 7])], atol=1e-10)   # probe frequency 0, T = 1: the pulse-free Gram matrix
    R.main(["--state", "inf", "--hz", "2.31", "--tmax", "0.5", "--nvec", "2", "--out", str(tmp_path)])
    y = np.load(tmp_path / "L4_hx0.5_J1_inf_hz2.31" / "eta0_r0000.npz", allow_pickle=True)
    assert y["C_stat"].shape == (2, 11, 6, 6) and y["seeds"].tolist() == [[MS, 9001, 0, 0], [MS, 9001, 0, 1]]
    c0 = y["C_stat"][:, 0]; assert np.allclose(np.einsum("vaa->va", c0), 1.0, atol=1e-12) and np.abs(c0 - np.eye(6)[None]).max() < 0.03    # random states: off-diagonal ~ 1/sqrt(D)

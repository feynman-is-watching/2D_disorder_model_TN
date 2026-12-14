"""Bond (coupling) disorder J_ij = J (1 + W u_ij): landscape, exact dynamics, PEPS (report/D_bond_plan.md)."""
import numpy as np
import pytest
from scipy.linalg import expm

from tnent import Lattice, landscape, bond_landscape, bond_couplings
from tnent.exact import initial_state, diagonal, apply_H, evolve, dense_hamiltonian, bond_J
from tnent.measures import rdm, concurrence, ckw_ledger, fully_entangled_fraction
from tnent.peps import evolve_peps


def _external_bonds(lat):
    """Indices (into lat.bonds()) of the bonds that touch exactly one of the two pair sites."""
    a, b = lat.pair()
    return [k for k, (i, j) in enumerate(lat.bonds()) if (i in (a, b)) != (j in (a, b))]


def _by_offset(L, seed, r):
    lat = Lattice(L)
    a, _ = lat.pair()
    ra, ca = lat.coords(a)
    u = bond_landscape(lat, seed, r)
    out = {}
    for k, (i, j) in enumerate(lat.bonds()):
        (ri, ci), (rj, _cj) = lat.coords(i), lat.coords(j)
        out[(ri - ra, ci - ca, 0 if rj == ri else 1)] = u[k]
    return out


def test_bond_landscape_shared_between_lattices():
    d4, d5, d6, d8, d10 = (_by_offset(L, 123, 7) for L in (4, 5, 6, 8, 10))
    assert len(d4) == 24 and len(d5) == 40 and len(d10) == 180
    for small, big in ((d4, d5), (d5, d6), (d6, d8), (d8, d10)):
        assert all(big[key] == val for key, val in small.items())
    u4 = bond_landscape(Lattice(4), 123, 7)
    assert np.all(np.abs(u4) <= 1.0) and len(set(np.round(u4, 12))) == 24
    assert not np.allclose(u4, bond_landscape(Lattice(4), 123, 8))
    # a different stream from the site landscape of the same realisation
    assert not np.isin(np.round(u4, 12), np.round(landscape(Lattice(4), 123, 7), 12)).any()
    assert np.array_equal(bond_couplings(u4, 1.0, 0.0), np.ones(24))
    assert np.allclose(bond_couplings(u4, 1.0, 0.5), 1 + 0.5 * u4)
    assert bond_couplings(u4, 1.0, 1.0).min() >= 0.0  # W <= 1 never flips a sign


def test_uniform_bond_array_equals_scalar():
    lat = Lattice(3)
    nb = len(lat.bonds())
    eta = np.linspace(-1, 1, lat.N)
    assert np.array_equal(diagonal(lat, 1.0, eta), diagonal(lat, np.ones(nb), eta))
    assert np.array_equal(dense_hamiltonian(lat, 1.0, 0.5, eta), dense_hamiltonian(lat, np.ones(nb), 0.5, eta))
    got = {}
    for tag, J in (("scalar", 1.0), ("array", np.ones(nb))):
        evolve_peps(lat, J, 0.5, eta, "Phi+", [0.0, 0.2], D=4, dt=0.05,
                    callback=lambda k, t, e, tag=tag: got.__setitem__((tag, k), e.to_dense()))
    assert np.allclose(got[("scalar", 1)], got[("array", 1)], rtol=0, atol=1e-13)
    with pytest.raises(ValueError):
        bond_J(lat, np.ones(nb + 1))


def test_bond_disorder_matches_dense_and_quimb():
    import quimb as qu

    lat = Lattice(3)
    rng = np.random.default_rng(11)
    Jb = bond_couplings(bond_landscape(lat, 5, 2), 1.0, 0.8)
    eta = rng.uniform(-1, 1, lat.N)
    H = dense_hamiltonian(lat, Jb, 0.5, eta)
    dims = [2] * lat.N
    Hq = sum(Jb[k] * qu.ikron(qu.pauli("Z"), dims, [i, j], sparse=True) for k, (i, j) in enumerate(lat.bonds()))
    Hq = Hq + 0.5 * sum(qu.ikron(qu.pauli("X"), dims, [s], sparse=True) for s in range(lat.N))
    Hq = Hq + sum(eta[s] * qu.ikron(qu.pauli("Z"), dims, [s], sparse=True) for s in range(lat.N))
    psi = rng.normal(size=2**lat.N) + 1j * rng.normal(size=2**lat.N)
    got = apply_H(psi, diagonal(lat, Jb, eta), 0.5, lat.N)
    assert np.allclose(got, H @ psi)
    assert np.allclose(got, np.asarray(Hq @ psi).ravel())
    psi0 = initial_state(lat, "Phi+")
    out = {}
    evolve(psi0, lat, Jb, 0.5, eta, [0.7], lambda k, t, p: out.__setitem__(0, p))
    assert np.linalg.norm(out[0] - expm(-1j * H * 0.7) @ psi0) < 1e-8


@pytest.mark.parametrize("W", [0.25, 1.0])
def test_hx0_closed_form_random_bonds_4x4(W):
    """h_x = 0: the pair coherence is the product of cos(2 J_k t) over the six bonds that leave the pair, so
    C_ab = |prod|, F = (1 + C_ab) / 2, tau_a = 1 and no other pair concurrence appears."""
    lat = Lattice(4)
    a, b = lat.pair()
    Jb = bond_couplings(bond_landscape(lat, 20261106, 3), 1.0, W)
    ext = _external_bonds(lat)
    assert len(ext) == 6
    out = {}
    evolve(initial_state(lat, "Phi+"), lat, Jb, 0.0, np.zeros(lat.N), [0.3, np.pi / 4, 1.0, np.pi / 2, 4.0],
           lambda k, t, p: out.__setitem__(t, p))
    for t, psi in out.items():
        c = abs(np.prod(np.cos(2 * Jb[ext] * t)))
        led = ckw_ledger(psi, a, lat.N)
        assert abs(led["tau"] - 1.0) < 1e-9
        assert abs(led["C"][b] - c) < 1e-7
        assert np.nansum(np.delete(led["C"], [a, b]) ** 2) < 1e-9
        assert abs(fully_entangled_fraction(rdm(psi, [a, b], lat.N)) - (1 + c) / 2) < 1e-7


def test_hx0_peps_D2_exact_random_bonds_4x4():
    """h_x = 0 with random couplings is still a weighted graph state: the D = 2 simple update is exact and the
    simple-update spectrum of every bond outside the pair is (cos^2, sin^2)(J_k t); the pair bond stays (1/2, 1/2)."""
    lat = Lattice(4)
    a, b = lat.pair()
    Jb = bond_couplings(bond_landscape(lat, 20261106, 1), 1.0, 1.0)
    times = [0.0, 0.3, 1.0, np.pi / 2]
    ref, got, spec = {}, {}, {}
    evolve(initial_state(lat, "Phi+"), lat, Jb, 0.0, np.zeros(lat.N), times, lambda k, t, p: ref.__setitem__(k, p.copy()))

    def cb(k, t, e):
        got[k] = e.to_dense()
        spec[k] = e.bond_spectra()

    ev = evolve_peps(lat, Jb, 0.0, np.zeros(lat.N), "Phi+", times, D=2, dt=0.05, callback=cb)
    assert ev.stats.max_bond == 2
    kpair = lat.bonds().index((a, b))
    ext = _external_bonds(lat)
    for k, t in enumerate(times):
        assert abs(abs(np.vdot(got[k], ref[k])) - 1) < 1e-9
        assert abs(concurrence(rdm(got[k], [a, b], lat.N)) - abs(np.prod(np.cos(2 * Jb[ext] * t)))) < 1e-7
        pred = np.sort(np.stack([np.cos(Jb * t) ** 2, np.sin(Jb * t) ** 2], axis=1), axis=1)[:, ::-1]
        pred[kpair] = 0.5
        assert spec[k].shape == (len(Jb), 2)
        assert np.abs(spec[k] - pred).max() < 1e-9
        assert np.allclose(spec[k].sum(axis=1), 1.0)


def test_sublattice_symmetry_random_bonds():
    """(Phi+, {J_ij}, eta) and (Psi+, {-J_ij}, eta with sublattice A flipped) have identical RDM spectra."""
    lat = Lattice(3)
    rng = np.random.default_rng(4)
    Jb = bond_couplings(bond_landscape(lat, 9, 0), 1.0, 0.7)
    eta = rng.uniform(-2, 2, lat.N)
    etaA = eta.copy()
    for s in range(lat.N):
        if lat.sublattice(s) == 0:
            etaA[s] *= -1
    p1, p2 = {}, {}
    evolve(initial_state(lat, "Phi+"), lat, Jb, 0.5, eta, [1.7], lambda k, tt, p: p1.__setitem__(0, p))
    evolve(initial_state(lat, "Psi+"), lat, -Jb, 0.5, etaA, [1.7], lambda k, tt, p: p2.__setitem__(0, p))
    a, b = lat.pair()
    for region in ([a, b], [a], [a, b, lat.neighbors(a)[0]]):
        s1 = np.linalg.eigvalsh(rdm(p1[0], region, lat.N))
        s2 = np.linalg.eigvalsh(rdm(p2[0], region, lat.N))
        assert np.allclose(s1, s2, atol=1e-10)


def test_trotter_second_order_random_bonds_3x3():
    lat = Lattice(3)
    Jb = bond_couplings(bond_landscape(lat, 3, 1), 1.0, 1.0)
    eta = np.zeros(lat.N)
    H = dense_hamiltonian(lat, Jb, 0.5, eta)
    psi0 = initial_state(lat, "Phi+")
    errs = {}
    for dt in (0.05, 0.025):
        got = {}
        evolve_peps(lat, Jb, 0.5, eta, "Phi+", [0.0, 0.3], D=64, dt=dt, cutoff=1e-14, callback=lambda k, t, e: got.__setitem__(k, e.to_dense()))
        errs[dt] = np.linalg.norm(got[1] - expm(-1j * H * 0.3) @ psi0)
    assert errs[0.05] < 5e-3
    assert 3.5 < errs[0.05] / errs[0.025] < 4.5, errs


def test_trotter_second_order_random_bonds_and_fields_3x3():
    """Coupling disorder together with on-site disorder (report/D_mix_plan.md): the PEPS evolution of the combined
    Hamiltonian converges to the dense reference with the second-order Trotter scaling, and at h_x = 0 the on-site
    field changes neither the pair fidelity nor the bond spectra (it is a product of local Z rotations)."""
    lat = Lattice(3)
    rng = np.random.default_rng(21)
    Jb = bond_couplings(bond_landscape(lat, 3, 1), 1.0, 1.0)
    eta = 4.0 * rng.uniform(-1, 1, lat.N)
    H = dense_hamiltonian(lat, Jb, 0.5, eta)
    psi0 = initial_state(lat, "Phi+")
    errs = {}
    for dt in (0.05, 0.025):
        got = {}
        evolve_peps(lat, Jb, 0.5, eta, "Phi+", [0.0, 0.3], D=64, dt=dt, cutoff=1e-14, callback=lambda k, t, e: got.__setitem__(k, e.to_dense()))
        errs[dt] = np.linalg.norm(got[1] - expm(-1j * H * 0.3) @ psi0)
    assert errs[0.05] < 2e-2
    assert 3.5 < errs[0.05] / errs[0.025] < 4.5, errs
    # h_x = 0: exact evolution with and without the field gives the same pair fidelity
    a, b = lat.pair()
    out = {}
    for tag, e in (("field", eta), ("none", np.zeros(lat.N))):
        evolve(psi0, lat, Jb, 0.0, e, [0.9], lambda k, t, p, tag=tag: out.__setitem__(tag, fully_entangled_fraction(rdm(p, [a, b], lat.N))))
    assert abs(out["field"] - out["none"]) < 1e-12


# ---------------------------------------------------------------- transformed couplings (report/D_sign_plan.md, 2026-11-14)
def test_bond_modes():
    """bond_couplings: the default is unchanged; 'abs' keeps the sizes and removes the signs; 'sign' keeps the signs at one size."""
    lat = Lattice(4)
    u = bond_landscape(lat, 20261106, 0)
    Js = bond_couplings(u, 1.0, 2.0)
    assert np.array_equal(Js, 1.0 * (1.0 + 2.0 * u)) and np.array_equal(Js, bond_couplings(u, 1.0, 2.0, "signed"))
    assert (Js < 0).any() and (Js > 0).any()
    Ja = bond_couplings(u, 1.0, 2.0, "abs")
    assert np.array_equal(Ja, np.abs(Js)) and (Ja >= 0).all()
    Jg = bond_couplings(u, 1.0, 2.0, "sign", 1.48)
    assert np.allclose(np.abs(Jg), 1.48) and np.array_equal(np.sign(Jg), np.sign(Js))
    with pytest.raises(ValueError):
        bond_couplings(u, 1.0, 2.0, "sign")
    with pytest.raises(ValueError):
        bond_couplings(u, 1.0, 2.0, "nonsense")


def _gauge_pattern(lat, mags, g):
    """J_ij = g_i g_j |J_ij| and the Bell state that goes with it (Phi+ if g_a g_b = +1, Psi+ otherwise)."""
    a, b = lat.pair()
    J = np.array([g[i] * g[j] * mags[k] for k, (i, j) in enumerate(lat.bonds())])
    return J, ("Phi+" if g[a] * g[b] > 0 else "Psi+")


def test_gauge_transformation_exact_3x3():
    """Without on-site fields, flipping a set of sites with X changes the signs of the couplings across its boundary and maps
    Phi+ to Psi+ when exactly one pair site is in the set; pair fidelity and concurrence are unchanged. A frustrated sign
    pattern is not of this form and does change them."""
    lat = Lattice(3)
    N = lat.N
    a, b = lat.pair()
    rng = np.random.default_rng(7)
    mags = np.abs(1 + 2 * rng.uniform(-1, 1, len(lat.bonds())))

    def curves(J, bell):
        U = expm(-1j * dense_hamiltonian(lat, J, 0.5, np.zeros(N)) * 0.25)
        psi = np.asarray(initial_state(lat, bell)).reshape(-1)
        F, C = [], []
        for _ in range(17):
            r2 = rdm(psi, [a, b], N)
            F.append(fully_entangled_fraction(r2)); C.append(concurrence(r2))
            psi = U @ psi
        return np.array(F), np.array(C)

    F0, C0 = curves(mags, "Phi+")
    for _ in range(4):
        J, bell = _gauge_pattern(lat, mags, rng.choice([-1, 1], N))
        F, C = curves(J, bell)
        assert np.abs(F - F0).max() < 1e-12 and np.abs(C - C0).max() < 1e-12
    g = np.ones(N, int); g[a] = -1                       # the pair bond negative: Phi+ is then not the matching state
    assert np.abs(curves(_gauge_pattern(lat, mags, g)[0], "Phi+")[0] - F0).max() > 0.01
    k = next(k for k, (i, j) in enumerate(lat.bonds()) if a not in (i, j) and b not in (i, j))
    Jf = mags.copy(); Jf[k] = -Jf[k]                     # one flipped bond away from the pair: frustrated plaquettes
    assert np.abs(curves(Jf, "Phi+")[0] - F0).max() > 0.01


def test_gauge_transformation_peps_3x3():
    """The PEPS evolution (simple update with truncation) and its reduced states are covariant under the same transformation:
    the truncated pair state has the same fidelity and concurrence, and every bond the same simple-update spectrum."""
    from tnent.measures import pair_metrics
    from tnent.peps import PEPSEvolver, initial_peps
    lat = Lattice(3)
    a, b = lat.pair()
    rng = np.random.default_rng(11)
    mags = np.abs(1 + 2 * rng.uniform(-1, 1, len(lat.bonds())))
    g = rng.choice([-1, 1], lat.N); g[a], g[b] = 1, -1    # the pair bond changes sign, so the Bell state must change too
    J, bell = _gauge_pattern(lat, mags, g)
    assert bell == "Psi+" and (J < 0).any()
    out = []
    for Jb, bl in ((mags, "Phi+"), (J, bell)):
        ev = PEPSEvolver(initial_peps(lat, bl), lat, Jb, 0.5, np.zeros(lat.N), 4)      # D = 4 truncates on 3x3 within this time
        rows = []
        for t in (0.5, 1.0, 1.5, 2.0):
            ev.advance(t, 0.025)
            v = ev.to_dense(); v = v / np.linalg.norm(v)
            m = pair_metrics(rdm(v, [a, b], lat.N))
            rows.append((m["fef"], m["C"], np.sort(ev.bond_spectra().ravel())))
        out.append((rows, ev.stats.max_discarded))
    assert out[0][1] > 1e-6                               # the bond dimension did truncate
    for (f0, c0, s0), (f1, c1, s1) in zip(out[0][0], out[1][0]):
        assert abs(f0 - f1) < 1e-9 and abs(c0 - c1) < 1e-9 and np.abs(s0 - s1).max() < 1e-9

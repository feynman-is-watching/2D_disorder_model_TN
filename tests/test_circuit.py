"""Gate circuit with Pauli errors (tnent.circuit): formulas, the three parts of the noise average, the read-out."""
import itertools
import math

import numpy as np
import pytest
from scipy.linalg import expm

from tnent import circuit as C
from tnent import exact
from tnent.disorder import bond_couplings, bond_landscape, landscape
from tnent.lattice import Lattice

SEED = 20261106


def make(L, W=0.0, hz=0.0, eta=0.0, r=0, J=1.0, hx=0.5):
    lat = Lattice(L)
    h = eta * landscape(lat, SEED, r) + hz
    Jb = np.asarray(bond_couplings(bond_landscape(lat, SEED, r), J, W), dtype=float)
    return C.Circuit(lat, Jb, hx, h)


def exact_pair(c, protocol, t, bell):
    """Continuous-time pair state from dense matrices (3x3)."""
    H = exact.dense_hamiltonian(c.lat, c.Jb, c.hx, c.h)
    H0 = exact.dense_hamiltonian(c.lat, c.Jb, 0.0, c.h)
    psi = c.prepare(bell)
    if protocol == "N":
        psi = expm(-1j * t * H) @ psi
    elif protocol == "R":
        psi = (expm(-1j * t * H0) @ (expm(-1j * t * H) @ psi)[c.flip])[c.flip]
    else:
        U = expm(-1j * t / 2 * H)
        psi = (U @ (U @ psi)[c.flip])[c.flip]
    return c.pair_state(psi)


def test_layers_and_bond_classes():
    for L, counts in ((3, (6, 6, 0)), (4, (7, 12, 5)), (5, (7, 15, 18)), (6, (7, 16, 37))):
        lat = Lattice(L)
        c = C.Circuit(lat, 1.0, 0.5, np.zeros(lat.N)) if L <= 4 else None
        if c is None:                                   # classes only (no state vector for the larger lattices)
            from tnent import localize
            a, b = lat.pair(); nb = set(localize.outer_neighbours(lat)[0])
            cls = [0 if (set(bd) & {a, b}) else (1 if (set(bd) & nb) else 2) for bd in lat.bonds()]
            assert tuple(cls.count(k) for k in range(3)) == counts
            continue
        assert sorted(m for s in c.sub for m in s) == list(range(len(c.bonds)))
        assert tuple(int((c.bond_class() == k).sum()) for k in range(3)) == counts
        assert len(c.rev) == (5 if L == 3 else 6) and all(c.bond_class()[m] == 0 for m in c.rev)      # on 3x3 the second pair spin is on the edge
    c = make(4)
    assert [len(s) for s in c.sub] == [8, 4, 8, 4]


def test_program_counts():
    c = make(4, W=2.0, hz=4.62)
    for n in (2, 8, 12):
        for P, extra in (("N", 0), ("E", 0), ("R", 6)):
            ops, loc = c.program(P, 1.3, n, True)
            assert sum(1 for x in loc if x[0] == 2) == 24 * n + 1 + extra
            assert sum(1 for x in loc if x[0] == 1) == 16 * (n + 2) + 2
            assert all(0 <= x[3] < len(ops) for x in loc)
            _, loc0 = c.program(P, 1.3, n, False)
            assert sum(1 for x in loc0 if x[0] == 2) == 24 * n + extra
    with pytest.raises(ValueError):
        c.program("E", 1.0, 3)


def test_fast_layer_equals_plain():
    rng = np.random.default_rng(1)
    for L in (3, 4):
        c = make(L, hz=1.7, eta=3.0, r=2)
        psi = rng.normal(size=2 ** c.N) + 1j * rng.normal(size=2 ** c.N)
        for tau in (0.05, 0.31):
            assert np.abs(c.S(psi, tau) - c.S_plain(psi, tau)).max() < 1e-13


def test_single_qubit_gate_is_the_exponential():
    c = make(3, hz=2.31, eta=4.0, r=1)
    X = np.array([[0, 1], [1, 0]]); Z = np.diag([1.0, -1.0])
    for s in (0, 4):
        assert np.abs(c.gate(s, 0.37) - expm(-1j * 0.37 * (c.h[s] * Z + c.hx * X))).max() < 1e-14


def test_trotter_second_order_and_exact_limit():
    c = make(3, W=2.0, hz=4.62, r=0)
    t = 1.1
    for P in "NRE":
        for bell in (True, False):
            ex = C.f_phi(exact_pair(c, P, t, bell))
            e = [abs(C.f_phi(c.error_free(P, t, n, bell)) - ex) for n in (16, 32, 64)]
            assert e[2] < 2e-4
            assert 3.5 < e[0] / e[1] < 4.5 and 3.5 < e[1] / e[2] < 4.5


def test_reversal_gates_equal_pulse_form():
    c = make(3, W=2.0, hz=4.62, r=1)
    t, n = 0.9, 6
    ops, loc = c.program("N", t, n, True)
    psi = c.checkpoints(ops)[-1]
    H0 = exact.dense_hamiltonian(c.lat, c.Jb, 0.0, c.h)
    ref = c.pair_state((expm(-1j * t * H0) @ psi[c.flip])[c.flip])
    got = c.error_free("R", t, n, True)
    assert abs(ref[0, 0] - got[0, 0]) < 1e-13 and abs(ref[3, 3] - got[3, 3]) < 1e-13 and abs(abs(ref[0, 3]) - abs(got[0, 3])) < 1e-13
    assert abs(C.f_phi(ref) - C.f_phi(got)) < 1e-13


def test_no_drive_is_exact_for_every_depth():
    c = make(3, W=2.0, hz=4.62, r=0, hx=0.0)
    t = 1.3
    prod = np.prod(np.abs(np.cos(2 * c.Jb[c.rev] * t)))
    phi = np.zeros(4); phi[0] = phi[3] = 1 / np.sqrt(2)
    for n in (2, 4, 6):
        assert abs(C.f_phi(c.error_free("N", t, n, True)) - (0.5 + 0.5 * prod)) < 1e-13
        assert abs(C.f_phi(c.error_free("N", t, n, False)) - (0.25 + 0.25 * prod)) < 1e-13
        for P in "RE":
            rho = c.error_free(P, t, n, True)
            assert abs(np.real(phi @ rho @ phi) - 1) < 1e-13
            assert abs(C.f_phi(c.error_free(P, t, n, False)) - 0.5) < 1e-13


def test_state_vector_and_density_matrix_agree_without_errors():
    c = make(3, hz=2.31, eta=2.0, r=3)
    dm = C.DensityMatrix(c)
    for P in "NRE":
        for bell in (True, False):
            assert np.abs(c.error_free(P, 1.0, 4, bell) - dm.pair_state(P, 1.0, 4, bell, 0.0)).max() < 1e-13


def test_depolarising_forms():
    c = make(3)
    dm = C.DensityMatrix(c)
    rng = np.random.default_rng(3)
    A = rng.normal(size=(512, 512)) + 1j * rng.normal(size=(512, 512))
    rho = A @ A.conj().T; rho /= np.trace(rho)

    def conj_pauli(rho, s, P):
        cols = np.array([c.pauli(rho[:, k], s, P) for k in range(512)]).T
        return np.array([np.conj(c.pauli(np.conj(cols[k]), s, P)) for k in range(512)])

    p = 0.07
    ref1 = (1 - p) * rho + p / 3 * sum(conj_pauli(rho, 4, P) for P in "XYZ")
    assert np.abs(dm.depol1(rho, 4, p) - ref1).max() < 1e-15
    ref2 = (1 - p) * rho
    for Pa, Pb in itertools.product("IXYZ", repeat=2):
        if (Pa, Pb) != ("I", "I"):
            ref2 = ref2 + p / 15 * conj_pauli(conj_pauli(rho, 2, Pa), 7, Pb)
    assert np.abs(dm.depol2(rho, 2, 7, p) - ref2).max() < 1e-15
    assert np.abs(dm.depol2(rho, 7, 2, p) - ref2).max() < 1e-15


def test_checkpoints_do_not_change_a_run():
    c = make(3, W=2.0, hz=4.62, r=2)
    rng = np.random.default_rng(5)
    for P in "NRE":
        ops, loc = c.program(P, 1.2, 4, True)
        ck = c.checkpoints(ops)
        assert np.abs(c.run(ops, loc) - ck[-1]).max() == 0
        for errs, _, _ in c.sample_configs(loc, 0.02, 0.01, 6, rng):
            assert np.abs(c.run(ops, loc, errs) - c.run(ops, loc, errs, ck)).max() < 1e-13


def test_first_order_term_is_exact():
    """No error + every single error reproduces the density matrix up to the probability of two or more errors."""
    c = make(3, W=2.0, hz=4.62, r=0)
    dm = C.DensityMatrix(c)
    for P in "NRE":
        ops, loc = c.program(P, 1.0, 4, True)
        ck = c.checkpoints(ops)
        r2, r1, c2, c1 = c.single_errors(ops, loc, ck)
        rho0 = c.pair_state(ck[-1])
        d = {"rho0": rho0, "r2": r2, "r1": r1, "rs": np.zeros((0, 4, 4)), "k2": np.zeros(0, int), "k1": np.zeros(0, int), "ref": np.zeros(0, int)}
        for p in (1e-5, 1e-4):
            rho, info = C.noisy_pair_state(d, p)
            ex = dm.pair_state(P, 1.0, 4, True, p)
            assert np.abs(rho - ex).max() <= info["P2plus"]
            assert np.abs(ex - rho0).max() > 30 * info["P2plus"]            # the first-order change is far larger than the remainder
        # second-order remainder: the error of the first-order sum falls by 100 when p falls by 10
        e = [np.abs(C.noisy_pair_state(d, p)[0] - dm.pair_state(P, 1.0, 4, True, p)).max() for p in (1e-4, 1e-5)]
        assert 80 < e[0] / e[1] < 125
        assert len(c2) == len(r2) and len(c1) == len(r1) and set(c2[:, 0]) <= {0, 1, 2}


def test_noise_average_against_density_matrix():
    c = make(3, W=2.0, hz=4.62, r=0)
    dm = C.DensityMatrix(c)
    rng = np.random.default_rng(11)
    for P, bell in (("N", True), ("E", True), ("R", True), ("E", False)):
        d = c.noise_data(P, np.pi / 2, 4, bell, 1000, rng)
        assert len(d["rs"]) == 3000 and (d["k2"] + d["k1"]).min() >= 2
        for p in (0.0, 5e-4, 1e-3, 3e-3, 1e-2):
            rho, info = C.noisy_pair_state(d, p)
            ex = dm.pair_state(P, np.pi / 2, 4, bell, p)
            assert abs(np.trace(rho) - 1) < 1e-9
            assert abs(C.f_phi(rho) - C.f_phi(ex)) < 4e-3
            if p > 0:
                assert abs(info["weight_sum"] / info["P2plus"] - 1) < 0.05
                assert info["ess"] > 300


def test_weights_are_unbiased():
    """E[sum of weights] = P(two or more errors) for any target rate: exact sum over the classes (k2, k1)."""
    N2, N1 = 7, 5
    cls = [(a, b) for a in range(N2 + 1) for b in range(N1 + 1) if a + b >= 2]
    k2 = np.array([a for a, _ in cls]); k1 = np.array([b for _, b in cls])
    counts = (11, 23, len(cls) - 34)
    ref = np.repeat(np.arange(3), counts)
    for p in (5e-4, 2e-3, 1e-2, 3e-2):
        w = C.mis_weights(k2, k1, ref, N2, N1, p)
        tot = 0.0
        for (a, b), wk in zip(cls, w):
            mult = math.comb(N2, a) * math.comb(N1, b)
            drawn = 0.0
            for j, pr in enumerate(C.P2_REF):
                Q0, _, Z, q2, q1 = C.probabilities(N2, N1, pr)
                drawn += counts[j] * Q0 * q2 ** a * q1 ** b / Z
            tot += mult * drawn * wk
        assert abs(tot / C.probabilities(N2, N1, p)[2] - 1) < 1e-8          # P(k >= 2) = 1 - P0 - P1 loses digits when it is tiny
    P0, P1, P2p, _, _ = C.probabilities(N2, N1, 0.01)
    assert abs(P0 - 0.99 ** N2 * 0.999 ** N1) < 1e-15 and abs(P0 + P1 + P2p - 1) < 1e-15


def test_sampled_configurations():
    c = make(3)
    _, loc = c.program("R", 1.0, 4, True)
    rng = np.random.default_rng(2)
    cfg = c.sample_configs(loc, 0.01, 0.001, 4000, rng)
    assert len(cfg) == 4000
    kinds = np.array([x[0] for x in loc])
    for errs, k2, k1 in cfg[:300]:
        assert k2 + k1 == len(errs) >= 2 and len({g for g, _ in errs}) == len(errs)
        for g, P in errs:
            assert (len(P) == 2 and P in C.PAULI2) if kinds[g] == 2 else (P in C.PAULI1)
    N2, N1 = int((kinds == 2).sum()), int((kinds == 1).sum())
    # mean number of errors given two or more, against the exact value
    lam = np.array([sum(k2 for _, k2, _ in cfg), sum(k1 for _, _, k1 in cfg)]) / 4000
    P0, P1, P2p, o2, o1 = C.probabilities(N2, N1, 0.01)
    e2 = (N2 * 0.01 - P0 * N2 * o2) / P2p
    e1 = (N1 * 0.001 - P0 * N1 * o1) / P2p
    assert abs(lam[0] - e2) < 0.05 and abs(lam[1] - e1) < 0.03


def test_settings_formula_and_shots():
    rng = np.random.default_rng(7)
    for _ in range(20):
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = A @ A.conj().T; rho /= np.trace(rho)
        assert abs(C.f_settings(C.settings(rho)) - C.f_phi(rho)) < 1e-13
    phi = np.zeros((4, 4)); phi[0, 0] = phi[3, 3] = phi[0, 3] = phi[3, 0] = 0.5
    e = C.settings(phi, eps=0.01)
    assert abs(e["ZZ"] - 0.98 ** 2) < 1e-14 and abs(e["XX"] - 0.98 ** 2) < 1e-14 and abs(e["YY"] + 0.98 ** 2) < 1e-14 and abs(e["QQ"]) < 1e-14
    assert abs(C.f_settings(e) - (1 + 0.98 ** 2) / 4 - 0.5 * 0.98 ** 2) < 1e-14
    # simulated shots against the first-order formula
    rho = (0.8 * phi + 0.2 * np.eye(4) / 4).astype(complex)
    rho[0, 3] *= np.exp(0.7j); rho[3, 0] *= np.exp(-0.7j)
    e = C.settings(rho, eps=0.01)
    M, reps = 500, 4000
    est = []
    for _ in range(reps):
        m = {k: (2 * rng.binomial(M, (1 + v) / 2) - M) / M for k, v in e.items()}
        est.append(C.f_settings(m))
    assert abs(np.std(est) / (C.sigma1(e) / np.sqrt(M)) - 1) < 0.05
    assert abs(C.shots(0.6, 0.5) - (3 * 0.5 / 0.1) ** 2) < 1e-9 and C.shots(0.45, 0.5) == float("inf") and abs(C.shots(0.45, 0.5, above=False) - 900) < 1e-9

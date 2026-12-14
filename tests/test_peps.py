import numpy as np
import pytest
from scipy.linalg import expm

from tnent import Lattice, landscape, eta_field
from tnent.exact import initial_state, evolve, dense_hamiltonian
from tnent.measures import rdm, concurrence
from tnent.peps import initial_peps, evolve_peps, run_bp, rdm_bp, rdm_exact_contract, loop_weights


@pytest.mark.parametrize("bell", ["Phi+", "Phi-", "Psi+", "Psi-", None])
def test_initial_peps_matches_statevector(bell):
    lat = Lattice(4)
    v = np.asarray(initial_peps(lat, bell).to_dense()).reshape(-1)
    assert np.linalg.norm(v - initial_state(lat, bell)) < 1e-12


def test_hx0_peps_D2_is_exact_4x4():
    """At h_x = 0 there is no Trotter error and the state is a weighted graph state with an
    exact D = 2 PEPS, so the simple update must reproduce the exact statevector."""
    lat = Lattice(4)
    eta = eta_field(landscape(lat, 20261106, 0), 4.0)
    times = [0.0, 0.3, np.pi / 4, 1.0, np.pi / 2]
    ref, got = {}, {}
    evolve(initial_state(lat, "Phi+"), lat, 1.0, 0.0, eta, times, lambda k, t, p: ref.__setitem__(k, p.copy()))
    ev = evolve_peps(lat, 1.0, 0.0, eta, "Phi+", times, D=2, dt=0.05, callback=lambda k, t, e: got.__setitem__(k, e.to_dense()))
    assert ev.stats.max_bond == 2
    a, b = lat.pair()
    for k, t in enumerate(times):
        assert abs(abs(np.vdot(got[k], ref[k])) - 1) < 1e-9
        assert abs(concurrence(rdm(got[k], [a, b], lat.N)) - abs(np.cos(2 * t)) ** 6) < 1e-7


def test_trotter_second_order_3x3():
    lat = Lattice(3)
    rng = np.random.default_rng(3)
    eta = rng.uniform(-2, 2, lat.N)
    H = dense_hamiltonian(lat, 1.0, 0.5, eta)
    psi0 = initial_state(lat, "Phi+")
    times = [0.0, 0.3]
    errs = {}
    for dt in (0.05, 0.025):
        got = {}
        evolve_peps(lat, 1.0, 0.5, eta, "Phi+", times, D=64, dt=dt, cutoff=1e-14, callback=lambda k, t, e: got.__setitem__(k, e.to_dense()))
        errs[dt] = np.linalg.norm(got[1] - expm(-1j * H * 0.3) @ psi0)
    assert errs[0.05] < 5e-3
    ratio = errs[0.05] / errs[0.025]
    assert 3.5 < ratio < 4.5, ratio


def test_rdm_contraction_methods_4x4():
    """Exact contraction of the PEPS equals the dense RDM; BP is approximate and the loop
    corrections reduce the error; loop weights are available for the decay-rate estimate."""
    lat = Lattice(4)
    rng = np.random.default_rng(5)
    eta = rng.uniform(-2, 2, lat.N)
    got = {}
    evolve_peps(lat, 1.0, 0.5, eta, "Phi+", [0.0, 0.3], D=4, dt=0.025, callback=lambda k, t, e: got.__setitem__(k, e.state()))
    psi = got[1]
    v = np.asarray(psi.to_dense()).reshape(-1)
    v /= np.linalg.norm(v)
    bp, info = run_bp(psi, tol=1e-10)
    assert info.converged
    for name, sites in lat.regions().items():
        rho_d = rdm(v, sites, lat.N)
        e_x = np.linalg.norm(rdm_exact_contract(psi, lat, sites) - rho_d, 1)
        e_b = np.linalg.norm(rdm_bp(bp, lat, sites) - rho_d, 1)
        e_g = np.linalg.norm(rdm_bp(bp, lat, sites, gloops=6, method="gloop") - rho_d, 1)
        e_l = np.linalg.norm(rdm_bp(bp, lat, sites, gloops=8, method="loop") - rho_d, 1)  # the production path
        assert e_x < 1e-12, (name, e_x)
        assert e_b < 0.1, (name, e_b)
        assert e_g < 0.5 * e_b, (name, e_b, e_g)
        assert e_l < 0.5 * e_b, (name, e_b, e_l)
        rho_l = rdm_bp(bp, lat, sites, gloops=8, method="loop")
        assert abs(np.trace(rho_l) - 1) < 1e-12 and np.linalg.eigvalsh(rho_l).min() > -1e-3  # normalised, essentially positive
    lw = loop_weights(bp, 6)
    assert len(lw) > 0 and all(l >= 4 for l, _ in lw)


def test_truncation_indicator_history():
    """Each Trotter step records (t, max per-gate indicator, sum of positive per-gate indicators); the sum of the
    per-step sums equals the evolver's running total, and with D large enough nothing is discarded."""
    lat = Lattice(3)
    eta = np.linspace(-2, 2, lat.N)
    ev = evolve_peps(lat, 1.0, 0.5, eta, "Phi+", [0.0, 0.2], D=2, dt=0.05, callback=lambda k, t, e: None)
    assert len(ev.stats.history) == 4 and all(len(h) == 3 for h in ev.stats.history)
    assert abs(sum(h[2] for h in ev.stats.history) - ev.stats.sum_discarded) < 1e-12
    assert all(h[2] >= h[1] - 1e-15 or h[1] <= 0 for h in ev.stats.history)
    ev2 = evolve_peps(lat, 1.0, 0.5, eta, "Phi+", [0.0, 0.2], D=64, dt=0.05, cutoff=1e-14, callback=lambda k, t, e: None)
    assert ev2.stats.sum_discarded < 1e-10


def test_try_optimizers_falls_back_on_einsum_symbol_limit():
    """The production path optimizer is retried with the deterministic greedy path when cotengra hands numpy.einsum
    non-ASCII index symbols (more than 52 indices in one pairwise step); other exceptions propagate unchanged."""
    from tnent.peps import _try_optimizers, _OPTIMIZERS
    assert _OPTIMIZERS[0] == "auto-hq"
    calls = []

    def flaky(opt):
        calls.append(opt)
        if opt == "auto-hq":
            raise UnicodeEncodeError("ascii", "À", 0, 1, "ordinal not in range(128)")
        return opt
    assert _try_optimizers(flaky) == "greedy" and calls == ["auto-hq", "greedy"]

    def always(opt):
        raise UnicodeEncodeError("ascii", "À", 0, 1, "x")
    with pytest.raises(UnicodeEncodeError):
        _try_optimizers(always)

    def other(opt):
        raise ValueError("unrelated")
    with pytest.raises(ValueError):
        _try_optimizers(other)


def test_to_dense_pad_leaves_the_state_unchanged():
    """Zero-padding the bonds before the statevector contraction (run_peps.py --dense-pad) must not change the state;
    checked at times when the bonds are unequal (coupling disorder with small couplings)."""
    from tnent import bond_couplings, bond_landscape
    from tnent.peps import PEPSEvolver
    lat = Lattice(3)
    Jb = bond_couplings(bond_landscape(lat, 20261106, 0), 1.0, 2.0)
    ev = PEPSEvolver(initial_peps(lat, "Phi+"), lat, Jb, 0.5, np.zeros(lat.N), 8)
    unequal = 0
    for t in (0.0, 0.05, 0.1, 0.2, 0.3):
        ev.advance(t, 0.025)
        psi = ev.state()
        dims = [psi.ind_size(ix) for ix in psi.inner_inds()]
        unequal += int(min(dims) < max(dims))
        assert np.abs(ev.to_dense() - ev.to_dense(pad=True)).max() < 1e-12
    assert unequal >= 3

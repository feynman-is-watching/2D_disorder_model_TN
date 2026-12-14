"""Pair-only read-out protocols inside the PEPS evolution (tnent.peps_pulse; report/D_pepspulse_plan.md)."""
import numpy as np
import pytest

from tnent import Lattice, bond_couplings, bond_landscape, exact, measures, peps, peps_pulse, pulse

SEED = 20261106
PHI = pulse.PHI_PLUS


def ffix(rho):
    return float(np.real(PHI.conj() @ rho @ PHI))


def td(r1, r2):
    return 0.5 * np.abs(np.linalg.eigvalsh((r1 - r2 + (r1 - r2).conj().T) / 2)).sum()


def couplings(lat, W, r=0):
    return 1.0 if W == 0 else np.asarray(bond_couplings(bond_landscape(lat, SEED, r), 1.0, W), dtype=float)


def evolver(lat, J, hx, h, bell, D):
    return peps.PEPSEvolver(peps.initial_peps(lat, bell), lat, J, hx, np.asarray(h, float), D)


def statevector_states(lat, J, hx, h, bell, t):
    """Pair states of N, R, E from the state vector (the route of scripts/run_pulse.py)."""
    N = lat.N; a, b = lat.pair(); st = pulse.Stepper(lat, J, hx, h); flip = pulse.flip_index(lat); psi0 = np.asarray(exact.initial_state(lat, bell))
    psi = st.advance(psi0.copy(), t); half = st.advance(psi0.copy(), t / 2)
    return (measures.rdm(psi, [a, b], N), measures.rdm(pulse.reversal_statevector(psi, t, lat, J, h), [a, b], N), measures.rdm(pulse.echo(st, half, t / 2, flip), [a, b], N))


def peps_states(lat, J, hx, h, bell, t, D, dt):
    ev = evolver(lat, J, hx, h, bell, D)
    ev.advance(t / 2, dt)
    cE = peps_pulse.protocol_E(ev, t, dt)
    ev.advance(t, dt)
    cR, disc = peps_pulse.protocol_R(ev, t)
    return ev, cR, cE, disc


def test_pair_bonds_are_the_pair_bond_and_the_six_neighbour_bonds():
    for L in (4, 5, 6):
        lat = Lattice(L); a, b = lat.pair(); kb = peps_pulse.pair_bonds(lat); bonds = lat.bonds()
        assert len(kb) == 7 and sum(1 for k in kb if set(bonds[k]) == {a, b}) == 1
        assert all((a in bonds[k]) or (b in bonds[k]) for k in kb)
        assert not any(((a in bd) or (b in bd)) for k, bd in enumerate(bonds) if k not in kb)


def test_clone_is_independent():
    lat = Lattice(3); h = np.full(lat.N, 1.3)
    ev = evolver(lat, 1.0, 0.5, h, "Phi+", 4); ev.advance(0.2, 0.05)
    v0 = ev.to_dense().copy(); n0 = ev.nsteps; hist0 = list(ev.stats.history)
    c = peps_pulse.clone(ev); peps_pulse.pulse_pair(c); c.advance(0.5, 0.05); peps_pulse.reverse_couplings(c, 0.7)
    assert np.allclose(ev.to_dense(), v0, atol=1e-13) and ev.nsteps == n0 and ev.stats.history == hist0 and ev.t == pytest.approx(0.2)
    assert c.nsteps > n0 and len(c.stats.history) > len(hist0)


@pytest.mark.parametrize("W,hz", [(0.0, 0.0), (0.0, 4.62), (2.0, 4.62)])
def test_without_drive_reversal_and_echo_return_the_bell_state(W, hz):
    lat = Lattice(3); J = couplings(lat, W); h = np.full(lat.N, hz)
    for t in (0.4, 1.3):
        ev, cR, cE, disc = peps_states(lat, J, 0.0, h, "Phi+", t, D=2, dt=0.05)
        assert 1 - ffix(peps_pulse.pair_dense(cR)[0]) < 1e-10 and 1 - ffix(peps_pulse.pair_dense(cE)[0]) < 1e-10
        assert max(abs(x) for x in disc) < 1e-10                                   # nothing is discarded: the gates are exact at D = 2
        sN = statevector_states(lat, J, 0.0, h, "Phi+", t)[0]
        assert td(peps_pulse.pair_dense(ev)[0], sN) < 1e-10


def test_without_drive_on_the_4x4_lattice_reversal_and_echo_return_the_bell_state():
    """Check (i) of the plan on the lattice of the benchmark: there the pair has six neighbours (seven bonds are reversed)."""
    lat = Lattice(4); J = couplings(lat, 2.0); h = np.full(lat.N, 4.62); t = 1.3
    ev, cR, cE, disc = peps_states(lat, J, 0.0, h, "Phi+", t, D=2, dt=0.05)
    assert len(peps_pulse.pair_bonds(lat)) == 7 and max(abs(x) for x in disc) < 1e-10
    for c in (cR, cE):
        assert 1 - ffix(peps_pulse.pair_dense(c)[0]) < 1e-10
        out = peps_pulse.read_pair(c, gloops=6)
        assert out["converged"] and 1 - ffix(out["bp"]) < 1e-8 and 1 - ffix(out["loop"]) < 1e-8      # BP is exact without drive


def test_without_drive_the_control_gives_one_half_after_reversal_and_echo():
    lat = Lattice(3); h = np.full(lat.N, 2.31); t = 0.9
    ev, cR, cE, _ = peps_states(lat, 1.0, 0.0, h, None, t, D=2, dt=0.05)
    assert pulse.f_phi(peps_pulse.pair_dense(cR)[0]) == pytest.approx(0.5, abs=1e-10)
    assert pulse.f_phi(peps_pulse.pair_dense(cE)[0]) == pytest.approx(0.5, abs=1e-10)


@pytest.mark.parametrize("W,hz,bell", [(0.0, 4.62, "Phi+"), (2.0, 4.62, "Phi+"), (0.0, 4.62, None)])
def test_with_drive_the_peps_protocols_agree_with_the_state_vector(W, hz, bell):
    """Bond dimension 16 and a small Trotter step on 3x3: what remains is the Trotter error (measured 2e-4 in the design stage)."""
    lat = Lattice(3); J = couplings(lat, W); h = np.full(lat.N, hz); t = 1.6
    ev, cR, cE, _ = peps_states(lat, J, 0.5, h, bell, t, D=16, dt=0.0125)
    ref = statevector_states(lat, J, 0.5, h, bell, t)
    for c, s in zip((ev, cR, cE), ref):
        assert td(peps_pulse.pair_dense(c)[0], s) < 6e-4


def test_reversal_needs_only_the_terms_that_contain_a_pair_spin():
    """State-vector statement behind protocol R: the full exp(-i H0 t) and its restriction to the pair's terms give the same pair state."""
    lat = Lattice(3); J = couplings(lat, 2.0); h = np.full(lat.N, 4.62) + 0.3 * np.arange(lat.N); t = 1.1; N = lat.N; a, b = lat.pair()
    psi = pulse.Stepper(lat, J, 0.5, h).advance(np.asarray(exact.initial_state(lat, "Phi+")), t)
    full = measures.rdm(pulse.reversal_statevector(psi, t, lat, J, h), [a, b], N)
    Jb = exact.bond_J(lat, J); z = 1 - 2 * ((np.arange(2 ** N)[:, None] >> (N - 1 - np.arange(N))[None, :]) & 1)       # Z eigenvalues, site 0 = most significant bit
    d = sum(Jb[k] * z[:, i] * z[:, j] for k, (i, j) in enumerate(lat.bonds()) if i in (a, b) or j in (a, b)) + h[a] * z[:, a] + h[b] * z[:, b]
    part = measures.rdm(pulse.pulse(np.exp(-1j * t * d) * pulse.pulse(psi, lat), lat), [a, b], N)
    assert td(full, part) < 1e-12


def test_cumulative_truncation_is_the_sum_of_the_step_maxima():
    lat = Lattice(3); h = np.zeros(lat.N)
    ev = evolver(lat, 1.0, 0.5, h, "Phi+", 2); ev.advance(1.0, 0.05)
    hist = ev.stats.history
    assert peps_pulse.cumulative_truncation(ev) == pytest.approx(sum(max(x[1], 0.0) for x in hist)) and peps_pulse.cumulative_truncation(ev) > 0
    assert peps_pulse.cumulative_truncation(ev, 10) == pytest.approx(sum(max(x[1], 0.0) for x in hist[10:]))
    c = peps_pulse.protocol_E(ev, 2.0, 0.05)                                    # the branch continues the history of the forward run
    assert peps_pulse.cumulative_truncation(c) >= peps_pulse.cumulative_truncation(ev) and c.nsteps == ev.nsteps + 20


def test_read_pair_matches_the_dense_state_without_drive():
    """At h_x = 0 BP is exact on this model (tests/test_peps.py), also after the pulses and the reversal gates."""
    lat = Lattice(3); h = np.full(lat.N, 1.7); t = 0.7
    ev, cR, cE, _ = peps_states(lat, 1.0, 0.0, h, "Phi+", t, D=2, dt=0.05)
    for c in (ev, cR, cE):
        rec = peps_pulse.read_pair(c, gloops=6)
        dense = peps_pulse.pair_dense(c)[0]
        assert rec["converged"] and td(rec["loop"], dense) < 1e-8 and td(rec["bp"], dense) < 1e-8

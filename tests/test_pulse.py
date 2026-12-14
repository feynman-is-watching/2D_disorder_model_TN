"""Pair-only read-out with pi pulses on the pair (tnent.pulse, scripts/run_pulse.py; report/D_pulse_plan.md)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from tnent import exact as E, localize, measures, pulse
from tnent.disorder import bond_couplings, bond_landscape, landscape
from tnent.lattice import Lattice

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
SEED = 20261106
lat = Lattice(3); N = lat.N; D = 2 ** N; A, B = lat.pair(); FLIP = pulse.flip_index(lat)


def model(hx=0.5, hz=0.0, eta=0.0, W=0.0, r=1):
    h = eta * landscape(lat, SEED, r) + hz
    Jb = bond_couplings(bond_landscape(lat, SEED, r), 1.0, W) if W else 1.0
    H = E.dense_hamiltonian(lat, Jb, hx, np.asarray(h, float))
    w, U = np.linalg.eigh(H)
    return dict(h=h, Jb=Jb, w=w, U=U, hx=hx)


def evo(m, psi, t):
    return m["U"] @ (np.exp(-1j * m["w"] * t) * (m["U"].conj().T @ psi))


def pair(psi):
    return measures.rdm(psi, [A, B], N)


@pytest.mark.parametrize("bell", ["Phi+", None])
def test_reversal_from_blocks_equals_statevector_route(bell):
    m = model(hz=0.7, eta=3.0, W=2.0); psi0 = np.asarray(E.initial_state(lat, bell)); rv = pulse.Reversal(lat, m["Jb"], m["h"])
    for t in (0.3, 1.1, 4.0):
        psi = evo(m, psi0, t); G = localize.pair_blocks(psi, lat)
        for dl, ep in pulse.VARIANTS + ((0.13, -0.2),):
            ref = pair(pulse.reversal_statevector(psi, t, lat, m["Jb"], m["h"], dl, ep))
            assert np.abs(rv.rho(G, t, dl, ep) - ref).max() < 1e-12


@pytest.mark.parametrize("kw", [dict(), dict(hz=4.62), dict(eta=8.0), dict(W=2.0, hz=4.62)])
def test_ideal_reversal_gives_the_neighbour_readout_value(kw):
    m = model(**kw); Jk = localize.neighbour_couplings(lat, m["Jb"]); rv = pulse.Reversal(lat, m["Jb"], m["h"])
    for bell in ("Phi+", None):
        psi0 = np.asarray(E.initial_state(lat, bell))
        for t in (0.4, 0.8, np.pi / 2, 3.3, 9.0):
            G = localize.pair_blocks(evo(m, psi0, t), lat)
            assert abs(pulse.f_phi(rv.rho(G, t)) - localize.quantities(G, t, Jk)["f_loc"]) < 1e-12


@pytest.mark.parametrize("kw", [dict(), dict(eta=8.0), dict(W=2.0, hz=4.62)])
def test_without_the_drive_both_pulse_protocols_return_the_bell_state(kw):
    m = model(hx=0.0, **kw); st = pulse.Stepper(lat, m["Jb"], 0.0, m["h"])
    for t in (0.3, np.pi / 2, 7.7):
        psi0 = np.asarray(E.initial_state(lat, "Phi+"))
        rR = pair(pulse.reversal_statevector(evo(m, psi0, t), t, lat, m["Jb"], m["h"])); rE = pair(pulse.cpmg(st, psi0, t, 1, FLIP))
        assert abs(pulse.f_fix(rR) - 1) < 1e-12 and abs(pulse.f_fix(rE) - 1) < 1e-12
        c0 = np.asarray(E.initial_state(lat, None))                                   # control: exactly 1/2 after the reversal and after the echo
        for rho in (pair(pulse.reversal_statevector(evo(m, c0, t), t, lat, m["Jb"], m["h"])), pair(pulse.cpmg(st, c0, t, 1, FLIP))):
            assert abs(pulse.f_phi(rho) - 0.5) < 1e-12
        Jk = localize.neighbour_couplings(lat, m["Jb"])                               # without pulses the neighbours dephase the control too: 1/4 + 1/4 prod |cos 2 J_k t|
        assert abs(pulse.f_phi(pair(evo(m, c0, t))) - (0.25 + 0.25 * np.prod(np.abs(np.cos(2 * Jk * t))))) < 1e-12
        assert abs(pulse.f_phi(pair(evo(m, psi0, t))) - (0.5 + 0.5 * np.prod(np.abs(np.cos(2 * Jk * t))))) < 1e-12        # Bell pair, no pulse: (1 + C_ab)/2


def test_stepper_echo_and_four_pulses_match_dense_evolution():
    m = model(hz=1.3, eta=2.0, W=0.5); st = pulse.Stepper(lat, m["Jb"], 0.5, m["h"]); psi0 = np.asarray(E.initial_state(lat, "Phi+")); t = 2.6
    assert np.abs(st.advance(psi0, t) - evo(m, psi0, t)).max() < 1e-8
    half = evo(m, psi0, t / 2); ref = evo(m, half[FLIP], t / 2)[FLIP]
    assert np.abs(pulse.echo(st, half, t / 2, FLIP) - ref).max() < 1e-8 and np.abs(pulse.cpmg(st, psi0, t, 1, FLIP) - ref).max() < 1e-8
    v = evo(m, psi0, t / 8)
    for seg in (t / 4, t / 4, t / 4, t / 8):
        v = evo(m, v[FLIP], seg)
    assert np.abs(pulse.cpmg(st, psi0, t, 4, FLIP) - v).max() < 1e-8                    # even number of pulses: no final flip


def test_pulse_is_minus_xx_for_an_exact_pi_rotation():
    psi = np.asarray(E.initial_state(lat, "Phi+")) * np.exp(1j * np.arange(D))
    assert np.abs(pulse.pulse(psi, lat) + psi[FLIP]).max() < 1e-13
    assert np.abs(pulse.pulse(pulse.pulse(psi, lat, 0.3), lat, -0.3 - 2.0) - psi).max() < 1e-12      # rotations about x compose: pi(1.3) + pi(-1.3) = 0


def test_isolated_pair_closed_forms():
    J, hx = 1.0, 0.5; Om = np.sqrt(J ** 2 + 4 * hx ** 2)
    for t in (0.2, 0.8, np.pi / (2 * Om), 1.9, 6.3):
        rho = pulse.isolated_pair(J, hx, 0.0, 0.0, t); ctl = pulse.isolated_pair(J, hx, 0.0, 0.0, t, pulse.PLUS_PLUS)
        assert abs(pulse.f_phi(rho) - (1 - 4 * hx ** 2 / Om ** 2 * np.sin(Om * t) ** 2)) < 1e-12
        assert abs(pulse.f_phi(ctl) - (0.5 + 0.5 * np.sin(Om * t) ** 2)) < 1e-12        # J = 2 h_x: the product state becomes the Bell state
    assert measures.concurrence(pulse.isolated_pair(J, hx, 0.0, 0.0, np.pi / (2 * Om))) < 1e-7                         # the Bell pair is a product state there
    assert abs(measures.concurrence(pulse.isolated_pair(J, hx, 0.0, 0.0, np.pi / (2 * Om), pulse.PLUS_PLUS)) - 1) < 1e-7      # the concurrence is a square root of eigenvalues
    J, hx = 0.7, 0.3; Om = np.sqrt(J ** 2 + 4 * hx ** 2); t = 1.234                                                     # general J, h_x
    assert abs(pulse.f_phi(pulse.isolated_pair(J, hx, 0.0, 0.0, t, pulse.PLUS_PLUS)) - (0.5 + 2 * J * hx / Om ** 2 * np.sin(Om * t) ** 2)) < 1e-12


@pytest.mark.parametrize("bell,start", [("Phi+", pulse.PHI_PLUS), (None, pulse.PLUS_PLUS)])
def test_frozen_neighbour_reference_equals_a_lattice_with_the_drive_on_the_pair_only(bell, start):
    m = model(hz=0.9, eta=2.5, W=2.0); hx = 0.5
    X = np.array([[0, 1], [1, 0]], dtype=complex); I2 = np.eye(2, dtype=complex)

    def op(site):
        out = np.ones((1, 1), dtype=complex)
        for s in range(N):
            out = np.kron(out, X if s == site else I2)
        return out

    H0 = E.dense_hamiltonian(lat, m["Jb"], 0.0, np.asarray(m["h"], float)); H = H0 + hx * (op(A) + op(B)); w, U = np.linalg.eigh(H); d0 = np.diag(H0).real
    ev = lambda v, t: U @ (np.exp(-1j * w * t) * (U.conj().T @ v)); psi0 = np.asarray(E.initial_state(lat, bell))
    for t in (0.6, 2.2):
        ref = pulse.frozen_neighbours(lat, m["Jb"], hx, m["h"], t, start); psi = ev(psi0, t)
        assert np.abs(pair(psi) - ref["N"]).max() < 1e-11
        assert np.abs(pair((np.exp(-1j * d0 * t) * psi[FLIP])[FLIP]) - ref["R"]).max() < 1e-11
        assert np.abs(pair(ev(ev(psi0, t / 2)[FLIP], t / 2)[FLIP]) - ref["E"]).max() < 1e-11


def test_run_script_arrays_and_identity():
    import run_pulse
    out, meta = run_pulse.run(3, 0.5, 1.0, "Phi+", 0.6, 2.0, 0.5, 2, SEED, 1.2, True, 48, 1e-11)
    T, ne = len(out["times"]), len(out["times_echo"])
    assert out["rho_N"].shape == (T, 4, 4) and out["rho_R"].shape == (T, len(pulse.VARIANTS), 4, 4) and out["rho_E"].shape == (ne, 4, 4) and out["rho_E4"].shape == (ne, 4, 4)
    assert np.allclose(np.einsum("tii->t", out["rho_N"]).real, 1) and np.allclose(np.einsum("tvii->tv", out["rho_R"]).real, 1) and np.allclose(np.einsum("eii->e", out["rho_E"]).real, 1)
    assert np.abs(np.array([pulse.f_phi(r) for r in out["rho_R"][:, 0]]) - out["f_loc"]).max() < 1e-11 and np.abs(np.array([pulse.f_phi(r) for r in out["rho_N"]]) - out["f_phi"]).max() < 1e-12
    assert meta["norm_dev_max"] < 1e-9 and meta["cpmg4"] and abs(out["times_echo"][0] - 0.2) < 1e-12 and np.isclose(out["times"], np.round(np.pi / 2, 10)).sum() == 0     # tmax 1.2 < pi/2
    # the echo at the first echo time against the dense evolution
    m = model(hz=0.6, eta=2.0, W=0.5, r=2); psi0 = np.asarray(E.initial_state(lat, "Phi+")); t = float(out["times_echo"][2])
    assert np.abs(out["rho_E"][2] - pair(evo(m, evo(m, psi0, t / 2)[FLIP], t / 2)[FLIP])).max() < 1e-8
    times, te = run_pulse.time_grids(10.0)
    assert len(times) == 207 and len(te) == 56 and np.isin(np.round(np.pi / 2 * np.arange(1, 7), 10), times).all() and np.isin(np.round(np.pi / 2 * np.arange(1, 7), 10), te).all()

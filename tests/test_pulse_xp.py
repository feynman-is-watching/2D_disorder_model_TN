"""Pair-only read-outs from a state vector on numpy / cupy (tnent.pulse_xp; report/D_l5pulse_plan.md)."""
from pathlib import Path

import numpy as np
import pytest

from tnent import Lattice, bond_couplings, bond_landscape, exact, landscape, localize, measures, pulse, pulse_xp

SEED = 20261106
PHI = pulse.PHI_PLUS
ROOT = Path(__file__).resolve().parents[1]


def ffix(rho):
    return float(np.real(PHI.conj() @ rho @ PHI))


def setup(L, W, hz, eta, r=0):
    lat = Lattice(L)
    h = eta * landscape(lat, SEED, r) + hz
    J = np.asarray(bond_couplings(bond_landscape(lat, SEED, r), 1.0, W), dtype=float) if W else 1.0
    return lat, J, h


def test_time_grids():
    g4, g10, e4, e10 = pulse_xp.grid(4.0), pulse_xp.grid(10.0), pulse_xp.echo_times(4.0), pulse_xp.echo_times(10.0)
    assert len(g4) == 22 and len(g10) == 56 and len(e4) == 12 and len(e10) == 18
    for x in (0.8, round(np.pi / 2, 10), round(np.pi, 10)):
        assert np.abs(g4 - x).min() < 1e-12 and np.abs(e4 - x).min() < 1e-12            # the two times of the readings are in both grids
    assert all(np.abs(g4 - x).min() < 1e-12 for x in e4) and all(np.abs(g10 - x).min() < 1e-12 for x in e10)
    assert np.allclose(e10[-6:], [5, 6, 7, 8, 9, 10]) and np.all(np.diff(g10) > 0) and np.all(np.diff(e10) > 0)
    assert abs((e4 / 2).sum() - 13.3561944902) < 1e-9


@pytest.mark.parametrize("W,hz,eta,bell", [(0.0, 0.0, 0.0, "Phi+"), (0.0, 4.62, 0.0, None), (0.0, 0.0, 8.0, "Phi+"), (2.0, 4.62, 0.0, "Phi+"), (2.0, 4.62, 0.0, None)])
def test_matches_the_route_of_tnent_pulse(W, hz, eta, bell):
    """N, R, E of the backend-agnostic runner against the functions of tnent.pulse (the route of scripts/run_pulse.py), 3x3."""
    lat, J, h = setup(3, W, hz, eta, r=1)
    N = lat.N
    a, b = lat.pair()
    t_out, t_e = pulse_xp.grid(2.0), pulse_xp.echo_times(2.0)
    g = pulse_xp.PairReadout(lat, J, 0.5, h, "numpy", m_max=40, tol=1e-12, dt_max=0.1)
    res, _ = g.run(g.initial(bell), t_out, t_e)
    st = pulse.Stepper(lat, J, 0.5, h, m_max=48, tol=1e-12)
    flip = pulse.flip_index(lat)
    psi0 = np.asarray(exact.initial_state(lat, bell))
    for k in (0, 5, len(t_out) - 1):
        psi = st.advance(psi0.copy(), float(t_out[k]))
        assert np.abs(res["N"][k] - measures.rdm(psi, [a, b], N)).max() < 1e-9
        assert np.abs(res["R"][k] - measures.rdm(pulse.reversal_statevector(psi, float(t_out[k]), lat, J, h), [a, b], N)).max() < 1e-9
    for e in (0, len(t_e) - 1):
        half = st.advance(psi0.copy(), float(t_e[e]) / 2)
        assert np.abs(res["E"][e] - measures.rdm(pulse.echo(st, half, float(t_e[e]) / 2, flip), [a, b], N)).max() < 1e-9
    assert np.abs(np.trace(res["N"], axis1=1, axis2=2) - 1).max() < 1e-9 and np.abs(np.trace(res["E"], axis1=1, axis2=2) - 1).max() < 1e-9


def test_without_drive_closed_forms():
    """h_x = 0: R and E return the Bell state; N follows 1/2 + 1/2 prod |cos 2 J_k t|; the control gives 1/2 after R and E."""
    lat, J, h = setup(3, 2.0, 4.62, 0.0, r=2)
    sites, owner = localize.outer_neighbours(lat)
    Jk = localize.neighbour_couplings(lat, J, sites, owner)
    t_out, t_e = pulse_xp.grid(2.0), pulse_xp.echo_times(2.0)
    g = pulse_xp.PairReadout(lat, J, 0.0, h, "numpy")
    res, _ = g.run(g.initial("Phi+"), t_out, t_e)
    assert max(1 - ffix(x) for x in res["R"]) < 1e-12 and max(1 - ffix(x) for x in res["E"]) < 1e-12
    closed = 0.5 + 0.5 * np.prod(np.abs(np.cos(2 * np.outer(t_out, Jk))), axis=1)
    assert np.abs(np.array([pulse.f_phi(x) for x in res["N"]]) - closed).max() < 1e-12
    resc, _ = g.run(g.initial(None), t_out, t_e)
    assert np.abs(np.array([pulse.f_phi(x) for x in resc["R"]]) - 0.5).max() < 1e-12 and np.abs(np.array([pulse.f_phi(x) for x in resc["E"]]) - 0.5).max() < 1e-12
    closed_c = 0.25 + 0.25 * np.prod(np.abs(np.cos(2 * np.outer(t_out, Jk))), axis=1)
    assert np.abs(np.array([pulse.f_phi(x) for x in resc["N"]]) - closed_c).max() < 1e-12


def test_reproduces_a_stored_4x4_run():
    """The stored exact 4x4 run of the pulse study (other script, other stepper settings) at the common times up to Jt = 1.6."""
    f = ROOT / "data/exact_pulse/L4_hx0.5_J1_Phi+_W2_hz4.62/eta0_r0007.npz"
    if not f.exists():
        pytest.skip("data/exact_pulse is not on this machine")
    z = np.load(f, allow_pickle=True)
    lat, J, h = setup(4, 2.0, 4.62, 0.0, r=7)
    assert np.abs(h - z["h_field"]).max() < 1e-13 and np.abs(J - z["J_bond"]).max() < 1e-13
    t_out, t_e = pulse_xp.grid(1.6), pulse_xp.echo_times(1.6)
    tt, te = np.asarray(z["times"], float), np.asarray(z["times_echo"], float)
    io = np.array([int(np.argmin(np.abs(tt - x))) for x in t_out])
    ie = np.array([int(np.argmin(np.abs(te - x))) for x in t_e])
    assert np.abs(tt[io] - t_out).max() < 1e-12 and np.abs(te[ie] - t_e).max() < 1e-12
    g = pulse_xp.PairReadout(lat, J, 0.5, h, "numpy")
    res, _ = g.run(g.initial("Phi+"), t_out, t_e)
    assert np.abs(res["N"] - np.asarray(z["rho_N"])[io]).max() < 1e-8
    assert np.abs(res["R"] - np.asarray(z["rho_R"])[io, 0]).max() < 1e-8
    assert np.abs(res["E"] - np.asarray(z["rho_E"])[ie]).max() < 1e-8


def test_gpu_equals_numpy():
    cupy = pytest.importorskip("cupy")
    try:
        cupy.zeros(1).get()
    except Exception:  # noqa: BLE001  (no usable device)
        pytest.skip("no GPU")
    lat, J, h = setup(4, 2.0, 4.62, 0.0, r=3)
    t_out, t_e = pulse_xp.grid(1.0), pulse_xp.echo_times(1.0)
    out = {}
    for be in ("numpy", "cupy"):
        g = pulse_xp.PairReadout(lat, J, 0.5, h, be)
        out[be], _ = g.run(g.initial("Phi+"), t_out, t_e)
    assert max(np.abs(out["numpy"][k] - out["cupy"][k]).max() for k in "NRE") < 1e-9

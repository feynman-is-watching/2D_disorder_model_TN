"""Cluster model for the pair read-out (tnent.cluster; report/D_frozen_plan.md)."""
import numpy as np
import pytest

from tnent import cluster, exact as E, measures, pulse
from tnent.disorder import bond_couplings, bond_landscape, landscape
from tnent.lattice import Lattice

SEED = 20261106
X = np.array([[0, 1], [1, 0]], dtype=complex)
I2 = np.eye(2, dtype=complex)


def _op(lat, site):
    out = np.ones((1, 1), dtype=complex)
    for s in range(lat.N):
        out = np.kron(out, X if s == site else I2)
    return out


def _exact(lat, Jb, hx, h, driven, bell, times):
    """Dense reference in the conventions of tnent.exact: the drive acts on `driven` only."""
    H0 = E.dense_hamiltonian(lat, Jb, 0.0, np.asarray(h, float))
    H = H0 + hx * sum(_op(lat, s) for s in driven)
    w, U = np.linalg.eigh(H)
    d0 = np.diag(H0).real
    ev = lambda v, t: U @ (np.exp(-1j * w * t) * (U.conj().T @ v))
    psi0 = np.asarray(E.initial_state(lat, bell))
    flip = pulse.flip_index(lat)
    a, b = lat.pair()
    pr = lambda psi: measures.rdm(psi, [a, b], lat.N)
    out = {k: [] for k in cluster.SEQUENCES}
    for t in times:
        psi = ev(psi0, t)
        out["N"].append(pr(psi))
        out["R"].append(pr((np.exp(-1j * d0 * t) * psi[flip])[flip]))
        out["E"].append(pr(ev(ev(psi0, t / 2)[flip], t / 2)[flip]))
    return {k: np.array(v) for k, v in out.items()}


@pytest.mark.parametrize("bell", ["Phi+", None])
@pytest.mark.parametrize("W", [0.0, 2.0])
def test_cluster_model_is_exact_when_only_the_cluster_is_driven(bell, W):
    lat = Lattice(3)
    h = 3.0 * landscape(lat, SEED, 2) + 0.9
    Jb = bond_couplings(bond_landscape(lat, SEED, 2), 1.0, W) if W else 1.0
    C = cluster.pair_cluster(lat)
    assert len(C) == 7 and len(cluster.outside_sites(lat, C)) == 2
    times = np.array([0.6, np.pi / 2, 2.2])
    ref = _exact(lat, Jb, 0.5, h, C, bell, times)
    got, info = cluster.cluster_model(lat, Jb, 0.5, h, times, bell=bell is not None)
    assert info["n_configs"] == 4
    for k in cluster.SEQUENCES:
        assert np.abs(ref[k] - got[k]).max() < 1e-11
    full = _exact(lat, Jb, 0.5, h, range(lat.N), bell, times)             # not trivially exact: the full drive differs
    assert max(np.abs(full[k] - got[k]).max() for k in cluster.SEQUENCES) > 1e-3


@pytest.mark.parametrize("bell", [True, False])
def test_drive_on_the_pair_only_is_the_frozen_neighbour_model(bell):
    lat = Lattice(4)
    h = 8.0 * landscape(lat, SEED, 3)
    a, b = lat.pair()
    times = np.array([0.4, np.pi / 2, 3.3])
    got, info = cluster.cluster_model(lat, 1.0, 0.5, h, times, driven=(a, b), bell=bell)
    assert len(info["sites"]) == 8 and len(info["outside"]) == 6 and info["n_configs"] == 64
    start = pulse.PHI_PLUS if bell else pulse.PLUS_PLUS
    for i, t in enumerate(times):
        ref = pulse.frozen_neighbours(lat, 1.0, 0.5, h, float(t), start)
        for k in cluster.SEQUENCES:
            assert np.abs(ref[k] - got[k][i]).max() < 1e-11


def test_without_the_drive_the_pulse_sequences_return_the_bell_state():
    lat = Lattice(4)
    h = 16.0 * landscape(lat, SEED, 1)
    times = np.array([0.3, np.pi / 2, 7.7])
    got, _ = cluster.cluster_model(lat, 1.0, 0.0, h, times)
    for i, t in enumerate(times):
        assert abs(pulse.f_fix(got["R"][i]) - 1) < 1e-12 and abs(pulse.f_fix(got["E"][i]) - 1) < 1e-12
        assert abs(pulse.f_phi(got["N"][i]) - 0.5 * (1 + abs(np.cos(2 * t)) ** 6)) < 1e-12        # six outer bonds, J = 1


def test_cluster_and_outside_sizes_and_the_resonance_weight():
    for L, n_out in ((4, 6), (5, 9), (6, 10), (8, 10)):
        lat = Lattice(L)
        C = cluster.pair_cluster(lat)
        assert len(C) == 8 and C[:2] == list(lat.pair()) and len(cluster.outside_sites(lat, C)) == n_out
    lat = Lattice(4)
    a, _ = lat.pair()
    h = np.zeros(lat.N)
    # four neighbours, h = 0: sum of z in {-4, -2, 0, 2, 4} with weights 1, 4, 6, 4, 1 over 16
    ref = (6 * 1.0 + 8 * 0.25 / (0.25 + 4) + 2 * 0.25 / (0.25 + 16)) / 16
    assert abs(cluster.resonance_weight(lat, 0.5, h, a) - ref) < 1e-14
    with pytest.raises(ValueError):
        cluster.cluster_model(lat, 1.0, 0.5, h, [1.0], sites=[0, 1, 2])

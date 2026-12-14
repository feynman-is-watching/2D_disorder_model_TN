"""Pair entanglement recovered by reading out the neighbours of the pair (src/tnent/localize.py, option --nb-blocks of run_exact.py;
report/D_meas_plan.md)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from tnent import Lattice, bond_couplings, bond_landscape, landscape, localize
from tnent.exact import dense_hamiltonian, diagonal, initial_state, z_values
from tnent.measures import concurrence, fully_entangled_fraction, rdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
MS = 20261106


def _state(lat, bell):
    return np.asarray(initial_state(lat, bell)).reshape(-1).astype(complex)


def test_outer_neighbours_couplings_and_outcome_signs():
    lat = Lattice(4); a, b = lat.pair()
    sites, owner = localize.outer_neighbours(lat)
    assert (a, b) == (5, 6) and sites == [1, 9, 4, 2, 10, 7] and owner == [5, 5, 5, 6, 6, 6]            # order of Lattice.neighbors: up, down, left, right
    assert all(k in lat.neighbors(p) for p, k in zip(owner, sites))
    assert np.array_equal(localize.neighbour_couplings(lat, 1.5), 1.5 * np.ones(6))
    Jb = bond_couplings(bond_landscape(lat, MS, 3), 1.0, 2.0)                                              # signs mixed
    Jk = localize.neighbour_couplings(lat, Jb)
    pos = {tuple(sorted(bd)): m for m, bd in enumerate(lat.bonds())}
    assert np.array_equal(Jk, [Jb[pos[tuple(sorted((p, k)))]] for p, k in zip(owner, sites)]) and (Jk < 0).any() and (Jk > 0).any()
    assert np.array_equal(localize.outcome_signs(2), [[1, 1], [1, -1], [-1, 1], [-1, -1]])
    s5, o5 = localize.outer_neighbours(Lattice(5))
    assert len(s5) == 6 and len(set(s5)) == 6


@pytest.mark.parametrize("L", [3, 4])
def test_blocks_sum_to_the_pair_density_matrix(L):
    lat = Lattice(L); N = lat.N; a, b = lat.pair()
    rng = np.random.default_rng(L); psi = rng.normal(size=2 ** N) + 1j * rng.normal(size=2 ** N); psi /= np.linalg.norm(psi)
    sites, _ = localize.outer_neighbours(lat)
    G = localize.pair_blocks(psi, lat)
    assert G.shape == (2 ** len(sites), 4, 4) and np.allclose(G, G.conj().transpose(0, 2, 1))
    assert np.allclose(G.sum(0), rdm(psi, [a, b], N), atol=1e-13)
    # tr G(z) is the probability of the outcome z of the neighbours
    z = localize.outcome_signs(len(sites)); p = np.abs(psi) ** 2
    for m in (0, 1, len(z) // 2, len(z) - 1):
        mask = np.ones(2 ** N, dtype=bool)
        for k, s in enumerate(sites):
            mask &= z_values(N, s) == z[m, k]
        assert abs(np.trace(G[m]).real - p[mask].sum()) < 1e-13
    with pytest.raises(ValueError):
        localize.pair_blocks(psi, lat, [a, sites[0]])


@pytest.mark.parametrize("L", [3, 4])
def test_commuting_limit_is_fully_recovered_for_any_couplings(L):
    """h_x = 0: f_loc = 1 at all times whatever the couplings and longitudinal fields; the pair alone follows prod |cos 2 J_k t|;
    without the Bell pair f_loc = 1/2 exactly."""
    lat = Lattice(L); N = lat.N; a, b = lat.pair()
    Jb = bond_couplings(bond_landscape(lat, MS, 1), 1.0, 2.0); field = 8.0 * landscape(lat, MS, 1) + 0.7
    sites, owner = localize.outer_neighbours(lat); Jk = localize.neighbour_couplings(lat, Jb, sites, owner)
    pos = {tuple(sorted(bd)): m for m, bd in enumerate(lat.bonds())}; Jab = Jb[pos[(a, b)]]
    d = np.asarray(diagonal(lat, Jb, field)); psi0, plus = _state(lat, "Phi+"), _state(lat, None)
    for t in (0.0, 0.3, np.pi / 4, 1.0, np.pi / 2, 3.7, 9.9):
        q = localize.quantities(localize.pair_blocks(np.exp(-1j * d * t) * psi0, lat), t, Jk)
        assert abs(q["f_loc"] - 1) < 1e-12 and abs(q["L_opt"] - 1) < 1e-12 and abs(q["L_C"] - 1) < 1e-6 and abs(q["pop"] - 0.5) < 1e-13            # the concurrence of a pure state is accurate to about 1e-8 (square roots of eigenvalues near zero)
        assert abs(q["f_phi"] - (1 + np.prod(np.abs(np.cos(2 * Jk * t)))) / 2) < 1e-12
        c = localize.quantities(localize.pair_blocks(np.exp(-1j * d * t) * plus, lat), t, Jk)
        assert abs(c["f_loc"] - 0.5) < 1e-12 and abs(c["L_C"] - abs(np.sin(2 * Jab * t))) < 1e-6
    # the wrong sign of the phase does not recover it
    t = np.pi / 4; G = localize.pair_blocks(np.exp(-1j * d * t) * psi0, lat)
    assert 0.5 + abs((localize.decoder_phases(-t, Jk) * G[:, 0, 3]).sum()) < 0.9


def _evolved(hx=0.5, n=6, dt=0.3):
    lat = Lattice(3); N = lat.N
    Jb = bond_couplings(bond_landscape(lat, MS, 2), 1.0, 0.5); field = 2.0 * landscape(lat, MS, 2) + 1.0
    U = expm(-1j * dense_hamiltonian(lat, Jb, hx, field) * dt); psi = _state(lat, "Phi+"); out = []
    for k in range(1, n + 1):
        psi = U @ psi; out.append((k * dt, psi.copy()))
    return lat, Jb, out


def test_undoing_the_pair_neighbour_couplings_gives_the_same_number():
    lat, Jb, states = _evolved(); N = lat.N; a, b = lat.pair()
    sites, owner = localize.outer_neighbours(lat); Jk = localize.neighbour_couplings(lat, Jb, sites, owner)
    seen = []
    for t, psi in states:
        q = localize.quantities(localize.pair_blocks(psi, lat), t, Jk)
        V = np.exp(1j * t * sum(J * z_values(N, p) * z_values(N, k) for J, p, k in zip(Jk, owner, sites)))
        assert abs(localize.f_phi(rdm(V * psi, [a, b], N)) - q["f_loc"]) < 1e-12
        assert abs(localize.f_phi(rdm(psi, [a, b], N)) - q["f_phi"]) < 1e-12
        seen.append(q["f_loc"] - q["f_phi"])
    assert max(np.abs(seen)) > 1e-3                                                                         # the two numbers do differ in this run


def test_bounds():
    lat, Jb, states = _evolved(); N = lat.N; a, b = lat.pair(); Jk = localize.neighbour_couplings(lat, Jb)
    for t, psi in states:
        r2 = rdm(psi, [a, b], N); q = localize.quantities(localize.pair_blocks(psi, lat), t, Jk)
        assert q["L_C"] >= 2 * q["L_opt"] - 1 - 1e-6 and q["L_opt"] >= q["f_loc"] - 1e-12 and q["L_opt"] >= q["f_phi"] - 1e-12
        assert fully_entangled_fraction(r2) >= q["f_phi"] - 1e-12 and concurrence(r2) >= 2 * q["f_phi"] - 1 - 1e-10
        assert q["L_C"] >= concurrence(r2) - 1e-6 and max(q["f_phi"], q["f_loc"], q["L_opt"]) <= 1 + 1e-12


def test_special_indices():
    times = np.unique(np.concatenate([np.round(np.arange(0.0, 10.0 + 1e-9, 0.05), 10), np.round([n * np.pi / 2 for n in range(1, 7)], 10)]))
    got = times[localize.special_indices(times)]
    want = sorted([0.80, 2.35, 3.95, 5.50, 7.05, 8.65] + [n * np.pi / 2 for n in range(1, 7)])
    assert len(got) == 12 and np.allclose(got, want, atol=1e-9)
    short = np.round(np.arange(0.0, 0.5 + 1e-9, 0.05), 10)
    assert localize.special_indices(short) == []


def test_nb_blocks_option_of_run_exact(tmp_path):
    """Without the option a run is as before; with it the arrays are added and agree with the library functions."""
    import run_exact
    times = np.unique(np.concatenate([np.round(np.arange(0.0, 1.6 + 1e-9, 0.05), 10), [np.round(np.pi / 2, 10)]]))
    kw = dict(L=3, hx=0.5, bell="Phi+", eta_s=2.0, r=2, master_seed=MS, times=times, gmn_every=5, regions=[], backend="numpy", m_max=48, tol=1e-11, bond_W=0.5, hz=1.0)
    a, ma = run_exact.run_one(**kw); b, mb = run_exact.run_one(nb_blocks=True, **kw)
    assert ma["nb_blocks"] is False and mb["nb_blocks"] is True and not any(k.startswith("nb_") for k in a)
    new = {"nb_f_phi", "nb_f_loc", "nb_L_opt", "nb_L_C", "nb_p00", "nb_p11", "nb_c", "nb_sites", "nb_owner", "nb_J", "nb_full", "nb_full_times"}
    assert set(b) - set(a) == new and set(a) <= set(b)
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a if k != "step_time")                    # the run itself is untouched, bit for bit
    lat = Lattice(3); sites, owner = localize.outer_neighbours(lat)
    assert list(b["nb_sites"]) == sites and list(b["nb_owner"]) == owner and np.array_equal(b["nb_J"], localize.neighbour_couplings(lat, b["J_bond"]))
    assert np.abs(b["nb_f_phi"] - ((b["nb_p00"] + b["nb_p11"]).sum(1) / 2 + np.abs(b["nb_c"].sum(1)))).max() < 1e-13
    ph = np.array([localize.decoder_phases(t, b["nb_J"]) for t in times])
    assert np.abs(b["nb_f_loc"] - ((b["nb_p00"] + b["nb_p11"]).sum(1) / 2 + np.abs((ph * b["nb_c"]).sum(1)))).max() < 1e-13
    assert np.abs(b["nb_L_opt"] - ((b["nb_p00"] + b["nb_p11"]).sum(1) / 2 + np.abs(b["nb_c"]).sum(1))).max() < 1e-13
    assert (b["fef_ab"] >= b["nb_f_phi"] - 1e-12).all() and abs(b["nb_f_loc"][0] - 1) < 1e-12 and (b["nb_L_C"] >= 2 * b["nb_L_opt"] - 1 - 1e-6).all()
    k = localize.special_indices(times)
    assert np.array_equal(b["nb_full_times"], times[k]) and np.allclose(b["nb_full_times"], [0.8, np.pi / 2])
    assert np.array_equal(b["nb_full"][:, :, 0, 3], b["nb_c"][k]) and np.array_equal(b["nb_full"][:, :, 3, 3].real, b["nb_p11"][k])
    # h_x = 0: recovered at all output times; Bell-less control at the threshold
    kw0 = dict(kw, hx=0.0); c, _ = run_exact.run_one(nb_blocks=True, **kw0); d, _ = run_exact.run_one(nb_blocks=True, **dict(kw0, bell=None))
    assert np.abs(c["nb_f_loc"] - 1).max() < 1e-9 and np.abs(d["nb_f_loc"] - 0.5).max() < 1e-9 and c["nb_f_phi"].min() < 0.75
    # command line
    run_exact.main(["--L", "3", "--hx", "0.5", "--eta", "2", "--nreal", "1", "--r0", "2", "--bond-W", "0.5", "--hz", "1", "--tmax", "0.2", "--regions", "none", "--nb-blocks", "--out", str(tmp_path)])
    f = np.load(tmp_path / "L3_hx0.5_J1_Phi+_W0.5_hz1" / "eta2_r0002.npz")
    assert new <= set(f.files) and np.allclose(f["nb_f_loc"], b["nb_f_loc"][:5], atol=1e-9)
    with pytest.raises(SystemExit):
        run_exact.main(["--L", "3", "--eta", "2", "--tmax", "0.1", "--regions", "none", "--nb-blocks", "--backend", "cupy", "--out", str(tmp_path)])

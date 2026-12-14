"""On-site field with the sizes of the landscape and one sign, h_i = eta |u_i| (option --eta-mode abs of the run scripts; report/D_absfield_plan.md)."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from tnent import Lattice, landscape
from tnent.exact import dense_hamiltonian, initial_state
from tnent.measures import concurrence, fully_entangled_fraction, rdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
MS = 20261106


def _curves(lat, field, hx, n=9, dt=0.25):
    N = lat.N; a, b = lat.pair()
    U = expm(-1j * dense_hamiltonian(lat, 1.0, hx, np.asarray(field, dtype=float)) * dt)
    psi = np.asarray(initial_state(lat, "Phi+")).reshape(-1)
    F, C = [], []
    for _ in range(n):
        r2 = rdm(psi, [a, b], N)
        F.append(fully_entangled_fraction(r2)); C.append(concurrence(r2))
        psi = U @ psi
    return np.array(F), np.array(C)


def test_eta_mode_option_of_the_run_scripts():
    """--eta-mode: the default leaves a run untouched; 'abs' uses eta |u_i|, is recorded, and marks the directory name."""
    import run_exact
    import run_peps
    assert run_exact.eta_dir_tag() == "" and run_exact.eta_dir_tag("signed") == "" and run_exact.eta_dir_tag("abs") == "_etaabs"
    with pytest.raises(ValueError):
        run_exact.eta_dir_tag("other")
    times = np.round(np.arange(0.0, 0.5 + 1e-9, 0.05), 10)
    kw = dict(L=3, hx=0.5, bell="Phi+", r=2, master_seed=MS, times=times, gmn_every=5, regions=[], backend="numpy", m_max=48, tol=1e-11)
    lat = Lattice(3); u = landscape(lat, MS, 2)
    assert (u < 0).any() and (u > 0).any()                                                                                   # this landscape does mix the signs
    a, ma = run_exact.run_one(eta_s=4.0, **kw); b, mb = run_exact.run_one(eta_s=4.0, eta_mode="signed", **kw)
    assert ma["eta_mode"] == "signed" and np.array_equal(a["eta_field"], 4.0 * u)
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in ("eta_field", "fef_ab", "C_ab", "S_half"))               # default = explicit 'signed', bit for bit
    c, mc = run_exact.run_one(eta_s=4.0, eta_mode="abs", **kw)
    assert mc["eta_mode"] == "abs" and np.array_equal(c["eta_field"], 4.0 * np.abs(u)) and np.array_equal(c["u_field"], u) and (c["eta_field"] >= 0).all()
    assert np.abs(c["fef_ab"] - a["fef_ab"]).max() > 1e-4                                                                   # dropping the signs changes the run
    d, _ = run_exact.run_one(eta_s=4.0, eta_mode="abs", hz=0.25, **kw)
    assert np.allclose(d["eta_field"], 4.0 * np.abs(u) + 0.25)                                                              # the uniform field still adds
    with pytest.raises(ValueError):
        run_exact.run_one(eta_s=4.0, eta_mode="other", **kw)
    pk = dict(L=3, hx=0.5, bell="Phi+", r=2, master_seed=MS, times=times, D=4, dt=0.025, cutoff=1e-10, regions=[], dense=True, gloops=6, loop_max=6, loop_every=5, bp_tol=1e-10)
    p1, q1 = run_peps.run_one(eta_s=4.0, eta_mode="abs", **pk)
    assert q1["eta_mode"] == "abs" and np.array_equal(p1["eta_field"], c["eta_field"])
    assert np.abs(p1["fef_ab"] - c["fef_ab"]).max() < 2e-3 and np.abs(p1["fef_ab"] - a["fef_ab"]).max() > 1e-4            # PEPS with |u| follows the exact run with |u|
    p0, q0 = run_peps.run_one(eta_s=4.0, **pk)
    assert q0["eta_mode"] == "signed" and np.array_equal(p0["eta_field"], a["eta_field"])


def test_abs_is_the_signed_run_on_a_landscape_without_negative_sites():
    """Where no site of the landscape is negative, eta |u| = eta u: the 'abs' run repeats the existing run bit for bit (landscape 20 on 4x4)."""
    import run_exact
    lat = Lattice(3)
    r = next(r for r in range(20000) if (landscape(lat, MS, r) > 0).all())
    times = np.round(np.arange(0.0, 0.5 + 1e-9, 0.05), 10)
    kw = dict(L=3, hx=0.5, bell="Phi+", r=r, master_seed=MS, times=times, gmn_every=5, regions=[], backend="numpy", m_max=48, tol=1e-11)
    a, _ = run_exact.run_one(eta_s=4.0, **kw); b, _ = run_exact.run_one(eta_s=4.0, eta_mode="abs", **kw)
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in ("eta_field", "fef_ab", "C_ab", "S_half"))
    assert (landscape(Lattice(4), MS, 20) > 0).all()                                                                        # the 4x4 landscape used as this check in the plan


def test_common_sign_is_irrelevant_and_hx0_is_untouched_exact_3x3():
    """Global spin flip: the field -eta |u| is the same calculation as +eta |u|; at h_x = 0 the field changes no entanglement."""
    lat = Lattice(3); u = landscape(lat, MS, 3)
    Fp, Cp = _curves(lat, 4.0 * np.abs(u), 0.5); Fm, Cm = _curves(lat, -4.0 * np.abs(u), 0.5)
    assert np.abs(Fp - Fm).max() < 1e-12 and np.abs(Cp - Cm).max() < 1e-10
    Fs, _ = _curves(lat, 4.0 * u, 0.5)
    assert np.abs(Fp - Fs).max() > 1e-3                                                                                     # but it is not the signed random field
    F0, C0 = _curves(lat, np.zeros(lat.N), 0.0); F1, C1 = _curves(lat, 4.0 * np.abs(u), 0.0)
    assert np.abs(F1 - F0).max() < 1e-12 and np.abs(C1 - C0).max() < 1e-12


def test_single_flip_weight_is_the_same_for_signed_and_abs_fields():
    """The single-flip weight h_x^2 / (h_x^2 + eps^2), eps = h_i + sum_j z_j, averaged over the neighbour configurations, depends on |h_i| only."""
    lat = Lattice(4); hx = 0.5; nb = {i: [] for i in range(lat.N)}
    for i, j in lat.bonds():
        nb[i].append(j); nb[j].append(i)

    def weight(h):
        return np.array([np.mean([hx ** 2 / (hx ** 2 + (h[s] + sum(z)) ** 2) for z in itertools.product((1, -1), repeat=len(nb[s]))]) for s in range(lat.N)])

    for r in (0, 7, 31):
        u = landscape(lat, MS, r)
        for eta in (4.0, 8.0):
            assert np.abs(weight(eta * u) - weight(eta * np.abs(u))).max() < 1e-14

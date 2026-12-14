"""Longitudinal field of constant size with a site-dependent sign (option --hs of the run scripts; report/D_binary_plan.md)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from tnent import Lattice, landscape, sign_field
from tnent.exact import dense_hamiltonian, initial_state
from tnent.measures import concurrence, fully_entangled_fraction, rdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _curves(lat, J, field, hx, bell="Phi+", n=9, dt=0.25):
    N = lat.N; a, b = lat.pair()
    U = expm(-1j * dense_hamiltonian(lat, J, hx, np.asarray(field, dtype=float)) * dt)
    psi = np.asarray(initial_state(lat, bell)).reshape(-1)
    F, C = [], []
    for _ in range(n):
        r2 = rdm(psi, [a, b], N)
        F.append(fully_entangled_fraction(r2)); C.append(concurrence(r2))
        psi = U @ psi
    return np.array(F), np.array(C)


def _pattern_3x3():
    """A sign pattern on 3x3 in which exactly one pair site is flipped."""
    lat = Lattice(3); a, b = lat.pair()
    s = np.ones(lat.N); s[[0, 2, a]] = -1.0
    return lat, s


def test_sign_field_patterns():
    lat = Lattice(4); a, b = lat.pair()
    u = landscape(lat, 20261106, 3)
    f = sign_field(u, 2.31, 0.5)
    assert np.array_equal(f, 2.31 * np.where(u < 0, -1.0, 1.0)) and np.allclose(np.abs(f), 2.31)      # p = 1/2: the signs of the random field of the landscape
    assert np.all(sign_field(u, 2.31, 0.0) == 2.31) and np.all(sign_field(u, 2.31, 1.0) == -2.31)       # p = 0 is the uniform field
    neg = [set(np.flatnonzero(sign_field(u, 1.0, p) < 0)) for p in (0.125, 0.25, 0.5, 0.75)]
    assert neg[0] <= neg[1] <= neg[2] <= neg[3] and len(neg[2]) > 0                                     # the flipped sets are nested in p
    # the fraction of flipped sites follows p (many landscapes)
    frac = np.mean([np.mean(sign_field(landscape(lat, 20261106, r), 1.0, 0.25) < 0) for r in range(200)])
    assert abs(frac - 0.25) < 0.03
    # the 4x4 pattern is the block of the 5x5 pattern around the pair (common random numbers)
    lat5 = Lattice(5); f5 = sign_field(landscape(lat5, 20261106, 3), 2.31, 0.5).reshape(5, 5)
    assert np.array_equal(f5[1:5, 1:5], f.reshape(4, 4))
    # fixed patterns
    ob = sign_field(u, 1.5, pattern="only_b", lat=lat); pr = sign_field(u, 1.5, pattern="pair", lat=lat); st = sign_field(u, 1.5, pattern="staggered", lat=lat)
    assert list(np.flatnonzero(ob < 0)) == [b] and sorted(np.flatnonzero(pr < 0)) == sorted([a, b])
    assert (st < 0).sum() == 8 and st[a] > 0 and st[b] < 0 and all(st[i] * st[j] < 0 for i, j in lat.bonds())
    assert np.allclose(np.abs(ob), 1.5) and np.allclose(np.abs(pr), 1.5) and np.allclose(np.abs(st), 1.5)
    with pytest.raises(ValueError):
        sign_field(u, 1.0, 1.5)
    with pytest.raises(ValueError):
        sign_field(u, 1.0, pattern="staggered")
    with pytest.raises(ValueError):
        sign_field(u, 1.0, pattern="other", lat=lat)


def test_complement_pattern_is_the_same_calculation_exact_3x3():
    """The global spin flip maps every sign to its opposite and leaves couplings, transverse field and the initial state unchanged."""
    lat, s = _pattern_3x3()
    Fp, Cp = _curves(lat, 1.0, 2.31 * s, 0.5); Fm, Cm = _curves(lat, 1.0, -2.31 * s, 0.5)
    assert np.abs(Fp - Fm).max() < 1e-12 and np.abs(Cp - Cm).max() < 1e-12
    Fu, _ = _curves(lat, 1.0, 2.31 * np.ones(lat.N), 0.5)
    assert np.abs(Fp - Fu).max() > 0.01                                    # but a sign pattern is not the uniform field


def test_sign_pattern_is_a_uniform_field_with_sign_changed_couplings_exact_3x3():
    """X on the flipped sites: uniform field, couplings J s_i s_j (no frustrated plaquette), and Phi+ -> Psi+ when one pair site is flipped."""
    lat, s = _pattern_3x3(); a, b = lat.pair()
    Jg = np.array([s[i] * s[j] for i, j in lat.bonds()])
    assert s[a] * s[b] < 0
    F1, C1 = _curves(lat, 1.0, 2.31 * s, 0.5, "Phi+"); F2, C2 = _curves(lat, Jg, 2.31 * np.ones(lat.N), 0.5, "Psi+")
    assert np.abs(F1 - F2).max() < 1e-12 and np.abs(C1 - C2).max() < 1e-12
    F3, _ = _curves(lat, Jg, 2.31 * np.ones(lat.N), 0.5, "Phi+")
    assert np.abs(F1 - F3).max() > 0.01                                    # the Bell type has to be changed with it
    # staggered pattern = ferromagnet in a uniform field with Psi+ (one sublattice flipped)
    st = sign_field(None, 2.31, pattern="staggered", lat=lat)
    F4, C4 = _curves(lat, 1.0, st, 0.5, "Phi+"); F5, C5 = _curves(lat, -1.0, 2.31 * np.ones(lat.N), 0.5, "Psi+")
    assert np.abs(F4 - F5).max() < 1e-12 and np.abs(C4 - C5).max() < 1e-12


def test_sign_pattern_changes_no_entanglement_at_hx0_3x3():
    lat, s = _pattern_3x3()
    F0, C0 = _curves(lat, 1.0, np.zeros(lat.N), 0.0); F, C = _curves(lat, 1.0, 2.31 * s, 0.0)
    assert np.abs(F - F0).max() < 1e-12 and np.abs(C - C0).max() < 1e-12


def test_complement_pattern_peps_3x3():
    """The truncated PEPS evolution is covariant under the global flip: same pair fidelity, concurrence and simple-update spectra."""
    from tnent.measures import pair_metrics
    from tnent.peps import PEPSEvolver, initial_peps
    lat, s = _pattern_3x3(); a, b = lat.pair()
    out = []
    for sg in (1.0, -1.0):
        ev = PEPSEvolver(initial_peps(lat, "Phi+"), lat, 1.0, 0.5, 0.7 * sg * s, 4)      # D = 4 truncates on 3x3 within this time
        rows = []
        for t in (0.5, 1.0, 1.5, 2.0):
            ev.advance(t, 0.025)
            v = ev.to_dense(); v = v / np.linalg.norm(v)
            m = pair_metrics(rdm(v, [a, b], lat.N))
            rows.append((m["fef"], m["C"], np.sort(ev.bond_spectra().ravel())))
        out.append((rows, ev.stats.max_discarded))
    assert out[0][1] > 1e-6                                       # the bond dimension did truncate
    for (f0, c0, s0), (f1, c1, s1) in zip(out[0][0], out[1][0]):
        assert abs(f0 - f1) < 1e-9 and abs(c0 - c1) < 1e-9 and np.abs(s0 - s1).max() < 1e-9


def test_hs_option_of_the_run_scripts():
    """--hs: the default leaves a run untouched; a non-zero value adds hs * s_i, is recorded, and marks the directory name."""
    import run_exact
    import run_peps
    assert run_exact.sign_dir_tag(0.0) == "" and run_exact.sign_dir_tag(2.31, 0.5) == "_hs2.31p0.5" and run_exact.sign_dir_tag(4.62, 0.125) == "_hs4.62p0.125"
    assert run_exact.sign_dir_tag(2.31, 0.5, "staggered") == "_hs2.31staggered" and run_exact.sign_dir_tag(2.31, 0.5, "only_b") == "_hs2.31only_b"
    times = np.round(np.arange(0.0, 0.5 + 1e-9, 0.05), 10)
    kw = dict(L=3, hx=0.5, bell="Phi+", r=2, master_seed=20261106, times=times, gmn_every=5, regions=[], backend="numpy", m_max=48, tol=1e-11)
    lat = Lattice(3); u = landscape(lat, 20261106, 2)
    a, ma = run_exact.run_one(eta_s=1.0, **kw); b, mb = run_exact.run_one(eta_s=1.0, hs=0.0, **kw)
    assert ma["hs"] == 0.0 and ma["hs_pattern"] == "landscape"
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in ("eta_field", "fef_ab", "C_ab", "S_half"))              # default = explicit zero, bit for bit
    c, mc = run_exact.run_one(eta_s=0.0, hs=2.31, hs_p=0.5, **kw)
    assert mc["hs"] == 2.31 and mc["hs_p"] == 0.5 and np.array_equal(c["eta_field"], sign_field(u, 2.31, 0.5)) and np.array_equal(c["u_field"], u)
    assert len(set(np.sign(c["eta_field"]))) == 2                                                                           # this landscape does mix the signs
    d, _ = run_exact.run_one(eta_s=1.0, hz=0.25, hs=2.31, hs_p=0.25, **kw)
    assert np.allclose(d["eta_field"], 1.0 * u + 0.25 + sign_field(u, 2.31, 0.25))                                         # the three fields add
    e, me = run_exact.run_one(eta_s=0.0, hs=2.31, hs_pattern="staggered", **kw)
    assert me["hs_pattern"] == "staggered" and np.array_equal(e["eta_field"], sign_field(u, 2.31, pattern="staggered", lat=lat))
    f, _ = run_exact.run_one(eta_s=0.0, hz=2.31, **kw)
    assert np.abs(c["fef_ab"] - f["fef_ab"]).max() > 1e-4                                                                   # the sign pattern is not the uniform field
    pk = dict(L=3, hx=0.5, bell="Phi+", r=2, master_seed=20261106, times=times, D=4, dt=0.025, cutoff=1e-10, regions=[], dense=True, gloops=6, loop_max=6, loop_every=5, bp_tol=1e-10)
    p1, q1 = run_peps.run_one(eta_s=0.0, hs=2.31, hs_p=0.5, **pk)
    assert q1["hs"] == 2.31 and q1["hs_p"] == 0.5 and np.array_equal(p1["eta_field"], c["eta_field"])
    assert np.abs(p1["fef_ab"] - c["fef_ab"]).max() < 2e-3 and np.abs(p1["fef_ab"] - f["fef_ab"]).max() > 1e-4            # PEPS with the pattern follows the exact run with the pattern
    p0, q0 = run_peps.run_one(eta_s=0.0, **pk)
    assert q0["hs"] == 0.0 and not np.any(p0["eta_field"])

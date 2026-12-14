"""Uniform longitudinal field h_z added to every site (option --hz of the run scripts; report/D_hz_plan.md)."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from tnent import Lattice
from tnent.exact import dense_hamiltonian, initial_state
from tnent.measures import concurrence, fully_entangled_fraction, rdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _couplings(lat, seed=7):
    return 1 + 2 * np.random.default_rng(seed).uniform(-1, 1, len(lat.bonds()))      # 1 + 2u: mixed signs


def _curves(lat, J, hz, hx, n=13, dt=0.25):
    N = lat.N; a, b = lat.pair()
    U = expm(-1j * dense_hamiltonian(lat, J, hx, np.full(N, hz)) * dt)
    psi = np.asarray(initial_state(lat, "Phi+")).reshape(-1)
    F, C, P = [], [], []
    for _ in range(n):
        r2 = rdm(psi, [a, b], N)
        F.append(fully_entangled_fraction(r2)); C.append(concurrence(r2)); P.append(float(np.real(np.vdot(psi, psi[::-1]))))
        psi = U @ psi
    return np.array(F), np.array(C), np.array(P)


def test_sign_of_uniform_field_is_irrelevant_exact_3x3():
    """The global spin flip maps h_z to -h_z and leaves couplings, transverse field and the initial state unchanged."""
    lat = Lattice(3); J = _couplings(lat)
    for hz in (0.5, 2.31):
        Fp, Cp, Pp = _curves(lat, J, hz, 0.5); Fm, Cm, Pm = _curves(lat, J, -hz, 0.5)
        assert np.abs(Fp - Fm).max() < 1e-12 and np.abs(Cp - Cm).max() < 1e-12 and np.abs(Pp - Pm).max() < 1e-12
        F0, _, P0 = _curves(lat, J, 0.0, 0.5)
        assert np.abs(P0 - 1).max() < 1e-12                       # without a longitudinal field the global flip is conserved
        assert np.abs(Fp - F0).max() > 0.01 and np.abs(Pp[2:]).max() < 0.9      # with it the dynamics changes and the sector is left


def test_uniform_field_changes_no_entanglement_at_hx0_3x3():
    lat = Lattice(3); J = _couplings(lat)
    F0, C0, _ = _curves(lat, J, 0.0, 0.0)
    for hz in (0.5, 2.31):
        F, C, _ = _curves(lat, J, hz, 0.0)
        assert np.abs(F - F0).max() < 1e-12 and np.abs(C - C0).max() < 1e-12


def test_sign_of_uniform_field_is_irrelevant_peps_3x3():
    """The truncated PEPS evolution is covariant as well: same pair fidelity, concurrence and simple-update spectra for h_z and -h_z."""
    from tnent.measures import pair_metrics
    from tnent.peps import PEPSEvolver, initial_peps
    lat = Lattice(3); a, b = lat.pair(); J = _couplings(lat, 11)
    out = []
    for hz in (0.7, -0.7):
        ev = PEPSEvolver(initial_peps(lat, "Phi+"), lat, J, 0.5, np.full(lat.N, hz), 4)      # D = 4 truncates on 3x3 within this time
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


def test_hz_option_of_the_run_scripts():
    """--hz: the default leaves a run untouched; a non-zero value is added to every site, recorded, and marks the directory name."""
    import run_exact
    import run_peps
    assert run_exact.field_dir_tag(0.0) == "" and run_exact.field_dir_tag(0.5) == "_hz0.5" and run_exact.field_dir_tag(2.31) == "_hz2.31"
    times = np.round(np.arange(0.0, 0.5 + 1e-9, 0.05), 10)
    kw = dict(L=3, hx=0.5, bell="Phi+", r=0, master_seed=20261106, times=times, gmn_every=5, regions=[], backend="numpy", m_max=48, tol=1e-11, bond_W=2.0)
    a, ma = run_exact.run_one(eta_s=1.0, **kw); b, mb = run_exact.run_one(eta_s=1.0, hz=0.0, **kw); c, mc = run_exact.run_one(eta_s=1.0, hz=0.5, **kw)
    assert ma["hz"] == 0.0 and mc["hz"] == 0.5
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in ("eta_field", "fef_ab", "C_ab", "S_half"))              # default = explicit zero, bit for bit
    assert np.allclose(c["eta_field"], a["eta_field"] + 0.5) and np.array_equal(c["u_field"], a["u_field"]) and np.array_equal(c["J_bond"], a["J_bond"])
    assert np.abs(c["fef_ab"] - a["fef_ab"]).max() > 1e-4                                                                   # the field does enter the Hamiltonian
    d, md = run_exact.run_one(eta_s=0.0, hz=-0.5, **kw); e, me = run_exact.run_one(eta_s=0.0, hz=0.5, **kw)
    assert np.allclose(e["eta_field"], 0.5) and np.abs(d["fef_ab"] - e["fef_ab"]).max() < 1e-10                             # sign of the field
    pk = dict(L=3, hx=0.5, bell="Phi+", r=0, master_seed=20261106, times=times, D=4, dt=0.025, cutoff=1e-10, regions=[], dense=True, gloops=6, loop_max=6, loop_every=5, bp_tol=1e-10, bond_W=2.0)
    p0, q0 = run_peps.run_one(eta_s=0.0, **pk); p1, q1 = run_peps.run_one(eta_s=0.0, hz=0.5, **pk)
    assert q0["hz"] == 0.0 and q1["hz"] == 0.5 and not np.any(p0["eta_field"]) and np.allclose(p1["eta_field"], 0.5)
    assert np.abs(p1["fef_ab"] - e["fef_ab"]).max() < 2e-3 and np.abs(p0["fef_ab"] - p1["fef_ab"]).max() > 1e-4            # PEPS with the field follows the exact run with the field

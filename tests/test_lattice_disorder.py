import numpy as np
from tnent import Lattice, landscape, eta_field


def test_bonds_and_pair():
    for L in (2, 3, 4, 5):
        lat = Lattice(L)
        assert len(lat.bonds()) == 2 * L * (L - 1)
        a, b = lat.pair()
        assert b == a + 1
        assert lat.sublattice(a) != lat.sublattice(b)
    assert Lattice(4).pair() == (5, 6)
    assert Lattice(5).pair() == (12, 13)


def test_regions_are_inside_lattice():
    for L in (4, 5):
        lat = Lattice(L)
        for name, sites in lat.regions().items():
            assert all(0 <= s < lat.N for s in sites), name
            assert len(set(sites)) == len(sites)


def test_half_cut_separates_pair():
    for L in (4, 5):
        lat = Lattice(L)
        left, right = lat.half_cut()
        a, b = lat.pair()
        assert a in left and b in right
        assert sorted(left + right) == list(range(lat.N))
    assert len(Lattice(4).half_cut()[0]) == 8


def test_landscape_shared_between_L4_and_L5():
    u5 = landscape(Lattice(5), 123, 7).reshape(5, 5)
    u4 = landscape(Lattice(4), 123, 7).reshape(4, 4)
    assert np.allclose(u4, u5[1:5, 1:5])
    assert np.all(np.abs(u5) <= 1.0)
    assert np.allclose(u5, landscape(Lattice(5), 123, 7).reshape(5, 5))
    assert not np.allclose(u5, landscape(Lattice(5), 123, 8).reshape(5, 5))
    assert np.allclose(eta_field(u4, 4.0), 4.0 * u4)


def test_output_filenames_with_fractional_eta():
    """Regression: eta=0.5 must not collapse to eta0.npz (Path.with_suffix pitfall)."""
    from pathlib import Path
    outdir = Path("x")
    eta_s, r = 0.5, 3
    assert (outdir / f"eta{eta_s:g}_r{r:04d}.npz").name == "eta0.5_r0003.npz"
    assert (outdir / f"eta{eta_s:g}_r{r:04d}").with_suffix(".npz").name == "eta0.npz"  # the pitfall

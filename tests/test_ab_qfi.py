import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_ab_qfi import analyze, physical, qfi, G


def pure(v):
    a = np.array(v, complex)
    return np.outer(a, a.conj()) / np.vdot(a,a)


plus = pure([1,0,0,1])
minus = pure([1,0,0,-1])
mixed = (plus + minus)/2


class TestLocalQFI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / "analysis"

    def write(self, r, states, *, eta=4, bp=None, flags=None, name=None, **overrides):
        times = list(range(len(states)))
        meta = dict(r=r,eta=eta,engine="peps",L=16,pair=[119,120],times=times,
                    rdm_tol=1e-10,gloops=6,master_seed=20261106,D=8,wall_seconds=float(r))
        meta.update(overrides)
        np.savez(self.folder / (name or f"eta{eta}_r{r:04d}.npz"),
                 meta=json.dumps(meta), pair=meta["pair"], times=times, loop_rho_AB=states,
                 bp_rho_AB=states if bp is None else bp,
                 bp_converged=np.ones(len(times),bool) if flags is None else flags)

    def test_analytic_values(self):
        for rho, expected in [(plus,4.), (pure([1,0,0,1j]),4.), (mixed,0.),
                              (pure([1,1,1,1]),2.), (pure([0,1,1,0]),0.)]:
            self.assertAlmostEqual(qfi(rho), expected)
        for v in np.linspace(0.,1.,11):
            self.assertAlmostEqual(qfi(v*plus+(1-v)*mixed),4*v*v)

    def test_both_averages_and_separate_readouts(self):
        self.write(0,[plus,plus],bp=[plus,mixed])
        self.write(1,[plus,minus],bp=[plus,mixed])
        self.write(0,[plus,plus],eta=0)
        analyze(self.folder,self.out)
        with np.load(self.out / "eta4.0_loop_mean.npz",allow_pickle=False) as f:
            np.testing.assert_allclose(f["mean_qfi"],[4,4])
            np.testing.assert_allclose(f["qfi_of_mean_rho"],[4,0],atol=1e-12)
            np.testing.assert_allclose(f["gap"],[0,4],atol=1e-12)
            np.testing.assert_allclose(f["mean_rho_AB"][1],mixed)
        with np.load(self.out / "eta4.0_bp_mean.npz") as f:
            np.testing.assert_allclose(f["mean_qfi"],[4,0],atol=1e-12)
        with np.load(self.out / "eta0.0_loop_mean.npz") as f:
            np.testing.assert_allclose(f["qfi_of_mean_rho"],[4,4])
            self.assertTrue(np.isnan(f["mean_qfi_sem"]).all())
        with self.assertRaises(FileExistsError):
            analyze(self.folder,self.out)

    def test_invalid_mask_and_sem(self):
        bad = np.diag([1.1,-.1,0,0]).astype(complex)
        self.write(0,[plus,plus,plus,plus],flags=[True,True,False,True])
        self.write(1,[mixed,bad,plus,plus*np.nan],flags=[True,True,False,True])
        analyze(self.folder,self.out,["loop"])
        with np.load(self.out / "eta4.0_loop_mean.npz") as f:
            np.testing.assert_array_equal(f["n_valid"],[2,1,0,1])
            np.testing.assert_allclose(f["mean_qfi"],[2,4,np.nan,4])
            np.testing.assert_allclose(f["qfi_of_mean_rho"],[1,4,np.nan,4])
            np.testing.assert_allclose(f["mean_qfi_sem"],[2,np.nan,np.nan,np.nan])
        with (self.out / "by_realization.csv").open() as fp:
            labels = {row["status"] for row in csv.DictReader(fp)}
        self.assertEqual(labels,{"ok","negative_eigenvalue","nonfinite","bp_not_converged"})

    def test_duplicates_and_count(self):
        self.write(0,[plus])
        with self.assertRaisesRegex(ValueError,"count"):
            analyze(self.folder,self.out,expected=2)
        self.write(0,[plus],name="eta4.0_r0000.npz")
        with self.assertRaisesRegex(ValueError,"duplicate"):
            analyze(self.folder,self.out)

    def test_incompatible_configs(self):
        self.write(0,[plus])
        self.write(1,[plus],master_seed=23)
        with self.assertRaisesRegex(ValueError,"mixed configuration"):
            analyze(self.folder,self.out)

    def test_physical_validation(self):
        self.assertEqual(physical(plus*2,1e-10)[1],"bad_trace")
        damaged = plus.copy()
        damaged[0,3] = 0
        self.assertEqual(physical(damaged,1e-10)[1],"nonhermitian")
        tiny = np.diag([1+1e-13,-1e-13,0,0]).astype(complex)
        self.assertEqual(physical(tiny,1e-10)[1],"ok")

    def test_random_mixed_states(self):
        # Independent SLD via the Sylvester equation in vectorized form.
        rng = np.random.default_rng(32)
        for _ in range(12):
            a = rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
            rho = a @ a.conj().T
            rho /= np.trace(rho)
            derivative = -1j*(G @ rho - rho @ G)
            mat = np.kron(rho,np.eye(4))+np.kron(np.eye(4),rho.T)
            sld = np.linalg.solve(mat,2*derivative.ravel()).reshape(4,4)
            self.assertAlmostEqual(qfi(rho),np.trace(derivative @ sld).real,10)


if __name__ == "__main__":
    unittest.main()

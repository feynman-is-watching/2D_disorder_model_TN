from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_ab_qfi import qfi
from qfi_resample import COLUMNS, bootstrap, jackknife, qfi_batch, resample_columns


def dephased_bell(c):
    """Bell-diagonal-type state with populations 1/2 on |00>,|11> and coherence c (|c| <= 1/2)."""
    r = np.zeros((4, 4), complex)
    r[0, 0] = r[3, 3] = 0.5
    r[0, 3], r[3, 0] = c, np.conj(c)
    return r


class TestResample(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        n = 9
        self.c = rng.uniform(0.1, 0.5, n) * np.exp(1j * rng.uniform(0, 2 * np.pi, n))
        self.rhos = np.array([dephased_bell(c) for c in self.c])

    def test_batch_matches_reference_qfi(self):
        rng = np.random.default_rng(2)
        for _ in range(10):
            a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            r = a @ a.conj().T
            r /= np.trace(r).real
            self.assertAlmostEqual(qfi_batch(r), qfi(r), places=10)

    def test_dephased_bell_formula(self):
        for c in self.c:
            self.assertAlmostEqual(qfi(dephased_bell(c)), 16 * abs(c) ** 2, places=10)

    def test_jackknife_equals_u_statistic(self):
        n, s = len(self.c), self.c.sum()
        u = 16 * (abs(s) ** 2 - np.sum(abs(self.c) ** 2)) / (n * (n - 1))
        est, se = jackknife(self.rhos)
        self.assertAlmostEqual(est, u, places=10)
        self.assertGreater(se, 0)
        naive = qfi(self.rhos.mean(0))
        self.assertLess(est, naive)

    def test_identical_samples_have_no_correction(self):
        rhos = np.array([dephased_bell(0.3j)] * 5)
        est, se = jackknife(rhos)
        self.assertAlmostEqual(est, 16 * 0.09, places=10)
        self.assertAlmostEqual(se, 0, places=10)
        sd, lo, hi = bootstrap(rhos, 200, np.random.default_rng(0))
        self.assertAlmostEqual(sd, 0, places=10)
        self.assertAlmostEqual(lo, hi, places=10)

    def test_bootstrap_interval_covers_naive(self):
        sd, lo, hi = bootstrap(self.rhos, 500, np.random.default_rng(0))
        naive = qfi(self.rhos.mean(0))
        self.assertTrue(lo <= naive <= hi)
        self.assertGreater(sd, 0)

    def test_resample_columns_skips_invalid(self):
        seqs = [[(r, "ok"), (None, "nonfinite")] for r in self.rhos]
        out = resample_columns(seqs, 2, n_boot=50)
        self.assertEqual(set(out), set(COLUMNS))
        self.assertTrue(np.isfinite(out[COLUMNS[0]][0]))
        self.assertTrue(all(np.isnan(out[k][1]) for k in COLUMNS))
        one = resample_columns(seqs[:1], 2, n_boot=50)
        self.assertTrue(all(np.isnan(one[k][0]) for k in COLUMNS))


if __name__ == "__main__":
    unittest.main()

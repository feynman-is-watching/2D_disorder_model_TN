import unittest

import numpy as np

from tnent import Lattice, exact, measures, magnetization as mag


class MagnetizationTests(unittest.TestCase):
    def test_representatives_are_unique_and_deterministic(self):
        lat = Lattice(4)
        a, b = lat.pair()
        targets = mag.radial_targets(lat, a, b, shells=[1, 2, 4])
        self.assertEqual([lat.coords(t.site) for t in targets], [(2, 1), (2, 2), (3, 1)])
        self.assertEqual([t.distance_squared for t in targets], [1, 2, 4])
        self.assertEqual(mag.radial_targets(lat, a, b, max_shells=1, include_partner=True)[0].site, b)
        with self.assertRaisesRegex(ValueError, "no eligible site"):
            mag.radial_targets(lat, a, b, shells=[3])

    def test_initial_bell_entropies_and_correlations(self):
        lat = Lattice(3)
        pair = lat.pair()
        psi = exact.initial_state(lat, "Phi+")
        rho = measures.rdm(psi, pair, lat.N)
        for anchor_index in (0, 1):
            obs = mag.entropy_observables(rho, anchor_index)
            self.assertAlmostEqual(obs["S_j_rest_bits"], 1)
            self.assertAlmostEqual(obs["S_AB_rest_bits"], 0)
        raw, connected, *_ = mag.correlation_observables(rho)
        np.testing.assert_allclose(raw, [1, -1, 1], atol=1e-12)
        np.testing.assert_allclose(connected, raw, atol=1e-12)

    def test_bloch_entropy_with_broken_symmetry_and_invalid_spectrum(self):
        y_plus = np.array([1, 1j]) / np.sqrt(2)
        rho_y = np.outer(y_plus, y_plus.conj())
        obs = mag.entropy_observables(np.kron(rho_y, rho_y), 1)
        self.assertAlmostEqual(obs["S_j_rest_bits"], 0)
        self.assertAlmostEqual(obs["S_j_from_X_bits"], 1)
        invalid = mag.entropy_observables(np.diag([1.001, -0.001, 0, 0]), 1)
        self.assertTrue(np.isnan(invalid["S_AB_rest_bits"]))
        self.assertLess(invalid["min_eig_rho_AB"], 0)

    def test_bp_corridor_transmits_two_hop_correlation(self):
        from tnent import peps

        lat = Lattice(3)
        a, b = lat.pair()
        left = lat.index(1, 0)
        psi = peps.initial_peps(lat, "Phi+")
        h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        cnot = np.eye(4)[[0, 1, 3, 2]]
        psi.gate_(h, lat.coords(left), contract=True)
        psi.gate_(cnot, (lat.coords(a), lat.coords(left)), contract="split")
        bp, _ = peps.run_bp(psi)
        path = mag.corridor(lat, b, left)
        self.assertEqual(set(path), {left, a, b})
        got = mag.corridor_rdm(bp, lat, b, left, path)
        direct = peps.rdm_exact_contract(psi, lat, [b, left], optimize="greedy")
        _, connected, *_ = mag.correlation_observables(got)
        np.testing.assert_allclose(got, direct, atol=1e-10)
        np.testing.assert_allclose(connected, [0, 0, 1], atol=1e-10)

        bp.normalize_message_pairs()
        bp.normalize_tensors()
        regions = mag.corridor_loop_regions(bp, lat, path, cutoff=5)
        np.testing.assert_allclose(mag.corridor_loop_rdm(bp, lat, b, left, regions), direct, atol=1e-10)

    def test_loop_corr_matches_existing_estimator_and_corrects_a_distant_pair(self):
        from tnent import peps

        lat = Lattice(3)
        a, b = lat.pair()
        target = lat.index(1, 0)
        ev = peps.evolve_peps(lat, 1.0, 0.5, np.zeros(lat.N), "Phi+", [0.3],
                             4, 0.025, lambda *_: None)
        bp, _ = peps.run_bp(ev.state())
        reference = peps.rdm_bp(bp, lat, [a, b], gloops=4, method="loop")
        near = mag.corridor_loop_regions(bp, lat, mag.corridor(lat, a, b), cutoff=4)
        np.testing.assert_allclose(mag.corridor_loop_rdm(bp, lat, a, b, near), reference, atol=1e-10)

        path = mag.corridor(lat, b, target)
        base_only = mag.corridor_loop_regions(bp, lat, path, cutoff=len(path))
        far = mag.corridor_loop_regions(bp, lat, path, cutoff=len(path) + 2)
        self.assertGreater(len(far), 1)
        bp_rho = mag.corridor_rdm(bp, lat, b, target, path)
        np.testing.assert_allclose(mag.corridor_loop_rdm(bp, lat, b, target, base_only), bp_rho, atol=1e-10)
        corrected = mag.corridor_loop_rdm(bp, lat, b, target, far)
        self.assertTrue(np.isfinite(corrected).all())
        self.assertGreater(np.linalg.norm(corrected - bp_rho), 1e-9)


if __name__ == "__main__":
    unittest.main()

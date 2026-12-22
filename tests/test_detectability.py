"""Checks on the burst-size measure, using noise whose answer is known."""

import unittest

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from src.eeg.analysis.detectability import make_burst, measured_size, predicted_size, thesis_auc
from src.eeg.analysis.noise import generate_pink_noise

FS = 160
BANDS = [2, 6, 10, 20, 40]


class DetectabilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        np.random.seed(0)
        cls.white = np.random.randn(32, 20_000)
        cls.pink = np.stack([generate_pink_noise(20_000) for _ in range(32)])

    def test_white_noise_matches_the_textbook_formula(self):
        for band in BANDS:
            burst = make_burst(band, FS)
            exact = np.sqrt(2) * norm.ppf(0.9) / np.sqrt(np.sum(burst**2))
            with self.subTest(band=band):
                self.assertAlmostEqual(measured_size(self.white, burst).mean() / exact, 1, delta=0.05)
                self.assertAlmostEqual(predicted_size(self.white, burst, FS).mean() / exact, 1, delta=0.05)

    def test_prediction_matches_measurement_in_pink_noise(self):
        for band in BANDS:
            burst = make_burst(band, FS)
            with self.subTest(band=band):
                ratio = predicted_size(self.pink, burst, FS).mean() / measured_size(self.pink, burst).mean()
                self.assertAlmostEqual(ratio, 1, delta=0.05)

    def test_a_burst_of_that_size_really_scores_090(self):
        burst = make_burst(6, FS)
        size = measured_size(self.pink, burst).mean()
        trials = self.pink[:, : 20_000 // len(burst) * len(burst)].reshape(-1, len(burst))
        present = np.arange(len(trials)) % 2 == 0
        scores = (trials + size * present[:, None] * burst) @ burst
        self.assertAlmostEqual(roc_auc_score(present, scores), 0.9, delta=0.03)

    def test_size_follows_the_units_of_the_noise(self):
        burst = make_burst(10, FS)
        np.testing.assert_allclose(measured_size(3 * self.pink, burst), 3 * measured_size(self.pink, burst))

    def test_a_rhythm_hides_bursts_at_its_own_frequency_only(self):
        rhythm = np.sin(2 * np.pi * 10.1 * np.arange(20_000) / FS)
        for band, low, high in [(10, 3, np.inf), (40, 0.95, 1.05)]:
            burst = make_burst(band, FS)
            ratio = measured_size(self.white + rhythm, burst).mean() / measured_size(self.white, burst).mean()
            with self.subTest(band=band):
                self.assertTrue(low < ratio < high, ratio)

    def test_thesis_score_runs_from_certain_to_guessing(self):
        burst = 0.3 * make_burst(40, FS)
        segments = np.random.default_rng(1).standard_normal((2000, len(burst)))
        before = segments.copy()
        self.assertGreater(thesis_auc(segments, burst, 0.1), 0.99)
        self.assertAlmostEqual(thesis_auc(segments, burst, 1000), 0.5, delta=0.05)
        np.testing.assert_array_equal(segments, before)


if __name__ == "__main__":
    unittest.main()
